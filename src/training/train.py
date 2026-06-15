"""Training loop for per-layer sparse skip transcoders on Llama-3.3-70B.

Entry points (must match jobs/*.sbatch)::

    python -m src.training.train --config configs/<cfg>.yaml --estimate-norms
    python -m src.training.train --config configs/<cfg>.yaml [--resume]

Structure
---------
``TrainerCore`` is the testable heart: it owns one ``VariantUnit`` per
(layer, variant) pair and consumes flattened activation micro-batches —
no LLM, no GPU required (the CPU unit tests drive it directly). ``main``
wires it to the frozen-model harvester, the token-shard reader, signals,
wandb/jsonl logging and the CheckpointManager.

Precision (decided; memory table in src/training/CHECKPOINT_FORMAT.md):
fp32 transcoder weights + fp32 grads + fp32 Adam moments, bf16 autocast for
all matmuls (sparsify's convention). Activations stay bf16 end-to-end until
the transcoder forward.

Schedule: linear warmup over ``lr_warmup_steps`` -> constant -> linear
cooldown to 0 over the final ``cooldown_frac`` of total steps. Grad clip 1.0
per (layer, variant). One Adam per variant (sparsify defaults: betas
(0.9, 0.999), eps 1e-8; the sweep lr grid {7e-5, 2e-4} brackets sparsify's
auto-lr 2e-4/sqrt(131072/2^14) ~= 7.1e-5).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .checkpoint import CheckpointManager
from .config import TrainRunConfig, Variant, load_config
from .data import Cursor, TokenShardReader
from .norms import load_norm_scalers
from .transcoder import SkipTranscoder


# --------------------------------------------------------------------- schedule
def lr_scale(step: int, total_steps: int, warmup_steps: int, cooldown_start: int) -> float:
    """Warmup -> constant -> linear cooldown. Pure function of the step index."""
    scale = 1.0
    if warmup_steps > 0:
        scale = min(scale, (step + 1) / warmup_steps)
    if total_steps > cooldown_start:
        scale = min(scale, max(0.0, (total_steps - step) / (total_steps - cooldown_start)))
    return scale


# ------------------------------------------------------------------ placement
def resolve_placement(cfg: TrainRunConfig) -> dict[tuple[int, int], torch.device]:
    """{(layer, variant_idx): device}, layer-major, per config.placement."""
    keys = [
        (L, vi)
        for L in cfg.model.hook_layers
        for vi in range(len(cfg.variants))
    ]
    if isinstance(cfg.placement, str):
        assert cfg.placement == "auto", f"unknown placement {cfg.placement!r}"
        n_gpu = torch.cuda.device_count()
        if n_gpu == 0:
            return {k: torch.device("cpu") for k in keys}
        return {k: torch.device(f"cuda:{i % n_gpu}") for i, k in enumerate(keys)}
    devs = [torch.device(f"cuda:{d}" if isinstance(d, int) else d) for d in cfg.placement]
    return dict(zip(keys, devs))


# ----------------------------------------------------------------- VariantUnit
class VariantUnit:
    """One transcoder + Adam for a single (layer, variant) pair."""

    def __init__(
        self,
        cfg: TrainRunConfig,
        layer: int,
        variant: Variant,
        device: torch.device,
        s_in: float,
        s_out: float,
    ):
        self.cfg = cfg
        self.layer = layer
        self.variant = variant
        self.device = device
        self.s_in = float(s_in)
        self.s_out = float(s_out)
        tc_cfg = cfg.transcoder
        self.tc = SkipTranscoder(
            tc_cfg.d_model,
            tc_cfg.d_features,
            variant.k,
            activation=tc_cfg.activation,
            threshold_ema_decay=tc_cfg.threshold_ema_decay,
            device=device,
        )
        self.opt = torch.optim.Adam(
            self.tc.parameters(),
            lr=variant.lr,
            betas=tuple(cfg.training.adam_betas),
            eps=cfg.training.adam_eps,
        )
        self.initialized = False  # data-dependent b_enc/b_dec init done?
        self._reset_step_stats()

    def _reset_step_stats(self):
        self.fvu_sum = 0.0
        self.auxk_sum = 0.0
        self.l0_sum = 0.0
        self.n_chunks = 0
        self.did_fire_step = torch.zeros(
            self.cfg.transcoder.d_features, dtype=torch.bool, device=self.device
        )

    @property
    def key(self) -> tuple[int, str]:
        return (self.layer, self.variant.tag)

    def process_chunk(self, x: Tensor, y: Tensor, chunks_per_step: int) -> None:
        """x/y: [n, d_model] RAW activations (any device/float dtype)."""
        x = x.to(self.device, non_blocking=True) / self.s_in
        y = y.to(self.device, non_blocking=True) / self.s_out
        if os.environ.get("TC_DEBUG_NONFINITE") == "1":
            # Pinpoint a data-dependent blow-up: report which harvested tensor
            # (and how badly) goes non-finite, before it corrupts a CUDA kernel.
            for nm, t in (("x_in", x), ("y_out", y)):
                nf = (~torch.isfinite(t)).sum().item()
                if nf:
                    raise RuntimeError(
                        f"[{self.key}] non-finite {nm}: {nf}/{t.numel()} bad; "
                        f"absmax={t.abs().amax().item():.3e} s_in={self.s_in:.3e} "
                        f"s_out={self.s_out:.3e}"
                    )
        if not self.initialized:
            self.tc.init_from_data(x.float().mean(0), y.float().mean(0))
            self.initialized = True
        tcc = self.cfg.transcoder
        dead_mask = (
            self.tc.dead_mask(tcc.dead_tokens_threshold) if tcc.auxk_alpha > 0 else None
        )
        out = self.tc(x, y, dead_mask=dead_mask)
        loss = out.fvu + tcc.auxk_alpha * out.auxk_loss
        (loss / chunks_per_step).backward()

        self.fvu_sum += float(out.fvu)
        self.auxk_sum += float(out.auxk_loss)
        self.l0_sum += float(out.l0)
        self.n_chunks += 1
        self.did_fire_step |= out.did_fire

    def end_step(self, scale: float, trained_tokens_in_step: int) -> dict[str, float]:
        torch.nn.utils.clip_grad_norm_(self.tc.parameters(), self.cfg.training.grad_clip)
        lr = self.variant.lr * scale
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.tc.update_fired_counters(self.did_fire_step, trained_tokens_in_step)

        n = max(self.n_chunks, 1)
        tcc = self.cfg.transcoder
        metrics = {
            "loss": self.fvu_sum / n + tcc.auxk_alpha * self.auxk_sum / n,
            "fvu": self.fvu_sum / n,
            "auxk": self.auxk_sum / n,
            "l0": self.l0_sum / n,
            "dead_frac": float(
                self.tc.dead_mask(tcc.dead_tokens_threshold).float().mean()
            ),
            "threshold_global": float(self.tc.threshold_global),
            "lr": lr,
        }
        self._reset_step_stats()
        return metrics


# ----------------------------------------------------------------- TrainerCore
class TrainerCore:
    """Device-agnostic multi-(layer,variant) trainer over activation micros."""

    def __init__(self, cfg: TrainRunConfig, scalers: dict[int, tuple[float, float]]):
        cfg.validate()
        self.cfg = cfg
        placement = resolve_placement(cfg)
        self.units: dict[tuple[int, str], VariantUnit] = {}
        for L in cfg.model.hook_layers:
            s_in, s_out = scalers[L]
            for vi, v in enumerate(cfg.variants):
                u = VariantUnit(cfg, L, v, placement[(L, vi)], s_in, s_out)
                self.units[u.key] = u

        t = cfg.training
        self.micros_per_step = t.batch_tokens // (t.model_micro_seqs * cfg.data.seq_len)
        self.chunks_per_step = t.batch_tokens // t.tc_micro_tokens
        self.step = 0
        self.tokens_seen = 0       # raw tokens (incl. excluded), drives the budget
        self.trained_tokens = 0    # mask-surviving tokens, drives dead counters
        self._micro_in_step = 0
        self._step_trained_tokens = 0

    def units_of_layer(self, layer: int) -> list[VariantUnit]:
        return [u for u in self.units.values() if u.layer == layer]

    def train_micro(
        self, acts: dict[int, tuple[Tensor, Tensor]], mask: Tensor
    ) -> dict[tuple[int, str], dict[str, float]] | None:
        """acts: {layer: (mlp_in, mlp_out)}, each [..., d_model] RAW (un-normalized);
        mask: bool, broadcast-flattenable to the token dim. Returns per-unit metrics
        when this micro completes an optimizer step, else None."""
        mask_flat = mask.reshape(-1)
        n_raw = mask_flat.numel()
        n_kept = int(mask_flat.sum())
        chunk = self.cfg.training.tc_micro_tokens

        for L in self.cfg.model.hook_layers:
            x, y = acts[L]
            x = x.reshape(-1, x.shape[-1])
            y = y.reshape(-1, y.shape[-1])
            m = mask_flat.to(x.device)
            x, y = x[m], y[m]
            for lo in range(0, x.shape[0], chunk):
                xc, yc = x[lo : lo + chunk], y[lo : lo + chunk]
                for u in self.units_of_layer(L):
                    u.process_chunk(xc, yc, self.chunks_per_step)

        self.tokens_seen += n_raw
        self._step_trained_tokens += n_kept
        self._micro_in_step += 1
        if self._micro_in_step < self.micros_per_step:
            return None

        scale = lr_scale(
            self.step,
            self.cfg.total_steps,
            self.cfg.training.lr_warmup_steps,
            self.cfg.cooldown_start_step,
        )
        metrics = {
            key: u.end_step(scale, self._step_trained_tokens)
            for key, u in self.units.items()
        }
        self.trained_tokens += self._step_trained_tokens
        self.step += 1
        self._micro_in_step = 0
        self._step_trained_tokens = 0
        return metrics

    # ------------------------------------------------------------- checkpoint
    def ckpt_units(self):
        return {
            key: (u.tc, u.opt, {"initialized": u.initialized})
            for key, u in self.units.items()
        }

    def shared_state(self, cursor: Cursor) -> dict:
        return {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "trained_tokens": self.trained_tokens,
            "cursor": cursor.to_json(),
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }

    def load_shared(self, shared: dict, extras: dict[tuple[int, str], dict]) -> Cursor:
        self.step = int(shared["step"])
        self.tokens_seen = int(shared["tokens_seen"])
        self.trained_tokens = int(shared["trained_tokens"])
        self._micro_in_step = 0
        self._step_trained_tokens = 0
        for key, extra in extras.items():
            self.units[key].initialized = bool(extra.get("initialized", True))
        rng = shared.get("rng", {})
        if "torch" in rng:
            torch.set_rng_state(rng["torch"].cpu().to(torch.uint8))
        if torch.cuda.is_available() and rng.get("cuda"):
            try:
                torch.cuda.set_rng_state_all(
                    [s.cpu().to(torch.uint8) for s in rng["cuda"]]
                )
            except RuntimeError as e:  # different GPU count than at save time
                print(f"WARNING: could not restore CUDA RNG states: {e}")
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "python" in rng:
            random.setstate(rng["python"])
        return Cursor.from_json(shared["cursor"])


# -------------------------------------------------------------------- logging
class MetricsLogger:
    def __init__(self, cfg: TrainRunConfig, resumed: bool):
        self.cfg = cfg
        self.path = cfg.run_dir / "metrics.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.wandb = None
        try:
            import wandb  # WANDB_MODE env (offline/disabled) is respected

            run_id = f"{cfg.run_name}".replace("/", "_")
            self.wandb = wandb.init(
                project=cfg.log.wandb_project,
                entity=cfg.log.wandb_entity,
                name=cfg.run_name,
                id=run_id,
                resume="allow" if resumed else None,
                config=json.loads(json.dumps(cfg, default=lambda o: o.__dict__)),
            )
        except Exception as e:  # wandb must never kill training
            print(f"WARNING: wandb disabled ({e})")

    def log(self, step: int, record: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if self.wandb is not None:
            flat = {}
            for k, v in record.items():
                if isinstance(v, dict):
                    flat.update({f"{k}/{kk}": vv for kk, vv in v.items()})
                else:
                    flat[k] = v
            self.wandb.log(flat, step=step)

    def finish(self):
        if self.wandb is not None:
            self.wandb.finish()


# ----------------------------------------------------------------------- main
def estimate_norms_main(cfg: TrainRunConfig) -> int:
    from .model_harvest import load_truncated_model
    from .norms import estimate_norms

    if cfg.norm_scalers_path.exists():
        print(f"norm scalers already at {cfg.norm_scalers_path}; skipping estimation")
        return 0
    reader = make_reader(cfg)
    model = load_truncated_model(cfg.model)
    estimate_norms(cfg, model, reader)
    return 0


def make_reader(cfg: TrainRunConfig) -> TokenShardReader:
    return TokenShardReader(
        cfg.data.tokenized_dir,
        seq_len=cfg.data.seq_len,
        num_jobs=cfg.data.num_jobs,
        job_index=cfg.data.job_index,
        row_range=tuple(cfg.data.row_range) if cfg.data.row_range else None,
    )


def train_main(cfg: TrainRunConfig, resume: bool) -> int:
    from .model_harvest import ActivationHarvester, load_truncated_model

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    done_path = run_dir / "DONE"
    if done_path.exists():
        print(f"{done_path} exists; nothing to do")
        return 0

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    scalers = load_norm_scalers(cfg.norm_scalers_path, cfg.model.hook_layers)
    reader = make_reader(cfg)
    core = TrainerCore(cfg, scalers)
    # Checkpoints are WRITTEN to cfg.ckpt_dir (fast node-local NVMe in prod) and
    # MIRRORED to cfg.ckpt_mirror_dir (durable BeeGFS run_dir). In local dev /
    # tests ckpt_dir == run_dir and ckpt_mirror_dir is None (old behaviour).
    ckpt_dir = cfg.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointManager(
        ckpt_dir, list(core.units.keys()), mirror_dir=cfg.ckpt_mirror_dir
    )
    if cfg.ckpt_mirror_dir is not None:
        print(f"checkpoints: local {ckpt_dir} -> mirror {cfg.ckpt_mirror_dir} "
              f"(every {cfg.checkpoint.mirror_every_minutes:g} min, + SIGTERM/DONE)")

    resumed_step = None
    if resume:
        resumed_step = ckpt.find_latest()
        if resumed_step is not None:
            shared, extras = ckpt.load(resumed_step, core.ckpt_units())
            cursor = core.load_shared(shared, extras)
            reader.set_cursor(cursor)
            print(
                f"resumed from step {core.step} "
                f"({core.tokens_seen:_} tokens, cursor row {cursor.global_row})"
            )
        else:
            print("--resume requested but no valid checkpoint found; starting fresh")

    total_steps = cfg.total_steps
    if core.step >= total_steps:
        print("token budget already complete; writing DONE")
        done_path.write_text("already complete at resume\n")
        return 0

    # Frozen model + hooks.
    model = load_truncated_model(cfg.model)
    harvester = ActivationHarvester(model, cfg.model.hook_layers)
    input_device = model.get_input_embeddings().weight.device

    exclude = torch.tensor(
        cfg.training.exclude_tokens, dtype=torch.long, device=input_device
    )

    # Signal handling: finish the current step, checkpoint everything, exit 0.
    stop_requested = {"flag": False, "sig": None}

    def _handler(signum, frame):
        stop_requested["flag"] = True
        stop_requested["sig"] = signum
        print(f"received signal {signum}; will checkpoint at next step boundary")

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGUSR1, _handler)

    logger = MetricsLogger(cfg, resumed=resumed_step is not None)

    def save(step: int) -> None:
        t0 = time.time()
        ckpt.save(
            step,
            core.ckpt_units(),
            core.shared_state(reader.cursor),
            keep_last=cfg.checkpoint.keep_last,
            norm_scalers_path=cfg.norm_scalers_path,
        )
        print(f"checkpoint step {step} saved (local) in {time.time() - t0:.1f}s")

    def mirror() -> None:
        if cfg.ckpt_mirror_dir is None:
            return
        t0 = time.time()
        mstep = ckpt.mirror_latest(keep_last=cfg.checkpoint.keep_last)
        if mstep is not None:
            print(f"checkpoint step {mstep} mirrored to BeeGFS in "
                  f"{time.time() - t0:.1f}s")

    last_ckpt_time = time.time()
    last_mirror_time = time.time()
    last_log_time = time.time()
    last_log_tokens = core.tokens_seen
    exhausted = False

    print(
        f"training {len(core.units)} (layer,variant) units, "
        f"{total_steps} steps x {cfg.training.batch_tokens:_} tokens "
        f"(start step {core.step})"
    )
    while core.step < total_steps:
        batch = reader.next_batch(cfg.training.model_micro_seqs)
        if batch is None or batch.shape[0] < cfg.training.model_micro_seqs:
            print(
                f"WARNING: data exhausted at step {core.step} "
                f"({core.tokens_seen:_} / {cfg.training.token_budget:_} tokens)"
            )
            exhausted = True
            break
        input_ids = torch.from_numpy(batch).to(input_device)
        if exclude.numel():
            mask = torch.isin(input_ids, exclude, invert=True)
        else:
            mask = torch.ones_like(input_ids, dtype=torch.bool)

        acts = harvester.harvest(input_ids)
        metrics = core.train_micro(acts, mask)
        if metrics is None:
            continue

        # ---- step boundary ----
        step = core.step
        if step % cfg.log.log_every_steps == 0 or step == total_steps:
            now = time.time()
            tps = (core.tokens_seen - last_log_tokens) / max(now - last_log_time, 1e-9)
            last_log_time, last_log_tokens = now, core.tokens_seen
            record = {
                "step": step,
                "tokens": core.tokens_seen,
                "trained_tokens": core.trained_tokens,
                "tokens_per_sec": tps,
                **{
                    f"layer_{L}/{tag}": m
                    for (L, tag), m in metrics.items()
                },
            }
            logger.log(step, record)
            head = next(iter(metrics.values()))
            print(
                f"step {step}/{total_steps} tokens {core.tokens_seen:_} "
                f"tps {tps:,.0f} fvu {head['fvu']:.4f} l0 {head['l0']:.1f} "
                f"dead {head['dead_frac']:.3f}"
            )

        due_steps = (
            cfg.checkpoint.every_steps > 0 and step % cfg.checkpoint.every_steps == 0
        )
        due_time = (time.time() - last_ckpt_time) / 60.0 >= cfg.checkpoint.every_minutes
        due_mirror = (
            (time.time() - last_mirror_time) / 60.0
            >= cfg.checkpoint.mirror_every_minutes
        )
        if stop_requested["flag"] or due_steps or due_time:
            save(step)
            last_ckpt_time = time.time()
            # Mirror to durable BeeGFS on SIGTERM (so the requeued job — possibly
            # on a fresh node — has the latest) or on the slow mirror cadence.
            if stop_requested["flag"] or due_mirror:
                mirror()
                last_mirror_time = time.time()
            if stop_requested["flag"]:
                print(f"exiting 0 after signal {stop_requested['sig']} checkpoint")
                logger.finish()
                return 0

    # Budget complete (or data exhausted): final checkpoint, mirror, + DONE.
    save(core.step)
    mirror()  # final checkpoint must land on durable BeeGFS for export/evals.
    reason = "data exhausted" if exhausted else "token budget complete"
    done_path.write_text(
        json.dumps(
            {
                "reason": reason,
                "step": core.step,
                "tokens_seen": core.tokens_seen,
                "token_budget": cfg.training.token_budget,
            }
        )
        + "\n"
    )
    print(f"DONE ({reason}) at step {core.step}, {core.tokens_seen:_} tokens")
    logger.finish()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--estimate-norms", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    if args.estimate_norms:
        return estimate_norms_main(cfg)
    return train_main(cfg, resume=args.resume)


if __name__ == "__main__":
    sys.exit(main())
