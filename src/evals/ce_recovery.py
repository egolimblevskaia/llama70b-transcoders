"""CE-recovery / FVU / L0 / dead-feature evaluation of per-layer skip transcoders.

Per evaluated layer L and transcoder variant V (one patched layer at a time):

  * clean CE        — frozen model, no intervention (computed once per batch)
  * patched CE      — model.model.layers[L].mlp output REPLACED by
                      V(post_attention_layernorm output), i.e. the transcoder
                      substitutes the MLP (raw space, norm scalers folded in)
  * zero-ablated CE — mlp output replaced by zeros (computed once per layer)
  * CE-recovered    = (CE_abl - CE_patch) / (CE_abl - CE_clean)
  * FVU / MSE / L0 / dead fraction — computed from the clean forward's captured
    (mlp_in, mlp_out): the transcoder runs standalone on the captured inputs,
    so these stats cost no extra model forwards.

Both activation modes are evaluated (config `modes`): "batchtopk" (training
semantics: relu + top k*n per chunk of `batchtopk_chunk_tokens` tokens) and
"jumprelu" (per-feature exported thresholds) — FORMAT_NOTES.md requires
verifying that JumpReLU-mode L0 ~= k and CE-recovered matches BatchTopK mode.

Efficiency notes (sweep use-case: 6 variants x 1 layer):
  * mlp_in is captured ONCE per batch from the clean forward; every variant's
    substitute output is computed from that capture (the prefix of a patched
    forward below layer L is identical to the clean forward, so this is exact).
  * Each patched CE still needs one full model forward per (layer, variant,
    mode): forwards per batch = 1 + n_layers * (1 + n_variants * n_modes).
    A "resume from layer L" partial forward would cut this further but is
    fragile across transformers versions; deliberately not done (correctness
    first — see module review notes).
  * Stats (FVU/L0/dead) are accumulated over ALL token positions; the CE loss
    masks targets in `exclude_tokens` (e.g. BOS). Set exclude_tokens to match
    training if training excluded tokens.

Run (cluster, train image, job GPUs):
    python -m src.evals.ce_recovery --config configs/eval_sweep.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.evals.metrics import (  # noqa: E402
    CEAccumulator,
    FireCounter,
    L0Accumulator,
    ReconAccumulator,
    ce_recovered,
)
from src.evals.reader import EvalShardReader  # noqa: E402
from src.evals.transcoders import EvalTranscoder  # noqa: E402

CE_CHUNK_POSITIONS = 16384  # positions per fp32 cross-entropy chunk (vocab 128k)


def resolve_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(_PROJECT_ROOT, p)


# --------------------------------------------------------------------- hooks
@contextmanager
def capture_layer_io(decoder_layers, layer_indices):
    """Capture {'in': post_attention_layernorm out, 'out': mlp out} per layer."""
    captured: dict[int, dict[str, object]] = {i: {} for i in layer_indices}
    handles = []

    def mk(store, key):
        def hook(module, inputs, output):
            store[key] = (output[0] if isinstance(output, tuple) else output).detach()
        return hook

    for i in layer_indices:
        blk = decoder_layers[i]
        handles.append(blk.post_attention_layernorm.register_forward_hook(
            mk(captured[i], "in")))
        handles.append(blk.mlp.register_forward_hook(mk(captured[i], "out")))
    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


@contextmanager
def substitute_mlp(decoder_layers, layer: int, substitute):
    """Replace layers[layer].mlp output. substitute: tensor [B,S,d] or 'zero'."""
    mlp = decoder_layers[layer].mlp

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        if substitute == "zero":
            return out.new_zeros(out.shape)
        return substitute.to(out.device, out.dtype)

    h = mlp.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


# ----------------------------------------------------------------------- CE
def ce_loss_sum(logits, input_ids, exclude_ids) -> tuple[float, int]:
    """Summed next-token CE (fp32, nats) + token count, masking targets in
    exclude_ids. logits [B,S,V], input_ids [B,S] (on any devices)."""
    import torch
    import torch.nn.functional as F

    targets = input_ids[:, 1:].to(logits.device).reshape(-1)
    lg = logits[:, :-1].reshape(-1, logits.shape[-1])
    keep = torch.ones_like(targets, dtype=torch.bool)
    for t in exclude_ids:
        keep &= targets != t
    loss_sum, n = 0.0, int(keep.sum())
    idx = keep.nonzero(as_tuple=True)[0]
    for s in range(0, idx.shape[0], CE_CHUNK_POSITIONS):
        sel = idx[s: s + CE_CHUNK_POSITIONS]
        loss_sum += float(F.cross_entropy(
            lg[sel].float(), targets[sel], reduction="sum"))
    return loss_sum, n


# ----------------------------------------------------------------- evaluate
def evaluate(model, decoder_layers, reader, layers, variants, cfg) -> dict:
    """Core eval loop (model-agnostic; CPU-testable with a tiny llama).

    variants: list of dicts {"name": str, "tc": {layer: transcoder-like}} where
    transcoder-like exposes .forward(x2d, mode, l0_acc=, fire_counter=,
    recon_acc=, y_target=) -> y2d  (EvalTranscoder, or a test double).
    """
    import torch

    modes = cfg["modes"]
    exclude_ids = cfg.get("exclude_tokens", [])
    n_eval_tokens = int(cfg["n_eval_tokens"])
    batch_seqs = int(cfg["data"].get("batch_seqs", 8))
    dead_min = float(cfg.get("dead_min_fires_per_million", 1.0))
    embed_device = model.get_input_embeddings().weight.device

    ce_clean = CEAccumulator()
    ce_abl = {L: CEAccumulator() for L in layers}
    ce_patch = {(L, v["name"], m): CEAccumulator()
                for L in layers for v in variants for m in modes}
    recon = {(L, v["name"], m): ReconAccumulator()
             for L in layers for v in variants for m in modes}
    l0 = {(L, v["name"], m): L0Accumulator()
          for L in layers for v in variants for m in modes}
    fires = {(L, v["name"], m): FireCounter(v["tc"][L].d_features)
             for L in layers for v in variants for m in modes}

    n_tokens = 0
    t0 = time.time()
    while n_tokens < n_eval_tokens:
        batch = reader.next_batch(batch_seqs)
        if batch is None:
            print(f"[ce_recovery] WARNING: data exhausted at {n_tokens} tokens "
                  f"(< {n_eval_tokens})")
            break
        input_ids = torch.from_numpy(batch).to(embed_device)
        B, S = input_ids.shape

        # ---- clean forward + capture ----
        with torch.no_grad(), capture_layer_io(decoder_layers, layers) as cap:
            out = model(input_ids=input_ids, use_cache=False)
        ls, n = ce_loss_sum(out.logits, input_ids, exclude_ids)
        ce_clean.add(ls, n)
        del out

        for L in layers:
            x = cap[L]["in"]   # [B,S,d] raw mlp_in
            y = cap[L]["out"]  # [B,S,d] raw mlp_out
            x2 = x.reshape(-1, x.shape[-1])
            y2 = y.reshape(-1, y.shape[-1])

            # ---- zero ablation CE (per layer) ----
            with torch.no_grad(), substitute_mlp(decoder_layers, L, "zero"):
                out = model(input_ids=input_ids, use_cache=False)
            ls, n = ce_loss_sum(out.logits, input_ids, exclude_ids)
            ce_abl[L].add(ls, n)
            del out

            # ---- per variant / mode: substitute from the captured mlp_in ----
            for v in variants:
                for m in modes:
                    key = (L, v["name"], m)
                    y_sub2 = v["tc"][L].forward(
                        x2, m,
                        l0_acc=l0[key], fire_counter=fires[key],
                        recon_acc=recon[key], y_target=y2,
                    )
                    y_sub = y_sub2.reshape(B, S, -1)
                    with torch.no_grad(), substitute_mlp(decoder_layers, L, y_sub):
                        out = model(input_ids=input_ids, use_cache=False)
                    ls, n = ce_loss_sum(out.logits, input_ids, exclude_ids)
                    ce_patch[key].add(ls, n)
                    del out, y_sub, y_sub2

        n_tokens += B * S
        rate = n_tokens / max(time.time() - t0, 1e-9)
        print(f"[ce_recovery] {n_tokens:_}/{n_eval_tokens:_} tokens "
              f"({rate:,.0f} tok/s incl. all patched forwards)", flush=True)

    # ------------------------------------------------------------- results
    results = {
        "n_tokens": n_tokens,
        "n_ce_tokens": ce_clean.n,
        "ce_clean": ce_clean.ce,
        "layers": {},
    }
    for L in layers:
        ld = {"ce_ablate": ce_abl[L].ce, "variants": {}}
        for v in variants:
            vd = {}
            for m in modes:
                key = (L, v["name"], m)
                vd[m] = {
                    "ce_patched": ce_patch[key].ce,
                    "ce_recovered": ce_recovered(
                        ce_clean.ce, ce_patch[key].ce, ce_abl[L].ce),
                    "fvu": recon[key].fvu,
                    "mse": recon[key].mse,
                    "l0": l0[key].l0,
                    # dead = NEVER fired over the eval (>=1 firing -> alive), per
                    # request 2026-06-22; the per-1M-token rate over-counted rare
                    # features as dead on short evals. dead_rate_1pm keeps the old metric.
                    "dead_frac": fires[key].never_fired_fraction,
                    "dead_rate_1pm": fires[key].dead_fraction(dead_min),
                    "never_fired_frac": fires[key].never_fired_fraction,
                }
            ld["variants"][v["name"]] = vd
        results["layers"][str(L)] = ld
    return results


# --------------------------------------------------------------------- main
def load_model(cfg):
    import torch
    from transformers import AutoModelForCausalLM

    mc = cfg["model"]
    max_memory = None
    if mc.get("max_memory_gb"):
        max_memory = {
            (int(k) if str(k).isdigit() else k): f"{v}GiB"
            for k, v in mc["max_memory_gb"].items()
        }
    model = AutoModelForCausalLM.from_pretrained(
        resolve_path(mc["path"]),
        torch_dtype=getattr(torch, mc.get("dtype", "bfloat16")),
        device_map=mc.get("device_map", "auto"),
        max_memory=max_memory,
        attn_implementation=mc.get("attn_implementation", "sdpa"),
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)
    return model


def build_variants(cfg, layers, decoder_layers):
    """Instantiate EvalTranscoders per (variant, layer) on each layer's device."""
    import torch

    tc_dtype = getattr(torch, cfg.get("tc_dtype", "bfloat16"))
    chunk = int(cfg.get("batchtopk_chunk_tokens", 8192))
    variants = []
    for spec in cfg["transcoders"]:
        tcs = {}
        for L in layers:
            device = next(decoder_layers[L].mlp.parameters()).device
            if spec.get("source", "run_dir") == "run_dir":
                tc = EvalTranscoder.from_run_dir(
                    resolve_path(spec["path"]), L,
                    variant=spec.get("variant"), k=spec.get("k"),
                    chunk_tokens=chunk, device=device, dtype=tc_dtype,
                )
            elif spec["source"] == "export_dir":
                tc = EvalTranscoder.from_export_dir(
                    resolve_path(spec["path"]), L, k=spec.get("k"),
                    chunk_tokens=chunk, device=device, dtype=tc_dtype,
                )
            else:
                raise ValueError(f"unknown transcoder source {spec['source']!r}")
            tcs[L] = tc
        variants.append({"name": spec["name"], "tc": tcs})
    return variants


def parse_layer_spec(spec) -> list[int]:
    if isinstance(spec, list):
        return [int(x) for x in spec]
    from src.export.export import parse_layers
    return parse_layers(str(spec))


def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--layers", default=None, help="override config layers, e.g. 0-19")
    ap.add_argument("--n_eval_tokens", type=int, default=None)
    ap.add_argument("--run_name", default=None)
    args = ap.parse_args(argv)

    with open(resolve_path(args.config)) as f:
        cfg = yaml.safe_load(f)
    if args.n_eval_tokens:
        cfg["n_eval_tokens"] = args.n_eval_tokens
    layers = parse_layer_spec(args.layers or cfg["layers"])
    run_name = args.run_name or cfg.get("run_name", "eval")
    if args.layers:
        run_name += f"_layers{args.layers.replace(',', '_')}"

    reader = EvalShardReader(
        resolve_path(cfg["data"]["tokenized_dir"]),
        seq_len=cfg["data"].get("seq_len"),
        start_row=int(cfg["data"].get("start_row", 0)),
    )

    print(f"[ce_recovery] loading model from {cfg['model']['path']} ...", flush=True)
    model = load_model(cfg)
    decoder_layers = model.model.layers
    assert max(layers) < len(decoder_layers)

    variants = build_variants(cfg, layers, decoder_layers)
    print(f"[ce_recovery] layers={layers} variants={[v['name'] for v in variants]} "
          f"modes={cfg['modes']}", flush=True)

    results = evaluate(model, decoder_layers, reader, layers, variants, cfg)
    results["config"] = cfg
    results["run_name"] = run_name

    out_dir = resolve_path(cfg.get("out_dir", "runs/evals"))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{run_name}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ce_recovery] wrote {out_path}")

    # Console summary
    for L in layers:
        ld = results["layers"][str(L)]
        for vname, vd in ld["variants"].items():
            for m, md in vd.items():
                print(f"  L{L:2d} {vname:24s} {m:9s} "
                      f"CErec={md['ce_recovered']:.4f} FVU={md['fvu']:.4f} "
                      f"L0={md['l0']:.1f} dead={md['dead_frac']:.3%}")


if __name__ == "__main__":
    main()
