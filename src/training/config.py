"""Config schema for per-layer sparse skip-transcoder training.

A single YAML file fully specifies a run. Parsed into plain dataclasses (no
simple-parsing dependency needed for nested YAML; we validate by hand).

Top-level YAML keys map 1:1 onto TrainRunConfig fields. See configs/smoke.yaml
for a fully commented example.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    # Local snapshot by default (jobs run with HF_HUB_OFFLINE=1); a hub id also
    # works. The HF name for provenance/export is meta-llama/Llama-3.3-70B-Instruct.
    name: str = (
        "/data/cluster/users/golimblevskaia/llama70b-transcoders/"
        "data/models/Llama-3.3-70B-Instruct"
    )
    # Ignored for local paths; kept for provenance (see data/models/.../REVISION).
    revision: str | None = "6f6073b423013f6a7d4d9f39144961bfbfbc386b"
    dtype: str = "bfloat16"
    # Layers whose (mlp_in, mlp_out) are harvested; transcoders are trained for
    # each of these. Must be a contiguous-or-not list; the model is truncated to
    # max(hook_layers)+1 decoder layers before weight loading.
    hook_layers: list[int] = field(default_factory=lambda: [40])
    # Per-GPU memory cap (GiB) handed to device_map="auto" as max_memory, so the
    # frozen LLM leaves room for transcoders + optimizer state on each GPU.
    # Keys are CUDA device indices (int) or "cpu". Example: {0: 60, 1: 120}.
    max_memory_gb: dict[Any, float] | None = None
    attn_implementation: str = "sdpa"


@dataclass
class DataConfig:
    # Directory containing tokenized shards + index.json (see data.py docstring
    # for the binding contract with the data agent).
    tokenized_dir: str = "data/tokenized/main"
    seq_len: int = 2048
    # Disjoint row-range sharding across concurrent jobs: this job reads the
    # job_index-th of num_jobs equal contiguous slices of the global row space.
    num_jobs: int = 1
    job_index: int = 0
    # Optional explicit global row range [start, stop) overriding num_jobs/job_index.
    row_range: list[int] | None = None


@dataclass
class TranscoderConfig:
    d_model: int = 8192
    d_features: int = 131072  # also supports 65536
    # 'batchtopk' (default, top k*N across the batch) or 'topk' (per-token).
    activation: str = "batchtopk"
    # AuxK loss weight (sparsify default recommendation 1/32).
    auxk_alpha: float = 0.03125
    # A feature is dead if it has not fired for this many tokens (sparsify default).
    dead_tokens_threshold: int = 10_000_000
    # EMA decay for the BatchTopK threshold estimate (per-feature + global scalar).
    threshold_ema_decay: float = 0.997


@dataclass
class Variant:
    k: int
    lr: float

    @property
    def tag(self) -> str:
        # Used in run-dir paths: variant_k32_lr7e-05
        return f"variant_k{self.k}_lr{self.lr:g}"


@dataclass
class TrainingConfig:
    token_budget: int = 20_000_000
    # Tokens per optimizer step (gradient accumulated over micro-batches).
    batch_tokens: int = 524_288
    # Sequences per frozen-LLM forward pass (throughput knob, 8-32 typical).
    model_micro_seqs: int = 16
    # Tokens per transcoder fwd/bwd chunk; BatchTopK is applied within each chunk.
    tc_micro_tokens: int = 8_192
    lr_warmup_steps: int = 1000
    # Linear LR cooldown over this final fraction of the token budget.
    cooldown_frac: float = 0.2
    grad_clip: float = 1.0
    # sparsify / torch.optim.Adam defaults.
    adam_betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    adam_eps: float = 1.0e-8
    # Token ids excluded from training (e.g. BOS). Empty by default.
    exclude_tokens: list[int] = field(default_factory=list)


@dataclass
class LogConfig:
    wandb_project: str = "llama70b-transcoders"
    wandb_entity: str | None = "hhixai"
    log_every_steps: int = 10


@dataclass
class CheckpointConfig:
    every_minutes: float = 30.0
    every_steps: int = 0  # 0 = disabled, only time/signal/end-of-run based
    keep_last: int = 2
    # How often the latest local checkpoint is MIRRORED to durable BeeGFS.
    # Local saves (every_minutes) are cheap node-local NVMe writes; mirroring is
    # the only thing that touches the shared FS, so it runs infrequently to keep
    # BeeGFS load light under many concurrent jobs. Also fires on SIGTERM and at
    # end-of-run regardless of this cadence. See checkpoint.py module docstring.
    # 2026-06-16: lowered 120->40. SLURM controller crashes on bulk submission
    # (IT debugging) hard-cancel jobs cluster-wide WITHOUT auto-requeue, and the
    # node-local NVMe is wiped on death -> resume falls back to the BeeGFS mirror.
    # A 40-min mirror caps the per-crash progress loss at ~40 min instead of ~2 h.
    mirror_every_minutes: float = 40.0


@dataclass
class TrainRunConfig:
    run_name: str = "run"
    seed: int = 0
    run_root: str = "runs"
    # Device placement of each transcoder: "auto" round-robins the flattened
    # (layer-major) list of (layer, variant) pairs over visible GPUs, or an
    # explicit list of CUDA device indices of length len(hook_layers)*len(variants),
    # ordered [for layer in hook_layers: for variant in variants].
    placement: Any = "auto"
    # Path to norm_scalers.json. If null, defaults to <run_dir>/norm_scalers.json.
    norms_path: str | None = None
    # How many tokens --estimate-norms streams.
    norm_estimation_tokens: int = 10_000_000

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    transcoder: TranscoderConfig = field(default_factory=TranscoderConfig)
    variants: list[Variant] = field(default_factory=lambda: [Variant(k=32, lr=7e-5)])
    training: TrainingConfig = field(default_factory=TrainingConfig)
    log: LogConfig = field(default_factory=LogConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    # ------------------------------------------------------------------ paths
    @property
    def run_dir(self) -> Path:
        """DURABLE (BeeGFS) run dir. Everything small/append-only or read by
        other tools lives here: metrics.jsonl, wandb, DONE, norm_scalers.json,
        and the MIRRORED checkpoints the export adapter / evals read. The big
        live checkpoint WRITES go to ckpt_dir instead (see below)."""
        return Path(self.run_root) / self.run_name

    @property
    def ckpt_dir(self) -> Path:
        """Where the CheckpointManager WRITES checkpoints (its run_dir).

        Production sets env LOCAL_CKPT_DIR (= $LOCAL_JOB_DIR/ckpt, node-local
        NVMe) in jobs/common.sh; then checkpoints are written locally and
        mirrored to ckpt_mirror_dir (= the durable BeeGFS run_dir). When the env
        var is unset (local dev / unit tests) this IS the durable run_dir, with
        no mirror — i.e. exactly the old single-dir behaviour."""
        local = os.environ.get("LOCAL_CKPT_DIR")
        if local:
            return Path(local) / self.run_name
        return self.run_dir

    @property
    def ckpt_mirror_dir(self) -> Path | None:
        """Durable mirror target for checkpoints, or None when not using local
        NVMe. When LOCAL_CKPT_DIR is set this is the BeeGFS run_dir so the
        mirror lands at the exact paths the export adapter expects."""
        if os.environ.get("LOCAL_CKPT_DIR"):
            return self.run_dir
        return None

    def variant_dir(self, layer: int, variant: Variant) -> Path:
        return self.run_dir / f"layer_{layer}" / variant.tag

    @property
    def norm_scalers_path(self) -> Path:
        if self.norms_path:
            return Path(self.norms_path)
        return self.run_dir / "norm_scalers.json"

    # -------------------------------------------------------------- validation
    def validate(self) -> None:
        assert self.model.hook_layers, "hook_layers must be non-empty"
        assert len(set(self.model.hook_layers)) == len(self.model.hook_layers)
        assert self.variants, "need at least one (k, lr) variant"
        for v in self.variants:
            assert 0 < v.k < self.transcoder.d_features
            assert v.lr > 0
        t = self.training
        assert t.batch_tokens % t.tc_micro_tokens == 0, (
            "batch_tokens must be a multiple of tc_micro_tokens for exact "
            "gradient-accumulation accounting"
        )
        seq_tokens = t.model_micro_seqs * self.data.seq_len
        assert seq_tokens % t.tc_micro_tokens == 0, (
            "model_micro_seqs*seq_len must be a multiple of tc_micro_tokens"
        )
        assert t.batch_tokens % seq_tokens == 0, (
            "batch_tokens must be a multiple of model_micro_seqs*seq_len"
        )
        assert 0.0 <= t.cooldown_frac < 1.0
        if not isinstance(self.placement, str):
            n = len(self.model.hook_layers) * len(self.variants)
            assert len(self.placement) == n, (
                f"placement must have {n} entries (layer-major) or be 'auto'"
            )

    # ------------------------------------------------------------ derived sizes
    @property
    def total_steps(self) -> int:
        return max(1, self.training.token_budget // self.training.batch_tokens)

    @property
    def cooldown_start_step(self) -> int:
        return int(self.total_steps * (1.0 - self.training.cooldown_frac))


def _build(cls, obj):
    """Recursively build dataclasses from nested dicts, with unknown-key check."""
    import dataclasses

    if obj is None:
        return cls()
    assert isinstance(obj, dict), f"expected mapping for {cls.__name__}, got {obj!r}"
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(obj) - set(fields)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in obj.items():
        ftype = fields[name].type
        if name == "variants":
            kwargs[name] = [Variant(**v) for v in value]
        elif name == "model":
            kwargs[name] = _build(ModelConfig, value)
        elif name == "data":
            kwargs[name] = _build(DataConfig, value)
        elif name == "transcoder":
            kwargs[name] = _build(TranscoderConfig, value)
        elif name == "training":
            kwargs[name] = _build(TrainingConfig, value)
        elif name == "log":
            kwargs[name] = _build(LogConfig, value)
        elif name == "checkpoint":
            kwargs[name] = _build(CheckpointConfig, value)
        else:
            kwargs[name] = value
        del ftype
    return cls(**kwargs)


def load_config(path: str | os.PathLike) -> TrainRunConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _build(TrainRunConfig, raw)
    cfg.validate()
    return cfg
