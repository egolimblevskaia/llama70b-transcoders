"""Checkpoint round-trip + resume determinism with tiny dims (CPU).

Drives TrainerCore directly with synthetic activation micros (no LLM): an
interrupted-and-resumed run must reproduce the uninterrupted run bit-for-bit.
"""

import torch

from src.training.checkpoint import CheckpointManager
from src.training.config import (
    DataConfig,
    ModelConfig,
    TrainingConfig,
    TranscoderConfig,
    TrainRunConfig,
    Variant,
)
from src.training.data import Cursor
from src.training.train import TrainerCore, lr_scale

D_MODEL, D_FEATURES = 16, 64
SEQ_LEN, MICRO_SEQS = 32, 2          # 64 tokens per micro
BATCH_TOKENS, TC_MICRO = 256, 32     # 4 micros/step, 8 chunks/step


def tiny_cfg(tmp_path) -> TrainRunConfig:
    cfg = TrainRunConfig(
        run_name="tiny",
        run_root=str(tmp_path),
        placement="auto",  # cpu (no cuda in the test env)
        model=ModelConfig(hook_layers=[0, 1]),
        data=DataConfig(seq_len=SEQ_LEN),
        transcoder=TranscoderConfig(
            d_model=D_MODEL, d_features=D_FEATURES, dead_tokens_threshold=100
        ),
        variants=[Variant(k=4, lr=1e-3), Variant(k=8, lr=3e-4)],
        training=TrainingConfig(
            token_budget=10 * BATCH_TOKENS,
            batch_tokens=BATCH_TOKENS,
            model_micro_seqs=MICRO_SEQS,
            tc_micro_tokens=TC_MICRO,
            lr_warmup_steps=3,
            cooldown_frac=0.2,
        ),
    )
    cfg.validate()
    return cfg


SCALERS = {0: (2.0, 3.0), 1: (1.5, 2.5)}


def micro(i: int):
    """Deterministic synthetic activations + mask for micro-batch i."""
    g = torch.Generator().manual_seed(1000 + i)
    acts = {
        L: (
            torch.randn(MICRO_SEQS, SEQ_LEN, D_MODEL, generator=g),
            torch.randn(MICRO_SEQS, SEQ_LEN, D_MODEL, generator=g),
        )
        for L in (0, 1)
    }
    mask = torch.ones(MICRO_SEQS, SEQ_LEN, dtype=torch.bool)
    mask[0, :2] = False  # exercise token exclusion
    return acts, mask


def run_micros(core: TrainerCore, start: int, stop: int):
    last_metrics = None
    for i in range(start, stop):
        acts, mask = micro(i)
        m = core.train_micro(acts, mask)
        if m is not None:
            last_metrics = m
    return last_metrics


def full_state(core: TrainerCore) -> dict:
    out = {}
    for key, u in core.units.items():
        for name, t in u.tc.weights_state_dict().items():
            out[(key, name)] = t.clone()
        for pid, st in u.opt.state_dict()["state"].items():
            for name, v in st.items():
                out[(key, "opt", pid, name)] = (
                    v.clone() if torch.is_tensor(v) else v
                )
    return out


def assert_states_equal(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        if torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), f"mismatch at {k}"
        else:
            assert a[k] == b[k], f"mismatch at {k}"


def test_resume_is_bitwise_deterministic(tmp_path):
    cfg = tiny_cfg(tmp_path)
    micros_per_step = BATCH_TOKENS // (MICRO_SEQS * SEQ_LEN)

    # Reference: 6 steps uninterrupted.
    torch.manual_seed(cfg.seed)
    ref = TrainerCore(cfg, SCALERS)
    run_micros(ref, 0, 6 * micros_per_step)
    assert ref.step == 6

    # Interrupted: 3 steps, checkpoint, fresh core, resume, 3 more steps.
    torch.manual_seed(cfg.seed)
    core1 = TrainerCore(cfg, SCALERS)
    run_micros(core1, 0, 3 * micros_per_step)
    mgr = CheckpointManager(cfg.run_dir, list(core1.units.keys()))
    mgr.save(
        core1.step,
        core1.ckpt_units(),
        core1.shared_state(Cursor(global_row=3 * micros_per_step)),
        keep_last=2,
    )

    torch.manual_seed(999)  # resumed process has different RNG before restore
    core2 = TrainerCore(cfg, SCALERS)
    step = mgr.find_latest()
    assert step == 3
    shared, extras = mgr.load(step, core2.ckpt_units())
    cursor = core2.load_shared(shared, extras)
    assert cursor.global_row == 3 * micros_per_step
    assert core2.step == 3
    assert all(u.initialized for u in core2.units.values())

    assert_states_equal(full_state(core1), full_state(core2))  # round-trip exact

    run_micros(core2, cursor.global_row, 6 * micros_per_step)
    assert core2.step == 6
    assert_states_equal(full_state(ref), full_state(core2))


def test_find_latest_skips_incomplete(tmp_path):
    cfg = tiny_cfg(tmp_path)
    torch.manual_seed(0)
    core = TrainerCore(cfg, SCALERS)
    mgr = CheckpointManager(cfg.run_dir, list(core.units.keys()))
    run_micros(core, 0, 2)
    mgr.save(3, core.ckpt_units(), core.shared_state(Cursor(8)), keep_last=5)
    mgr.save(6, core.ckpt_units(), core.shared_state(Cursor(16)), keep_last=5)
    assert mgr.find_latest() == 6
    # Corrupt step 6: remove one unit file -> falls back to step 3.
    (layer, tag) = list(core.units.keys())[0]
    (mgr.unit_dir(layer, tag) / mgr.step_name(6) / "optim.pt").unlink()
    assert mgr.find_latest() == 3


def test_prune_keeps_last_n(tmp_path):
    cfg = tiny_cfg(tmp_path)
    torch.manual_seed(0)
    core = TrainerCore(cfg, SCALERS)
    run_micros(core, 0, 2)
    mgr = CheckpointManager(cfg.run_dir, list(core.units.keys()))
    for s in (1, 2, 3):
        mgr.save(s, core.ckpt_units(), core.shared_state(Cursor(0)), keep_last=2)
    assert not mgr.is_complete(1)
    assert mgr.is_complete(2) and mgr.is_complete(3)
    # Convenience copies exist for the export adapter (multi-variant: per unit).
    for (layer, tag) in core.units:
        assert (mgr.unit_dir(layer, tag) / "state.safetensors").is_file()


def test_single_variant_export_copy(tmp_path):
    cfg = tiny_cfg(tmp_path)
    cfg.variants = cfg.variants[:1]
    cfg.validate()
    torch.manual_seed(0)
    core = TrainerCore(cfg, SCALERS)
    run_micros(core, 0, 2)
    mgr = CheckpointManager(cfg.run_dir, list(core.units.keys()))
    mgr.save(1, core.ckpt_units(), core.shared_state(Cursor(0)), keep_last=2)
    # Single-variant runs also publish <run_dir>/layer_<L>/state.safetensors,
    # the path src/export/checkpoint_adapter.py probes.
    for L in (0, 1):
        assert (cfg.run_dir / f"layer_{L}" / "state.safetensors").is_file()


def test_lr_schedule_shape():
    total, warmup, cooldown_start = 100, 10, 80
    assert lr_scale(0, total, warmup, cooldown_start) == 0.1
    assert lr_scale(9, total, warmup, cooldown_start) == 1.0
    assert lr_scale(50, total, warmup, cooldown_start) == 1.0
    assert lr_scale(80, total, warmup, cooldown_start) == 1.0
    assert abs(lr_scale(90, total, warmup, cooldown_start) - 0.5) < 1e-9
    assert lr_scale(99, total, warmup, cooldown_start) == 0.05
