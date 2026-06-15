"""Local-NVMe checkpoint mirroring (production blocker fix).

Exercises CheckpointManager(run_dir=local, mirror_dir=BeeGFS):
  * save() writes locally; mirror_latest() copies the latest complete step to
    the mirror at the exact BeeGFS paths the export adapter / evals read.
  * resume-on-a-new-node: a fresh empty local dir + a populated mirror -> the
    checkpoint is pulled DOWN and loads bit-for-bit (weights AND Adam state).
  * the mirror keeps only keep_last complete steps.
  * an interrupted mirror (mirror LATEST points at a half-copied step) still
    leaves an older complete step loadable.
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
from src.training.train import TrainerCore

from .test_checkpoint_resume import (
    BATCH_TOKENS,
    SCALERS,
    assert_states_equal,
    full_state,
    run_micros,
    tiny_cfg,
)


def _mgr(local, mirror, keys):
    return CheckpointManager(local, keys, mirror_dir=mirror)


def test_mirror_roundtrip_resume_on_new_node(tmp_path):
    """save locally + mirror; then simulate a requeue on a fresh node (empty
    local dir) and confirm find_latest()/load() pull from the mirror and match
    the original weights AND Adam state bit-for-bit."""
    cfg = tiny_cfg(tmp_path)
    local = tmp_path / "local_a"
    mirror = tmp_path / "beegfs_run"

    torch.manual_seed(0)
    core = TrainerCore(cfg, SCALERS)
    keys = list(core.units.keys())
    run_micros(core, 0, 4 * (BATCH_TOKENS // (32 * 2)))  # a few real steps
    assert core.step >= 2

    mgr = _mgr(local, mirror, keys)
    mgr.save(core.step, core.ckpt_units(), core.shared_state(Cursor(123)), keep_last=2)
    saved_step = core.step
    saved = full_state(core)

    # Nothing in the mirror until mirror_latest() runs.
    assert not (mirror / "LATEST").exists()
    assert mgr.mirror_latest(keep_last=2) == saved_step
    assert (mirror / "LATEST").read_text().strip() == str(saved_step)

    # Mirror lands at the exact BeeGFS paths the export adapter probes.
    for (layer, tag) in keys:
        assert (mirror / f"layer_{layer}" / tag / "state.safetensors").is_file()
        assert (mirror / f"layer_{layer}" / tag / mgr.step_name(saved_step)
                / "state.safetensors").is_file()
        assert (mirror / f"layer_{layer}" / tag / mgr.step_name(saved_step)
                / "optim.pt").is_file()
    assert (mirror / "shared" / mgr.step_name(saved_step) / "shared.pt").is_file()

    # --- simulate requeue on a DIFFERENT node: brand-new empty local dir ---
    local_new = tmp_path / "local_b_freshnode"
    mgr2 = _mgr(local_new, mirror, keys)
    assert mgr2._find_latest_in(local_new) is None  # local NVMe empty
    step = mgr2.find_latest()  # must pull down from the mirror
    assert step == saved_step
    # The pull-down materialized the checkpoint locally.
    assert mgr2.is_complete(saved_step, local_new)

    torch.manual_seed(999)
    core2 = TrainerCore(cfg, SCALERS)
    shared, extras = mgr2.load(step, core2.ckpt_units())
    cursor = core2.load_shared(shared, extras)
    assert cursor.global_row == 123
    assert core2.step == saved_step
    # Weights AND Adam moments restored bit-for-bit from the mirror.
    assert_states_equal(saved, full_state(core2))


def test_mirror_keeps_last_n(tmp_path):
    cfg = tiny_cfg(tmp_path)
    local = tmp_path / "local"
    mirror = tmp_path / "mirror"
    torch.manual_seed(0)
    core = TrainerCore(cfg, SCALERS)
    keys = list(core.units.keys())
    run_micros(core, 0, 2)
    mgr = _mgr(local, mirror, keys)
    for s in (1, 2, 3):
        mgr.save(s, core.ckpt_units(), core.shared_state(Cursor(0)), keep_last=5)
        mgr.mirror_latest(keep_last=2)
    # Mirror retains only the last 2 complete steps.
    assert not mgr.is_complete(1, mirror)
    assert mgr.is_complete(2, mirror)
    assert mgr.is_complete(3, mirror)
    assert (mirror / "LATEST").read_text().strip() == "3"


def test_interrupted_mirror_leaves_older_loadable(tmp_path):
    """If a mirror is killed mid-copy so mirror LATEST names a step whose copy is
    incomplete, find_latest() on the mirror must fall back to the previous
    complete step (and a fresh-node resume must load THAT)."""
    cfg = tiny_cfg(tmp_path)
    local = tmp_path / "local"
    mirror = tmp_path / "mirror"
    torch.manual_seed(0)
    core = TrainerCore(cfg, SCALERS)
    keys = list(core.units.keys())
    run_micros(core, 0, 2)
    mgr = _mgr(local, mirror, keys)

    mgr.save(2, core.ckpt_units(), core.shared_state(Cursor(8)), keep_last=5)
    assert mgr.mirror_latest(keep_last=5) == 2  # step 2 fully mirrored

    # Simulate an interrupted later mirror: step 4 in the mirror is incomplete
    # (a unit optim.pt missing) yet mirror LATEST was (wrongly) bumped to 4.
    mgr.save(4, core.ckpt_units(), core.shared_state(Cursor(16)), keep_last=5)
    mgr.mirror_latest(keep_last=5)
    (layer, tag) = keys[0]
    (mirror / f"layer_{layer}" / tag / mgr.step_name(4) / "optim.pt").unlink()
    (mirror / "LATEST").write_text("4\n")  # stale/incorrect pointer

    # find_latest on the mirror must skip incomplete 4 and report 2.
    assert mgr._find_latest_in(mirror) == 2

    # Fresh-node resume loads the older complete step (2), not the broken 4.
    local_new = tmp_path / "freshnode"
    mgr2 = _mgr(local_new, mirror, keys)
    assert mgr2.find_latest() == 2
    assert mgr2.is_complete(2, local_new)
