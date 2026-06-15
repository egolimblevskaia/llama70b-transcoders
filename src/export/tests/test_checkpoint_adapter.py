"""Adapter tests against the REAL src/training checkpoint conventions."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

torch = pytest.importorskip("torch")

from src.export.checkpoint_adapter import (  # noqa: E402
    find_layer_file,
    load_norm_scalers,
    load_trained_transcoder,
)
from src.export.tests.conftest import LAYER, S_IN, S_OUT, VARIANT, make_run_dir  # noqa: E402


def test_load_norm_scalers_nested_schema(fake_run_dir):
    run_dir, _ = fake_run_dir
    out = load_norm_scalers(run_dir)
    assert out[LAYER] == {"s_in": S_IN, "s_out": S_OUT}


def test_load_norm_scalers_flat_schema(tmp_path):
    with open(tmp_path / "norm_scalers.json", "w") as f:
        json.dump({"5": {"s_in": 1.5, "s_out": 2.5}}, f)
    out = load_norm_scalers(str(tmp_path))
    assert out[5] == {"s_in": 1.5, "s_out": 2.5}


def test_find_layer_file_training_layout(fake_run_dir):
    run_dir, _ = fake_run_dir
    # explicit variant
    p = find_layer_file(run_dir, LAYER, variant=VARIANT)
    assert p.endswith(os.path.join(f"layer_{LAYER}", VARIANT, "state.safetensors"))
    # variant=None with a single variant dir auto-detects
    assert find_layer_file(run_dir, LAYER) == p
    with pytest.raises(FileNotFoundError):
        find_layer_file(run_dir, LAYER + 1)


def test_find_layer_file_ambiguous_variant(tmp_path):
    run_dir, _ = make_run_dir(tmp_path)
    other = os.path.join(run_dir, f"layer_{LAYER}", "variant_k8_lr0.0001")
    os.makedirs(other)
    with pytest.raises(FileNotFoundError, match="multiple variant"):
        find_layer_file(run_dir, LAYER)


def test_load_trained_transcoder_canonical(fake_run_dir):
    run_dir, state = fake_run_dir
    tc = load_trained_transcoder(run_dir, LAYER, variant=VARIANT)
    assert tc.s_in == S_IN and tc.s_out == S_OUT
    assert torch.equal(tc.W_enc, state["W_enc"])
    assert torch.equal(tc.W_dec, state["W_dec"])
    assert torch.equal(tc.W_skip, state["W_skip"])
    d_f = state["b_enc"].shape[0]
    assert tc.threshold.shape == (d_f,)


def test_threshold_patching_uses_global(fake_run_dir):
    run_dir, state = fake_run_dir  # 4 unseen features, global EMA = 0.31
    tc = load_trained_transcoder(run_dir, LAYER)
    seen = state["threshold_seen"]
    assert torch.allclose(tc.threshold[~seen], torch.full((4,), 0.31))
    assert torch.equal(tc.threshold[seen], state["threshold_ema"][seen])
    assert (tc.threshold > 0).all()  # required for relu-before-topk equivalence


def test_threshold_patching_inf_without_global(tmp_path):
    run_dir, state = make_run_dir(tmp_path, with_global=False)
    tc = load_trained_transcoder(run_dir, LAYER)
    assert torch.isinf(tc.threshold[~state["threshold_seen"]]).all()


def test_orientation_fixed_by_shape(tmp_path):
    """Transposed W_enc/W_dec in the file are flipped back to [d_f, d_m]."""
    from safetensors.torch import save_file

    run_dir, state = make_run_dir(tmp_path)
    flipped = dict(state)
    flipped["W_enc"] = state["W_enc"].T.contiguous()
    flipped["W_dec"] = state["W_dec"].T.contiguous()
    path = os.path.join(run_dir, f"layer_{LAYER}", VARIANT, "state.safetensors")
    save_file(flipped, path)

    tc = load_trained_transcoder(run_dir, LAYER)
    assert torch.equal(tc.W_enc, state["W_enc"])
    assert torch.equal(tc.W_dec, state["W_dec"])


def test_missing_required_key_raises(tmp_path):
    from safetensors.torch import save_file

    run_dir, state = make_run_dir(tmp_path)
    bad = {k: v for k, v in state.items() if k != "W_dec"}
    path = os.path.join(run_dir, f"layer_{LAYER}", VARIANT, "state.safetensors")
    save_file(bad, path)
    with pytest.raises(KeyError, match="W_dec"):
        load_trained_transcoder(run_dir, LAYER)
