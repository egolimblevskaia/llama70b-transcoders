"""Shared fixtures: a tiny fake training run dir in the REAL src/training layout.

Layout written (matches src/training/{config,norms,transcoder}.py):
    <run_dir>/norm_scalers.json                 nested {"layers": {...}} schema
    <run_dir>/layer_<L>/variant_k4_lr0.0001/state.safetensors
with tensor keys from SkipTranscoder.weights_state_dict().
"""

from __future__ import annotations

import json
import os

import pytest

D_MODEL = 8
D_FEATURES = 24
LAYER = 3
VARIANT = "variant_k4_lr0.0001"
S_IN = 7.5
S_OUT = 0.6


def make_run_dir(tmp_path, *, n_unseen: int = 4, with_global: bool = True,
                 variant: str = VARIANT, seed: int = 0):
    import torch
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    d_f, d_m = D_FEATURES, D_MODEL
    W_enc = torch.randn(d_f, d_m, generator=g)
    W_dec = torch.randn(d_f, d_m, generator=g) * 0.1
    b_enc = torch.randn(d_f, generator=g) * 0.01
    b_dec = torch.randn(d_m, generator=g) * 0.01
    W_skip = torch.randn(d_m, d_m, generator=g) * 0.05
    threshold = torch.rand(d_f, generator=g) * 0.5 + 0.05  # strictly positive
    seen = torch.ones(d_f, dtype=torch.bool)
    if n_unseen:
        seen[:n_unseen] = False
        threshold[:n_unseen] = 0.0  # training leaves never-fired features at 0

    state = {
        "W_enc": W_enc,
        "b_enc": b_enc,
        "W_dec": W_dec,
        "b_dec": b_dec,
        "W_skip": W_skip,
        "threshold_ema": threshold,
        "threshold_seen": seen,
        "threshold_global": torch.tensor(0.31 if with_global else 0.0),
        "threshold_global_seen": torch.tensor(with_global),
        "num_tokens_since_fired": torch.zeros(d_f, dtype=torch.long),
    }

    run_dir = tmp_path / "run"
    layer_dir = run_dir / f"layer_{LAYER}" / variant
    layer_dir.mkdir(parents=True)
    save_file(state, str(layer_dir / "state.safetensors"))

    scalers = {
        "model": "dummy",
        "revision": "deadbeef",
        "seq_len": 16,
        "num_tokens": 1024,
        "exclude_tokens": [],
        "layers": {str(LAYER): {"s_in": S_IN, "s_out": S_OUT}},
    }
    with open(run_dir / "norm_scalers.json", "w") as f:
        json.dump(scalers, f)
    return str(run_dir), state


@pytest.fixture
def fake_run_dir(tmp_path):
    return make_run_dir(tmp_path)
