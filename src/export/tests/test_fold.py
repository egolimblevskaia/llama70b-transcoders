"""Folding algebra tests: pure-python scaling + torch numerical round-trip."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from src.export.fold import fold_normalization


def test_fold_pure_lists():
    out = fold_normalization(
        W_enc=[[2.0, 4.0]],
        W_dec=[[1.0, 1.0]],
        b_enc=[3.0],
        b_dec=[5.0, 7.0],
        W_skip=[[1.0, 0.0], [0.0, 1.0]],
        threshold=[0.5],
        s_in=2.0,
        s_out=3.0,
    )
    assert out["W_enc"] == [[1.0, 2.0]]          # / s_in
    assert out["b_enc"] == [3.0]                  # unchanged
    assert out["W_dec"] == [[3.0, 3.0]]           # * s_out
    assert out["b_dec"] == [15.0, 21.0]           # * s_out
    assert out["W_skip"] == [[1.5, 0.0], [0.0, 1.5]]  # * s_out/s_in
    assert out["activation_function.threshold"] == [0.5]  # unchanged


def test_fold_rejects_nonpositive_scalers():
    with pytest.raises(ValueError):
        fold_normalization([[1.0]], [[1.0]], [0.0], [0.0], None, None, 0.0, 1.0)
    with pytest.raises(ValueError):
        fold_normalization([[1.0]], [[1.0]], [0.0], [0.0], None, None, 1.0, -2.0)


def test_fold_omits_optional_keys():
    out = fold_normalization([[1.0]], [[1.0]], [0.0], [0.0], None, None, 1.0, 1.0)
    assert "W_skip" not in out and "activation_function.threshold" not in out


def test_fold_numeric_roundtrip_torch():
    """raw_forward(folded, x) == s_out * normalized_forward(orig, x / s_in)."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    d_m, d_f, n = 8, 24, 64
    s_in, s_out = 7.5, 0.6
    W_enc = torch.randn(d_f, d_m, generator=g)
    W_dec = torch.randn(d_f, d_m, generator=g)
    b_enc = torch.randn(d_f, generator=g) * 0.01
    b_dec = torch.randn(d_m, generator=g) * 0.01
    W_skip = torch.randn(d_m, d_m, generator=g) * 0.1
    thr = torch.rand(d_f, generator=g) * 0.3 + 0.01

    folded = fold_normalization(W_enc, W_dec, b_enc, b_dec, W_skip, thr, s_in, s_out)

    def jumprelu_forward(We, Wd, be, bd, Ws, t, x):
        pre = x @ We.T + be
        f = pre * (pre > t)
        return f @ Wd + bd + x @ Ws.T, pre

    x = torch.randn(n, d_m, generator=g) * 10.0  # raw scale

    y_raw, pre_raw = jumprelu_forward(
        folded["W_enc"], folded["W_dec"], folded["b_enc"], folded["b_dec"],
        folded["W_skip"], folded["activation_function.threshold"], x,
    )
    y_norm, pre_norm = jumprelu_forward(W_enc, W_dec, b_enc, b_dec, W_skip, thr, x / s_in)

    # Pre-activations identical -> thresholds / TopK selection invariant.
    assert torch.allclose(pre_raw, pre_norm, atol=1e-5)
    assert torch.allclose(y_raw, s_out * y_norm, atol=1e-4)


def test_fold_threshold_inf_passthrough():
    out = fold_normalization([[1.0]], [[1.0]], [0.0], [0.0], None, [math.inf], 2.0, 3.0)
    assert out["activation_function.threshold"] == [math.inf]
