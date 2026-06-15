"""Normalization folding: normalized-space trained weights -> raw-space weights.

Framework-agnostic on purpose: only scalar multiply/divide is applied to the
weight objects, so this works on torch tensors, numpy arrays, and (for the
no-torch unit tests) plain nested python lists.

================================== DERIVATION ==================================

Training-space forward (see checkpoint_adapter.py module docstring; matches
the assumed src/training math — re-verify there once CHECKPOINT_FORMAT.md
exists):

    x_n  = x / s_in
    pre  = x_n @ W_enc.T + b_enc
    f    = act(pre)                       # JumpReLU: pre * (pre > threshold)
    y_n  = f @ W_dec + b_dec + x_n @ W_skip.T
    y_raw_target = s_out * y_n            # raw-space reconstruction

We want raw-space weights (primed) such that circuit-tracer's
SingleLayerTranscoder forward on RAW x reproduces y_raw_target exactly
(single_layer_transcoder.py: encode = F.linear(x, W_enc', b_enc') i.e.
x @ W_enc'.T + b_enc'; decode = f @ W_dec' + b_dec' + x @ W_skip'.T).

Encoder:
    pre = (x/s_in) @ W_enc.T + b_enc
        = x @ (W_enc / s_in).T + b_enc          (scalar passes through transpose)
    => W_enc' = W_enc / s_in,  b_enc' = b_enc.
    The PRE-ACTIVATIONS ARE NUMERICALLY IDENTICAL to training, so:
      * threshold' = threshold (it compares against pre, feature space), and
      * BatchTopK selection order is unchanged (same pre values), so JumpReLU/
        TopK behavior is bit-identical (up to dtype) in raw space.

Decoder:
    s_out * (f @ W_dec + b_dec) = f @ (s_out * W_dec) + s_out * b_dec
    => W_dec' = W_dec * s_out,  b_dec' = b_dec * s_out.

Skip:
    s_out * ((x/s_in) @ W_skip.T) = x @ ((s_out/s_in) * W_skip).T
    => W_skip' = W_skip * (s_out / s_in).

Then for any x:
    f'(x)   = act(x @ W_enc'.T + b_enc') = act(pre) = f(x/s_in)     (identical)
    y'(x)   = f' @ W_dec' + b_dec' + x @ W_skip'.T
            = s_out * (f @ W_dec + b_dec + (x/s_in) @ W_skip.T)
            = s_out * y_n(x/s_in)  = y_raw_target.   QED.

Note feature ACTIVATION VALUES are unchanged by folding (only the decoder
norm absorbs s_out), so feature dashboards / autointerp computed on either
space agree.
=================================================================================
"""

from __future__ import annotations

from typing import Optional


def _scale(obj, c: float):
    """Multiply a tensor-like or nested list by scalar c."""
    if isinstance(obj, list):
        return [_scale(o, c) for o in obj]
    return obj * c


def fold_normalization(
    W_enc,
    W_dec,
    b_enc,
    b_dec,
    W_skip,
    threshold,
    s_in: float,
    s_out: float,
) -> dict:
    """Fold s_in/s_out into normalized-space weights; returns raw-space weights.

    Shapes (unchanged by folding):
        W_enc  [d_features, d_model]
        W_dec  [d_features, d_model]
        b_enc  [d_features]
        b_dec  [d_model]
        W_skip [d_model, d_model] or None
        threshold [d_features] or None

    Returns dict with the same keys (W_skip/threshold omitted when None),
    keyed by circuit-tracer safetensors names.
    """
    if s_in <= 0 or s_out <= 0:
        raise ValueError(f"Norm scalers must be positive, got s_in={s_in}, s_out={s_out}")

    out = {
        "W_enc": _scale(W_enc, 1.0 / s_in),  # W_enc' = W_enc / s_in
        "b_enc": _scale(b_enc, 1.0),          # unchanged (copy semantics for lists)
        "W_dec": _scale(W_dec, s_out),        # W_dec' = W_dec * s_out
        "b_dec": _scale(b_dec, s_out),        # b_dec' = b_dec * s_out
    }
    if W_skip is not None:
        out["W_skip"] = _scale(W_skip, s_out / s_in)  # W_skip' = W_skip * s_out/s_in
    if threshold is not None:
        # threshold lives in feature space (compares to pre-activations, which
        # folding leaves numerically identical) => unchanged.
        out["activation_function.threshold"] = _scale(threshold, 1.0)
    return out
