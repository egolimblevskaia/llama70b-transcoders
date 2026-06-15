"""Adapter between src/training checkpoints and src/export.

THIS FILE IS THE SINGLE SOURCE OF TRUTH FOR ALL ASSUMPTIONS ABOUT THE TRAINING
CHECKPOINT FORMAT. src/training/CHECKPOINT_FORMAT.md did not exist when this
was written; when it lands, reconcile *only this file* (and the alias tables
below) — nothing else in src/export or src/evals reads checkpoint files
directly.

TODO(reconciled against src/training/CHECKPOINT_FORMAT.md, 2026-06-12):
  * norm_scalers.json: CHECKPOINT_FORMAT.md says FLAT {"<layer>": {...}} in the
    run dir (metadata in norm_scalers_meta.json), while src/training/norms.py
    writes the nested {"layers": {...}} schema. load_norm_scalers accepts BOTH.
  * Weight file: <run_dir>/layer_<L>/variant_k<k>_lr<lr>/state.safetensors
    (sweep) and <run_dir>/layer_<L>/state.safetensors (single-variant prod
    hardlink) — both covered by _layer_file_candidates. CHECKPOINT_FORMAT.md
    diff item 1 (variant subdir candidate) is FIXED here; there is no layers/
    subdir (those candidates are harmless legacy fallbacks).
  * Tensor keys confirmed: W_enc/b_enc/W_dec/b_dec/W_skip (fp32, normalized
    space, [d_features, d_model], W_skip as x @ W_skip.T so
    _SKIP_NEEDS_TRANSPOSE=False), threshold_ema + threshold_seen +
    threshold_global(+_seen) + num_tokens_since_fired buffers.
  * Dead-feature thresholds (CHECKPOINT_FORMAT.md diff item 2 / caveat):
    threshold_ema == 0.0 where threshold_seen is False; training also applies
    relu BEFORE BatchTopK, so the exported JumpReLU (no relu) is equivalent
    ONLY for thresholds > 0. load_trained_transcoder patches unseen features to
    threshold_global (falling back to +inf) — keeps never-trained features
    silent, slightly softer than the doc's "+inf or max" suggestion.
  * step_<N>/ subdirs and shared.pt are checkpoint-manager internals; the
    adapter only ever reads the published state.safetensors hardlinks.

================================ ASSUMED CONTRACT ===============================

A "run dir" produced by src/training is assumed to look like:

    <run_dir>/
        norm_scalers.json            # REQUIRED. Real schema (src/training/norms.py):
                                     #   {"model": ..., "revision": ..., "seq_len": ...,
                                     #    "num_tokens": ..., "exclude_tokens": [...],
                                     #    "layers": {"<layer>": {"s_in": f, "s_out": f}}}
                                     #   A flat {"<layer>": {"s_in":..,"s_out":..}} mapping
                                     #   is accepted too. s_in / s_out are the scalars that
                                     #   training divided mlp_in / mlp_out activations by
                                     #   (mean L2 norm over tokens).
        layer_<i>/
            variant_k<k>_lr<lr>/     # one dir per (layer, variant); src/training
                                     # config.variant_dir(). Pass `variant` = that tag.
                state.safetensors    # per-layer weights, NORMALIZED space, keys below.

Fallbacks tried, in order, for the per-layer weight file (first hit wins) — see
_layer_file_candidates for the exact list; it covers both the real
<run_dir>/layer_<i>/<variant>/ layout and flat layouts. If `variant` is None and
<run_dir>/layer_<i>/ contains exactly one variant_* subdir, that one is used.

Tensor keys (aliases accepted, see _KEY_ALIASES). Shapes for our run:
d_model = 8192, d_features (d_transcoder) = 131072.

    W_enc      [d_features, d_model]   encoder weight; used as  x @ W_enc.T + b_enc
    W_dec      [d_features, d_model]   decoder weight; used as  f @ W_dec + b_dec
    b_enc      [d_features]
    b_dec      [d_model]
    W_skip     [d_model, d_model]      linear skip;   used as  x @ W_skip.T
    threshold  [d_features]            per-feature JumpReLU threshold EMA, recorded
                                       during BatchTopK training (running estimate of the
                                       per-feature min selected pre-activation). Lives in
                                       FEATURE space (compares against pre-activations),
                                       so it is invariant under input-side rescaling.
    threshold_seen        [d_features] bool, optional: feature ever fired while the
                                       EMA was recorded. Features with seen=False keep
                                       threshold_ema == 0, which in JumpReLU would make
                                       them fire on ANY positive pre-activation; the
                                       loader patches their threshold to the global
                                       scalar EMA (threshold_global) or +inf.
    threshold_global      []           scalar, optional: global EMA of the per-chunk
                                       BatchTopK cut-off (BatchTopK-paper threshold).
    threshold_global_seen []           bool scalar, optional.

Orientation is DISAMBIGUATED BY SHAPE whenever d_features != d_model (true here:
131072 vs 8192): if W_enc arrives [d_model, d_features] it is transposed, same
for W_dec. W_skip is square and CANNOT be disambiguated by shape — we assume the
x @ W_skip.T convention (same as circuit-tracer's SingleLayerTranscoder). If
training used x @ W_skip instead, fix `_SKIP_NEEDS_TRANSPOSE` below.

============================== TRAINING-SPACE MATH ==============================

Assumed forward pass in training (normalized space):

    x_n   = x_raw / s_in                                  # [*, d_model]
    pre   = x_n @ W_enc.T + b_enc                         # [*, d_features]
    f     = BatchTopK(pre)         (train-time)
          = pre * (pre > threshold)  (inference-time JumpReLU via threshold EMA)
    y_n   = f @ W_dec + b_dec + x_n @ W_skip.T            # [*, d_model]
    loss  = || y_n - y_raw / s_out ||^2  (+ aux terms)

so the raw-space reconstruction the exported transcoder must compute is

    y_raw = s_out * y_n(x_raw / s_in)

See fold.py for the algebra that folds s_in / s_out into the weights.
=================================================================================
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

# Key aliases: maps canonical name -> accepted names in the checkpoint file,
# tried in order. Extend here (only here) when CHECKPOINT_FORMAT.md lands.
_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "W_enc": ("W_enc", "w_enc", "encoder.weight", "enc.weight", "W_e"),
    "W_dec": ("W_dec", "w_dec", "decoder.weight", "dec.weight", "W_d"),
    "b_enc": ("b_enc", "encoder.bias", "enc.bias", "b_e"),
    "b_dec": ("b_dec", "decoder.bias", "dec.bias", "b_d"),
    "W_skip": ("W_skip", "w_skip", "skip.weight", "skip", "W_s"),
    "threshold": (
        "threshold_ema",  # src/training/transcoder.py weights_state_dict() name
        "threshold",
        "thresholds",
        "activation_function.threshold",
        "jumprelu.threshold",
    ),
    "threshold_seen": ("threshold_seen",),
    "threshold_global": ("threshold_global",),
    "threshold_global_seen": ("threshold_global_seen",),
}

# If training computed the skip as `x @ W_skip` (not `x @ W_skip.T`), set True.
_SKIP_NEEDS_TRANSPOSE = False

# Hard dims for this project; used to disambiguate orientation.
D_MODEL = 8192
D_FEATURES = 131072


@dataclass
class TrainedTranscoder:
    """One trained per-layer transcoder, NORMALIZED space, canonical orientation.

    All tensors are torch.Tensor (any float dtype; export casts later):
        W_enc  [d_features, d_model]
        W_dec  [d_features, d_model]
        b_enc  [d_features]
        b_dec  [d_model]
        W_skip [d_model, d_model]  (x @ W_skip.T convention) or None
        threshold [d_features] or None (None => no JumpReLU export possible)
    """

    layer: int
    s_in: float
    s_out: float
    W_enc: object
    W_dec: object
    b_enc: object
    b_dec: object
    W_skip: Optional[object]
    threshold: Optional[object]
    d_model: int = D_MODEL
    d_features: int = D_FEATURES


_WEIGHT_FILE_NAMES = ("state.safetensors", "weights.safetensors")


def _layer_file_candidates(run_dir: str, layer: int, variant: Optional[str]) -> list[str]:
    cands: list[str] = []
    layer_dir = os.path.join(run_dir, f"layer_{layer}")

    # Real src/training layout: <run_dir>/layer_<L>/<variant_tag>/<weight file>.
    variants: list[str] = []
    if variant:
        variants.append(variant)
    elif os.path.isdir(layer_dir):
        # variant=None: accept an unambiguous single variant_* subdir.
        subdirs = sorted(
            d for d in os.listdir(layer_dir)
            if d.startswith("variant_") and os.path.isdir(os.path.join(layer_dir, d))
        )
        if len(subdirs) == 1:
            variants.append(subdirs[0])
        elif len(subdirs) > 1:
            raise FileNotFoundError(
                f"{layer_dir} has multiple variant dirs {subdirs}; pass variant="
                f"one of them explicitly."
            )
    for v in variants:
        for fname in _WEIGHT_FILE_NAMES:
            cands.append(os.path.join(layer_dir, v, fname))

    # Legacy/flat fallbacks.
    stem = f"layer_{layer}" + (f"_{variant}" if variant else "")
    for fname in _WEIGHT_FILE_NAMES:
        cands.append(os.path.join(run_dir, "layers", stem, fname))
        cands.append(os.path.join(run_dir, stem, fname))
    cands.append(os.path.join(run_dir, "layers", stem + ".safetensors"))
    cands.append(os.path.join(run_dir, stem + ".safetensors"))
    return cands


def find_layer_file(run_dir: str, layer: int, variant: Optional[str] = None) -> str:
    cands = _layer_file_candidates(run_dir, layer, variant)
    for c in cands:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(
        f"No checkpoint file for layer {layer} (variant={variant!r}) under {run_dir}. "
        f"Tried: {cands}. If src/training uses a different layout, update "
        f"_layer_file_candidates in src/export/checkpoint_adapter.py."
    )


def load_norm_scalers(run_dir: str) -> dict[int, dict[str, float]]:
    """Load norm_scalers.json -> {layer_int: {"s_in": float, "s_out": float}}.

    Accepts both the real src/training/norms.py schema (per-layer entries nested
    under a top-level "layers" key, alongside metadata keys) and a flat
    {"<layer>": {"s_in":..,"s_out":..}} mapping.
    """
    path = os.path.join(run_dir, "norm_scalers.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} not found. Expected the src/training/norms.py schema "
            '({"layers": {"<i>": {"s_in": f, "s_out": f}}, ...}). '
            "See checkpoint_adapter.py header."
        )
    with open(path) as fh:
        raw = json.load(fh)
    if isinstance(raw.get("layers"), dict):  # real norms.py schema
        raw = raw["layers"]
    out: dict[int, dict[str, float]] = {}
    for k, v in raw.items():
        if not isinstance(v, dict):  # tolerate stray metadata keys in flat files
            continue
        # accept {"s_in":..., "s_out":...} and tolerate alias key names
        s_in = v.get("s_in", v.get("scale_in", v.get("in")))
        s_out = v.get("s_out", v.get("scale_out", v.get("out")))
        if s_in is None or s_out is None:
            raise KeyError(f"norm_scalers.json entry for layer {k} missing s_in/s_out: {v}")
        out[int(k)] = {"s_in": float(s_in), "s_out": float(s_out)}
    return out


def _pick(tensors: dict, canonical: str):
    for alias in _KEY_ALIASES[canonical]:
        if alias in tensors:
            return tensors[alias]
    return None


def _canonicalize(tensors: dict, layer: int, path: str) -> dict:
    """Map raw checkpoint tensors to canonical names + orientation.

    Pure dict/shape logic; tensor ops are limited to .T-style transpose via
    the object's own `.t()`/`.T` so this works for torch tensors.
    """
    out: dict[str, object] = {}
    for name in (
        "W_enc", "W_dec", "b_enc", "b_dec", "W_skip", "threshold",
        "threshold_seen", "threshold_global", "threshold_global_seen",
    ):
        out[name] = _pick(tensors, name)

    for req in ("W_enc", "W_dec", "b_enc", "b_dec"):
        if out[req] is None:
            raise KeyError(
                f"Required tensor '{req}' not found in {path} (layer {layer}); "
                f"keys present: {sorted(tensors)}. Add an alias in "
                f"checkpoint_adapter._KEY_ALIASES."
            )

    d_f = tuple(out["b_enc"].shape)[0]  # type: ignore[union-attr]
    d_m = tuple(out["b_dec"].shape)[0]  # type: ignore[union-attr]
    if d_f == d_m:
        raise ValueError(
            f"d_features == d_model == {d_f}: cannot disambiguate weight orientation "
            f"by shape. Update checkpoint_adapter._canonicalize."
        )

    def _orient(w, name):
        shape = tuple(w.shape)
        if shape == (d_f, d_m):
            return w
        if shape == (d_m, d_f):
            return w.T.contiguous() if hasattr(w, "contiguous") else w.T
        raise ValueError(f"{name} in {path} has unexpected shape {shape}; "
                         f"expected ({d_f},{d_m}) or ({d_m},{d_f}).")

    out["W_enc"] = _orient(out["W_enc"], "W_enc")
    out["W_dec"] = _orient(out["W_dec"], "W_dec")

    if out["W_skip"] is not None:
        sshape = tuple(out["W_skip"].shape)
        if sshape != (d_m, d_m):
            raise ValueError(f"W_skip in {path} has shape {sshape}, expected ({d_m},{d_m}).")
        if _SKIP_NEEDS_TRANSPOSE:
            w = out["W_skip"]
            out["W_skip"] = w.T.contiguous() if hasattr(w, "contiguous") else w.T

    if out["threshold"] is not None:
        tshape = tuple(out["threshold"].shape)
        if tshape != (d_f,):
            raise ValueError(f"threshold in {path} has shape {tshape}, expected ({d_f},).")

    out["_d_features"] = d_f
    out["_d_model"] = d_m
    return out


def load_trained_transcoder(
    run_dir: str,
    layer: int,
    variant: Optional[str] = None,
    device: str = "cpu",
) -> TrainedTranscoder:
    """Load one trained per-layer transcoder from a training run dir.

    Returns weights in NORMALIZED space with canonical orientation
    (see module docstring). Requires torch + safetensors (cluster only).
    """
    from safetensors import safe_open  # local import: keep module importable w/o torch

    path = find_layer_file(run_dir, layer, variant)
    scalers = load_norm_scalers(run_dir)
    if layer not in scalers:
        raise KeyError(f"norm_scalers.json has no entry for layer {layer}")

    tensors = {}
    with safe_open(path, framework="pt", device=device) as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    c = _canonicalize(tensors, layer, path)

    # --- JumpReLU threshold patching for never-fired features -----------------
    # Training (src/training/transcoder.py) tracks threshold_ema only for
    # features that fired; never-fired features keep threshold_ema == 0. A
    # JumpReLU threshold of 0 means "fire on every positive pre-activation",
    # which is the OPPOSITE of a dead feature. Patch unseen features to the
    # global BatchTopK threshold EMA if available, else +inf (never fire).
    threshold = c["threshold"]
    if threshold is not None and c.get("threshold_seen") is not None:
        import torch

        seen = c["threshold_seen"].bool()  # type: ignore[union-attr]
        unseen = ~seen
        if bool(unseen.any()):
            g = c.get("threshold_global")
            g_seen = c.get("threshold_global_seen")
            if g is not None and (g_seen is None or bool(g_seen)) and float(g) > 0:
                fallback = float(g)
            else:
                fallback = float("inf")
            threshold = threshold.clone()  # type: ignore[union-attr]
            threshold[unseen] = torch.tensor(fallback, dtype=threshold.dtype)
            print(
                f"[checkpoint_adapter] layer {layer}: patched threshold of "
                f"{int(unseen.sum())} never-fired features to {fallback}"
            )

    return TrainedTranscoder(
        layer=layer,
        s_in=scalers[layer]["s_in"],
        s_out=scalers[layer]["s_out"],
        W_enc=c["W_enc"],
        W_dec=c["W_dec"],
        b_enc=c["b_enc"],
        b_dec=c["b_dec"],
        W_skip=c["W_skip"],
        threshold=threshold,
        d_model=c["_d_model"],
        d_features=c["_d_features"],
    )
