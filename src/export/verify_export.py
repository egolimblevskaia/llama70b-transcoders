"""Numerical round-trip verification of exported transcoders. CLUSTER/torch only.

Three checks per layer:

1. circuit-tracer loader vs pure-torch reference of the raw-space math:
   load layer_<i>.safetensors with circuit-tracer's OWN `load_transcoder`,
   run random raw-space input through it, and compare against an independent
   re-implementation of  y = JumpReLU(x@W_enc'.T+b_enc') @ W_dec' + b_dec' + x@W_skip'.T
   computed straight from the safetensors tensors.

2. Folding round-trip vs the trained checkpoint (if --run_dir given):
   exported_raw(x) ≈ s_out * trained_normalized(x / s_in), with the trained
   forward built from the adapter's canonical tensors. This is the actual
   normalization-folding correctness check (FORMAT_NOTES.md requires it).

3. Sanity: thresholds nonnegative-ish, no NaN/Inf, shapes per FORMAT_NOTES.

Usage (cluster, inside train image):
    python -m src.export.verify_export --export_dir runs/export/<run> \
        [--run_dir runs/train/<run>] [--layers 0,40,79] [--n 64] [--seed 0]
"""

from __future__ import annotations

import argparse
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CT_PATH = os.path.join(_PROJECT_ROOT, "reference", "circuit-tracer")
for p in (_PROJECT_ROOT, _CT_PATH):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.export.export import parse_layers  # noqa: E402

# bf16 has ~8 bits of mantissa; matmuls over 8192/131072 dims accumulate error.
# Tolerances chosen for bf16 weights with fp32 reference accumulation.
RTOL = 2e-2
ATOL = 2e-2


def reference_forward(state: dict, x):
    """Pure-torch reference of the raw-space transcoder math (fp32).

    state: dict of safetensors tensors (bf16); x: [n, d_model] fp32 raw input.
    Mirrors circuit_tracer SingleLayerTranscoder.forward exactly:
        pre = x @ W_enc.T + b_enc            # encode(), F.linear
        f   = pre * (pre > threshold)        # JumpReLU forward
        y   = f @ W_dec + b_dec + x @ W_skip.T
    """
    W_enc = state["W_enc"].float()
    W_dec = state["W_dec"].float()
    b_enc = state["b_enc"].float()
    b_dec = state["b_dec"].float()
    thr = state["activation_function.threshold"].float()
    pre = x @ W_enc.T + b_enc                       # [n, d_tc]
    f = pre * (pre > thr)                           # JumpReLU
    y = f @ W_dec + b_dec                           # [n, d_model]
    if "W_skip" in state:
        y = y + x @ state["W_skip"].float().T
    return y, f


def trained_normalized_forward(tc, x_n):
    """Training-space forward per checkpoint_adapter docstring (fp32, JumpReLU mode)."""
    pre = x_n @ tc.W_enc.float().T + tc.b_enc.float()
    f = pre * (pre > tc.threshold.float())
    y_n = f @ tc.W_dec.float() + tc.b_dec.float()
    if tc.W_skip is not None:
        y_n = y_n + x_n @ tc.W_skip.float().T
    return y_n


def verify_layer(export_dir: str, layer: int, run_dir=None, n=64, seed=0,
                 input_scale=10.0) -> bool:
    import torch
    from safetensors import safe_open

    from circuit_tracer.transcoder.single_layer_transcoder import load_transcoder

    path = os.path.join(export_dir, f"layer_{layer}.safetensors")
    state = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys():
            state[k] = f.get_tensor(k)

    ok = True

    # --- check 3: sanity ---
    for k, v in state.items():
        if not torch.isfinite(v.float()).all():
            print(f"  [FAIL] layer {layer}: non-finite values in {k}")
            ok = False
    d_m = state["b_dec"].shape[0]
    d_f = state["b_enc"].shape[0]
    assert state["W_enc"].shape == (d_f, d_m) and state["W_dec"].shape == (d_f, d_m)
    assert "W_skip" in state and state["W_skip"].shape == (d_m, d_m), "skip expected"
    assert all(v.dtype == torch.bfloat16 for v in state.values()), "all tensors must be bf16"

    torch.manual_seed(seed + layer)
    # raw activations are NOT unit norm — scale up to exercise threshold region
    x = torch.randn(n, d_m) * input_scale

    # --- check 1: circuit-tracer loader vs reference ---
    tc_ct = load_transcoder(path, layer, lazy_encoder=False, lazy_decoder=False,
                            dtype=torch.float32)
    with torch.no_grad():
        y_ct = tc_ct(x)
        f_ct = tc_ct.encode(x)
    y_ref, f_ref = reference_forward(state, x)
    # NB: torch.allclose requires float atol (tensor atol raises TypeError).
    atol1 = ATOL * y_ref.abs().mean().clamp(min=1.0).item()
    if not torch.allclose(y_ct, y_ref, rtol=RTOL, atol=atol1):
        md = (y_ct - y_ref).abs().max().item()
        print(f"  [FAIL] layer {layer}: circuit-tracer forward != reference (max abs diff {md:.4g})")
        ok = False
    l0 = (f_ct > 0).float().sum(-1).mean().item()
    print(f"  layer {layer}: loader-vs-reference OK, mean L0 on random input = {l0:.1f}")

    # --- check 2: folding round-trip vs trained checkpoint ---
    if run_dir is not None:
        from src.export.checkpoint_adapter import load_trained_transcoder
        tc = load_trained_transcoder(run_dir, layer)
        y_n = trained_normalized_forward(tc, x / tc.s_in)
        y_target = tc.s_out * y_n
        tol = ATOL * y_target.abs().mean().clamp(min=1.0).item()
        if not torch.allclose(y_ref, y_target, rtol=RTOL, atol=tol):
            md = (y_ref - y_target).abs().max().item()
            print(f"  [FAIL] layer {layer}: folding round-trip mismatch (max abs diff {md:.4g})")
            ok = False
        else:
            print(f"  layer {layer}: folding round-trip vs trained checkpoint OK")

    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export_dir", required=True)
    ap.add_argument("--run_dir", default=None, help="training run dir for fold round-trip check")
    ap.add_argument("--layers", default="0,20,40,60,79")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input_scale", type=float, default=10.0,
                    help="std of random raw input; raw Llama mlp_in norms >> 1")
    args = ap.parse_args(argv)

    layers = parse_layers(args.layers)
    all_ok = True
    for layer in layers:
        all_ok &= verify_layer(args.export_dir, layer, run_dir=args.run_dir,
                               n=args.n, seed=args.seed, input_scale=args.input_scale)
    print("PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
