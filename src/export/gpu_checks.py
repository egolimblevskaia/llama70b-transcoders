"""GPU hook-equivalence check: HF forward hooks vs circuit-tracer nnsight captures.

Verifies the central training/export assumption (FORMAT_NOTES.md):

    mlp.hook_in  == model.model.layers[i].post_attention_layernorm  OUTPUT
    mlp.hook_out == model.model.layers[i].mlp                       OUTPUT

i.e. what the activation harvester captured from the raw HF model is exactly
what circuit-tracer's NNSightReplacementModel feeds to / reads from the
transcoders (llama mapping in circuit_tracer/utils/tl_nnsight_mapping.py).

Strategy: load the model ONCE through NNSightReplacementModel (with tiny dummy
transcoders — weights don't matter for hook locations). Then:
  A) register plain HF forward hooks on the *underlying* HF module
     (rm._model.model.layers[i].{post_attention_layernorm,mlp}) and run a raw
     forward on a fixed prompt;
  B) capture the same tensors via nnsight trace through
     rm.get_feature_input_loc(i).output / rm.get_feature_output_loc(i).output;
compare elementwise. Identical weights, identical input => must match to ~0
(same kernels; tolerance covers nondeterminism only).

Hook equivalence is an ARCHITECTURE property, so by default this runs on
meta-llama/Llama-3.2-1B (same LlamaForCausalLM graph) to keep it cheap; pass
--model meta-llama/Llama-3.3-70B-Instruct --device_map auto for the real thing.

Usage (cluster, train image):
    python -m src.export.gpu_checks [--model meta-llama/Llama-3.2-1B]
        [--layers 0,5,10] [--prompt "..."] [--dtype bfloat16]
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

PROMPT = "The National Digital Analytics Group (NDAG) studies how language models"


def build_dummy_transcoder_set(n_layers: int, d_model: int, device, dtype):
    """Tiny transcoders (d_tc=16) — only hook *locations* matter for this check."""
    import torch

    from circuit_tracer.transcoder.activation_functions import JumpReLU
    from circuit_tracer.transcoder.single_layer_transcoder import (
        SingleLayerTranscoder,
        TranscoderSet,
    )

    d_tc = 16
    tcs = {}
    for layer in range(n_layers):
        act = JumpReLU(torch.zeros(d_tc, device=device, dtype=dtype), 0.1)
        tcs[layer] = SingleLayerTranscoder(
            d_model, d_tc, act, layer, skip_connection=True, device=device, dtype=dtype
        )
    return TranscoderSet(
        tcs,
        feature_input_hook="mlp.hook_in",
        feature_output_hook="mlp.hook_out",
        scan_name="dummy-hook-check",
    )


def main(argv=None):
    import torch
    from transformers import AutoConfig

    from nnsight import save

    from circuit_tracer.replacement_model.replacement_model_nnsight import (
        NNSightReplacementModel,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--layers", default=None, help="comma list; default: first/middle/last")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--atol", type=float, default=1e-5)
    args = ap.parse_args(argv)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    cfg = AutoConfig.from_pretrained(args.model)
    n_layers = cfg.num_hidden_layers
    d_model = cfg.hidden_size

    if args.layers:
        probe_layers = [int(x) for x in args.layers.split(",")]
    else:
        probe_layers = sorted({0, n_layers // 2, n_layers - 1})

    print(f"[gpu_checks] model={args.model} n_layers={n_layers} d_model={d_model} "
          f"probe_layers={probe_layers} dtype={dtype}")

    transcoders = build_dummy_transcoder_set(n_layers, d_model, args.device, dtype)
    rm = NNSightReplacementModel.from_pretrained_and_transcoders(
        args.model, transcoders, device=args.device, dtype=dtype
    )

    input_ids = rm.ensure_tokenized(args.prompt).to(args.device)
    print(f"[gpu_checks] prompt tokens: {input_ids.shape}")

    # ---- A) raw HF forward hooks on the underlying module ----
    hf_model = rm._model  # nnsight LanguageModel wraps the real HF module here
    hf_in: dict[int, torch.Tensor] = {}
    hf_out: dict[int, torch.Tensor] = {}
    handles = []

    def mk_hook(store, layer):
        def hook(module, inputs, output):
            store[layer] = (output[0] if isinstance(output, tuple) else output).detach().clone()
        return hook

    for layer in probe_layers:
        block = hf_model.model.layers[layer]
        handles.append(block.post_attention_layernorm.register_forward_hook(mk_hook(hf_in, layer)))
        handles.append(block.mlp.register_forward_hook(mk_hook(hf_out, layer)))
    with torch.no_grad():
        hf_model(input_ids)
    for h in handles:
        h.remove()

    # ---- B) circuit-tracer nnsight captures ----
    ns_in: dict[int, torch.Tensor] = {}
    ns_out: dict[int, torch.Tensor] = {}
    with torch.no_grad(), rm.trace(input_ids):
        for layer in probe_layers:
            ns_in[layer] = save(rm.get_feature_input_loc(layer).output)
            out = rm.get_feature_output_loc(layer).output
            ns_out[layer] = save(out[0] if isinstance(out, tuple) else out)

    # ---- compare ----
    all_ok = True
    for layer in probe_layers:
        for name, a, b in (
            ("mlp.hook_in ", hf_in[layer], ns_in[layer]),
            ("mlp.hook_out", hf_out[layer], ns_out[layer]),
        ):
            a = a.float().squeeze()
            b = b.float().squeeze().to(a.device)
            if a.shape != b.shape:
                print(f"[FAIL] layer {layer} {name}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
                all_ok = False
                continue
            diff = (a - b).abs().max().item()
            ok = diff <= args.atol
            all_ok &= ok
            print(f"[{'PASS' if ok else 'FAIL'}] layer {layer:3d} {name}: "
                  f"max|diff|={diff:.3e} norm={a.norm().item():.2f}")

    print("\n" + ("ALL HOOK CHECKS PASSED" if all_ok else "HOOK CHECKS FAILED"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
