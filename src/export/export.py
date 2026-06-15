"""Export trained per-layer skip transcoders to circuit-tracer format.

Output layout (verified against reference/FORMAT_NOTES.md and
reference/circuit-tracer/circuit_tracer/transcoder/single_layer_transcoder.py):

    <out_dir>/
        config.yaml                 # model_name / model_kind / hooks
        layer_0.safetensors ... layer_79.safetensors
        README.md                   # template with eval-table placeholder
        manifest.json               # per-layer provenance: shapes, scalers, sha file sizes

Per-layer safetensors keys (ALL bf16):
    W_enc                          [d_tc, d_model]   used as x @ W_enc.T + b_enc
    W_dec                          [d_tc, d_model]   used as f @ W_dec + b_dec  (NOT transposed)
    b_enc                          [d_tc]
    b_dec                          [d_model]
    W_skip                         [d_model, d_model] used as x @ W_skip.T
    activation_function.threshold  [d_tc]            JumpReLU threshold (bandwidth 0.1 at load)

circuit-tracer's `load_transcoder` builds JumpReLU from
`activation_function.threshold` when the config has no `activation` key —
which is exactly the config we write.

Run on the cluster (needs torch + safetensors):

    python -m src.export.export --config configs/export.yaml
    # or
    python -m src.export.export --run_dir runs/train/<run> --out_dir runs/export/<run> \
        --layers 0-79
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.export.checkpoint_adapter import load_trained_transcoder  # noqa: E402
from src.export.fold import fold_normalization  # noqa: E402

MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct"
N_LAYERS = 80

CONFIG_YAML = (
    'model_name: "meta-llama/Llama-3.3-70B-Instruct"\n'
    'model_kind: "transcoder_set"\n'
    'feature_input_hook: "mlp.hook_in"\n'
    'feature_output_hook: "mlp.hook_out"\n'
)

README_TEMPLATE = """\
# Llama-3.3-70B-Instruct per-layer skip transcoders

Per-layer sparse skip transcoders (BatchTopK trained, exported with per-feature
JumpReLU thresholds) for all {n_layers} MLP layers of
`meta-llama/Llama-3.3-70B-Instruct`, in
[circuit-tracer](https://github.com/safety-research/circuit-tracer)
`transcoder_set` format.

- d_model: 8192, d_transcoder: 131072
- Reads `mlp.hook_in` (post_attention_layernorm output), predicts `mlp.hook_out`
  (MLP output, pre residual add). Linear skip connection (`W_skip`).
- Weights act on RAW model activations (training-time normalization folded in).
- dtype: bfloat16.

## Usage

```python
from circuit_tracer import ReplacementModel
model = ReplacementModel.from_pretrained(
    "meta-llama/Llama-3.3-70B-Instruct", "<this repo or local path>",
    backend="nnsight", dtype=torch.bfloat16,
)
```

## Evaluations

<!-- EVAL_TABLE_PLACEHOLDER: filled by src/evals/aggregate.py -->
| layer | CE recovered | FVU | L0 (JumpReLU) | L0 (BatchTopK) | dead % |
|---|---|---|---|---|---|
| TBD | | | | | |

## Provenance

See `manifest.json` for per-layer source checkpoints, norm scalers and export
metadata. Exported {date} by src/export/export.py.
"""


def parse_layers(spec: str) -> list[int]:
    """'0-79' | '0,5,10' | '0-3,70-79' -> sorted list of ints."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def export_layer(run_dir: str, out_dir: str, layer: int, variant=None) -> dict:
    """Export one layer; returns a manifest entry. Requires torch."""
    import torch
    from safetensors.torch import save_file

    tc = load_trained_transcoder(run_dir, layer, variant=variant)
    if tc.threshold is None:
        raise ValueError(
            f"Layer {layer}: no per-feature threshold EMA in checkpoint — cannot "
            f"export JumpReLU thresholds. (BatchTopK->JumpReLU conversion requires "
            f"the threshold EMA recorded during training; see FORMAT_NOTES.md.)"
        )

    # Fold in fp32 for accuracy, then cast bf16 once.
    folded = fold_normalization(
        W_enc=tc.W_enc.float(),
        W_dec=tc.W_dec.float(),
        b_enc=tc.b_enc.float(),
        b_dec=tc.b_dec.float(),
        W_skip=None if tc.W_skip is None else tc.W_skip.float(),
        threshold=tc.threshold.float(),
        s_in=tc.s_in,
        s_out=tc.s_out,
    )
    state = {k: v.to(torch.bfloat16).contiguous() for k, v in folded.items()}

    # Shape assertions against circuit-tracer's expectations.
    d_f, d_m = tc.d_features, tc.d_model
    assert state["W_enc"].shape == (d_f, d_m), state["W_enc"].shape
    assert state["W_dec"].shape == (d_f, d_m), state["W_dec"].shape
    assert state["b_enc"].shape == (d_f,)
    assert state["b_dec"].shape == (d_m,)
    assert state["activation_function.threshold"].shape == (d_f,)
    if "W_skip" in state:
        assert state["W_skip"].shape == (d_m, d_m)

    # Threshold sanity: training applies relu BEFORE BatchTopK, so the exported
    # JumpReLU (which has no relu) is only equivalent if every threshold is > 0.
    # The adapter patches never-fired features; anything <= 0 left here is a bug.
    thr = state["activation_function.threshold"].float()
    n_nonpos = int((thr <= 0).sum())
    if n_nonpos:
        print(
            f"[export] WARNING layer {layer}: {n_nonpos} thresholds <= 0 — these "
            f"features will fire on any positive pre-activation in JumpReLU mode."
        )

    path = os.path.join(out_dir, f"layer_{layer}.safetensors")
    save_file(state, path)

    return {
        "threshold_min": float(thr.min()),
        "threshold_finite_max": float(thr[torch.isfinite(thr)].max()) if bool(torch.isfinite(thr).any()) else None,
        "n_nonpositive_thresholds": n_nonpos,
        "n_inf_thresholds": int(torch.isinf(thr).sum()),
        "layer": layer,
        "file": os.path.basename(path),
        "bytes": os.path.getsize(path),
        "s_in": tc.s_in,
        "s_out": tc.s_out,
        "d_model": d_m,
        "d_transcoder": d_f,
        "skip_connection": "W_skip" in state,
        "variant": variant,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="configs/export.yaml (CLI args override)")
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--layers", default=None, help="e.g. 0-79 or 0,5,10 (default: 0-79)")
    ap.add_argument("--variant", default=None, help="checkpoint variant suffix, if any")
    ap.add_argument(
        "--allow_partial", action="store_true",
        help="Allow exporting a subset of layers (circuit-tracer needs ALL 0..79 "
             "to load the set; partial exports are for debugging only).",
    )
    args = ap.parse_args(argv)

    cfg = {}
    if args.config:
        import yaml
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh) or {}
    run_dir = args.run_dir or cfg.get("run_dir")
    out_dir = args.out_dir or cfg.get("out_dir")
    layers_spec = args.layers or cfg.get("layers", f"0-{N_LAYERS - 1}")
    variant = args.variant or cfg.get("variant")
    if not run_dir or not out_dir:
        ap.error("run_dir and out_dir required (via CLI or --config)")

    layers = parse_layers(str(layers_spec))
    if set(layers) != set(range(N_LAYERS)) and not args.allow_partial:
        ap.error(
            f"Layers {layers_spec} do not cover 0..{N_LAYERS - 1}; circuit-tracer "
            f"requires all layers. Pass --allow_partial for debug exports."
        )

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as fh:
        fh.write(CONFIG_YAML)
    with open(os.path.join(out_dir, "README.md"), "w") as fh:
        fh.write(README_TEMPLATE.format(
            n_layers=N_LAYERS, date=datetime.now(timezone.utc).strftime("%Y-%m-%d")))

    entries = []
    for layer in layers:
        print(f"[export] layer {layer} ...", flush=True)
        entries.append(export_layer(run_dir, out_dir, layer, variant=variant))

    manifest = {
        "model_name": MODEL_NAME,
        "source_run_dir": os.path.abspath(run_dir),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "n_layers_exported": len(entries),
        "layers": entries,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[export] done: {len(entries)} layers -> {out_dir}")


if __name__ == "__main__":
    main()
