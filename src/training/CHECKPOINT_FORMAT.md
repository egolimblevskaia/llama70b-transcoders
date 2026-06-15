# Training checkpoint format (binding)

Producer: `src/training/checkpoint.py` (`CheckpointManager`). Consumer:
`src/export/checkpoint_adapter.py` (reconciliation notes at the bottom).
Orientation ground truth: `reference/FORMAT_NOTES.md`.

## Run directory layout

```
runs/<run_name>/
    norm_scalers.json                 # FLAT map: {"<layer>": {"s_in": f, "s_out": f}}
    norm_scalers_meta.json            # provenance: model, revision, num_tokens, exclude_tokens
    metrics.jsonl                     # one JSON record per logged step
    LATEST                            # text: step index of newest COMPLETE checkpoint
    DONE                              # JSON line; written when the token budget completes
    shared/step_<NNNNNNNN>/
        shared.pt                     # run-level state (below)
        norm_scalers.json             # verbatim copy (scalers ship with every checkpoint)
    layer_<L>/
        state.safetensors             # ONLY for single-variant runs (prod): hardlink/copy
                                      # of the newest step's weights — the path probed by
                                      # src/export/checkpoint_adapter.find_layer_file
        variant_k<k>_lr<lr>/          # e.g. variant_k32_lr7e-05  (lr printed with %g)
            state.safetensors         # hardlink/copy of the newest step's weights
            step_<NNNNNNNN>/
                state.safetensors     # weights + buffers (keys below)
                optim.pt              # torch.save: {"optimizer": Adam state_dict,
                                      #              "extra": {"initialized": bool}}
```

Atomicity: every `step_*` directory is written as `step_*.tmp<pid>` then
renamed; `LATEST` is renamed into place only after every part exists. A step
is **valid** iff `shared/step_N/shared.pt` and every (layer, variant)'s
`step_N/{state.safetensors,optim.pt}` exist. `--resume` takes `LATEST` if
valid, else scans `shared/step_*` descending. `keep_last` (default 2) complete
checkpoints are retained.

## state.safetensors — exact keys

All in **normalized space** (training divides `mlp_in` by `s_in` and `mlp_out`
by `s_out`); `d_model = 8192`, `d_features = 131072` (or 65536).

| key | shape | dtype | meaning / use |
|---|---|---|---|
| `W_enc` | `[d_features, d_model]` | fp32 | `pre = x_n @ W_enc.T + b_enc` |
| `b_enc` | `[d_features]` | fp32 | encoder bias |
| `W_dec` | `[d_features, d_model]` | fp32 | `y_n = f @ W_dec + b_dec + x_n @ W_skip.T` |
| `b_dec` | `[d_model]` | fp32 | decoder bias |
| `W_skip` | `[d_model, d_model]` | fp32 | applied as `x_n @ W_skip.T` (circuit-tracer convention) |
| `threshold_ema` | `[d_features]` | fp32 | per-feature EMA (decay 0.997) of the min strictly-positive *selected* pre-activation per chunk → JumpReLU threshold |
| `threshold_seen` | `[d_features]` | bool | feature has ever fired; where False, `threshold_ema` is a meaningless 0.0 |
| `threshold_global` | scalar | fp32 | EMA of the per-chunk global min selected activation (BatchTopK-paper scalar variant) |
| `threshold_global_seen` | scalar | bool | |
| `num_tokens_since_fired` | `[d_features]` | int64 | dead-feature counter (dead ⇔ > 10M) |

Forward semantics (training, normalized space):

```
x_n  = mlp_in_raw  / s_in
pre  = relu(x_n @ W_enc.T + b_enc)
f    = BatchTopK_k(pre)            # top k·n_tokens entries across the whole chunk
y_n  = f @ W_dec + b_dec + x_n @ W_skip.T
loss = ||y_n - mlp_out_raw/s_out||² / total_variance  (+ auxk)
```

## shared.pt (torch.load with weights_only=False)

```
{"step": int, "tokens_seen": int, "trained_tokens": int,
 "cursor": {"global_row": int},               # src/training/data.Cursor
 "rng": {"torch": ByteTensor, "cuda": [ByteTensor]*n_gpu,
         "numpy": <np state tuple>, "python": <random state>}}
```

## Mapping to the circuit-tracer export (FORMAT_NOTES.md)

| export tensor | from checkpoint | fold (raw-space) |
|---|---|---|
| `W_enc` `[d_tc, d_model]` | `W_enc` | `W_enc / s_in` |
| `b_enc` `[d_tc]` | `b_enc` | unchanged |
| `W_dec` `[d_tc, d_model]` | `W_dec` (same orientation, used as `f @ W_dec`) | `W_dec * s_out` |
| `b_dec` `[d_model]` | `b_dec` | `b_dec * s_out` |
| `W_skip` `[d_model, d_model]` (`x @ W_skip.T`) | `W_skip` (same convention; no transpose) | `W_skip * (s_out / s_in)` |
| `activation_function.threshold` `[d_tc]` | `threshold_ema` | unchanged (feature space) |

Caveat for export: where `threshold_seen` is False the feature never fired;
its `threshold_ema` is 0.0, which a JumpReLU would treat as plain ReLU. Set
those thresholds to `+inf` (or `max(threshold_ema)`) at export to keep
never-trained features silent.

## Precision decision & memory table

**Decision: fp32 transcoder weights, fp32 gradients, fp32 Adam moments; all
matmuls under bf16 autocast; frozen LLM bf16.** This is sparsify's exact
recipe (fp32 `SparseCoder` + bf16 autocast forward) — full optimizer fidelity
at ~2x compute speedup, no bf16 round-off on small Adam updates. Checkpoint
weights are fp32; the exporter casts to bf16 at the end.

Per transcoder (width 131072): 2.215e9 params →

| component | fp32 plan (chosen) | bf16-weights alternative |
|---|---|---|
| weights | 8.9 GB | 4.4 GB |
| gradients | 8.9 GB | 4.4 GB |
| Adam m+v (fp32) | 17.7 GB | 17.7 GB |
| **per unit** | **35.4 GB** | 26.6 GB (rejected: update round-off, deviates from sparsify) |

Job shapes on 2×B200 (~192 GB/GPU, 384 GB total), bf16 LLM ≈ 2.1 GB embeddings
+ 1.72 GB/decoder-layer (no lm_head: `AutoModel`):

| job | frozen model (truncated) | transcoders | activations/overhead | total |
|---|---|---|---|---|
| sweep, layer 70, 6 variants | 71 layers ≈ 124 GB | 6 × 35.4 = 213 GB | ~20 GB | ~357 GB ✓ |
| prod 7-layer group, worst = layers 49-55 | 56 layers ≈ 98 GB | 7 × 35.4 = 248 GB | ~22 GB | ~368 GB ✓ |
| prod 6-layer group, worst = layers 74-79 | 80 layers ≈ 140 GB | 6 × 35.4 = 213 GB | ~22 GB | ~375 GB ✓ |

This is why production uses 12 groups split 8×7 + 4×6: a 7-transcoder group
with the full 80-layer stack would need ~248+140+22 ≈ 410 GB > 384 GB. The
deepest 4 groups (layers 56-79) therefore carry 6 transcoders.
`gen_prod_configs.py` additionally emits per-GPU `max_memory_gb` caps so
`device_map="auto"` biases the LLM away from the GPU holding ⌈n/2⌉
transcoders. Largest activation transients: dense pre-activations per chunk
(8192 × 131072 bf16 ≈ 2.1 GB fwd + backward temporaries) and harvest buffers
(~0.5 GB per hooked tensor per micro-batch).

## Reconciliation vs src/export/checkpoint_adapter.py (as of 2026-06-12)

Matches:
- `norm_scalers.json` is the flat `{"<layer>": {"s_in","s_out"}}` map the
  adapter parses (metadata moved to `norm_scalers_meta.json`).
- Single-variant (prod) runs publish `<run_dir>/layer_<L>/state.safetensors` —
  the adapter's 3rd candidate path with `variant=None`. Use that for export.
- Tensor keys: `W_enc/W_dec/b_enc/b_dec/W_skip` literal; threshold found via
  the adapter's `threshold_ema` alias. Orientation `[d_features, d_model]`
  matches; `W_skip` uses `x @ W_skip.T`, so `_SKIP_NEEDS_TRANSPOSE = False` is
  correct. Extra keys (`threshold_seen`, `threshold_global*`,
  `num_tokens_since_fired`) are ignored by the adapter's alias lookup.

Diffs the export agent should be aware of (do not block prod export):
1. **Multi-variant (sweep) layout**: weights live at
   `<run_dir>/layer_<L>/variant_k<k>_lr<lr>/state.safetensors`, which is NOT in
   `_layer_file_candidates` (the adapter builds `layer_<L>_<variant>/...`). To
   export a sweep variant, add the candidate
   `os.path.join(run_dir, f"layer_{layer}", variant, "state.safetensors")`
   with `variant="variant_k32_lr7e-05"`-style tags, or copy the file.
2. **Dead-feature thresholds**: `threshold_ema` is 0.0 wherever
   `threshold_seen` is False (see caveat above); the adapter does not read
   `threshold_seen`.
3. There is no `layers/` subdirectory (adapter candidates 1-2 never match).
