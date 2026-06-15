# src/evals + src/export — testing status (2026-06-12)

All tests run on the HEADNODE CPU inside the train image:

```
hostrun 'cd /data/cluster/users/golimblevskaia/llama70b-transcoders && \
  apptainer exec env/train.sif python -m pytest src/evals/tests src/export/tests -q'
```

Status: **56 passed** (torch 2.7.1 CPU mode, tiny dims).

## Verified on CPU (green)

### src/export
- Folding algebra (`fold.py`): pure-list unit tests + torch numerical
  round-trip `raw(folded, x) == s_out * normalized(orig, x/s_in)`, including
  pre-activation invariance (thresholds / TopK selection unchanged).
- Checkpoint adapter against the REAL training conventions
  (`CHECKPOINT_FORMAT.md`): flat AND nested norm_scalers.json, the
  `layer_<L>/variant_k<k>_lr<lr>/state.safetensors` layout, single-variant
  auto-detect, orientation fix-up by shape, alias keys, missing-key errors,
  and the never-fired-threshold patch (global EMA fallback, +inf fallback).
- End-to-end export → **circuit-tracer's own `load_transcoder`** round-trip
  (reference/circuit-tracer on sys.path; transformer-lens/nnsight imports
  exercised), exact config.yaml contents, manifest, bf16 dtypes, shapes,
  `verify_export.verify_layer` (incl. fold round-trip vs trained checkpoint).

### src/evals
- `metrics.py`: CE-recovered arithmetic (incl. degenerate denominators),
  streaming FVU/MSE vs direct computation, L0, dead-feature accounting
  (<1 fire / 1M tokens, configurable rate, small-sample behavior).
- `reader.py`: sequential reads across shard boundaries, short final batch,
  start_row/max_tokens windows, cursor positions, size/dtype/seq_len
  validation. NOTE: the index.json contract mirrors src/training/data.py;
  re-check against data/tokenized/eval/index.json once the data agent ships it.
- `transcoders.py` (EvalTranscoder): raw-space forward == trained normalized
  forward (folding), export-dir vs run-dir equivalence (bf16 tolerance),
  BatchTopK mode L0 <= k with chunking, JumpReLU encode_dense, stats plumbing
  (L0 / fire counts / recon SSE consistency).
- `ce_recovery.evaluate()` on a tiny random Llama (3 layers, CPU):
  - substituting the TRUE mlp output ⇒ patched CE == clean CE (exact),
  - substituting zeros ⇒ patched CE == zero-ablated CE (exact),
  - real tiny EvalTranscoder end-to-end in both modes ⇒ finite metrics,
  - exclude_tokens masks CE targets only,
  - `ce_loss_sum` == direct fp32 cross-entropy.
- `aggregate.py`: flatten/CSV/markdown table; matplotlib plot files written.
- `delphi_autointerp.py` against the REAL reference/delphi code:
  - `transcode=True` capture == post_attention_layernorm output (mlp.hook_in),
  - full LatentCache cache phase with our `encode_dense` (run → save_splits →
    save_config; delphi-standard layout),
  - score-phase components (OpenRouter client with custom base_url,
    DefaultExplainer, Detection/Fuzzing scorers, Pipeline) import + construct,
  - `select_latents` first/first_alive strategies.
  - Missing-deps note: the train image lacks vllm / faiss /
    sentence_transformers (stubbed — only used for the offline explainer and
    FAISS hard negatives, which we don't use) and orjson / asyncer / aiofiles
    (FUNCTIONAL stdlib shims installed by `install_optional_dep_stubs()`).

## Needs GPU / cluster (not yet validated)

- `ce_recovery` on the real 70B: device_map sharding, bf16 memory profile,
  throughput (forwards per batch = 1 + n_layers*(1 + n_variants*n_modes));
  real eval shards at data/tokenized/eval (do not exist yet).
- `src/export/gpu_checks.py`: HF-hook vs circuit-tracer-nnsight hook
  equivalence (run first on Llama-3.2-1B, then 70B). nnsight API usage
  (`from nnsight import save`, `rm._model`) matches what circuit-tracer itself
  imports but is unexecuted — treat as smoke-test-first.
- `verify_export` on real exported 80-layer set (bf16 4.4 GB/layer files).
- delphi cache phase at scale (10M tokens; in-RAM nonzero cache ≈ tens of GB
  per hookpoint — run few layers per job) and the score phase against a real
  OpenAI-compatible endpoint (network + API key; pipeline only constructed,
  never run end-to-end here).
- `aggregate.py` on real multi-json runs (only synthetic results tested).

## Known design notes

- Patched CE reuses the clean forward's captured mlp_in to compute every
  variant's substitute (exact: the patched prefix equals the clean prefix);
  each (layer, variant, mode) still costs one full forward.
- FVU/L0/dead stats are over ALL token positions; CE masks `exclude_tokens`
  targets only. Set exclude_tokens consistently with training.
- BatchTopK eval mode applies relu + top-k per chunk of
  `batchtopk_chunk_tokens` (= training tc_micro_tokens, default 8192).
