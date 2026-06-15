# Testing the training harness

## CPU unit tests (no GPU needed; run from the headnode container)

```bash
~/.local/bin/hostrun 'cd /data/cluster/users/golimblevskaia/llama70b-transcoders && \
  apptainer exec env/train.sif python -m pytest src/training/tests -x -q'
```

Status 2026-06-12: **30 passed** (torch CPU inside `env/train.sif`).

Coverage:
- `test_transcoder.py` — BatchTopK selects exactly `k·n_tokens` entries
  (incl. ties at the cutoff, cross-token reallocation, gradient flows only
  through selected entries); decoder init = unit-norm encoder transpose,
  `W_skip = 0`; `init_from_data` centers pre-activations; per-feature +
  global threshold EMA math (first-observation copy, then decay); auxk loss
  finite & positive with a dead mask; dead counters.
- `test_data.py` — sequential memmap reads across shard boundaries, cursor
  save/restore mid-shard, disjoint job sharding covering all rows,
  `row_range` override, seq_len/file-size validation, short final batch.
- `test_checkpoint_resume.py` — full checkpoint round-trip is exact and an
  interrupted+resumed `TrainerCore` run (3 steps → ckpt → fresh process →
  3 steps) is **bit-for-bit identical** to 6 uninterrupted steps (weights and
  Adam state, 4 (layer,variant) units on CPU); `find_latest` falls back past
  an incomplete checkpoint; pruning keeps `keep_last`; single-variant runs
  publish the export-adapter path `layer_<L>/state.safetensors`; LR schedule
  shape (warmup → constant → linear cooldown).
- `test_config_and_gen.py` — all shipped YAMLs load + validate; variant tag
  format; unknown-key rejection; prod groups cover layers 0-79 contiguously
  (8×7 + 4×6); generated prod configs validate and their `max_memory_gb`
  caps fit the truncated model.

Note: `tests/conftest.py` sets `SPARSIFY_DISABLE_TRITON=1` — the vendored
triton decoder imports on CPU but cannot run there. On GPU jobs the triton
path is used automatically.

## GPU smoke checklist (jobs/smoke.sbatch → configs/smoke.yaml)

Submit: `sbatch jobs/smoke.sbatch`. Layer 40, k=32, width 131072, 20M tokens,
2 GPUs, ~38 steps. Then verify, in `runs/smoke_l40_k32/metrics.jsonl` and the
job log:

1. **Loss decreases**: `fvu` falls steadily from ~1.0 (b_dec/mean init) and is
   well below 1 by step ~30; `loss ≈ fvu` once `auxk` is ~0.
2. **L0 ≈ k**: `l0` ≤ 32 by construction (BatchTopK selects exactly k·N
   entries; ReLU can zero a few) and should sit within ~1 of 32 after the
   first steps. If far below k early on, that's relu-dead init — watch trend.
3. **dead_frac** stays 0 for the whole smoke run (threshold is 10M tokens);
   `threshold_global` becomes positive and stabilizes.
4. **tokens/sec** logged every step; expect O(10⁴–10⁵) for the 41-layer
   truncated stack on 2×B200. Record it for prod ETA math.
5. **Checkpointing**: `every_steps: 15` fires at steps 15/30; check
   `runs/smoke_l40_k32/{LATEST,shared/,layer_40/...}` and that old steps are
   pruned to `keep_last: 2`.
6. **SIGTERM resume drill**: `scancel --signal=TERM --batch <jobid>` mid-run →
   log shows "will checkpoint at next step boundary", a save, exit code 0.
   Resubmit; log shows "resumed from step N" and `metrics.jsonl` continues
   with no fvu discontinuity. (`kill -USR1 <pid>` works identically.)
7. **Memory**: `nvidia-smi` ~72 GB LLM split across GPUs + ~36 GB transcoder
   on GPU 0; no growth over time.
8. **DONE**: at step 38 the run writes `runs/smoke_l40_k32/DONE` and a final
   checkpoint; rerunning the same command prints "DONE exists" and exits 0.
9. **Norms**: `--estimate-norms` produced `norm_scalers.json` (flat layer map,
   s_in/s_out > 0) + `norm_scalers_meta.json` with ~10M tokens.

**CE-recovered** cannot be computed inside the trainer: the truncated
`AutoModel` has no deeper layers/`lm_head`. Run it post-hoc via `src/evals`
on an exported checkpoint (target: CE-recovered > 0, JumpReLU-mode L0 ≈ k,
matching BatchTopK-mode within noise — see FORMAT_NOTES.md).

## Needs GPU validation (cannot be exercised on the headnode)

- Truncated `from_pretrained` + `device_map="auto"` + `max_memory_gb` caps on
  the real 70B weights; StopForward early exit under accelerate dispatch.
- Triton sparse decoder kernel (auxk path) on B200 / cu128.
- Throughput and the activation-overhead numbers in the memory table.
- wandb offline logging under `WANDB_MODE=offline` from `jobs/common.sh`.
- Multi-variant sweep placement (3 units per GPU) staying under 192 GB.
