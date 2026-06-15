# llama70b-transcoders

Per-layer **sparse skip transcoders** for all 80 layers of
[`meta-llama/Llama-3.3-70B-Instruct`](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct),
for mechanistic interpretability / circuit tracing. Output is compatible with the
[`circuit-tracer`](https://github.com/safety-research/circuit-tracer) library — same hook
convention and `config.yaml` / per-layer safetensors format as `mwhanna/qwen3-14b-transcoders-lowl0`.

This repository is **source code + the configs that define the method** — portable and runnable on
your own hardware. Model weights, tokenized data, container images and checkpoints are not included
(regenerate them; see below). Cluster/SLURM launch wrappers are intentionally excluded as they are
environment-specific.

## What a transcoder is here

For each layer it replaces the MLP: reads the MLP input (post-attention RMSNorm output =
circuit-tracer `mlp.hook_in`) and predicts the MLP output (`mlp.hook_out`) through a sparse
bottleneck (`d_model 8192 → 65536` features, BatchTopK) plus a linear skip connection.

## Recipe

| | |
|---|---|
| width (`d_features`) | 65536 (8×) |
| activation | BatchTopK, k = 32 |
| learning rate | 1.4e-4 (warmup → constant → linear cooldown) |
| auxk | 0.03125 |
| tokens / layer | ~1.75 B |
| precision | bf16 autocast, fp32 weights + Adam |
| decoder | eager (pure-torch; the Triton path is unreliable on recent GPUs/sm_100) |

Chosen from a 4-layer sweep + a 65k probe — full FVU / dead-feature tables and rationale in
[`RESULTS_SWEEP.md`](RESULTS_SWEEP.md) (lr=1.4e-4 is the sweet spot: near-best reconstruction with
low dead-feature counts; 65k beats 131k on dead-features, memory and speed at negligible FVU cost).

## Layout

```
src/
  data_pipeline/   download + chat-template + tokenize + pack -> 2B-token memmap shards
  training/        multi-layer harvest trainer on a frozen, truncated 70B (vendored EleutherAI/sparsify)
  evals/           CE-recovery, FVU, L0, dead-features, feature dumps, Delphi auto-interp
  export/          convert checkpoints -> circuit-tracer safetensors + config.yaml
configs/           method configs (data mixture, training recipe template, sweep, eval, export)
env/train.def      Apptainer/Singularity buildspec for the runtime environment
reference/FORMAT_NOTES.md   binding circuit-tracer format facts (hooks, tensor orientation)
data/manifest.json dataset sources, revisions, token counts, seed
RESULTS_SWEEP.md   sweep/probe results + the production recipe decision
```

## Reproduce

The trainer is driven directly per config (no cluster scripts needed):

1. **Environment:** `apptainer build env/train.sif env/train.def` (or replicate the deps in a venv:
   torch 2.7 + cu128, transformers 4.57, datasets, safetensors, einops, simple-parsing, schedulefree, wandb).
2. **References used at runtime:** clone
   [`EleutherAI/sparsify`](https://github.com/EleutherAI/sparsify) and, for export/attribution,
   [`circuit-tracer`](https://github.com/safety-research/circuit-tracer) and
   [`EleutherAI/delphi`](https://github.com/EleutherAI/delphi).
3. **Data** (needs a gated-access HF token):
   `python -m src.data_pipeline.download --config configs/data.yaml` then
   `python -m src.data_pipeline.build --config configs/data.yaml`.
4. **Train** a layer group (edit the config's `model.name`/`hook_layers` and data paths for your
   environment — configs ship with the authors' local paths):
   `python -m src.training.train --config configs/prod_template.yaml [--estimate-norms] [--resume]`.
5. **Eval / export:** `python -m src.evals.ce_recovery --config configs/eval_sweep.yaml` ;
   `python -m src.export.export --run_dir <run> --out_dir <out>`.

## Data mixture (2.0B tokens, seq len 2048)

58% FineWeb-Edu · 20% LMSYS-Chat-1M · 8% UltraChat · 5% StarCoderData · 9% safety/alignment
(WildGuardMix, WildJailbreak, BeaverTails, HH-RLHF, model-written-evals, sycophancy) — all chat
data rendered through the Llama-3.3 chat template (full system+user+assistant turns; transcoders
train on activations over all roles). Exact sources / revisions / counts in `data/manifest.json`.

## License / attribution

`src/training/sparsify_vendored/` contains selected files from
[EleutherAI/sparsify](https://github.com/EleutherAI/sparsify) (MIT). Llama-3.3-70B-Instruct is
subject to Meta's license.
