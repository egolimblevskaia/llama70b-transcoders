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

## Results (all 80 layers, 5M held-out tokens)

![Per-layer evaluation](plots/transcoder_eval.png)

Per-depth-band averages, JumpReLU export mode (the form circuit-tracer loads). Two dead-feature
definitions from the literature: **Dead** = never fired on the 5M-token eval set (following
[Gao et al. 2024](https://arxiv.org/abs/2406.04093)); **Rare** = firing frequency < 1e-6
("ultra-low frequency", following
[Bricken et al. 2023](https://transformer-circuits.pub/2023/monosemantic-features)) — note that
at 5M tokens this means <5 firings, so it is the noisier of the two. CE-recovery is only averaged
over layers where zero-ablating the MLP shifts loss by >0.05 nats — elsewhere the metric's
denominator is noise (count in parentheses):

| Layers | FVU (JumpReLU) | FVU (BatchTopK) | L0 | Dead % | Rare % (<1e-6) | CE-recovery (well-cond. layers) |
|---|---|---|---|---|---|---|
| 0–15  | 0.350 | 0.291 | 29.0 | 13.0 | 29.9 | 0.94 (6/16) |
| 16–31 | 0.508 | 0.496 | 30.2 | 1.2  | 15.1 | 0.77 (4/16) |
| 32–47 | 0.560 | 0.557 | 29.3 | 1.2  | 20.4 | 0.85 (1/16) |
| 48–63 | 0.624 | 0.621 | 28.3 | 4.3  | 42.1 | — (0/16) |
| 64–79 | 0.490 | 0.488 | 30.7 | 17.2 | 67.5 | 0.50 (3/16) |
| **all** | **0.506** | **0.491** | **29.5** | **7.4** | **35.0** | **0.79 (14/80)** |

FVU follows the expected depth profile (best at the extremes, ~0.6 mid-stack at k=32); L0 stays at
the trained k after JumpReLU export; CE-recovery is high where the MLP matters (0.99 / 1.00 / 0.96
at layers 0 / 3 / 7). Automated interpretability
([Delphi](https://github.com/EleutherAI/delphi) explain–detect–fuzz, GPT-5-mini) on random feature
subsets of 11 layers spanning the depth (0, 6, 10, 20, 30, 40, 50, 60, 70, 74, 79; 214 features
scored) gives a mean balanced accuracy of **0.67 (detection)** and **0.79 (fuzzing)** vs 0.5
chance, with coherent labels for the large majority of inspected features.

**Compute:** ≈3.3k B200 GPU-hours for production training (12 groups × ~139 h × 2 GPUs),
≈2.6×10²¹ FLOPs estimated analytically (~1.6×10²¹ activation harvesting + ~1.0×10²¹ transcoder
training); sweep + evals + export add ≈15%.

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
