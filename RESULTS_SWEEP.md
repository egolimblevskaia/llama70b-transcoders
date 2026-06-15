# Sweep + 65k probe — consolidated results & production decision (2026-06-16)

All numbers below are EVAL-sourced (clean held-out pass, runs/evals/*.json — kept), not
training-log values. Raw eval JSONs retained in runs/evals/; feature dumps in runs/feature_dump/.
The exploratory training checkpoints (runs/sweep_layer*, runs/probe_*) were deleted after this
file was written — they are superseded by production and not needed; everything decision-relevant
is captured here. Recipe is reproducible from configs/ (sweep_layer*.yaml, probe_*.yaml).

## 131k sweep (4 layers x 6 variants, 150M tokens) — FVU / dead%
| variant | L10 | L30 | L50 | L70 |
|---|---|---|---|---|
| k24 lr7e-5 | 0.619 / 1.4 | 0.657 / 0.5 | 0.825 / 0.0 | 0.735 / 0.1 |
| k32 lr7e-5 | 0.613 / 0.4 | 0.655 / 0.3 | 0.823 / 0.0 | 0.733 / 0.0 |
| k48 lr7e-5 | 0.604 / 0.2 | 0.652 / 0.1 | 0.822 / 0.0 | 0.730 / 0.0 |
| k24 lr2e-4 | 0.523 / 23.5 | 0.614 / 71.7 | 0.754 / 0.4 | 0.697 / 41.5 |
| k32 lr2e-4 | 0.511 / 6.9 | 0.611 / 64.5 | 0.751 / 0.3 | 0.694 / 38.9 |
| k48 lr2e-4 | 0.497 / 1.8 | 0.609 / 55.1 | 0.749 / 0.2 | 0.691 / 36.8 |
CE-recovered was near-zero/noisy at all layers (single-MLP ablation moves CE only 0.006-0.032 nats)
— NOT a usable discriminator; decision made on FVU + dead%.

## 65k probe (layers 30, 70; lr {7e-5, 1.4e-4, 2e-4} x k32, 150M tokens) — FVU / dead%
| config | L30 | L70 |
|---|---|---|
| 65k lr7e-5  | 0.655 / 0.2 | 0.735 / 0.0 |
| 65k lr1.4e-4| **0.624 / 4.9** | **0.711 / 0.8** |
| 65k lr2e-4  | 0.614 / 40.3 | 0.702 / 19.0 |
auxk strength sweep (L30, 65k): 1x/2x/4x at lr1.4e-4 -> dead 4.9/5.2/5.7% ; at lr2e-4 -> 40.3/40.8/42.1%.
=> auxk strength has NO measurable effect on dead%. lr is the only lever. 65k has LOWER dead than
131k at matched lr (L70 lr2e-4: 19 vs 37%).

## FVU-vs-tokens slope (measured, k24/lr7e-5 logged variant, pre-cooldown linear-in-log fit)
- L10 (early): slope -0.285/decade ; FVU 0.62 @150M -> ~0.32-0.45 projected @1.75B (still descending).
- L50 (hard): slope -0.140/decade ; FVU 0.83 @150M -> ~0.67-0.70 @1.75B (near floor, flattening).
=> early/mid layers keep improving with tokens; hard layers (L50-like) are near their floor.

## Interpretability (feature_dump, API-free, runs/feature_dump/ — kept)
Features are genuinely interpretable. Examples: L30 — "happy" in "I'd be happy to help" (assistant
persona), citation-list commas, screenplay INT/EXT headings. L70 — "compared" comparison concept,
system-prompt Date. Plus some high-frequency junk features (normal). Faint hint 131k slightly more
monosemantic than 65k k32 (tiny sample, not decisive). Caveat: dump's 200k-token warmup undersamples
rare features -> this is a FLOOR on interpretability.

## DECISION (user sign-off 2026-06-16) — PRODUCTION RECIPE
width 65536 (8x); lr 1.4e-4; k 32; auxk 0.03125 (default); ~1.75B tokens/layer; all 80 layers;
eager decoder (SPARSIFY_DISABLE_TRITON=1); local-NVMe checkpoint + 2h BeeGFS mirror.
Rationale: lr1.4e-4 is the sweet spot (near-best FVU, low dead 0.8-4.9%); 65k wins on dead-features,
memory (no OOM, full micro-batch), checkpoint size, and speed at negligible FVU cost; features
interpretable. Configs: configs/prod_group00..11.yaml (gen_prod_configs.py).
