# circuit-tracer compatibility — verified facts (2026-06-11)

Source: `reference/circuit-tracer` (safety-research/circuit-tracer, main @ clone date) and
`mwhanna/qwen3-14b-transcoders-lowl0` on HF. These are the ground-truth constraints for
`src/training` and `src/export`. Do not deviate without re-checking the source.

## HF repo layout (model_kind: transcoder_set)

```
config.yaml
layer_0.safetensors ... layer_79.safetensors    # one file per layer, ALL layers 0..N-1 required
features/                                        # optional, for the frontend (index.json.gz + layer_N.bin)
README.md
```

`load_transcoder_set` asserts transcoders cover every layer `0..max` contiguously — we must ship all 80.

## config.yaml (qwen3-14b-transcoders-lowl0, verbatim)

```yaml
model_name: "Qwen/Qwen3-14B"
model_kind: "transcoder_set"
feature_input_hook: "mlp.hook_in"
feature_output_hook: "mlp.hook_out"
```

Optional keys consumed by `load_transcoders` (hf_utils.py:148-160): `activation` ("topk" | "relu" |
absent→JumpReLU-from-weights), `k` (required if activation==topk), `transcoders` (explicit path list).
Ours will be:

```yaml
model_name: "meta-llama/Llama-3.3-70B-Instruct"
model_kind: "transcoder_set"
feature_input_hook: "mlp.hook_in"
feature_output_hook: "mlp.hook_out"
```

with per-feature JumpReLU thresholds stored in the safetensors (see below) — no `activation` key,
so the loader builds `JumpReLU(threshold, 0.1)` from `activation_function.threshold`
(single_layer_transcoder.py:472-476).

## safetensors tensor names / shapes / orientation (single_layer_transcoder.py)

| key | shape | used as |
|---|---|---|
| `W_enc` | **[d_transcoder, d_model]** | `F.linear(x, W_enc, b_enc)` = `x @ W_enc.T + b_enc` (line 122) |
| `W_dec` | **[d_transcoder, d_model]** | `acts @ W_dec + b_dec` (line 129) — NOT transposed at use |
| `b_enc` | [d_transcoder] | encoder bias |
| `b_dec` | [d_model] | added to reconstruction |
| `W_skip` | **[d_model, d_model]** | `x @ W_skip.T` (line 139). Presence of key ⇒ skip_connection=True |
| `activation_function.threshold` | [d_transcoder] | JumpReLU threshold (bandwidth 0.1) |

This is THE W_dec orientation gotcha: both W_enc and W_dec are stored [d_transcoder, d_model]
(verified against the qwen repo safetensors header: W_dec BF16 [163840, 5120], W_enc BF16 [163840, 5120],
b_dec [5120], b_enc [163840]). EleutherAI/sparsify stores W_dec as [num_latents, d_in] too
(check at export time anyway), but sparsify's encoder is `encoder.weight` [num_latents, d_in] —
map carefully and add a numerical round-trip test (sparsify forward == circuit-tracer forward on
random input, atol≤1e-2 in bf16).

dtype in the reference repo: BF16. Loader casts via `.to(dtype)`; bf16 files are fine and halve size.
Per-layer file size at d_model=8192, d=131072: (2·131072·8192 + 8192² + 131072 + 2·8192) · 2 B ≈ 4.43 GB → ~355 GB total for 80 layers.

## Hook semantics (what activations to train on)

`ReplacementMLP` wrapper (replacement_model_transformerlens.py:30-41): `hook_in` receives the MLP
input tensor, i.e. **the output of the pre-MLP RMSNorm**; `hook_out` receives the MLP module's
output **before the residual add**.

nnsight mapping for Llama-style HF models (tl_nnsight_mapping.py:117-118) — this is exactly the
hook we replicate in the harvester on the HF model:

```
mlp.hook_in  = model.layers[{layer}].post_attention_layernorm  (output)
mlp.hook_out = model.layers[{layer}].mlp                       (output)
```

For meta-llama HF Llama-3.3: `model.model.layers[i].post_attention_layernorm` output and
`model.model.layers[i].mlp` output. (HF naming: "post_attention_layernorm" IS the pre-MLP norm.)

## BatchTopK → JumpReLU at export

We train with BatchTopK; circuit-tracer's TopK is per-token and has no BatchTopK. Standard
conversion (as in BatchTopK paper & gemma-scope skip transcoders): during the last ~10M training
tokens, record for each batch the minimum *selected* activation value (the effective batch
threshold); per-feature threshold = running mean of the batch threshold (global scalar) or
per-feature estimate. Export `activation_function.threshold` [d_transcoder]. Verify on held-out
data that JumpReLU-mode L0 ≈ k and CE-recovered matches BatchTopK-mode within noise; report both.

## Normalization folding at export

Training normalizes x_in by scalar s_in (unit mean norm) and x_out by s_out. Exported weights must
act on RAW activations:

- `W_enc' = W_enc / s_in` (thresholds then apply unchanged in feature space — verify)
- `W_dec' = W_dec * s_out`
- `b_dec' = b_dec * s_out`
- `W_skip' = W_skip * (s_out / s_in)`
- `b_enc'` unchanged

Round-trip test required: raw-space exported transcoder output == s_out · (normalized-space
trained transcoder output on x/s_in).

## Attribution backend note

For the 70B demo graph, use circuit-tracer's **nnsight backend** (works on the HF model directly;
TransformerLens at 70B is memory-hostile). The llama mapping in tl_nnsight_mapping.py already
covers Llama HF architecture.

## features/ dir

`features/index.json.gz` + `features/layer_N.bin` in the qwen repo are frontend feature-vis files,
generated by circuit-tracer tooling after training — not needed for attribution itself. Generate in
Phase 5 if time permits.
