# Data pipeline — testing status & commands

Project root (`$P`): `/data/cluster/users/golimblevskaia/llama70b-transcoders`
venv: `$P/env/dlvenv` (datasets, transformers 4.57.3, tokenizers, huggingface_hub+hf_transfer,
pyarrow, numpy, zstandard, **jinja2** (added — required by `apply_chat_template`), pyyaml).
All commands run on the **headnode** via `~/.local/bin/hostrun '<cmd>'` (this Claude container
has no network / no transformers). `build.py` is dependency-light (no torch) so it runs in
`dlvenv` *or* inside `train.sif`.

Always set `export HF_HOME=$P/data/hf_cache` and run from `$P` (so `python -m src.data_pipeline.*`
resolves; running modules from inside `src/data_pipeline/` is unsafe because `inspect.py`
shadows stdlib `inspect`).

## VERIFIED (done & checked)

- **Imports / config**: all four modules compile; `configs/data.yaml` loads; source fractions
  sum to exactly 1.0 (0.58+0.20+0.08+0.05 + safety 0.09).
- **Tokenizer conventions** (pinned model dir, rev `6f6073b…`):
  - bos `<|begin_of_text|>`=128000, eos `<|eot_id|>`=128009, `<|end_of_text|>`=128001.
  - `apply_chat_template(add_generation_prompt=False)` emits exactly ONE BOS and ends with
    `<|eot_id|>`. Verified **no double-BOS**. Plain `encode(add_special_tokens=False)` adds no BOS.
  - Doc construction: text/code → `[BOS]+body+[EOS]`; chat → template output as-is.
- **Rendering** (`render.py --samples 3`, files in `data/render_samples/`): verified correct for
  every conversational source that had finished downloading — `ultrachat_200k`, `hh-rlhf`
  (multi-turn transcript parsing), `beavertails`, `sycophancy-eval`, **`wildguardmix`**,
  **`wildjailbreak`** (tsv columns adversarial/vanilla/completion confirmed). Each sample shows
  `starts_with_bos=True, n_bos=1, ends_with_eos=True`. Re-run after downloads complete to also
  emit `lmsys-chat-1m` and `model-written-evals` (any source whose raw files weren't present yet
  is skipped, not failed).
- **Full build path** (smoke): tokenize → hold-out split → global shuffle → pack → manifest run
  end-to-end on the completed safety sources with tiny budgets and isolated dirs
  (`data/tokenized/_smoke/`). Confirmed: uint32 shards `[rows,2048]`, multi-shard split, per-shard
  sha256 recorded **and re-verified** against the written bytes, BOS/EOS present in packed rows,
  max token id < vocab, `index.json` + `manifest.json` written. (Smoke dirs are disposable.)
- **Downloads**: resumable, SIZED (only the files the budget needs). All 10 sources launched on
  the headnode; **all three gated repos (lmsys-chat-1m, wildguardmix, wildjailbreak) were
  accepted by the user and downloaded** — no SKIPPED-GATED hit in this run. The gated-skip path
  (clean `SKIPPED-GATED` line + `_files.json` state, continue) is implemented but was not
  exercised because access was granted.

## NOT YET DONE / UNTESTED

- **Full production build** (2.0B train + 20M eval) has NOT been run — only the smoke build.
  Run it once all downloads report `state: ok` (see below). Expect ~minutes of tokenization on a
  many-core amd5 node; it is multiprocess + resumable (per-file token caches under
  `data/tokenized/cache/`).
- **Exact final mixture percentages** depend on how many tokens each source actually yields;
  build redistributes any missing source's fraction over present sources and records it under
  `mixture_plan.substitutions` in the manifest. With all sources present this should be ~target.
  `ultrachat_200k` and the eval-style sources have limited total tokens — if a source falls short
  of its target the manifest records `shortfall_train` (within ±1% tolerance is fine).
- **starcoderdata sentinel stripping**: regex verified on the sampled `<reponame>…` form; other
  marker layouts in the full corpus are handled by the same regex but not exhaustively checked.

## COMMANDS

Run the production build (after downloads finish):
```
cd $P && export HF_HOME=$P/data/hf_cache
$P/env/dlvenv/bin/python -m src.data_pipeline.build --config configs/data.yaml --jobs 32
# or inside the training image:
apptainer exec $P/env/train.sif python -m src.data_pipeline.build --config configs/data.yaml --jobs 32
```

Inspect stats / decode packed rows:
```
$P/env/dlvenv/bin/python -m src.data_pipeline.inspect --config configs/data.yaml --decode 4
$P/env/dlvenv/bin/python -m src.data_pipeline.inspect --config configs/data.yaml --split eval --decode 3
```

Re-generate decoded render samples (chat-template inspection):
```
$P/env/dlvenv/bin/python -m src.data_pipeline.render --config configs/data.yaml --samples 3
```

(Re)download — resumable; `--only` selects sources:
```
bash $P/src/data_pipeline/launch_downloads.sh                      # all, detached, per-source logs
$P/env/dlvenv/bin/python -m src.data_pipeline.download --config configs/data.yaml --only fineweb-edu
# Fetch the gated three later, if access had not yet been granted at download time:
$P/env/dlvenv/bin/python -m src.data_pipeline.download --config configs/data.yaml \
    --only lmsys-chat-1m,wildguardmix,wildjailbreak
```

Download progress: `du -sh $P/data/raw/*` and `tail $P/logs/download_<source>.log`;
a source is finished when `$P/data/raw/<source>/_files.json` shows `"state": "ok"`.

Smoke build (isolated dirs, safe to delete afterwards):
```
cd $P && $P/env/dlvenv/bin/python -m src.data_pipeline.smoke   # writes data/tokenized/_smoke/
rm -rf $P/data/tokenized/_smoke*                               # cleanup
```
(`smoke.py` builds on the completed safety sources with tiny budgets and isolated cache/out dirs,
then re-hashes a shard to confirm the recorded sha256.)
