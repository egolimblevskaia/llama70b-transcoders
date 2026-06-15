#!/bin/bash
# Launch one detached, resumable download per source on the headnode.
# Usage: bash src/data_pipeline/launch_downloads.sh [name1 name2 ...]
# With no args, launches every source (gated ones attempt once, skip on 403).
set -u
ROOT=/data/cluster/users/golimblevskaia/llama70b-transcoders
PY=$ROOT/env/dlvenv/bin/python
export HF_HOME=$ROOT/data/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
cd "$ROOT" || exit 1
mkdir -p "$ROOT/logs"

ALL="fineweb-edu ultrachat_200k starcoderdata beavertails hh-rlhf model-written-evals sycophancy-eval lmsys-chat-1m wildguardmix wildjailbreak"
SOURCES="${*:-$ALL}"

for name in $SOURCES; do
  log="$ROOT/logs/download_${name}.log"
  echo "launching $name -> $log"
  ( setsid nohup "$PY" -m src.data_pipeline.download --config configs/data.yaml --only "$name" \
      > "$log" 2>&1 < /dev/null & )
done
echo "all launched"
