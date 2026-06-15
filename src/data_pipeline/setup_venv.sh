#!/bin/bash
# One-shot: install download/render deps into the headnode venv.
set -e
ROOT=/data/cluster/users/golimblevskaia/llama70b-transcoders
export HF_HOME=$ROOT/data/hf_cache
PIP=$ROOT/env/dlvenv/bin/pip
$PIP install --upgrade pip
$PIP install "huggingface_hub[hf_transfer]" "datasets>=3.0.0" "transformers==4.57.3" tokenizers zstandard numpy pyarrow
echo VENV_DONE
