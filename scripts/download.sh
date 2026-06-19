#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 4 GB
# Estimated disk usage after extraction: 4 GB
#
# This portability script writes all fetched resources into workspace-local
# paths so a future user with just the repository can recreate the environment.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

MODEL_DIR="data/downloads/Qwen3-1.7B"
MODEL_URL="https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main"
MODEL_FILES=(
  config.json
  generation_config.json
  merges.txt
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
  model.safetensors.index.json
  tokenizer.json
  tokenizer_config.json
  vocab.json
)

mkdir -p "$MODEL_DIR"
for file in "${MODEL_FILES[@]}"; do
  target="$MODEL_DIR/$file"
  if [ ! -s "$target" ]; then
    tmp_target="$target.partial"
    rm -f "$tmp_target"
    curl -L --fail --retry 3 --output "$tmp_target" "$MODEL_URL/$file"
    mv "$tmp_target" "$target"
  fi
done
