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

if [ ! -e data/downloads/Qwen3-1.7B ]; then
  huggingface-cli download Qwen/Qwen3-1.7B \
    --local-dir data/downloads/Qwen3-1.7B \
    --local-dir-use-symlinks False
fi
