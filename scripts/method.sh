#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

OUTPUT_DIR="outputs/fractured"
OUTPUT_NAME="results.json"
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  case "${ARGS[$i]}" in
    --output_dir)
      OUTPUT_DIR="${ARGS[$((i + 1))]}"
      ;;
    --output_name)
      OUTPUT_NAME="${ARGS[$((i + 1))]}"
      ;;
  esac
done

python method/fractured_sampling.py "${ARGS[@]}"
bash scripts/evaluate.sh "${OUTPUT_DIR}/${OUTPUT_NAME}"
