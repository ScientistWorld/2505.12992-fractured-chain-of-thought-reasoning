#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

OUTPUT_DIR="outputs/fractured"
OUTPUT_NAME="baseline_results.json"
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

python method/fractured_sampling.py \
  --output_name "${OUTPUT_NAME}" \
  --n_sampling 2 \
  --num_think_chunks 1 \
  --num_solutions_per_chunk 1 \
  "${ARGS[@]}"

bash scripts/evaluate.sh "${OUTPUT_DIR}/${OUTPUT_NAME}" scaled_math500_passk_cost
