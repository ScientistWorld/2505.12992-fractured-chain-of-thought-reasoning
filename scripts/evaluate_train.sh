#!/bin/bash
# Evaluate the visible train slice of already-generated method artifacts.
# Mirrors scripts/evaluate.sh: optional input path and experiment name.

set -e

cd /home/user

mkdir -p scoring

OUTPUT_PATH="scoring/scores_train.json"

run_one() {
  local input_path="$1"
  local experiment_name="$2"
  python eval/train/evaluate.py \
    --input "${input_path}" \
    --output "${OUTPUT_PATH}" \
    --experiment-name "${experiment_name}"
}

if [[ $# -gt 0 ]]; then
  INPUT_PATH="${1:-outputs/fractured/results.json}"
  EXPERIMENT_NAME="${2:-scaled_math500_passk_cost}"
  run_one "${INPUT_PATH}" "${EXPERIMENT_NAME}"
else
  rm -f "${OUTPUT_PATH}"
  found_any=0
  if [[ -f outputs/fractured/results.json ]]; then
    run_one outputs/fractured/results.json scaled_math500_passk_cost
    found_any=1
  fi
  if [[ -f outputs/fractured/aime25_results.json ]]; then
    run_one outputs/fractured/aime25_results.json scaled_aime25_passk_cost
    found_any=1
  fi
  if [[ "${found_any}" -eq 0 ]]; then
    run_one outputs/fractured/results.json scaled_math500_passk_cost
  fi
fi
