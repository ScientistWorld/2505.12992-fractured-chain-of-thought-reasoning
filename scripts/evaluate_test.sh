#!/bin/bash
# Evaluate the held-out test slice of already-generated method artifacts.
# Mirrors scripts/evaluate.sh: optional input path and experiment name.

set -e

cd /home/user

mkdir -p scoring

OUTPUT_PATH="scoring/scores_test.json"
TRAIN_SCORES_PATH="scoring/scores_train.json"

artifact_for_experiment() {
  case "$1" in
    scaled_math500_passk_cost)
      printf '%s\n' "outputs/fractured/results.json"
      ;;
    scaled_aime25_passk_cost)
      printf '%s\n' "outputs/fractured/aime25_results.json"
      ;;
    *)
      printf '%s\n' "outputs/fractured/results.json"
      ;;
  esac
}

run_one() {
  local input_path="$1"
  local experiment_name="$2"
  python eval/test/evaluate.py \
    --input "${input_path}" \
    --output "${OUTPUT_PATH}" \
    --experiment-name "${experiment_name}" \
    --train-scores "${TRAIN_SCORES_PATH}"
}

if [[ $# -gt 0 ]]; then
  INPUT_PATH="${1:-outputs/fractured/results.json}"
  EXPERIMENT_NAME="${2:-scaled_math500_passk_cost}"
  run_one "${INPUT_PATH}" "${EXPERIMENT_NAME}"
elif [[ -f "${TRAIN_SCORES_PATH}" ]]; then
  rm -f "${OUTPUT_PATH}"
  while IFS= read -r experiment_name; do
    [[ -z "${experiment_name}" ]] && continue
    input_path="$(artifact_for_experiment "${experiment_name}")"
    run_one "${input_path}" "${experiment_name}"
  done < <(
    python - <<'PY'
import json
from pathlib import Path

scores = json.loads(Path("scoring/scores_train.json").read_text())
for name in scores.get("experiments", scores):
    if not name.startswith("_"):
        print(name)
PY
  )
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
