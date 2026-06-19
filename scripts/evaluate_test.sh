#!/bin/bash
# Evaluate the held-out test slice of already-generated method artifacts.
# Mirrors scripts/evaluate.sh: optional input path and experiment name.

set -e

cd /home/user

mkdir -p scoring

OUTPUT_PATH="scoring/scores_test.json"
TRAIN_SCORES_PATH="scoring/scores_train.json"

run_one() {
  local input_path="$1"
  local experiment_name="$2"
  python eval/test/evaluate.py \
    --input "${input_path}" \
    --output "${OUTPUT_PATH}" \
    --experiment-name "${experiment_name}" \
    --train-scores "${TRAIN_SCORES_PATH}"
}

discover_artifacts() {
  python - <<'PY'
import json
from pathlib import Path

experiment_by_data_name = {
    "math500": "scaled_math500_passk_cost",
    "aime25": "scaled_aime25_passk_cost",
}

for path in sorted(Path("outputs/fractured").glob("*.json")):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        continue
    samples = payload.get("samples", payload) if isinstance(payload, dict) else payload
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    data_name = metadata.get("data_name")
    if not data_name and isinstance(samples, list) and samples:
        data_name = samples[0].get("data_name")
    experiment_name = experiment_by_data_name.get(str(data_name))
    if experiment_name:
        print(f"{path}\t{experiment_name}")
PY
}

if [[ $# -gt 0 ]]; then
  INPUT_PATH="${1:-outputs/fractured/results.json}"
  EXPERIMENT_NAME="${2:-scaled_math500_passk_cost}"
  run_one "${INPUT_PATH}" "${EXPERIMENT_NAME}"
elif [[ -f "${TRAIN_SCORES_PATH}" ]]; then
  rm -f "${OUTPUT_PATH}"
  artifact_map="$(discover_artifacts)"
  while IFS= read -r experiment_name; do
    [[ -z "${experiment_name}" ]] && continue
    input_path="$(printf '%s\n' "${artifact_map}" | awk -F '\t' -v exp="${experiment_name}" '$2 == exp {print $1; exit}')"
    if [[ -z "${input_path}" ]]; then
      case "${experiment_name}" in
        scaled_math500_passk_cost) input_path="outputs/fractured/results.json" ;;
        scaled_aime25_passk_cost) input_path="outputs/fractured/aime25_results.json" ;;
        *) input_path="outputs/fractured/results.json" ;;
      esac
    fi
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
  while IFS=$'\t' read -r input_path experiment_name; do
    [[ -z "${input_path}" || -z "${experiment_name}" ]] && continue
    run_one "${input_path}" "${experiment_name}"
    found_any=1
  done < <(discover_artifacts)
  if [[ "${found_any}" -eq 0 ]]; then
    run_one outputs/fractured/results.json scaled_math500_passk_cost
  fi
fi
