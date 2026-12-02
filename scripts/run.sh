#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
bash scripts/evaluate.sh outputs/fractured/results.json scaled_math500_passk_cost
bash scripts/evaluate.sh outputs/fractured/aime25_results.json scaled_aime25_passk_cost
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python - <<'PY'
import json
import sys
from pathlib import Path

from validate import validate_reference, validate_scores

reference = json.loads(Path("scoring/reference.json").read_text())
errors = validate_reference(reference)
for score_path in (Path("scoring/scores.json"), Path("scoring/scores_train.json"), Path("scoring/scores_test.json")):
    if not score_path.exists():
        errors.append(f"{score_path}: missing")
        continue
    errors.extend(f"{score_path}: {err}" for err in validate_scores(json.loads(score_path.read_text()), reference))

if errors:
    print("Validation errors:")
    for err in errors:
        print(f"  - {err}")
    sys.exit(1)
PY
