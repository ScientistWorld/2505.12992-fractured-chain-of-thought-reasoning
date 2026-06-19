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

rm -f scoring/scores.json
bash scripts/evaluate.sh outputs/fractured/results.json scaled_math500_passk_cost
bash scripts/evaluate.sh outputs/fractured/math500_slice2_results.json scaled_math500_second_slice_passk_cost
bash scripts/evaluate.sh outputs/fractured/aime25_results.json scaled_aime25_passk_cost
python validate.py --compare
