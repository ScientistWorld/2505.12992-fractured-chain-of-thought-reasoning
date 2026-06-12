#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/fractured_sampling.py "$@"
bash scripts/evaluate.sh outputs/fractured/results.json
