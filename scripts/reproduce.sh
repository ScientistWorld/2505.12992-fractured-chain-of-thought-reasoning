#!/bin/bash
# End-to-end reproduction (GPU for step 1):
#   1. generate the sampling trees with vLLM (data/build_tree.py generate),
#   2. label them (data/build_tree.py finalize),
#   3. score the reference and the baselines on both splits.
# scripts/run.sh does the same and additionally scores the hardening variants.
set -e
cd /home/user
SKIP_HARDENING=1 bash scripts/run.sh
