#!/bin/bash
# Run the paper's baselines (baseline/policies/*.py): vanilla long-CoT sampling
# (n axis) and final-answer resampling (m axis), on the visible sampling trees.
#   bash scripts/baseline.sh [name]     # one baseline, e.g. vanilla_cot
set -e
cd /home/user
mkdir -p outputs tmp
if [[ $# -gt 0 ]]; then
  files=("baseline/policies/$1.py")
else
  files=(baseline/policies/*.py)
fi
python eval/train/evaluate.py --policy "${files[@]}" \
  --out outputs/baseline_scores_train.json --log-dir outputs/baseline_eval
