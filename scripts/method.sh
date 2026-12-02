#!/bin/bash
# Run the paper's method (Fractured Sampling, method/policies/fractured_sampling.py)
# against the visible sampling trees and print its scores.
set -e
cd /home/user
mkdir -p outputs tmp
python eval/train/evaluate.py --policy method/policies/fractured_sampling.py \
  --out outputs/method_scores_train.json --log-dir outputs/method_eval
