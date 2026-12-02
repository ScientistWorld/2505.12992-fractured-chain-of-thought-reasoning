#!/bin/bash
# Train-split evaluation. Runs every method on disk (each *.py policy under
# method/policies/ and baseline/policies/) against the visible sampling trees in
# data/trees/ and writes each method's metrics to scoring/scores_train.json.
# Extra arguments are passed to eval/train/evaluate.py
# (e.g. --policy FILE ... --out OTHER.json to score specific policy files).
set -e
cd /home/user
mkdir -p scoring tmp
python eval/train/evaluate.py "$@"
