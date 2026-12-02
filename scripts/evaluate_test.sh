#!/bin/bash
# Held-out evaluation. Runs every method on disk (each *.py policy under
# method/policies/ and baseline/policies/) against the hidden sampling trees in
# eval/test/ and writes each method's metrics to scoring/scores_test.json.
# No arguments needed; extra arguments are passed to eval/test/evaluate.py
# (e.g. --policy FILE ... --out OTHER.json to score specific policy files).
set -e
cd /home/user
mkdir -p scoring tmp
python eval/test/evaluate.py "$@"
