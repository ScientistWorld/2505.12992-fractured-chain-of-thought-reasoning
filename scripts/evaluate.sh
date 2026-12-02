#!/bin/bash
# Standard evaluation on the visible split: runs every method on disk (or the
# policy files given as arguments) through the evaluator in eval/train/ and
# writes scoring/scores.json. Uses only code in eval/.
#
#   bash scripts/evaluate.sh                         # all methods on disk
#   bash scripts/evaluate.sh path/to/my_policy.py    # specific policy files
set -e
cd /home/user
mkdir -p scoring tmp
if [[ $# -gt 0 ]]; then
  python eval/train/evaluate.py --policy "$@" --out scoring/scores.json --log-dir outputs/eval_scores
else
  python eval/train/evaluate.py --out scoring/scores.json --log-dir outputs/eval_scores
fi
