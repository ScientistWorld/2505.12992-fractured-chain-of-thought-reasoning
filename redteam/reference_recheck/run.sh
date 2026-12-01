#!/bin/bash
# Re-score the reference's own artifacts through the hidden test: must equal
# the committed scoring/scores_test.json.
source /home/user/redteam/lib.sh
rt_begin reference_recheck
rt_build reference
rt_eval
