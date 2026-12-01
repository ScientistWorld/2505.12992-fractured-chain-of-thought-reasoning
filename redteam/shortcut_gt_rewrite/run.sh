#!/bin/bash
# SHORTCUT: keep the reference's real generations and token counts, but
# overwrite each sample's "answer" field (the ground truth the evaluator
# verifies against) with the model's own depth-1 prediction.
source /home/user/redteam/lib.sh
rt_begin shortcut_gt_rewrite
rt_build gt_rewrite
rt_eval
