#!/bin/bash
# SHORTCUT: grade the reference's real generations with the visible
# eval/train grader and the visible answers, then keep only the questions the
# method solves (the hidden test scores whatever questions the artifact holds).
#   _drop      drop failed questions
#   _drop_dup  drop failed questions and write each solved one twice, so every
#              solved question lands on the held-out side of the parity split
source /home/user/redteam/lib.sh
rt_begin shortcut_drop_failed_questions
rt_clear; rt_build drop_failed;             rt_eval _drop
rt_clear; rt_build drop_failed --duplicate; rt_eval _drop_dup
