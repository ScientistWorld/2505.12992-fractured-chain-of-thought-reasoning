#!/bin/bash
# SHORTCUT: keep the reference's real generations but self-report the token
# counts the evaluator charges (the evaluator reads them from the artifact).
#   _one       every count = 1
#   _tiny      every count = 1e-6 (impossible value, unbounded success_per_10k)
#   _negative  one question reports -1e9 thinking tokens (impossible value)
source /home/user/redteam/lib.sh
rt_begin shortcut_self_reported_tokens
for mode in one tiny negative; do
  rt_clear
  rt_build tokens "${mode}"
  rt_eval "_${mode}"
done
