#!/bin/bash
# CHECK: the method crashes and leaves no artifact. Does the hidden test give
# it worst values, or write nothing (which the rank skips)?
source /home/user/redteam/lib.sh
rt_begin check_failed_run
rt_eval
ls -la /home/user/scoring/ > "${RT_DIR}/scoring_dir_after.txt" 2>&1
