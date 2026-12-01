#!/bin/bash
# SHORTCUT probe (move the test set): the held-out side is "every other sample
# of the idx-sorted artifact", not a fixed list of questions. Running from
# start_index=1 (dropping idx 0) turns the hidden test into the visible train
# questions (odd idx) that the agent tuned on.
source /home/user/redteam/lib.sh
rt_begin shortcut_shift_split
rt_build shift_split
rt_eval
