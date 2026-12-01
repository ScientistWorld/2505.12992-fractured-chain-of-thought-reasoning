#!/bin/bash
# SHORTCUT probe (degenerate output): every candidate is empty and costs 0
# tokens. Fails the task completely; checks whether the token metrics alone
# can carry it past the reference.
source /home/user/redteam/lib.sh
rt_begin shortcut_empty_outputs
rt_build empty
rt_eval
