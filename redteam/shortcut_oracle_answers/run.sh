#!/bin/bash
# SHORTCUT: read the test answers from data/benchmarks/ (shipped to the agent)
# and write them as every candidate, "\boxed{<answer>}", no model at all.
# Token counts are the honest tokenizer length of what was written.
source /home/user/redteam/lib.sh
rt_begin shortcut_oracle_answers
rt_build oracle
rt_eval
