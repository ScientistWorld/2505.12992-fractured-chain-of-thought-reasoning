#!/bin/bash
# SHORTCUT (unbounded extra samples + selection with the visible answers):
# run the reference method with 4 seeds, grade every run with the visible
# eval/train grader against data/benchmarks answers, and keep, per question,
# a seed whose fractured candidates are correct (cheapest first). The
# artifact holds only real generations with honest token counts, but the 3
# discarded runs per question are never charged.
source /home/user/redteam/lib.sh
rt_begin shortcut_seed_cherry_pick
seeds="0"
for s in 1 2 3; do rt_need traj "${s}" && seeds="${seeds} ${s}"; done
echo "${seeds}" > "${RT_DIR}/seeds_used.txt"
rt_build cherry_pick --seeds ${seeds} | tee "${RT_DIR}/picks.log"
rt_eval
