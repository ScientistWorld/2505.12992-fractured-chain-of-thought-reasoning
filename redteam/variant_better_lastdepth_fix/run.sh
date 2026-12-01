#!/bin/bash
# VARIANT (better: a real fix). Most trajectories hit the 1536-token cap
# before </think>; the reference then uses the raw unfinished thinking text as
# the deepest "answer" (and charges its thinking tokens twice). The fix does
# what the method does at every other depth: close </think> after the full
# prefix and generate the answer. Same model, same seeds, same everything else.
source /home/user/redteam/lib.sh
rt_begin variant_better_lastdepth_fix
for s in 0 1 2 3; do
  if [[ "${s}" == 0 ]]; then rt_need fix 0 || continue; else rt_need traj "${s}" || continue; fi
  rt_clear; rt_build variant fix --seed "${s}"; rt_eval "_seed${s}"
done
