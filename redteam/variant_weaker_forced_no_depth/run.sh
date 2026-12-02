#!/bin/bash
# VARIANT (weaker than variant_better_forced_answer: key idea removed). Only
# the deepest forced answer (full prefix) is kept, H=1.
source /home/user/redteam/lib.sh
rt_begin variant_weaker_forced_no_depth
for s in 0 1 2 3; do
  rt_need forced "${s}" || continue
  rt_clear; rt_build variant forced_no_depth --seed "${s}"; rt_eval "_seed${s}"
done
