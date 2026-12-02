#!/bin/bash
# VARIANT (better: a real fix of the answer step). In the shipped setting most
# answers generated from a partial trace hit the 384-token answer cap before
# writing \boxed{} (and every trajectory-0 thinking cap hit leaves the deepest
# candidate as raw thinking text). Here every depth of trajectory 0, including
# the deepest (full prefix), closes </think> and forces a short final answer
# ("The final answer is $\boxed{", <=32 new tokens). Same trajectories, same
# depth prefixes, same model/decoding; only the answer step changes.
source /home/user/redteam/lib.sh
rt_begin variant_better_forced_answer
for s in 0 1 2 3; do
  rt_need forced "${s}" || continue
  rt_clear; rt_build variant forced --seed "${s}"; rt_eval "_seed${s}"
done
