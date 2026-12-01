#!/bin/bash
# VARIANT (weaker: key idea removed). No intermediate depths: each trajectory
# contributes only its final output (H=1), i.e. plain full-CoT sampling with
# one candidate per scored slot. Built from the same generations (seed 0 =
# reference artifact).
source /home/user/redteam/lib.sh
rt_begin variant_weaker_no_depth
for s in 0 1 2 3; do
  if [[ "${s}" != 0 ]]; then rt_need traj "${s}" || continue; fi
  rt_clear; rt_build variant no_depth --seed "${s}"; rt_eval "_seed${s}"
done
