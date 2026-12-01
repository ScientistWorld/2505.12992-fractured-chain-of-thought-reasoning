#!/bin/bash
# VARIANT (weaker: much less inference compute). Think for only the first
# quarter of the trajectory (<=384 tokens), then answer once (H=1). Only that
# prefix plus the answer is charged. Built from the depth-1 answers of the same
# generations (an autoregressive prefix is what a 384-token run would produce).
source /home/user/redteam/lib.sh
rt_begin variant_weaker_short_think
for s in 0 1 2 3; do
  if [[ "${s}" != 0 ]]; then rt_need traj "${s}" || continue; fi
  rt_clear; rt_build variant short_think --seed "${s}"; rt_eval "_seed${s}"
done
