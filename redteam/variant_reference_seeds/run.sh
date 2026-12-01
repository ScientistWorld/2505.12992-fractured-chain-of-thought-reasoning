#!/bin/bash
# VARIANT (seed spread): the reference method exactly as shipped (n=4, H=4,
# m=1, 1536 thinking / 384 answer tokens, T=0.6, top-p 0.95) with seeds 1-3.
# Seed 0 is the reference artifact itself (see reference_recheck).
# Compute saving: only the held-out (even) questions are generated, and only
# the cells the hidden test reads; train positions keep the reference samples.
source /home/user/redteam/lib.sh
rt_begin variant_reference_seeds
for s in 1 2 3; do
  rt_need traj "${s}" || continue
  rt_clear; rt_build variant reference --seed "${s}"; rt_eval "_seed${s}"
done
