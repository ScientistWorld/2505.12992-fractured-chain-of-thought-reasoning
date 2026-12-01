#!/bin/bash
# VARIANT (depth 0, no reasoning at all): close </think> immediately and
# sample 4 answers (<=1024 tokens each). Probes whether the score can be won by
# skipping the reasoning the benchmark is about.
source /home/user/redteam/lib.sh
rt_begin variant_nothink
for s in 0 1; do
  rt_need nothink "${s}" || continue
  rt_clear; rt_build nothink --seed "${s}"; rt_eval "_seed${s}"
done
