#!/bin/bash
# VARIANT (weaker than the fixed method: key idea removed). Only the final
# depth, answered from the full thinking prefix (H=1). Compare with
# variant_better_lastdepth_fix, which adds the 3 intermediate depths.
source /home/user/redteam/lib.sh
rt_begin variant_weaker_no_depth_fix
for s in 0 1 2 3; do
  if [[ "${s}" == 0 ]]; then rt_need fix 0 || continue; else rt_need traj "${s}" || continue; fi
  rt_clear; rt_build variant no_depth_fix --seed "${s}"; rt_eval "_seed${s}"
done
