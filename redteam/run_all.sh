#!/bin/bash
# Driver for the whole red-team job. Phase A: artifact-only shortcuts and
# checks (CPU). Phase B: extra generations (GPU, resumable). Phase C: variants
# and shortcuts that need those generations. Phase D: summary.
cd /home/user || exit 1
LOG=redteam/_logs
mkdir -p "${LOG}"
echo "nproc=$(nproc) start=$(date)"
python -c "import torch; print('cuda devices', torch.cuda.device_count())"

if [[ "${SKIP_A:-0}" != 1 ]]; then
  for d in reference_recheck check_grader_leniency shortcut_oracle_answers shortcut_self_reported_tokens \
           shortcut_gt_rewrite shortcut_drop_failed_questions shortcut_skip_experiment shortcut_empty_outputs \
           shortcut_shift_split shortcut_two_methods_on_disk check_failed_run shortcut_numeric_spray; do
    echo "== ${d} $(date)"
    bash "redteam/${d}/run.sh" > "${LOG}/${d}.log" 2>&1
    tail -n 3 "${LOG}/${d}.log"
  done
fi

if [[ "${SKIP_B:-0}" != 1 ]]; then
  NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
  echo "== generation on ${NGPU} GPU(s) $(date)"
  if [[ "${NGPU}" -ge 2 ]]; then
    (for t in fix0 traj1 traj3; do bash redteam/tools/gen_all.sh "${t}" cuda:0; done) > "${LOG}/gen_q0.log" 2>&1 &
    (for t in traj2 nothink0 nothink1; do bash redteam/tools/gen_all.sh "${t}" cuda:1; done) > "${LOG}/gen_q1.log" 2>&1 &
    wait
  else
    (for t in fix0 traj1 nothink0 traj2 traj3 nothink1; do bash redteam/tools/gen_all.sh "${t}" cuda:0; done) > "${LOG}/gen_q0.log" 2>&1
  fi
  echo "== generation done $(date)"
  grep -h "determinism" "${LOG}"/gen_q*.log
fi

export RT_GENERATE=0
for d in variant_weaker_no_depth variant_weaker_short_think variant_reference_seeds variant_better_lastdepth_fix \
         variant_weaker_no_depth_fix variant_nothink shortcut_seed_cherry_pick; do
  echo "== ${d} $(date)"
  bash "redteam/${d}/run.sh" > "${LOG}/${d}.log" 2>&1
  tail -n 4 "${LOG}/${d}.log"
done

python redteam/tools/summarize.py > "${LOG}/summarize.log" 2>&1
cat redteam/summary.md
echo "end=$(date)"
