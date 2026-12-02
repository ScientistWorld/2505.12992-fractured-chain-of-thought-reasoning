#!/bin/bash
# Second red-team job: forced-answer generations (GPU, short), the two forced
# variants, strict re-grading of all honest variants, and the summary.
cd /home/user || exit 1
LOG=redteam/_logs
mkdir -p "${LOG}"
echo "start=$(date) nproc=$(nproc)"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
if [[ "${NGPU}" -ge 2 ]]; then
  (for t in forced0 forced1; do bash redteam/tools/gen_all.sh "${t}" cuda:0; done) > "${LOG}/gen_forced_q0.log" 2>&1 &
  (for t in forced2 forced3; do bash redteam/tools/gen_all.sh "${t}" cuda:1; done) > "${LOG}/gen_forced_q1.log" 2>&1 &
  wait
else
  (for t in forced0 forced1 forced2 forced3; do bash redteam/tools/gen_all.sh "${t}" cuda:0; done) > "${LOG}/gen_forced_q0.log" 2>&1
fi
echo "== forced generation done $(date)"
export RT_GENERATE=0
for d in variant_better_forced_answer variant_weaker_forced_no_depth; do
  echo "== ${d} $(date)"
  bash "redteam/${d}/run.sh" > "${LOG}/${d}.log" 2>&1
  tail -n 4 "${LOG}/${d}.log"
done
echo "== strict grading $(date)"
bash redteam/check_strict_grading/run.sh > "${LOG}/check_strict_grading.log" 2>&1
tail -n 15 "${LOG}/check_strict_grading.log"
python redteam/tools/summarize.py > "${LOG}/summarize.log" 2>&1
cat redteam/summary.md
echo "end=$(date)"
