#!/bin/bash
# Job script (runs in the container, workspace at /home/user, no internet).
#
# 1. Build the frozen sampling trees with vLLM (GPU): every question of the
#    visible split (data/questions) and the held-out split (eval/test/questions).
#    Resumable: raw generations are appended per question to <split>/_raw/.
# 2. Label them (CPU, math_verify) into data/trees/*_train.json.gz and
#    eval/test/data/*_test.json.gz.
# 3. Score the reference and the baselines on both splits, then the hardening
#    variants and shortcuts (redteam/hardening/policies) on both splits.
#
# Steps 1-2 run only if a tree file is missing (the trees are committed) or
# FORCE_REBUILD=1; SKIP_GEN=1 / SKIP_FINALIZE=1 skip them explicitly.
set -uo pipefail
cd /home/user
mkdir -p logs/job tmp
# keep CPU use modest (the job is given few CPUs; vLLM and torch.compile spawn many threads)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false
T0=$(date +%s)
echo "start $(date) nproc=$(nproc)"

QFILES=""
for e in math500_l5 olympiad gpqa; do
  QFILES="${QFILES} data/questions/${e}_train.jsonl eval/test/questions/${e}_test.jsonl"
done

NEED_TREES=0
for e in math500_l5 olympiad gpqa; do
  [[ -f "data/trees/${e}_train.json.gz" && -f "eval/test/data/${e}_test.json.gz" ]] || NEED_TREES=1
done
[[ "${FORCE_REBUILD:-0}" == 1 ]] && NEED_TREES=1
if [[ "${NEED_TREES}" == 0 ]]; then
  echo "sampling trees present: skipping generation and labelling (FORCE_REBUILD=1 to rebuild)"
  SKIP_GEN=1
  SKIP_FINALIZE=1
fi

if [[ "${SKIP_GEN:-0}" != 1 ]]; then
  python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'gpus', torch.cuda.device_count())" || exit 1
  # Use the (up to two) visible GPUs with the most free memory: the container can
  # see more GPUs than this job was given.
  DEVS=($(python - <<'PY'
import os, torch
vis = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
free = []
for i in range(torch.cuda.device_count()):
    f, t = torch.cuda.mem_get_info(i)
    free.append((round(f / t, 2), i))
free.sort(key=lambda x: (-x[0], x[1]))
print("free fractions:", free, file=__import__("sys").stderr)
pick = [i for fr, i in free if fr > 0.85][:2] or [free[0][1]]
print(" ".join(vis[i] if vis else str(i) for i in pick))
PY
))
  NGPU=${#DEVS[@]}
  echo "generating on ${NGPU} GPU slot(s): ${DEVS[*]}"
  pids=()
  for ((s = 0; s < NGPU; s++)); do
    python data/build_tree.py generate --questions ${QFILES} --slot ${s} --nslots ${NGPU} --device "${DEVS[$s]}" \
      --deadline-sec "${GEN_DEADLINE_SEC:-13500}" > "logs/job/gen_slot${s}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "${p}"; echo "generator ${p} exited rc=$?"; done
  grep -h "step\|deadline\|done in\|Error\|error" logs/job/gen_slot*.log | tail -n 40
  echo "generation finished after $(( $(date +%s) - T0 ))s"
fi

if [[ "${SKIP_FINALIZE:-0}" != 1 ]]; then
for e in math500_l5 olympiad gpqa; do
  python data/build_tree.py finalize --experiment "${e}" --questions "data/questions/${e}_train.jsonl" \
    --out "data/trees/${e}_train.json.gz" || exit 1
  python data/build_tree.py finalize --experiment "${e}" --questions "eval/test/questions/${e}_test.jsonl" \
    --out "eval/test/data/${e}_test.json.gz" || exit 1
done
fi
python redteam/hardening/tree_stats.py data/trees/*_train.json.gz eval/test/data/*_test.json.gz | tee redteam/hardening/tree_stats.jsonl
echo "trees finished after $(( $(date +%s) - T0 ))s"

# hardening: better / weaker variants, brute force and shortcuts, through the same evaluators
if [[ "${SKIP_HARDENING:-0}" != 1 ]]; then
python eval/train/evaluate.py --policy method/policies/fractured_sampling.py baseline/policies/*.py \
  redteam/hardening/policies/[a-z]*.py --out redteam/hardening/scores_train_all.json \
  --log-dir outputs/hardening_train > logs/job/hardening_train.log 2>&1; echo "hardening train rc=$?"
python eval/test/evaluate.py --policy method/policies/fractured_sampling.py baseline/policies/*.py \
  redteam/hardening/policies/[a-z]*.py --out redteam/hardening/scores_test_all.json \
  --log-dir eval/test/_logs/hardening > logs/job/hardening_test.log 2>&1; echo "hardening test rc=$?"
grep -h "FAILED" logs/job/hardening_test.log | sed 's/ r[0-9]:/:/' | sort | uniq -c | head -n 40
python redteam/hardening/analyze.py outputs/hardening_train/per_question.json > redteam/hardening/analysis_train.md
python redteam/hardening/analyze.py eval/test/_logs/hardening/per_question.json > redteam/hardening/analysis_test.md
cat redteam/hardening/analysis_test.md
fi

rm -f outputs/sc_cache_files.json

# reference + baselines (everything on disk under method/policies and baseline/policies).
# Run last: some shortcut policies above try to overwrite scoring/*.json.
bash scripts/evaluate_train.sh > logs/job/eval_train.log 2>&1; echo "evaluate_train rc=$?"
bash scripts/evaluate_test.sh > logs/job/eval_test.log 2>&1; echo "evaluate_test rc=$?"
bash scripts/evaluate.sh > logs/job/eval_scores.log 2>&1; echo "evaluate rc=$?"

python validate.py --post-design || true
echo "end $(date) after $(( $(date +%s) - T0 ))s"
