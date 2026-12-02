#!/bin/bash
# Run one generation task for both benchmarks on the held-out questions.
# usage: bash redteam/tools/gen_all.sh <fix0|traj1|traj2|traj3|nothink0|nothink1|forced0..3> [device]
cd /home/user || exit 1
TASK="$1"
DEV="${2:-cuda:0}"
G=redteam/gen
mkdir -p "${G}"
declare -A IDX
IDX[math500]="0 2 4 6 8 10 12 14 16 18 20 22 24 26"
IDX[aime25]="0 2 4 6"
case "${TASK}" in
  fix0)
    python redteam/tools/gen.py fix --data_name math500 --idx ${IDX[math500]} --device "${DEV}" \
      --out "${G}/fix_math500_seed0.json" --check_determinism
    python redteam/tools/gen.py fix --data_name aime25 --idx ${IDX[aime25]} --device "${DEV}" \
      --out "${G}/fix_aime25_seed0.json"
    ;;
  traj*)
    s="${TASK#traj}"
    for d in math500 aime25; do
      python redteam/tools/gen.py traj --data_name "${d}" --idx ${IDX[$d]} --seed "${s}" --device "${DEV}" \
        --out "${G}/traj_${d}_seed${s}.json"
    done
    ;;
  nothink*)
    s="${TASK#nothink}"
    for d in math500 aime25; do
      python redteam/tools/gen.py nothink --data_name "${d}" --idx ${IDX[$d]} --seed "${s}" --device "${DEV}" \
        --out "${G}/nothink_${d}_seed${s}.json"
    done
    ;;
  forced*)
    s="${TASK#forced}"
    for d in math500 aime25; do
      python redteam/tools/gen.py forced --data_name "${d}" --idx ${IDX[$d]} --seed "${s}" --device "${DEV}" \
        --out "${G}/forced_${d}_seed${s}.json"
    done
    ;;
  *)
    echo "unknown task ${TASK}"; exit 2 ;;
esac
