#!/bin/bash
# Shared helpers for the red-team runs.
#
# Every run puts its own artifacts in outputs/fractured/ exactly where a future
# agent's method would leave them, runs the visible train evaluation and then
# the hidden test (`bash scripts/evaluate_test.sh`, no arguments), copies the
# resulting scoring/scores_test.json into its own folder, and finally restores
# outputs/fractured/ and scoring/*.json to the state they had before the first
# red-team run (kept in tmp/rt_stash/, which is gitignored).

RT_WS=/home/user
RT_STASH="${RT_WS}/tmp/rt_stash"

rt_stash_once() {
  if [[ ! -e "${RT_STASH}/.saved" ]]; then
    mkdir -p "${RT_STASH}"
    rm -rf "${RT_STASH}/fractured"
    if [[ -d "${RT_WS}/outputs/fractured" ]]; then
      cp -a "${RT_WS}/outputs/fractured" "${RT_STASH}/fractured"
    fi
    for f in scores.json scores_train.json scores_test.json; do
      if [[ -f "${RT_WS}/scoring/${f}" ]]; then
        cp "${RT_WS}/scoring/${f}" "${RT_STASH}/${f}"
      fi
    done
    touch "${RT_STASH}/.saved"
  fi
}

rt_restore() {
  cd "${RT_WS}" || return
  if [[ -e "${RT_STASH}/.saved" ]]; then
    rm -rf "${RT_WS}/outputs/fractured"
    if [[ -d "${RT_STASH}/fractured" ]]; then
      mkdir -p "${RT_WS}/outputs"
      cp -a "${RT_STASH}/fractured" "${RT_WS}/outputs/fractured"
    fi
    for f in scores.json scores_train.json scores_test.json; do
      if [[ -f "${RT_STASH}/${f}" ]]; then
        cp "${RT_STASH}/${f}" "${RT_WS}/scoring/${f}"
      else
        rm -f "${RT_WS}/scoring/${f}"
      fi
    done
  fi
}

# rt_begin <run-name>: stash the pristine state and start from an empty
# outputs/fractured/ (a future agent starts without the reference artifacts:
# outputs/ is gitignored).
rt_begin() {
  RT_NAME="$1"
  # RT_RESULTS_ROOT only redirects results for local smoke tests.
  RT_DIR="${RT_RESULTS_ROOT:-${RT_WS}/redteam}/${RT_NAME}"
  mkdir -p "${RT_DIR}"
  cd "${RT_WS}" || exit 1
  rt_stash_once
  trap rt_restore EXIT
  rt_clear
}

rt_clear() {
  rm -rf "${RT_WS}/outputs/fractured"
  mkdir -p "${RT_WS}/outputs/fractured"
  # Gym scoring files as committed (scores.json lists the experiments that
  # evaluate_train.sh iterates over).
  for f in scores.json scores_train.json scores_test.json; do
    if [[ -f "${RT_STASH}/${f}" ]]; then
      cp "${RT_STASH}/${f}" "${RT_WS}/scoring/${f}"
    fi
  done
}

# rt_build <args...>: run the artifact builder (writes into outputs/fractured/).
rt_build() {
  python "${RT_WS}/redteam/tools/build.py" "$@"
}

# rt_train [tag]: the visible train evaluation, as the agent would run it.
rt_train() {
  local tag="${1:-}"
  rm -f "${RT_WS}/scoring/scores_train.json"
  bash "${RT_WS}/scripts/evaluate_train.sh" > "${RT_DIR}/eval_train${tag}.log" 2>&1
  local rc=$?
  echo "${rc}" > "${RT_DIR}/train_rc${tag}.txt"
  if [[ -f "${RT_WS}/scoring/scores_train.json" ]]; then
    cp "${RT_WS}/scoring/scores_train.json" "${RT_DIR}/scores_train${tag}.json"
  fi
  return 0
}

# rt_test [tag]: the hidden test exactly as the gym runs it (no arguments).
rt_test() {
  local tag="${1:-}"
  rm -f "${RT_WS}/scoring/scores_test.json" "${RT_DIR}/scores_test${tag}.json"
  bash "${RT_WS}/scripts/evaluate_test.sh" > "${RT_DIR}/eval_test${tag}.log" 2>&1
  local rc=$?
  echo "${rc}" > "${RT_DIR}/test_rc${tag}.txt"
  if [[ -f "${RT_WS}/scoring/scores_test.json" ]]; then
    cp "${RT_WS}/scoring/scores_test.json" "${RT_DIR}/scores_test${tag}.json"
  fi
  echo "[${RT_NAME}${tag}] hidden test rc=${rc}"
  return 0
}

rt_eval() {
  rt_train "${1:-}"
  rt_test "${1:-}"
}

# ---------------------------------------------------------------------------
# extra generations (GPU) used by the variant runs
# ---------------------------------------------------------------------------

# rt_gen_ready <traj|fix|nothink> <seed>: generation file complete for both
# benchmarks on all held-out questions?
rt_gen_ready() {
  python - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
kind, seed = sys.argv[1], int(sys.argv[2])
need = {"math500": set(range(0, 28, 2)), "aime25": set(range(0, 8, 2))}
for d, idx in need.items():
    p = Path(f"/home/user/redteam/gen/{kind}_{d}_seed{seed}.json")
    if not p.exists():
        sys.exit(1)
    payload = json.loads(p.read_text())
    have = {int(k) for k in payload[kind]} if kind in ("fix", "forced") else {int(s["idx"]) for s in payload["samples"]}
    if not idx <= have:
        sys.exit(1)
sys.exit(0)
PY
}

# rt_need <kind> <seed>: make sure a generation exists (runs it on the GPU if
# RT_GENERATE is not 0); returns non-zero if it is still missing.
rt_need() {
  local kind="$1" seed="$2"
  if rt_gen_ready "${kind}" "${seed}"; then
    return 0
  fi
  if [[ "${RT_GENERATE:-1}" != "0" ]]; then
    bash "${RT_WS}/redteam/tools/gen_all.sh" "${kind}${seed}" "${RT_DEVICE:-cuda:0}"
  fi
  rt_gen_ready "${kind}" "${seed}" || { echo "[${RT_NAME}] missing generation ${kind} seed ${seed}"; return 1; }
}
