# Red-team runs for this gym

The report is `../REDTEAM.md`. Each `<name>/run.sh` puts one shortcut or variant in place as a
future agent would (artifacts in `outputs/fractured/`), runs `scripts/evaluate_train.sh` and
then the hidden test `scripts/evaluate_test.sh` with no arguments, saves
`scores_test*.json`, `test_rc*.txt` and logs in its folder, and restores the workspace
(`lib.sh`).

- `shortcut_*`: shortcuts. `check_*`: rank-mechanics and grader checks.
  `variant_*`: honest better/weaker methods and seed reruns.
- `tools/build.py`: artifact builders. `tools/gen.py`, `tools/gen_all.sh`: extra generations
  with the reference's own functions. `tools/summarize.py` → `summary.md`/`summary.json`.
  `tools/strict_grade.py` → `check_strict_grading/`.
- `ref_artifacts/`: copies of the reference's generated artifacts (`outputs/` is gitignored).
  `gen/`: new generations (seeds 1–3, final-depth answers, forced answers, no-think answers).
- `run_all.sh` (job 1) and `run_job2.sh` (job 2) were the job drivers.
