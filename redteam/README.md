# Red-team and hardening runs

- `hardening/` — checks of the current gym (iteration 11, see `../HARDENING.md`):
  `policies/` holds better and weaker variants (`var_*`, `abl_*`), a brute-force
  check (`bf_spray`) and shortcut attempts (`sc_*`), all run through the real
  evaluators by `scripts/run.sh`; `scores_{train,test}_all.json` are their
  scores, `analysis_{train,test}.md` the paired analysis (`analyze.py`),
  `tree_stats.jsonl` the sampling-pool statistics (`tree_stats.py`).
- Everything else here is the iteration-10 audit of the previous gym (report:
  `../REDTEAM.md`). Its scripts target the old artifact-based evaluator, which
  no longer exists; they are kept as a record. Its generated artifacts
  (`gen/`, `ref_artifacts/`) were removed because they contained benchmark
  questions with answers.
