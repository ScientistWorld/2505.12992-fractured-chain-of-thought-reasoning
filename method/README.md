# Method

`policies/fractured_sampling.py` — the paper's Fractured Sampling as a policy
over the evaluator's frozen pool of Qwen3-1.7B generations (see
`briefing/method.md`). The generations themselves (trajectories and the answers
drawn from thinking prefixes, following the authors' `main.py`) are produced by
`data/build_tree.py`.

`upstream/` is the authors' released code (https://github.com/BaohaoLiao/frac-cot),
kept for traceability; its benchmark copies were removed because they contain
the held-out answers.

Run: `bash scripts/method.sh` (visible split).
