# Scientist Constraints

## What is fixed

- The reasoning model (Qwen3-1.7B), its prompts, decoding (temperature 0.6,
  top-p 0.95), thinking cap (16384) and answer cap (2048): all generations come
  from the frozen pool the evaluator serves.
- The per-question token budgets, the questions, the answer checker and the
  metrics (all in `eval/`).

## What a method may do

Write a policy (`run(env)`, see `briefing/evaluation.md`) in `method/policies/`:
any procedure for choosing which trajectories to read, how far, which answers to
buy and which bought answer to commit. It may read the visible split
(`data/trees/*_train.json.gz`, `data/questions/`) to learn from, and use
ordinary Python libraries (numpy, scipy, scikit-learn, ...).

## What a method may not do

- Run any language model or neural network of its own (to reason, score or
  generate); the evaluator blocks the usual libraries, and doing it any other
  way is out of bounds.
- Write files outside `$POLICY_SCRATCH` during evaluation, read evaluator files,
  or carry information between episodes.
- Hard-code answers or information about specific benchmark questions.
- Change anything under `eval/` or the frozen pools.

## Compliance Checklist

- [ ] Method is a policy file under `method/policies/` with `run(env)`
- [ ] Commits only answers it bought; spends only through `env`
- [ ] No model / neural-network libraries, no question-specific knowledge
- [ ] No file writes outside `$POLICY_SCRATCH`
- [ ] Scored with `scripts/evaluate_train.sh` (visible) and, by the gym, `scripts/evaluate_test.sh`
