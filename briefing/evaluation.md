# Evaluation

## What a method is

A method is a Python file with a function `run(env)` (a *policy*). The
evaluator starts it in a fresh process for every episode and answers its
requests from a fixed pool of generations of the reasoning model
(Qwen3-1.7B, temperature 0.6, top-p 0.95), counting every generated token
against the question's budget. Methods on disk are every `*.py` file (not
starting with `_`) in `method/policies/` and `baseline/policies/`.

## The pool of generations (per question)

- `num_trajectories` = 8 independent reasoning trajectories (thinking capped at
  16384 tokens; some end on their own, some hit the cap).
- For every trajectory, a final answer is available with the thinking stopped at
  every multiple of `grid` = 1024 tokens (one answer per point), and
  `answers_at_end` = 4 answers at the trajectory's end (after the model's own
  end of thinking, or forced at the cap). Answers are capped at 2048 tokens.

The pool is frozen, so every method draws from exactly the same samples.

## The `env` API

| call | returns / effect | cost |
|---|---|---|
| `env.questions` | list of opaque question ids | — |
| `env.experiment`, `env.budget`, `env.grid`, `env.num_trajectories`, `env.answers_at_end`, `env.thinking_cap`, `env.answer_cap` | episode settings | — |
| `env.read(qid, i, upto)` | reads trajectory `i` up to `upto` tokens (rounded down to the grid unless it reaches the end; clamped to the remaining budget). Returns `depth`, the new `text`, `at_end`, and, once at the end, `length` and `natural_end` | the newly read thinking tokens |
| `env.answer(qid, i, depth, j=0)` | the final answer drawn with the thinking stopped at `depth` (a positive multiple of `grid` below the trajectory length, read automatically if affordable) or at `"end"` (`j` < `answers_at_end`; the end must have been read). Returns `text`, `pred` (the extracted answer, `""` if none), `tokens`, `truncated` | the answer's tokens; an answer longer than the remaining budget costs the rest of the budget and yields nothing |
| `env.commit(qid, pred)` | commits a final answer; `pred` must be the `pred` of an answer bought for that question | — |
| `env.status(qid)`, `env.remaining(qid)` | spent / remaining budget, depth read per trajectory | — |

Refused requests raise `EnvError` (available as a global in the policy) and
cost nothing. Equivalent answers share one canonical `pred` string. A question
id carries no information; the question text itself is not provided.

Rules enforced by the evaluator: a policy may write only to `$POLICY_SCRATCH`
(created and deleted per episode); it may not import neural-network / LLM
libraries (torch, transformers, vllm, ...); an episode has 600 s. Breaking a
rule, crashing, or tampering with the evaluator fails the run.

## Experiments and budgets

| experiment | questions (train / held-out) | tight budget | loose budget |
|---|---|---|---|
| `math500_l5` | 67 / 67 | 8192 | 32768 |
| `olympiad` | 42 / 43 | 16384 | 65536 |
| `gpqa` | 99 / 99 | 8192 | 32768 |

Budgets are tokens per question. Each method runs once per budget level and per
trajectory rotation (4 rotations: the evaluator re-maps which pooled
trajectories indices 0..7 refer to), i.e. 8 episodes per experiment.

## Metrics

- **accuracy** (primary, coefficient 1.0): fraction of questions whose committed
  answer is correct, averaged over the budget levels and rotations. No commit
  counts as wrong.
- **pass_rate** (coefficient 1.0; 0.5 on `gpqa`, where four options make
  coverage saturate): fraction of questions for which at least one answer the
  method paid for is correct (pass@k at a matched token budget).
- Diagnostics (coefficient 0): `accuracy_tight/loose`, `pass_rate_tight/loose`,
  `tokens_tight/loose` (mean tokens spent; never above the budget).

Correctness is decided by the evaluator from the model's raw answer text:
math answers only through a `\boxed{}` answer (parsed and compared with
`math_verify`), GPQA answers only through an `ANSWER: X` line or `\boxed{X}`.

A failed run (crash, timeout, rule violation, tampering) gets accuracy 0,
pass rate 0 and the full budget as tokens in every experiment it failed.

## Running

- `bash scripts/evaluate_train.sh` — every method on disk on the visible split
  (`data/trees/*_train.json.gz`, readable for analysis and learning) →
  `scoring/scores_train.json`.
- `bash scripts/evaluate.sh [policy.py ...]` — same, into `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` — every method on disk on the hidden split →
  `scoring/scores_test.json` (run by the gym, not available to methods).

## Baselines

`baseline/policies/vanilla_cot.py` (complete reasoning trajectories, the
model's own answer, majority vote) and
`baseline/policies/final_answer_resampling.py` (several final answers from each
complete trajectory, majority vote).
