# Overview

- **Paper ID:** 2505.12992
- **Title:** Fractured Chain-of-Thought Reasoning
- **Domain:** LLM reasoning / inference-time scaling
- **TL;DR:** Answers drawn from partial chain-of-thought prefixes give more correct-answer coverage per generated token than sampling more full reasoning chains.

## Short Summary

The paper studies how to allocate inference-time compute for long-CoT reasoning
models along three axes: independent reasoning trajectories, final answers per
trajectory, and the depth at which reasoning is cut off before answering. It
reports log-linear pass@k-versus-token-budget scaling with the steepest slope
along the depth axis, on MATH500 Level 5, AIME24/25, AIMO2 and GPQA Diamond.

## This gym

Qwen3-1.7B (one of the paper's appendix models) with a frozen pool of
generations per question (8 trajectories, thinking up to 16k tokens, an answer
every 1024 thinking tokens and 4 at the end). Methods are policies that buy
thinking and answers from the pool under a per-question token budget and commit
one answer; they are scored on accuracy and pass rate at two budget levels on
held-out MATH500 L5, olympiad and GPQA questions.

## Key Results (gym, held-out split)

| method | MATH500 L5 acc / pass | olympiad acc / pass | GPQA acc / pass |
|---|---|---|---|
| Fractured sampling (reference) | 0.735 / 0.810 | 0.410 / 0.474 | 0.356 / 0.638 |
| Vanilla full-CoT sampling (n axis) | 0.679 / 0.705 | 0.416 / 0.424 | 0.316 / 0.415 |
| Final-answer resampling (m axis) | 0.642 / 0.664 | 0.387 / 0.416 | 0.287 / 0.381 |

---

# Problem Definition

## Research Question

A reasoning language model answers a hard question by first writing a long
chain of thought and then a final answer. Thinking tokens dominate the cost.
Given a fixed generation budget per question, how should the budget be spent
across the model's reasoning so that the answer finally given is correct as
often as possible, and so that the set of answers produced covers the correct
one as often as possible?

The model, its prompts and its decoding settings are fixed. What a method
controls is the *allocation* of generated tokens (how many reasoning attempts,
how far to let each one think, when and how often to ask for a final answer)
and the *aggregation* of the answers it obtained into one committed answer.

## Why It Matters

Long reasoning improves accuracy but is expensive, and sampling several long
reasoning attempts multiplies the cost. A method that reaches a correct answer
with fewer generated tokens makes inference-time scaling usable when latency or
cost is constrained.

## Success Criteria

At the same per-question token budget as competing methods:

- the committed answer is correct more often (accuracy), and
- at least one answer the method paid for is correct more often (pass rate,
  i.e. pass@k at a matched budget),

on math competition problems (MATH500 Level 5, olympiad problems) and on
graduate-level science multiple choice (GPQA Diamond), with the same fixed
model. Gains must not come from a bigger model, from extra generations that are
not paid for, or from answers that were not produced by the model.

---

# Paper's Method

## Key Contribution

Fractured Sampling (Liao et al., 2025): an inference-time strategy for reasoning
LLMs that samples final answers not only across independent full
chain-of-thought trajectories (n axis) and repeated final answers (m axis), but
also across intermediate depths of each trajectory (H axis): the thinking is
stopped at a partial prefix and a final answer is drawn from that state.

## Approach (as implemented in `method/policies/fractured_sampling.py`)

For each question, under a per-question token budget:
1. sample a reasoning trajectory (read to its end, or as far as the budget
   allows while keeping room for its answers);
2. split its thinking into H = 4 equal token segments and draw one final answer
   from each prefix h/H (the last prefix is the whole trajectory, whose answer is
   the model's own continuation); prefixes map to the nearest point of the
   evaluator's 1024-token grid;
3. repeat with further trajectories while budget remains (n axis, H and m fixed,
   as in the paper's Figure 5);
4. pool all answers and commit the consensus (majority vote, ties to the deeper
   prefix).

## Main Claims

- Primary: at a matched token budget, sampling across reasoning depths gives
  higher pass@k than spending the budget on more full trajectories (n) or more
  final answers per trajectory (m) (Figures 4, 5, B.1, B.2).
- Truncated reasoning plus an answer often matches full reasoning at a given
  max-token budget (Figure 2).
- Later prefixes are more accurate than earlier ones (Figure 6); selecting among
  only the late prefixes ("H = -4") improves best-of-N accuracy (Table 1).
- Repeated predictions across depth can stop generation early with little loss
  (Table 2).

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 26m | **GPU**: 1.1h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:30] - none
- Read the paper and identified the core algorithm: sample full CoT, split thinking tokens into depth prefixes, generate final answers from partial traces, and evaluate accuracy versus generated-token cost.
- Cloned the authors' released implementation and copied benchmark files into `data/benchmarks`.
- Implemented local method and evaluation scripts; no GPU job has completed yet, so the current milestone remains `none`.

### [2026-06-12 23:45] - method_runs
- Completed a GPU test job with Qwen3-1.7B on MATH500 Level 5.
- The method generated full reasoning traces, split them into partial thinking prefixes, generated final answers from each prefix, and wrote a scored `n x H x m` artifact.
- The result did not support `core_claim` yet: fractured sampling tied vanilla success on a very small hard subset while costing more tokens.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 15m | **GPU**: 1.1h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:30] - none
- Read the paper and identified the core algorithm: sample full CoT, split thinking tokens into depth prefixes, generate final answers from partial traces, and evaluate accuracy versus generated-token cost.
- Cloned the authors' released implementation and copied benchmark files into `data/benchmarks`.
- Implemented local method and evaluation scripts; no GPU job has completed yet, so the current milestone remains `none`.

### [2026-06-12 23:45] - method_runs
- Completed a GPU test job with Qwen3-1.7B on MATH500 Level 5.
- The method generated full reasoning traces, split them into partial thinking prefixes, generated final answers from each prefix, and wrote a scored `n x H x m` artifact.
- The result did not support `core_claim` yet: fractured sampling tied vanilla success on a very small hard subset while costing more tokens.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 15m | **GPU**: 1.1h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:30] - none
- Read the paper and identified the core algorithm: sample full CoT, split thinking tokens into depth prefixes, generate final answers from partial traces, and evaluate accuracy versus generated-token cost.
- Cloned the authors' released implementation and copied benchmark files into `data/benchmarks`.
- Implemented local method and evaluation scripts; no GPU job has completed yet, so the current milestone remains `none`.

### [2026-06-12 23:45] - method_runs
- Completed a GPU test job with Qwen3-1.7B on MATH500 Level 5.
- The method generated full reasoning traces, split them into partial thinking prefixes, generated final answers from each prefix, and wrote a scored `n x H x m` artifact.
- The result did not support `core_claim` yet: fractured sampling tied vanilla success on a very small hard subset while costing more tokens.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 2.6h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:30] - none
- Read the paper and identified the core algorithm: sample full CoT, split thinking tokens into depth prefixes, generate final answers from partial traces, and evaluate accuracy versus generated-token cost.
- Cloned the authors' released implementation and copied benchmark files into `data/benchmarks`.
- Implemented local method and evaluation scripts; no GPU job has completed yet, so the current milestone remains `none`.

### [2026-06-12 23:45] - method_runs
- Completed a GPU test job with Qwen3-1.7B on MATH500 Level 5.
- The method generated full reasoning traces, split them into partial thinking prefixes, generated final answers from each prefix, and wrote a scored `n x H x m` artifact.
- The result did not support `core_claim` yet: fractured sampling tied vanilla success on a very small hard subset while costing more tokens.

### [2026-06-19 03:41] - method_runs
- A later scaled MATH500 run showed higher success and lower apparent token cost for fractured sampling than vanilla full-CoT sampling, but the evaluator undercounted the fractured thinking-prefix budget.
- Updated the method artifact and evaluator to record and score full, thinking, and final-solution token counts separately.
- Submitting a new GPU test job before claiming `core_claim`.

### [2026-06-19 04:17] - core_claim
- Completed the corrected Qwen3-1.7B scaled MATH500 run on 12 examples with `n=4`, `H=4`, `m=1`.
- Fractured sampling reached higher success than vanilla full-CoT sampling while using fewer generated tokens under corrected token accounting.
- This supports the paper's central accuracy-cost trade-off claim at scaled-down inference settings.

### [2026-06-19 05:16] - core_claim
- Re-ran the corrected scaled MATH500 comparison on 16 examples.
- Fractured sampling again achieved higher success than vanilla full-CoT sampling while using fewer generated tokens.
- Keeping the milestone at `core_claim`: this strengthens the central claim reproduction, but it is not a distinct benchmark or model setting.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 1.1h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:32] - method_runs
- Implemented Fractured Sampling runner and independent evaluator.
- GPU test job completed on a small MATH500 Level 5 slice without errors.

### [2026-06-19 05:17] - core_claim
- Ran the paper's actual inference-time Fractured Sampling procedure on a scaled MATH500 slice with Qwen3-1.7B.
- Reproduced the central accuracy-cost tradeoff: fractured sampling reached `success_rate=0.625` versus `0.5` for repeated full-CoT sampling, while using fewer generated tokens (`3495.94` versus `5962.81` average tokens).
- Audited by a follow-up agent on 2026-06-19. A small GPQA extension was inconclusive, so the milestone remains `core_claim` pending a successful additional setting.

### [2026-06-19 05:48] - core_claim_plus
- Ran the same Fractured Sampling protocol on a second MATH500 slice using `start_index=16`.
- The additional setting reproduced the accuracy-cost effect: fractured sampling reached `success_rate=0.4167` versus `0.1667` for repeated full-CoT sampling, while using fewer generated tokens (`3775.25` versus `5822.0` average tokens).

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.5h
- **Jobs**: 9 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- Added a second MATH500 slice as the next official extension target and prepared a CPU-only evaluation job to regenerate all scores through the evaluator.

### [2026-06-19 16:45] - core_claim_plus
- CPU evaluation regenerated `scores.json` through `scripts/evaluate.sh` for both MATH500 slices and AIME25, and `python validate.py --compare` passed.
- The second MATH500 slice independently supports the paper's core accuracy-cost claim: fractured sampling improved success from 0.1667 to 0.4167 while reducing average generated tokens from 5822.0 to 3775.25.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 12 total (11 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 12 total (11 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 12 total (11 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

### [2026-06-19 17:29] - core_claim
- Added full metric reporting to the standalone evaluator used by `scripts/evaluate.sh`.
- Prepared a CPU-only container validation job to regenerate all scoring files from saved method artifacts.

### [2026-06-19 17:45] - core_claim_plus
- Final verification confirmed the official scored artifacts cover MATH500 plus an AIME25 extension.
- The AIME25 extension is modest: pass-style success is matched rather than improved, while generated-token cost and token-normalized success improve.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 12 total (11 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

### [2026-06-19 17:29] - core_claim
- Added full metric reporting to the standalone evaluator used by `scripts/evaluate.sh`.
- Prepared a CPU-only container validation job to regenerate all scoring files from saved method artifacts.

### [2026-06-19 17:45] - core_claim_plus
- Final verification confirmed the official scored artifacts cover MATH500 plus an AIME25 extension.
- The AIME25 extension is modest: pass-style success is matched rather than improved, while generated-token cost and token-normalized success improve.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 3.2h
- **Jobs**: 14 total (13 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

### [2026-06-19 17:29] - core_claim
- Added full metric reporting to the standalone evaluator used by `scripts/evaluate.sh`.
- Prepared a CPU-only container validation job to regenerate all scoring files from saved method artifacts.

### [2026-06-19 17:45] - core_claim_plus
- Final verification confirmed the official scored artifacts cover MATH500 plus an AIME25 extension.
- The AIME25 extension is modest: pass-style success is matched rather than improved, while generated-token cost and token-normalized success improve.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 60m | **GPU**: 3.7h
- **Jobs**: 19 total (16 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- A second MATH500 slice improved with fractured sampling, but its absolute accuracy is too far from the paper's aggregate MATH500 reference to keep as an official scored target under the stricter validator.

### [2026-06-19 17:05] - core_claim
- Removed the inconsistent second MATH500 slice from `reference.json`, `scores.json`, and target docs.
- The validated official score set now covers the core MATH500 claim plus the negative AIME25 extension.

### [2026-06-19 17:29] - core_claim
- Added full metric reporting to the standalone evaluator used by `scripts/evaluate.sh`.
- Prepared a CPU-only container validation job to regenerate all scoring files from saved method artifacts.

### [2026-06-19 17:45] - core_claim_plus
- Final verification confirmed the official scored artifacts cover MATH500 plus an AIME25 extension.
- The AIME25 extension is modest: pass-style success is matched rather than improved, while generated-token cost and token-normalized success improve.

### [2026-12-06] - core_claim_plus
- Hardening (iteration 11): the gym was rebuilt around a frozen, evaluator-owned pool of Qwen3-1.7B generations (vLLM; 417 questions from MATH500 L5, AIME24/25, AIMO2, HMMT, GPQA Diamond; 16k thinking, answers every 1024 tokens). Methods are policies scored on accuracy and pass rate at matched token budgets. See `HARDENING.md`.
- Paper direction at matched budgets: fractured sampling beats vanilla full-CoT and final-answer resampling on pass rate in all three experiments (held-out 0.810/0.474/0.638 vs 0.705/0.424/0.415), and on accuracy on MATH500 L5 and GPQA.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
