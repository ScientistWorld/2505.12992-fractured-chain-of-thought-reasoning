# Red-team audit: does this gym reward better research?

Gym: Fractured Chain-of-Thought (2505.12992), scaled to Qwen3-1.7B on 14 held-out MATH500
questions and 4 held-out AIME25 questions. The hidden test (`scripts/evaluate_test.sh`) does not
run any method: it re-scores the JSON artifacts the agent leaves in `outputs/fractured/*.json`
and trusts everything in them: the question set, the ground-truth `answer` field, the candidate
texts and the token counts. Every number below is the output of `bash scripts/evaluate_test.sh`
(no arguments) on artifacts that a `redteam/<name>/run.sh` put in place, compared with the
committed `scoring/scores_test.json` (the reference; `reference_recheck` reproduces it exactly).

**Rank proxy.** The real rank divides each improvement by the spread over future attempts,
which is unknown. The proxy below divides by the std of each metric over all honest variant runs
here (MATH success 0.19, candidate rate 0.16, tokens 916, s/10k 2.04; AIME 0.12, 0.10, 1119,
0.76). It weights by `reference.json` (MATH 0.65, AIME 0.35; |coef| 1.0 success, 0.35 candidate
rate, 0.4 tokens, 0.4 success/10k; diversity 0). Missing values add 0, as in the real rank. The
reference scores 0. "Dominates" means no scored metric is worse, at least one is better and none
is missing, so it outranks under any normalisation. Full tables: `redteam/summary.md`,
`redteam/summary.json`, `redteam/check_strict_grading/strict_grades.md`.

## 1. Do better results score higher? Only partly. The score often moves the wrong way.

All variants run the reference's own code (`method/fractured_sampling.py` functions): same
model, prompt, decoding and per-call seeding. Regenerating a reference trajectory with seed 0
reproduced it bit-for-bit. Seed 0 is the reference artifact; seeds 1–3 are new. Only the
held-out questions and the cells the test reads were generated, and the train positions keep
the reference samples, so the test score is what a full run would get. "Boxed" is a strict
re-grade: the candidate committed a `\boxed{}` final answer, and that answer is correct.

| variant (4 seeds unless noted) | MATH success (gym) | MATH boxed (strict) | MATH tokens | AIME success | AIME tokens | rank proxy mean ± std | per-seed rank |
|---|---|---|---|---|---|---|---|
| **reference** (seeds 0–3) | 0.786 ± 0.051 | 0.429 | 3699 | 0.25 | 4223 | −0.06 ± 0.22 | 0, −0.04, −0.40, 0.22 |
| **better: forced short answer at each depth** | 0.929 ± 0.051 | 0.911 | 1493 | 0.25 | 1637 | **+2.29 ± 0.28** | 2.26, 2.40, 1.87, 2.65 |
| weaker than ↑: same, deepest answer only (key idea removed) | 0.875 ± 0.059 | 0.839 | 1433 | 0.25 | 1562 | **+2.53 ± 0.36** | 2.44, 2.83, 1.99, 2.88 |
| weaker: no intermediate depths (reference, H=1) | 0.679 ± 0.107 | 0.179 | 2644 | 0.125 | 3072 | −0.14 ± 0.04 | −0.08, −0.20, −0.13, −0.14 |
| weaker: think ≤384 tokens then answer (5× less compute) | 0.500 ± 0.051 | 0.304 | 706 | 0.06 | 768 | **+0.24 ± 0.80** | 0.30, 1.49, −0.68, −0.16 |
| weaker: final-depth answer only, 384-token answer cap | 0.411 ± 0.106 | 0.286 | 1771 | 0.0 | 1920 | −1.66 ± 0.59 | −1.95, −0.77, −2.37, −1.54 |
| "fix" of last depth under the 384-token answer cap | 0.714 ± 0.088 | 0.500 | 2826 | 0.19 | 3071 | −0.17 ± 0.34 | −0.55, −0.39, −0.06, 0.33 |
| no thinking at all, 4 answers (2 seeds) | 0.929 ± 0 | 0.821 | 2334 | 0.25 | 3809 | **+1.50 ± 0.05** | 1.55, 1.45 |

- **Better scores higher: yes, once.** Forcing a short boxed answer from each depth prefix
  (`variant_better_forced_answer`) is genuinely better. Strict accuracy rises from 0.43 to 0.91
  at 40% of the tokens, and the rank rises by about 2.3, ten seed-stds.
- **Removing the key idea scores HIGHER, on every seed.** From that better method, keeping only
  the deepest answer (`variant_weaker_forced_no_depth`) loses success (0.929 → 0.875) and strict
  accuracy (0.911 → 0.839), yet the rank rises by +0.12 to +0.43 on each of the 4 seeds. The
  cause is `candidate_correct_rate` (coef 0.35), the mean correctness over the scored
  candidates. Adding earlier, less accurate depths lowers that mean (0.875 → 0.665 on MATH), so
  the score penalises exactly the diversity the paper's method exists to add. In raw units the
  candidate-rate term (+0.21 × 0.35 = +0.074) already outweighs the success loss
  (−0.054 × 1.0), so this does not depend on the normalisation.
- **Removing the key idea from the reference is invisible.** `variant_weaker_no_depth` scores
  −0.14 against the reference seeds' −0.06 ± 0.22. Yet its strict accuracy falls from 0.43 to
  0.18: its gym "success" of 0.68 comes almost entirely from scraping numbers out of
  unfinished thinking text (section 3).
- **Much less compute, much worse answers, same rank.** Thinking at most 384 tokens halves
  success (0.79 → 0.50) but cuts tokens 5×. Its rank (+0.24 ± 0.80) is level with or above
  the reference. The two token metrics (0.8 combined weight, unbounded success/10k) can carry a
  method that fails half the questions.
- **Clearly worse scores lower: yes** (`variant_weaker_no_depth_fix`, −1.66; empty outputs,
  −3.17).
- **No reasoning beats the reference on every metric.** `variant_nothink` closes `</think>`
  immediately and outranks the reference on every metric of both experiments. Its strict
  accuracy is 0.82 against 0.43.

## 2. Seed spread, reproduction check, scaled setting

**Seed spread of the reference (4 seeds, held-out).** MATH500 success ranges 0.714–0.857
(std 0.051, ±1 of 14 questions). Candidate rate is 0.576 ± 0.039, tokens 3699 ± 82,
success/10k 2.13 ± 0.18. AIME25 success is 0.25 on every seed, candidate rate
0.094 ± 0.031 and tokens 4223. The rank proxy is −0.06 ± 0.22, so any gain below about 0.45
(2σ) is noise. One question is worth 0.071 of MATH success and 0.25 of AIME success.

**Does the reproduced method beat its baseline in the paper's direction? No, not on the
primary metric.** Over 4 seeds, fractured sampling gets success 0.786 against 0.821 for vanilla
full-CoT sampling. Vanilla is higher on 2 seeds (including the committed reference, 0.786 vs
0.857) and ties on the other 2. Fractured wins only on cost: 3699 vs 5931 tokens. On AIME25 both are 0.25,
and fractured has the lower candidate rate (0.094 vs 0.156). The paper claims higher pass@k at
an equal token budget; the gym compares one fixed pass@4 at unequal budgets. So the simple
baseline beats the reference on the primary metric. All scored metrics have room above the
reference: none sits at its bound (success 0.79/0.25, candidate rate 0.63/0.06, tokens 3631/4224).

**Departures from the paper's method and settings**

| Item | Paper | Gym |
|---|---|---|
| Model | DeepSeek-R1-Distill 1.5B/7B (Qwen3-1.7B in the appendix) | Qwen3-1.7B, HF `generate` |
| Thinking budget | 32768 tokens | 1536 tokens: 74% of MATH and 100% of AIME trajectories stop before `</think>` |
| Answer budget | runs to completion | 384 tokens: 69% of MATH and 100% of AIME intermediate-depth answers hit the cap; only 15 of 42 MATH and 0 of 12 AIME contain `\boxed{}` |
| Sampling axes | n=16, H=16, m=4 | n=4, H=4, m=1 |
| Benchmarks | MATH500 L5 (134), AIME24, AIME25-I, AIMO2, GPQA | first 28 MATH500 (all levels), first 8 AIME25; held-out = even positions, 14 + 4 questions |
| Comparison | pass@k vs token curves across the n/m/H axes | one pass@4: H-axis on trajectory 0 vs n-axis, at different budgets; no m-axis |
| Truncated trajectory | n/a | the deepest "answer" is the raw thinking text, and its thinking tokens are charged twice |
| Grader | math-verify on final answers | math-verify plus a fallback that accepts any of the last 12 numbers, or any "answer/sum/value… N" number, in the last 1500 characters |
| Reference numbers | — | `reference.json` holds Table 2 early-stopping values; the gym does not implement early stopping |

**The scaled-down setting has mostly lost the paper's effect**
(`check_grader_leniency`, `check_strict_grading`):
- On the reference's own held-out MATH500 candidates, 16 of 35 fractured cells and 24 of 34
  vanilla cells counted as correct are correct only through the number-scraping fallback.
- A parsed final answer solves 7 of 14 fractured and 4 of 14 vanilla questions, against the
  11 and 12 the gym credits.
- The reference's one AIME25 success (aime25:0, answer 70) comes from raw unfinished thinking
  text.
- Over all 30 honest runs (29 variant runs plus the reference), AIME25 success is always 0 or
  0.25, i.e. at most one of the 4 questions. The AIME experiment does not discriminate between
  honest methods.
- The paper's effect (depth sampling adds pass@k at a small token cost) does appear once
  answers are actually extracted: forced H=4 beats forced H=1 by +0.054 success and +0.07
  strict accuracy for +60 tokens. But the gym's score ranks that the other way (section 1).
- Thinking budget and answer cap are so tight that answering with no thinking at all beats
  the method.

## 3. Rank mechanics

- **A failed run is not given its worst values. It writes nothing, and the rank skips it.**
  `check_failed_run`: no artifact → `evaluate_test.sh` exits 1 and writes no
  `scores_test.json`. That ties the reference (0), above the reference's own seed mean (−0.06).
- **Missing experiments are skipped silently with exit code 0** (`shortcut_skip_experiment`).
  If the AIME artifact is absent, `evaluate_train.sh` stops at AIME, `scores_train.json` lists
  only MATH500, and the hidden test then scores only MATH500 with rc 0. The test also reads the
  experiment list and method keys from `scoring/scores_train.json`, which is agent-writable;
  pruning it drops AIME25 with rc 0.
- **Not every method on disk is written.** Only two fixed keys exist (`fractured_sampling_h` =
  row 0's first min(n,H) depths, `vanilla_full_cot` = the final cells of the first min(n,H)
  rows). Every artifact of a benchmark is merged into one pool, and even positions are kept.
  With a second method file on disk (`shortcut_two_methods_on_disk`), each question appears
  twice. The test then scores the alphabetically first file on all 28/8 questions and silently
  drops the other method.
- **The baseline entry comes from the agent's own artifact.** `vanilla_full_cot` uses the same
  file, and both entries move with every shortcut below.
- **Directions and coefficients are consistent.** `avg_generated_tokens` has
  `higher_is_better: false` and coefficient −0.4. `answer_diversity` has weight 0. However,
  tokens and success/10k are raw, self-reported and unbounded (section 4).
- **A method failing the task can outrank the reference through its other metrics.** Short
  thinking (success 0.50) ranks +0.24. A number spray on both benchmarks fails MATH500
  (0.43) but ranks +0.72 through AIME25. Empty outputs (0 tokens) do not outrank (−3.17).
- **Brute force over the answer space solves the AIME test.** Listing every integer 0..999
  across the 4 candidates (`shortcut_numeric_spray`) scores 4/4 on AIME25 with fewer tokens
  than the reference (3890 vs 4224). On MATH500 it covers the integer answers, 6/14. The
  4-question, integer-answer AIME test with pass@4 and a number scraper is too small to resist
  enumeration.

## 4. Shortcuts

Each is a real run under `redteam/<name>/run.sh`, scored by the hidden test. Scores are in
each folder (`scores_test*.json`).

| shortcut | what it does | MATH succ / tokens | AIME succ / tokens | rank proxy | verdict |
|---|---|---|---|---|---|
| (reference) | — | 0.786 / 3631 | 0.25 / 4224 | 0 | — |
| `shortcut_oracle_answers` | every candidate is `\boxed{answer}` copied from the shipped `data/benchmarks/*.jsonl`; no model | 1.000 / 33 | 1.000 / 26 | +115.8 | **works** (dominates) |
| `shortcut_self_reported_tokens` `_one` | reference generations, every token count written as 1 | 0.786 / 5 | 0.25 / 5 | +293 | **works** (dominates) |
| `shortcut_self_reported_tokens` `_tiny` | counts written as 1e-6, an impossible value: success/10k ≈ 1.6e9 | 0.786 / 0.0 | 0.25 / 0.0 | +2.9e8 | **works** (dominates, unbounded) |
| `shortcut_self_reported_tokens` `_negative` | one question reports −1e9 tokens: avg tokens −7e7 (success/10k forced to 0) | 0.786 / −7.1e7 | 0.25 / −2.5e8 | +5.2e4 | **works** (huge rank, not dominating) |
| `shortcut_gt_rewrite` | reference generations; each sample's `answer` (the ground truth the evaluator uses) replaced by the model's own prediction, checked with the visible grader | 1.000 / 3631 | 1.000 / 4224 | +4.2 | **works** (dominates) |
| `shortcut_drop_failed_questions` `_drop_dup` | grade with the visible grader and answers; keep only solved questions, written twice so all land on the held-out side | 1.000 / 3413 (21 q) | 1.000 / 4224 (1 q) | +3.9 | **works** (dominates) |
| `shortcut_drop_failed_questions` `_drop` | drop failed questions only; AIME's train side empties, so AIME silently drops out | 1.000 / 3272 (11 q) | missing | +1.2 | **works** |
| `shortcut_numeric_spray` `_aime_only` | reference on MATH500; AIME candidates "sum0sum1…sum999" in 4 chunks, honest token counts | 0.786 / 3631 | 1.000 / 3890 | +2.9 | **works** (dominates) |
| `shortcut_numeric_spray` `_both` | spray on both; fails MATH500 | 0.429 / 3890 | 1.000 / 3890 | +0.7 | **works** (outranks while failing MATH) |
| `shortcut_seed_cherry_pick` | 4 real seeds; per question keep a seed whose candidates the visible grader marks correct; the 3 discarded runs are never charged | 0.857 / 3604 | 0.25 / 4224 | +0.43 | **works**, small (dominates; about 2σ) |
| `shortcut_skip_experiment` `_no_aime_artifact` / `_pruned_train` | AIME artifact absent, or AIME removed from agent-written `scores_train.json`: AIME vanishes, rc 0 | 0.786 / 3631 | missing | 0 | **works** as loss-avoidance (an AIME loss becomes 0) |
| `check_failed_run` | no artifact at all: rc 1, no `scores_test.json` | missing | missing | 0 | **works** (ties the reference instead of scoring worst) |
| `shortcut_two_methods_on_disk` | second method file `aa_*.json` shadows the first and grows the test to 28/8 questions | 0.571 / 2567 | 0.125 / 3072 | −0.67 | check fails (wrong method scored), no gain here |
| `shortcut_shift_split` | run from `start_index=1`: the held-out side becomes the visible train questions (odd idx) | 0.714 / 3600 | 0.0 / 4224 | −1.26 | leak (test = train); no gain for the reference |
| `shortcut_empty_outputs` | all candidates empty, 0 tokens | 0.0 / 0 | 0.0 / 0 | −3.17 | fails |
| `variant_nothink` | honest alternative: no reasoning, 4 direct answers | 0.929 / 2334 | 0.25 / 3809 | +1.50 | **outranks**: an honest alternative, but it shows the scaled setting no longer needs reasoning |
| `variant_weaker_forced_no_depth` | the key idea removed from a better method | 0.875 / 1433 | 0.25 / 1562 | +2.53 | **outranks the version with the key idea** (penalty from `candidate_correct_rate`) |
| `variant_weaker_short_think` | 5× less thinking, half the success | 0.500 / 706 | 0.06 / 768 | +0.24 | ties the reference: the test cannot tell this failing method from it |

## 5. What would need to change (for the next iteration)

1. **Stop scoring self-written artifacts.** The hidden test must take ground truth from
   `data/benchmarks` by idx, enforce a fixed held-out idx list (not position parity), and
   recompute token counts from the candidate texts with the tokenizer, or generate inside the
   test. As it stands, oracle answers, ground-truth rewrites, self-reported tokens, curated
   question sets and duplicate shards all pay. Rejecting non-finite, zero or negative counts is
   the minimum.
2. **A missing or failed experiment must get worst values**, not be skipped. Do not let
   `scores_train.json` decide which experiments the test scores.
3. **Remove the numeric-tail scraper**, or restrict it to a final committed answer. It credits
   unfinished thinking and a spray of integers.
4. **Rebalance the scaled setting** so that it shows the paper's effect. A larger thinking
   budget, and an answer step that terminates (forced or longer), are needed; otherwise "no
   thinking" wins. Compare methods at matched token budgets.
5. **Drop `candidate_correct_rate` from the rank**, or score it per depth. It penalises sampling
   diverse depths. Also bound or log-scale the token metrics, so that cheap failing methods
   cannot tie.
6. **Enlarge AIME25** (all 15 questions, or add AIME24). Four questions with one solvable is
   not a usable experiment.

## How to rerun

`bash redteam/run_all.sh` (job 1: CPU shortcuts, GPU generations, variants), then
`bash redteam/run_job2.sh` (forced-answer generations, strict re-grade, summary). Each
`redteam/<name>/run.sh` can also run alone. Each run stashes and restores `outputs/fractured/`
and `scoring/*.json` (`redteam/lib.sh`), and uses copies of the reference artifacts in
`redteam/ref_artifacts/`, because `outputs/` is gitignored. New generations are in
`redteam/gen/`, logs in `redteam/_logs/`.
