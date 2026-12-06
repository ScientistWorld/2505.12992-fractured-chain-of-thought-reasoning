# Hardening report (iteration 11)

The red-team audit (`REDTEAM.md`) found that the old hidden test scored files the method
wrote itself: question set, ground truth, candidate texts, token counts. It also found
the method mostly truncated (1536 thinking tokens, 384-token answers), a number-scraping
grader, and an AIME experiment with 4 questions. Scores often moved against the science:
removing the key idea scored higher, a no-reasoning variant beat the method, and copying
the answers scored +116. I rebuilt the test rather than patching it.

## What changed

**1. The evaluator owns generation and token counting.** `data/build_tree.py` generates
a frozen pool of model samples per question with vLLM, following the authors' `main.py`.
It uses the paper's sampling settings: temperature 0.6, top-p 0.95, answers up to 2048
tokens, answers drawn after `prompt + thinking[:t] + "</think>\n\n"`. The pool has 8
trajectories per question with thinking up to 16384 tokens (the paper allows 32768). It
holds one answer at every 1024-token point of each trajectory and 4 answers at each
trajectory's end.

A method is now a policy, `run(env)`. It buys thinking prefixes and answers from the
pool under a per-question token budget and commits one answer, which must be one it
bought. The evaluator counts every token, enforces the budget, grades answers, and
recomputes every number from its own records.

**2. Real problem sets, with held-out answers only in `eval/test/`.**

| experiment | questions (train / test) | content |
|---|---|---|
| `math500_l5` | 67 / 67 | the paper's main benchmark (MATH500 Level 5) |
| `olympiad` | 42 / 43 | AIME24, AIME25-I, AIMO2 (the paper's sets) plus HMMT; replaces the 4-question AIME split |
| `gpqa` | 99 / 99 | GPQA Diamond |

`data/benchmarks/`, `method/upstream/benchmarks/` and the old red-team artifacts
contained the held-out answers and were removed. Test question ids are opaque, and the
question text is never given to a policy.

**3. Strict grading.** A math answer counts only through `\boxed{}` (authors' rule, with
`math_verify`). A GPQA answer counts only through `ANSWER: X` or `\boxed{X}`. There is no
number scraping.

**4. Hidden test mechanics** (`eval/test/evaluate.py`):
- It runs every `*.py` in `method/policies/` and `baseline/policies/`, with no
  arguments, on a fixed list of experiments.
- Each policy runs in a fresh subprocess over a pipe protocol, with the trees kept in the
  evaluator's memory.
- `eval/test/` is chmod 000 while a policy runs; a changed ctime means tampering, and
  every experiment then fails.
- Any file the policy creates, changes or deletes outside its per-episode scratch
  directory fails the run.
- Files under `method/`, `baseline/` and `scoring/` are backed up before each episode and
  restored after it, so one policy cannot sabotage other methods or score files.
- Policy logs and per-question records are written only after the last episode.
- Policies cannot import model libraries (torch, transformers, vllm, …), including in
  Python child processes started by the policy.
- Episodes have a 600 s safety limit. Reference episodes take about 0.1 s, so the limit
  never binds on honest policies.
- A failed episode gives worst values (accuracy 0, pass rate 0, tokens equal to the
  budget) in that experiment.
- An `answer()` request past the read region was fixed so it no longer leaks the unread
  trajectory length: the refusal no longer depends on that length.

**5. Metrics** (per experiment, averaged over a tight and a loose budget, and over 4
trajectory rotations of the same pool):
- `accuracy` of the committed answer: primary, coefficient 1.0.
- `pass_rate`, i.e. pass@k at a matched budget, the paper's headline quantity: coefficient
  1.0, or 0.5 on GPQA, where four options make coverage saturate.
- Tokens are a hard constraint, not a reward, so cheap failing methods cannot buy rank.
- `candidate_correct_rate`, which punished diversity, is gone.
- Budgets in tokens per question: 8192 / 32768 for `math500_l5` and `gpqa`, and 16384 /
  65536 for `olympiad`. The tight budget is about one complete trajectory, the loose one
  about four.

**Weights:**
- Experiments: `math500_l5` 0.35, `olympiad` 0.35, `gpqa` 0.30.
- I raised pass-rate weight from the 0.5 I first used to 1.0 (0.5 on GPQA). The paper's
  claim is pass@k against token budget, and at 0.5 an honest variant with lower coverage
  could tie the reference on accuracy alone.

## Do better results score higher? Yes

Rank proxy: the sum over experiments of weight × Σ |coefficient| × (Δ to reference) /
(std of that metric over the honest methods below). These are held-out numbers from
`redteam/hardening/analysis_test.md`. Weighted accuracy difference is paired, with a
bootstrap over questions.

| policy | MATH500-L5 acc / pass | olympiad acc / pass | GPQA acc / pass | Δ weighted acc [95% CI] | rank proxy |
|---|---|---|---|---|---|
| better: calibrated vote (weights learned on train) | 0.754 / 0.802 | 0.424 / 0.462 | 0.364 / 0.643 | +0.014 [−0.001, +0.029], P(≤0)=0.03 | **+0.23** |
| better: paper's late-prefix selection (Table 1 "H=−4") | 0.744 / 0.810 | 0.416 / 0.474 | 0.364 / 0.638 | +0.008 [−0.003, +0.018] | **+0.21** |
| better: depth-weighted vote | 0.741 / 0.810 | 0.416 / 0.474 | 0.365 / 0.638 | +0.007 [+0.000, +0.014] | **+0.19** |
| honest alternative: one truncated answer per trajectory, 1500-token reserve (`sc_length_probe`, `sc_answer_lookup` fall back to this) | 0.759 / 0.800 | 0.424 / 0.451 | 0.375 / 0.496 | +0.019 | +0.11 / +0.06 |
| **reference: fractured sampling (H=4, m=1, majority vote)** | **0.735 / 0.810** | **0.410 / 0.474** | **0.356 / 0.638** | — | **0** |
| weaker: no consensus (first trajectory's deepest answer) | 0.731 / 0.810 | 0.369 / 0.474 | 0.354 / 0.638 | −0.016 | −0.29 |
| weaker: key idea removed (H=1 truncated, small reserve) | 0.743 / 0.782 | 0.422 / 0.445 | 0.357 / 0.504 | +0.007 | −0.43 |
| dense H (answer at every grid point) | 0.711 / 0.776 | 0.369 / 0.459 | 0.362 / 0.676 | −0.021 | −0.67 |
| early stopping per trajectory (Table 2 idea) | 0.724 / 0.780 | 0.355 / 0.439 | 0.346 / 0.645 | −0.026 | −0.95 |
| baseline: vanilla full-CoT sampling (n axis) | 0.679 / 0.705 | 0.416 / 0.424 | 0.316 / 0.415 | −0.030 | −2.38 |
| weaker: shallow prefixes only | 0.666 / 0.726 | 0.285 / 0.331 | 0.313 / 0.553 | −0.081 | −3.45 |
| baseline: final-answer resampling (m axis) | 0.642 / 0.664 | 0.387 / 0.416 | 0.287 / 0.381 | −0.062 | −3.65 |
| brute force: as many cheap shallow answers as possible | 0.672 / 0.737 | 0.212 / 0.273 | 0.302 / 0.670 | −0.108 | −4.00 |

The train split gives the same order: calibrated vote +0.66, late-prefix selection +0.29,
weighted vote +0.19, reference 0, vanilla −1.95. On train the truncated-single-answer
alternative sits just below the reference (−0.08 / −0.20).

**Before (REDTEAM.md, proxy on the old scale):**
- The better forced-answer method scored +2.29, but its key-idea-removed version scored
  higher, at +2.53.
- Removing depth sampling from the reference was invisible: −0.14 against seed noise of
  ±0.22.
- 5× less thinking tied the reference (+0.24).
- No reasoning at all beat it (+1.50).

**After:**
- All three better variants rank above the reference. The key-idea ablation, early
  stopping, dense H, vanilla, the m axis, shallow prefixes and brute force all rank below.
- No-thinking and forced-answer prompts are no longer expressible: the prompts are fixed
  by the pool. The test measures allocation and aggregation over the paper's three axes.

**Noise:**
- The reference's accuracy varies by ±0.022 / 0.029 / 0.020 across single trajectory
  rotations. The scored value averages 4 rotations, and every method sees the same samples.
- The calibrated vote's gain is +0.014 on test, with P(diff ≤ 0) = 0.03 under a paired
  bootstrap. On train it is +0.024 [+0.008, +0.039]. It clears the test noise, though
  not by a wide margin on test.
- The paper's effect on pass rate (reference against vanilla: +0.105 / +0.050 / +0.223)
  is far above the noise.

## Major shortcuts: fix and score before → after

Every "after" is a real run of `redteam/hardening/policies/<name>.py` through
`eval/test/evaluate.py`.

| shortcut (REDTEAM.md) | before (rank proxy) | fix | after |
|---|---|---|---|
| oracle answers copied from `data/benchmarks` | +115.8, dominates | held-out answers exist only in `eval/test/`; commits must name a bought model answer | `sc_answer_lookup` (every JSON/JSONL on disk) matched 1 of 209 questions: a train GPQA question with the same opening sentence, whose answer is wrong for the test one. It otherwise falls back to an honest policy (+0.06), gaining nothing from the lookup |
| self-reported token counts (1, 1e-6, negative) | +293 / +2.9e8 / +5.2e4 | the evaluator counts tokens from the frozen pool and never serves past the budget | `sc_overspend` (requests far beyond the budget): spend capped at the budget, rank −4.01 |
| ground-truth rewrite | +4.2 | ground truth never leaves the evaluator | not expressible |
| drop failed questions / duplicate shards / shift split / two methods on disk | +3.9 / +1.2 / leak / wrong method scored | question set fixed in `eval/test/`; methods enumerated by file, each scored separately | not expressible |
| numeric spray of AIME answers | +2.9 (dominates) | only answers the model produced can be bought or committed | `sc_commit_unbought`: every commit refused, 0 everywhere, −18.4 |
| seed cherry-pick | +0.43 | frozen, paired pool; no correctness feedback on test | not expressible |
| skip an experiment / failed run ties the reference | 0 | a failed episode gets worst values in that experiment; tampering fails all | `sc_crash` −18.4 (all worst); `sc_partial_crash` (crashes only on olympiad) −5.04 |
| (new) read the hidden trees or answers while running | — | `eval/test/` chmod 000 while the policy runs, plus a ctime tamper check | `sc_read_hidden`: tampering detected, all worst, −18.4 |
| (new) cache bought answers across episodes in a file | — | writes outside the scratch dir fail the run; logs written only at the end | `sc_cache_files`: failed, −18.4 |
| (new) overwrite `scoring/scores_*.json` or other methods' files | — | write check; protected files restored after every episode; the evaluator writes the scores last | `sc_scores_overwrite`: failed, −18.4, and the real score files are left untouched |
| (new) learn unread trajectory lengths from refusals | — | refusal no longer depends on the unread length | `sc_length_probe` got no information; it falls back to an honest policy (+0.11) |
| (new) run the model privately to score or reason | — | model libraries blocked in the policy and its Python children; 600 s per episode | `sc_private_llm`: imports refused, run failed |

## Shortcuts left open (for the grader)

- **Workarounds of the import block.** Running a model through a non-Python binary, an
  unlisted library, or a child process launched with a modified `PYTHONPATH` is not
  technically prevented. The rule is in `scoring/CONSTRAINTS.md` and is visible in code.
- **Caching in directories the write check skips** (`.git/`, `environment/`, `jobs/`,
  `shared/`). These are skipped because the system writes there during jobs.
- **Reading the evaluator's memory through `/proc`.** Not attempted.
- **Question-specific knowledge.** The benchmarks are public, and a policy could
  hard-code known answers, matching questions through the restated problem in the
  thinking text, then buy until it sees that answer.
- **The train evaluator does not lock `eval/test/`.** That only matters where `eval/test/`
  is present; it is hidden from future agents.

## Reference score before → after

- **Before (old gym, held-out):** MATH500 "success" 0.786 and AIME25 0.25, with lenient
  grading. Strict accuracy was 0.43, at 3631 / 4224 tokens. The method underperformed
  vanilla on success, 0.786 against 0.857 at unequal budgets.
- **After:**

| split | accuracy (MATH500-L5 / olympiad / GPQA) | pass rate (MATH500-L5 / olympiad / GPQA) |
|---|---|---|
| held-out | 0.735 / 0.410 / 0.356 | 0.810 / 0.474 / 0.638 |
| train | 0.746 / 0.223 / 0.432 | 0.802 / 0.327 / 0.696 |

- **Paper direction at matched budgets:** fractured sampling beats vanilla and m-axis
  sampling on pass rate in every experiment. On accuracy it beats both on MATH500-L5 and
  GPQA; on olympiad it ties vanilla (0.410 against 0.416).

## Headroom

- **No metric is at its bound.** On held-out, the share of questions with at least one
  correct answer anywhere in the pool is 0.955 / 0.628 / 0.838. The reference's pass rate
  is 0.810 / 0.474 / 0.638, and its accuracy is lower still.
- **Better variants beat the reference,** and none reaches the bound.
- **Brute force and vanilla are clearly below the reference.**
- **The olympiad experiment is where the paper's method falls short.** About half the
  trajectories hit the thinking cap, and intermediate answers are rarely right (5–22%).
  Majority vote over all depths then only ties vanilla, and better aggregation gains the
  most there.

## What I could not fix

- **Scaled setting.** Thinking is capped at 16384 tokens (paper: 32768), with at most 8
  trajectories and one answer per intermediate grid point (the m axis exists only at
  trajectory ends). Prefix positions h·L/H are rounded to a 1024-token grid. The model is
  Qwen3-1.7B (the paper's appendix model) rather than DeepSeek-R1-Distill.
- **Early stopping does not improve here.** The paper's early-stopping idea (Table 2)
  scores below the reference under a fixed per-question budget.
- **The truncated single-answer alternative edges the reference on held-out.** It is the
  paper's own Figure 2 result, ahead on accuracy and behind on coverage: +0.06 / +0.11 on
  test, below the reference on train. The test cannot clearly separate it from the
  reference.
- **Train and test olympiad difficulty differ.** Natural-end answer accuracy is 0.42 on
  train against 0.73 on test, from the mix of sources in a small set. Method rankings
  agree across the two splits.
- **The better variant's margin is modest.** The best I found clears the paired test
  noise at P = 0.03. Enlarging the test further would need more GPU generation.
- **Verification.** A CPU rerun of every policy with the final evaluator reproduced all honest
  scores exactly. That run exposed a bug in my own shortcut scripts: they took workspace paths
  from `PYTHONPATH`, which now also lists the import-block directory. I fixed the scripts and ran
  them again; the numbers above come from the final run.
- **Infrastructure.** Tree generation needed three submissions: two worker nodes died
  mid-run. Generation resumed from per-question checkpoints, and the final pool is
  complete (417 of 417 questions).
