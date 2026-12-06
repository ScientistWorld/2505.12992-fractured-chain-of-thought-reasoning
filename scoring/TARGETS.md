# Evaluation Targets

Every experiment is scored by `scripts/evaluate_test.sh` (held-out split) and
`scripts/evaluate_train.sh` (visible split) from the evaluator's own records of
what each policy bought and committed.

## Primary: accuracy (math500_l5, olympiad, gpqa)

Fraction of questions whose committed answer is correct, averaged over the
tight and loose budgets and four trajectory rotations. Coefficient 1.0.
Reference (held-out): 0.735 / 0.410 / 0.356.

## Benefit: pass_rate (math500_l5, olympiad, gpqa)

Fraction of questions where at least one paid-for answer is correct, i.e.
pass@k at a matched token budget, the paper's headline quantity. Coefficient
1.0 (0.5 on gpqa). Reference (held-out): 0.810 / 0.474 / 0.638. The paper's
direction holds: higher than vanilla full-CoT sampling (0.705 / 0.424 / 0.415)
and final-answer resampling (0.664 / 0.416 / 0.381) at the same budgets.

## Constraint: token budget

Each question has a fixed budget (8192 / 32768 tokens for math500_l5 and gpqa,
16384 / 65536 for olympiad). The evaluator counts every generated token and
never serves beyond the budget; `tokens_tight` / `tokens_loose` report the
spend (diagnostic, coefficient 0). Fixed model, prompts, decoding and sample
pool; committed answers must be answers the method paid for.

## Diagnostics

`accuracy_tight`, `accuracy_loose`, `pass_rate_tight`, `pass_rate_loose`,
`tokens_tight`, `tokens_loose` (coefficient 0).
