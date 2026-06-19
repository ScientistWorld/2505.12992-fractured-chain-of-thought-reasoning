# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 23:31] - method_runs
- Implemented a local fractured-sampling runner and independent evaluator.
- First GPU smoke test executed the paper's core algorithm end to end.

### [2026-06-19 06:31] - core_claim
- Scaled MATH500 reproduction showed higher pass-style success for fractured sampling while using fewer generated tokens than full-CoT trajectory sampling.
- Validation passes with both benefit and token-cost constraint metrics.

### [2026-06-19 06:34] - core_claim
- Prepared a registered AIME25 extension job to test whether the accuracy-cost result transfers beyond the current MATH500 target.
