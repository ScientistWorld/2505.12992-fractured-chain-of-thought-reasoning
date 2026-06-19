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

### [2026-06-19 07:45] - core_claim
- Cancelled the first AIME25 extension attempt after infrastructure preemption left it at 0/15 processed examples for the full job window.
- Added checkpoint/resume support to the method runner and prepared an 8-example AIME25 retry under the same scaled fractured-sampling protocol.
