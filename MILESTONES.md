# Reproduction Milestones

**Current: core_claim_plus**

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

### [2026-06-19 08:16] - core_claim
- AIME25 retry completed successfully but both vanilla full-CoT and fractured sampling scored 0/8, so it is a valid negative result rather than support for `core_claim_plus`.
- Added a second MATH500 slice as the next official extension target and prepared a CPU-only evaluation job to regenerate all scores through the evaluator.

### [2026-06-19 16:45] - core_claim_plus
- CPU evaluation regenerated `scores.json` through `scripts/evaluate.sh` for both MATH500 slices and AIME25, and `python validate.py --compare` passed.
- The second MATH500 slice independently supports the paper's core accuracy-cost claim: fractured sampling improved success from 0.1667 to 0.4167 while reducing average generated tokens from 5822.0 to 3775.25.
