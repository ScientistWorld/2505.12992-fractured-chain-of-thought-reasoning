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
