# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Stopped at `core_claim` after validating the central accuracy-cost trade-off on a larger scaled MATH500 slice. Higher milestones would require broader benchmark/model coverage or closer-to-paper sampling scale.
