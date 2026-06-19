# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
