# Progress

## What Works

- Paper analyzed and authors' code cloned to `method/upstream`.
- Released benchmark JSONL files copied into `data/benchmarks` so data loading is independent of `method/`.
- Implemented a local fractured-sampling runner in `method/fractured_sampling.py`.
- Implemented independent evaluation in `eval/evaluate_fractured.py`.

## Results

First GPU test job completed successfully on 2026-06-12. On 6 MATH500 Level 5 questions with Qwen3-1.7B, `n=2`, `H=4`, `m=1`, both vanilla full-CoT and fractured sampling reached 0.1667 success. This establishes that the actual method runs end to end, but it does not support the core claim because fractured sampling did not improve success on that tiny, hard subset.

## Remaining

- Re-run the more informative single-axis comparison with corrected token accounting: `n=4`, `H=4` on mixed MATH500 examples, comparing four full trajectories against four depth candidates from one trajectory.
- If the scaled core claim is not supported, increase sample count, token limit, or switch to the closer DeepSeek-R1-Distill-Qwen-1.5B model.
- Add more settings after the core claim works.

## Issues

- The exact main-figure pass@k values are plotted rather than tabulated in the paper markdown. `scoring/reference.json` therefore uses the closest tabulated MATH500 accuracy-token reference from Table 2 while the reproduction records scaled results separately under the same accuracy-cost metric contract.
- The first evaluator version undercounted vanilla token cost when aggregating multiple full trajectories. This was fixed before the second job by counting total generated tokens for the compared candidate set.
- After the second job, I found that fractured-sampling token cost was missing the one-time thinking-prefix generation cost. The method artifact now records full, thinking, and final-solution token counts separately, and the evaluator uses `C_thinking + H * C_solution` style accounting for the fractured side. A new job is pending to regenerate `scores.json` with this corrected constraint metric.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The first reproduction uses Qwen3-1.7B because it is already available in the shared model cache and is one of the paper's appendix validation models. The main text primarily reports DeepSeek-R1 family models.
- The first job scaled down from the paper's `n=16`, `H=16`, `m=4`, and `max_tokens=32768` to `n=2`, `H=4`, `m=1`, and shorter token limits to fit a smoke-test GPU job. The fractured sampling procedure itself is unchanged.
