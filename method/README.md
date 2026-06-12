# Fractured Chain-of-Thought Reproduction

This directory contains the paper method implementation and the authors' released
repository under `method/upstream` for traceability.

The local runner `fractured_sampling.py` implements the same inference-time
procedure used by the paper:

1. sample one or more full long-CoT trajectories from a reasoning LLM;
2. split each generated thinking trace into equal token-count prefixes;
3. append `</think>` at each prefix and sample final answers from those partial
   reasoning states;
4. store all candidates in an `n x H x m` structure for pass/fail evaluation.

The default scaled run uses Qwen3-1.7B from `data/downloads/Qwen3-1.7B` and the
released MATH500 Level 5 benchmark in `data/benchmarks`.
