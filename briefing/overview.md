# Overview

- **Paper ID:** 2505.12992
- **Title:** Fractured Chain-of-Thought Reasoning
- **Domain:** LLM reasoning / inference-time scaling
- **TL;DR:** Answers drawn from partial chain-of-thought prefixes give more correct-answer coverage per generated token than sampling more full reasoning chains.

## Short Summary

The paper studies how to allocate inference-time compute for long-CoT reasoning
models along three axes: independent reasoning trajectories, final answers per
trajectory, and the depth at which reasoning is cut off before answering. It
reports log-linear pass@k-versus-token-budget scaling with the steepest slope
along the depth axis, on MATH500 Level 5, AIME24/25, AIMO2 and GPQA Diamond.

## This gym

Qwen3-1.7B (one of the paper's appendix models) with a frozen pool of
generations per question (8 trajectories, thinking up to 16k tokens, an answer
every 1024 thinking tokens and 4 at the end). Methods are policies that buy
thinking and answers from the pool under a per-question token budget and commit
one answer; they are scored on accuracy and pass rate at two budget levels on
held-out MATH500 L5, olympiad and GPQA questions.

## Key Results (gym, held-out split)

| method | MATH500 L5 acc / pass | olympiad acc / pass | GPQA acc / pass |
|---|---|---|---|
| Fractured sampling (reference) | 0.735 / 0.810 | 0.410 / 0.474 | 0.356 / 0.638 |
| Vanilla full-CoT sampling (n axis) | 0.679 / 0.705 | 0.416 / 0.424 | 0.316 / 0.415 |
| Final-answer resampling (m axis) | 0.642 / 0.664 | 0.387 / 0.416 | 0.287 / 0.381 |
