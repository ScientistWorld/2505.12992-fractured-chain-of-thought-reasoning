# Research Direction

## Research Problem

Inference-time compute allocation for a long chain-of-thought reasoning model:
with a fixed token budget per question, how to distribute generation across
independent reasoning attempts, reasoning depth, and repeated final answers, and
how to turn the answers obtained into one committed answer.

## Core Contribution

The paper's contribution is to sample answers along an additional axis of the
reasoning process and to show that this gives more correct-answer coverage per
token. Improvements in this gym change allocation and aggregation policies over
the same fixed pool of model generations.

## Approach Scope

In bounds: adaptive allocation across trajectories, depths and answers;
stopping rules; answer aggregation and selection (weighting, agreement,
features of the bought text such as length or truncation); statistics or small
non-neural models learned from the visible split.

## Out of Bounds

Running another model (or the same model) privately, changing prompts or
decoding, using answers not produced by the model, fine-tuning, external
retrieval, or question-specific knowledge.
