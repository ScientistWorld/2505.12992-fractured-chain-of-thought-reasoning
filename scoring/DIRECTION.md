# Research Direction

## Research Problem

This benchmark studies inference-time scaling for reasoning language models. The research question is how to allocate a fixed generation budget so that a model is more likely to produce at least one correct answer without retraining.

## Core Contribution

The paper's contribution is a family of sampling strategies that varies where candidate answers are generated within a reasoning process. Future work should improve this accuracy-cost trade-off by changing inference-time sampling, candidate allocation, stopping, or answer-selection behavior.

## Approach Scope

In-bounds changes include different allocations across candidate count, reasoning depth, final-answer diversity, stopping rules, answer aggregation, or lightweight scoring of already generated candidates. The base model and benchmark data should remain fixed for comparable scores.

## Out of Bounds

Replacing the problem with fine-tuning, external retrieval, supervised training on the test distribution, or simply switching to a larger model is out of scope. Those changes may improve accuracy but do not test the paper's central claim about efficient inference-time reasoning allocation.
