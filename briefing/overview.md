# Overview

- **Paper ID:** 2505.12992
- **Title:** Fractured Chain-of-Thought Reasoning
- **Domain:** LLM reasoning / inference-time scaling
- **TL;DR:** The paper shows that sampling answers from partial chain-of-thought prefixes can improve reasoning accuracy per generated token.

## Short Summary

The paper studies how to allocate inference-time compute for long-CoT reasoning models. It finds that full reasoning traces are not always necessary: partial reasoning prefixes can still lead to correct final answers. Fractured Sampling formalizes this by sampling across independent trajectories, final-answer diversity, and intermediate reasoning depth. The reported results show improved pass@k versus token budget across math and science reasoning benchmarks.

## Key Results

- On five reasoning benchmarks, depth-based sampling produced steeper pass@k gains versus token budget than sampling only more full trajectories or more final answers.
- In the reported Best-of-N table for DS-R1-Qwen-7B, using the last four depth positions with four answers improved average accuracy from 60.4% to 70.8%.
- The early-stopping variant reduced average tokens by about 20% while preserving accuracy in the reported Table 2 settings.
