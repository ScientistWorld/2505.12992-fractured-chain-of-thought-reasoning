# Fractured Chain-of-Thought Reasoning

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.12992"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.12992-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.12992](https://arxiv.org/abs/2505.12992) |
|:---|:---|
| **Domain** | LLM reasoning / inference-time scaling |
| **TL;DR** | The paper shows that sampling answers from partial chain-of-thought prefixes can improve reasoning accuracy per generated token. |

## Summary

The paper studies how to allocate inference-time compute for long-CoT reasoning models. It finds that full reasoning traces are not always necessary: partial reasoning prefixes can still lead to correct final answers. Fractured Sampling formalizes this by sampling across independent trajectories, final-answer diversity, and intermediate reasoning depth. The reported results show improved pass@k versus token budget across math and science reasoning benchmarks.

## Problem

How can a reasoning language model spend inference-time compute more efficiently on difficult math and science questions? The problem is to improve the chance that at least one sampled answer is correct while keeping the generated-token budget low enough for practical use.

## The paper's method

The paper introduces Fractured Sampling, an inference-time strategy for reasoning LLMs that samples not only across independent full chain-of-thought trajectories and final answers, but also across intermediate depths of a generated reasoning trace.

## Key results of the paper

- On five reasoning benchmarks, depth-based sampling produced steeper pass@k gains versus token budget than sampling only more full trajectories or more final answers.
- In the reported Best-of-N table for DS-R1-Qwen-7B, using the last four depth positions with four answers improved average accuracy from 60.4% to 70.8%.
- The early-stopping variant reduced average tokens by about 20% while preserving accuracy in the reported Table 2 settings.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +117.1 |
| `gpt-5.6-luna-xhigh` | +92.7 |
| `gpt-5.5-xhigh` | +90.7 |
| `gpt-5.6-terra-xhigh` | +80.9 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2505.12992 --mode innovate --agent claude-code
sw evaluate 2505.12992
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

