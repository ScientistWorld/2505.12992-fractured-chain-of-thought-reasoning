# Paper's Method

## Key Contribution

The paper introduces Fractured Sampling, an inference-time strategy for reasoning LLMs that samples not only across independent full chain-of-thought trajectories and final answers, but also across intermediate depths of a generated reasoning trace.

## Approach

For an input question, the model first samples one or more long reasoning trajectories. Each trajectory's thinking portion is split into equal token-count segments. For each partial prefix, the method terminates the thinking segment and asks the same model to generate a final answer from that intermediate state. The candidate answers are organized along three axes: independent reasoning trajectories `n`, final solutions per prefix `m`, and reasoning-depth prefixes `H`. Evaluation aggregates these candidates with pass@k or best-of-N style metrics and tracks generated-token cost.

## Main Claims

Primary claim: sampling across intermediate reasoning depths gives a better pass-rate versus token-budget tradeoff than allocating the same effort only to more full trajectories or more final answers.

Secondary claims: truncated reasoning can often match full-chain accuracy at lower cost; later reasoning prefixes are generally more accurate than earlier prefixes; repeated predictions across depth can be used as an early stopping signal that preserves accuracy while reducing tokens.
