# Problem Definition

## Research Question

How can a reasoning language model spend inference-time compute more efficiently on difficult math and science questions? The problem is to improve the chance that at least one sampled answer is correct while keeping the generated-token budget low enough for practical use.

## Why It Matters

Long reasoning traces can improve accuracy, but they are expensive because most generated tokens are intermediate reasoning rather than the final answer. A good solution makes inference-time scaling useful when latency or token budget is constrained.

## Success Criteria

A successful system should raise answer success rate or pass@k on challenging reasoning benchmarks and report its generated-token cost. Improvements should not come only from using a larger model, more questions, or unbounded extra samples.
