# Paper's Method

## Key Contribution

Fractured Sampling (Liao et al., 2025): an inference-time strategy for reasoning
LLMs that samples final answers not only across independent full
chain-of-thought trajectories (n axis) and repeated final answers (m axis), but
also across intermediate depths of each trajectory (H axis): the thinking is
stopped at a partial prefix and a final answer is drawn from that state.

## Approach (as implemented in `method/policies/fractured_sampling.py`)

For each question, under a per-question token budget:
1. sample a reasoning trajectory (read to its end, or as far as the budget
   allows while keeping room for its answers);
2. split its thinking into H = 4 equal token segments and draw one final answer
   from each prefix h/H (the last prefix is the whole trajectory, whose answer is
   the model's own continuation); prefixes map to the nearest point of the
   evaluator's 1024-token grid;
3. repeat with further trajectories while budget remains (n axis, H and m fixed,
   as in the paper's Figure 5);
4. pool all answers and commit the consensus (majority vote, ties to the deeper
   prefix).

## Main Claims

- Primary: at a matched token budget, sampling across reasoning depths gives
  higher pass@k than spending the budget on more full trajectories (n) or more
  final answers per trajectory (m) (Figures 4, 5, B.1, B.2).
- Truncated reasoning plus an answer often matches full reasoning at a given
  max-token budget (Figure 2).
- Later prefixes are more accurate than earlier ones (Figure 6); selecting among
  only the late prefixes ("H = -4") improves best-of-N accuracy (Table 1).
- Repeated predictions across depth can stop generation early with little loss
  (Table 2).
