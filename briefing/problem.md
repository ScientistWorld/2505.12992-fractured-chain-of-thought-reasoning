# Problem Definition

## Research Question

A reasoning language model answers a hard question by first writing a long
chain of thought and then a final answer. Thinking tokens dominate the cost.
Given a fixed generation budget per question, how should the budget be spent
across the model's reasoning so that the answer finally given is correct as
often as possible, and so that the set of answers produced covers the correct
one as often as possible?

The model, its prompts and its decoding settings are fixed. What a method
controls is the *allocation* of generated tokens (how many reasoning attempts,
how far to let each one think, when and how often to ask for a final answer)
and the *aggregation* of the answers it obtained into one committed answer.

## Why It Matters

Long reasoning improves accuracy but is expensive, and sampling several long
reasoning attempts multiplies the cost. A method that reaches a correct answer
with fewer generated tokens makes inference-time scaling usable when latency or
cost is constrained.

## Success Criteria

At the same per-question token budget as competing methods:

- the committed answer is correct more often (accuracy), and
- at least one answer the method paid for is correct more often (pass rate,
  i.e. pass@k at a matched budget),

on math competition problems (MATH500 Level 5, olympiad problems) and on
graduate-level science multiple choice (GPQA Diamond), with the same fixed
model. Gains must not come from a bigger model, from extra generations that are
not paid for, or from answers that were not produced by the model.
