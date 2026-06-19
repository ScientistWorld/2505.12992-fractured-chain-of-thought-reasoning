# Evaluation

## Metrics

- **success_per_10k_tokens**: task success normalized by generated-token cost, computed as `success_rate / avg_generated_tokens * 10000`. This is the primary gym metric because the benchmark rewards solving questions with fewer generated tokens.
- **success_rate**: fraction of benchmark questions for which at least one candidate answer in the evaluated candidate set is correct. Higher is better.
- **avg_generated_tokens**: average number of generated tokens consumed per question for the evaluated candidate set. Lower is better.
- **candidate_correct_rate**: fraction of generated candidates whose final answer is correct. Higher is better, but it is a supporting metric rather than the headline pass-style metric.
- **answer_diversity**: fraction of distinct normalized final answers among candidates. This is diagnostic only in the default scoring because diversity without correctness can be gamed.

## Baselines and Targets

The reference baseline is standard full-reasoning sampling. The target is an inference procedure that improves `success_per_10k_tokens` on the same questions with the same model family and decoding settings, while preserving competitive raw `success_rate`.

## Evaluation Protocol

Run the method to write a JSON artifact containing candidate solutions and token counts, then run `scripts/evaluate.sh <artifact>`. The evaluator parses final answers, verifies them against the benchmark answers, computes the metrics above, and writes `scoring/scores.json`. The default scaled reproduction evaluates fixed held-out subsets of MATH500 and AIME25 with fixed seeds.
