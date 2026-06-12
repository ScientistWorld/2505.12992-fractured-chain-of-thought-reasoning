# Evaluation

## Metrics

- **success_rate**: fraction of benchmark questions for which at least one candidate answer in the evaluated candidate set is correct. Higher is better.
- **avg_generated_tokens**: average number of generated tokens consumed per question for the evaluated candidate set. Lower is better.

## Baselines and Targets

The reference baseline is standard full-reasoning sampling. The target is an inference procedure that improves the accuracy-cost tradeoff on the same questions with the same model family and decoding settings.

## Evaluation Protocol

Run the method to write a JSON artifact containing candidate solutions and token counts, then run `scripts/evaluate.sh <artifact>`. The evaluator parses final answers, verifies them against the benchmark answers, and writes `scoring/scores.json`. The default scaled reproduction evaluates a fixed prefix of MATH500 examples with a fixed random seed.
