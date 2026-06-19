# Scientist Constraints

## Model

Use the provided Qwen3-1.7B checkpoint path, `data/downloads/Qwen3-1.7B`, for the scaled reproduction benchmark unless an experiment explicitly defines another fixed model. The paper's claim is about inference-time allocation, so switching to a larger or stronger model would confound method improvements with model scaling.

## Data

Use the tracked benchmark files under `data/benchmarks/` and the same split selected by the experiment. Do not add external math training or test examples, and do not tune on the evaluated examples.

## Inference Budget

Report generated-token cost using `scripts/evaluate.sh`. Any improvement is judged primarily by `success_per_10k_tokens`, with raw `success_rate` and `avg_generated_tokens` retained as supporting metrics. Increasing candidate count, maximum tokens, or response length is only valid if the token-normalized success metric remains competitive.

## Output Contract

Methods must write artifacts in the JSON structure consumed by `scripts/evaluate.sh`: per-example candidate answers, ground-truth answer, and token counts. The evaluator must remain independent of `method/`.

## Compliance Checklist

- [ ] Uses `data/downloads/Qwen3-1.7B` for `scaled_math500_passk_cost`
- [ ] Uses only the tracked benchmark split for evaluation
- [ ] Does not train or tune on evaluated examples
- [ ] Reports `success_per_10k_tokens`, `success_rate`, and `avg_generated_tokens`
- [ ] Evaluation runs through `scripts/evaluate.sh`
