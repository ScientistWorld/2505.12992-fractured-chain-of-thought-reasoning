# Scientist Constraints

## Model

Use the provided Qwen3-1.7B checkpoint path, `data/downloads/Qwen3-1.7B`, for the scaled reproduction benchmark unless an experiment explicitly defines another fixed model. The paper's claim is about inference-time allocation, so switching to a larger or stronger model would confound method improvements with model scaling.

## Data

Use the tracked benchmark files under `data/benchmarks/` and the same split selected by the experiment. Do not add external math training or test examples, and do not tune on the evaluated examples.

## Inference Budget

Report generated-token cost using `scripts/evaluate.sh`. Any improvement must be judged jointly by `success_rate` and `avg_generated_tokens`; increasing candidate count, maximum tokens, or response length is only valid if the resulting token metric remains competitive.

## Output Contract

Methods must write artifacts in the same structure consumed by `eval/evaluate_fractured.py`: per-example candidate answers, ground-truth answer, and token counts. The evaluator must remain independent of `method/`.

## Compliance Checklist

- [ ] Uses `data/downloads/Qwen3-1.7B` for `scaled_math500_passk_cost`
- [ ] Uses only the tracked benchmark split for evaluation
- [ ] Does not train or tune on evaluated examples
- [ ] Reports both `success_rate` and `avg_generated_tokens`
- [ ] Evaluation runs through `scripts/evaluate.sh`
