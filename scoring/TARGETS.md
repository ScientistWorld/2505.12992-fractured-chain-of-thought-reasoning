# Evaluation Targets

## Primary: scaled_math500_passk_cost

Measures whether the evaluated system produces at least one correct answer among the compared candidates on the MATH500 slice.

- **Metric**: `success_rate` (higher is better)
- **How to run**: `bash scripts/evaluate.sh <artifact.json> scaled_math500_passk_cost`

## Constraint: scaled_math500_passk_cost

Measures the generated-token budget required to obtain those candidates. This guards against trivial gains from simply producing longer or more numerous responses.

- **Metric**: `avg_generated_tokens` (lower is better)
- **How to run**: `bash scripts/evaluate.sh <artifact.json> scaled_math500_passk_cost`

## Extension: scaled_math500_second_slice_passk_cost

Repeats the MATH500 success-rate and generated-token accounting on a non-overlapping evaluation slice. This checks that the result is not isolated to the first sampled subset.

- **Metric**: `success_rate` (higher is better)
- **Constraint**: `avg_generated_tokens` (lower is better)
- **How to run**: `bash scripts/evaluate.sh <artifact.json> scaled_math500_second_slice_passk_cost`

## Extension: scaled_aime25_passk_cost

Applies the same success-rate and generated-token accounting to AIME25, a harder olympiad-style benchmark reported in the paper's early-stopping table.

- **Metric**: `success_rate` (higher is better)
- **Constraint**: `avg_generated_tokens` (lower is better)
- **How to run**: `bash scripts/evaluate.sh <artifact.json> scaled_aime25_passk_cost`
