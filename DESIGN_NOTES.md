> **Superseded (iteration 11).** This describes the previous, artifact-scoring gym. The current design, evaluation and checks are in `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for copy-paste mistakes. The train script writes `scoring/scores_train.json` through `eval/train/evaluate.py`; the test script writes `scoring/scores_test.json` through `eval/test/evaluate.py`.
- Checked for train/test cross-import leakage. The held-out evaluator does not import train code; its only train dependency is reading `scores_train.json` to require the same method keys on the test slice.
- Confirmed the split evaluators read already-generated method artifacts rather than rerunning the method inline.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs remain.
- Ran `bash -n` on both split evaluation scripts.

## Changed

- Added metric triangulation to both `eval/train/evaluate.py` and `eval/test/evaluate.py`:
  - `candidate_correct_rate` measures the mean correctness of compared candidates, so a method cannot rely only on one lucky pass@k hit.
  - `answer_diversity` measures parsed-answer spread across compared candidates. It is intentionally low-weight because diversity alone is gameable, but it helps detect collapsed sampling when paired with correctness.
  - `success_per_10k_tokens` rewards the paper's accuracy-cost quantity directly without using hardware-dependent runtime.
- Added required metric descriptions and coefficients for the new metrics in `scoring/reference.json`, while preserving the existing paper-reported reference values under `results`.
- Replaced fixed filename checks in `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with lightweight artifact discovery under `outputs/fractured/*.json`, using artifact metadata or sample `data_name` to map artifacts to experiments. Explicit path arguments still work.
- Updated split script discovery to combine multiple artifact shards for the same experiment into `tmp/eval_inputs/<experiment>.json` before scoring. This avoids silently overwriting an earlier MATH500 shard when both `results.json` and `math500_slice2_results.json` are present.
- Added a bounded numeric tail fallback to both split evaluators after the first real run showed AIME samples with visible unboxed final answers being scored as all incorrect. `math_verify` remains the primary verifier; the fallback only supplies additional parsed numeric candidates from answer-like tail text.
- Changed split selection to alternate by stable dataset `idx` when present, falling back to hashed identity only for unindexed samples. The second real run showed the hash split put all AIME correct samples on the held-out side, saturating visible train correctness at zero. The visible train side uses the odd-indexed half so AIME25 `success_rate` discriminates methods during development.

## Runtime Concerns for Next Iteration

- The legacy one-shot evaluator `eval/evaluate_fractured.py` still emits only `success_rate` and `avg_generated_tokens`; this pass was scoped to the split-specific evaluators. If the runner continues to compare `scoring/scores.json` against the expanded `reference.json`, align that evaluator in a later source pass.
- `answer_diversity` should not be interpreted as an independent quality metric. A random-answer shortcut can increase it, so its coefficient is small and it must be read with `success_rate` and `candidate_correct_rate`.
- Very small AIME25 slices may make train/test gaps noisy. The split is still useful because it is paired with MATH500 and multiple metric angles, but runner results should check for saturation or all-zero candidate-correctness.
- The split still assumes the standard fractured-output artifact schema with `solution`, `token_counts`, and optional `trajectory_token_counts`. A future method can differ internally, but it must export that schema for the split evaluators to score it.
