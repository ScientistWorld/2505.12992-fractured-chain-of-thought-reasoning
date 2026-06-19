#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

rm -f scoring/scores.json
rm -f outputs/fractured/results.json outputs/fractured/math500_slice2_results.json outputs/fractured/aime25_results.json

bash scripts/method.sh \
  --data_name math500 \
  --num_test_sample 16 \
  --start_index 0 \
  --model_name_or_path data/downloads/Qwen3-1.7B \
  --output_dir outputs/fractured \
  --output_name results.json \
  --n_sampling 4 \
  --num_think_chunks 4 \
  --num_solutions_per_chunk 1 \
  --max_tokens_per_call 1536 \
  --max_tokens_per_solution 384 \
  --temperature 0.6 \
  --top_p 0.95 \
  --seed 0 \
  --experiment_name scaled_math500_passk_cost

bash scripts/method.sh \
  --data_name math500 \
  --num_test_sample 12 \
  --start_index 16 \
  --model_name_or_path data/downloads/Qwen3-1.7B \
  --output_dir outputs/fractured \
  --output_name math500_slice2_results.json \
  --n_sampling 4 \
  --num_think_chunks 4 \
  --num_solutions_per_chunk 1 \
  --max_tokens_per_call 1536 \
  --max_tokens_per_solution 384 \
  --temperature 0.6 \
  --top_p 0.95 \
  --seed 17 \
  --experiment_name scaled_math500_second_slice_passk_cost

bash scripts/method.sh \
  --data_name aime25 \
  --num_test_sample 8 \
  --start_index 0 \
  --model_name_or_path data/downloads/Qwen3-1.7B \
  --output_dir outputs/fractured \
  --output_name aime25_results.json \
  --n_sampling 4 \
  --num_think_chunks 4 \
  --num_solutions_per_chunk 1 \
  --max_tokens_per_call 1536 \
  --max_tokens_per_solution 384 \
  --temperature 0.6 \
  --top_p 0.95 \
  --seed 23 \
  --experiment_name scaled_aime25_passk_cost

python validate.py --compare
