#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

python method/fractured_sampling.py \
  --data_name math500_level5 \
  --num_test_sample 6 \
  --model_name_or_path data/downloads/Qwen3-1.7B \
  --output_dir outputs/fractured \
  --output_name results.json \
  --n_sampling 2 \
  --num_think_chunks 4 \
  --num_solutions_per_chunk 1 \
  --max_tokens_per_call 1536 \
  --max_tokens_per_solution 384 \
  --temperature 0.6 \
  --top_p 0.95 \
  --seed 0

bash scripts/evaluate.sh outputs/fractured/results.json scaled_math500_l5_passk_cost
