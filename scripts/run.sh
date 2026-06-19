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
  --seed 17

bash scripts/evaluate.sh outputs/fractured/math500_slice2_results.json scaled_math500_slice2_passk_cost
