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
  --data_name gpqa \
  --num_test_sample 8 \
  --model_name_or_path data/downloads/Qwen3-1.7B \
  --output_dir outputs/fractured \
  --output_name gpqa_results.json \
  --n_sampling 4 \
  --num_think_chunks 4 \
  --num_solutions_per_chunk 1 \
  --max_tokens_per_call 1024 \
  --max_tokens_per_solution 256 \
  --temperature 0.6 \
  --top_p 0.95 \
  --seed 11

bash scripts/evaluate.sh outputs/fractured/gpqa_results.json scaled_gpqa_passk_cost
