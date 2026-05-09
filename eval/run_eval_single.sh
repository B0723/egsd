#!/bin/bash

cd /home/sankuai/buyixin02/egsd/eval

BASE_MODEL="/home/sankuai/buyixin02/egsd/model/Qwen3-1.7B"
FINETUENED_MODEL="/home/sankuai/buyixin02/egsd/output/qwen31b_empo_k8/checkpoint-65"

if [ -z "$FINETUENED_MODEL" ]; then
    echo "Usage: bash run_eval_single.sh <checkpoint_dir>"
    echo "Example: bash run_eval_single.sh /home/sankuai/buyixin02/egsd/output/qwen31b_empo_k8/checkpoint-100"
    exit 1
fi

echo "=========================================="
echo "Evaluating: $FINETUENED_MODEL"
echo "=========================================="

NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 python evaluate_math.py \
    --base_model "$BASE_MODEL" \
    --dataset "aime24" \
    --val_n 12 \
    --temperature 1.0 \
    --tensor_parallel_size 4 \
    --checkpoint_dir "$FINETUENED_MODEL"
