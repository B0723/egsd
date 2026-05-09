#!/bin/bash

cd /home/sankuai/buyixin02/egsd/eval

BASE_MODEL="/home/sankuai/buyixin02/egsd/model/Qwen3-1.7B"
OUTPUT_DIR="/home/sankuai/buyixin02/egsd/output/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005"

# evaluate checkpoints 70 to 95 (step 5)
for STEP in 70 75 80 85 90 95; do
    FINETUENED_MODEL="${OUTPUT_DIR}/checkpoint-${STEP}"
    echo "=========================================="
    echo "Evaluating checkpoint-${STEP}"
    echo "=========================================="
    NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 python evaluate_math.py \
        --base_model "$BASE_MODEL" \
        --dataset "aime24" \
        --val_n 12 \
        --temperature 1.0 \
        --tensor_parallel_size 4 \
        --checkpoint_dir "$FINETUENED_MODEL"
    wait
done
