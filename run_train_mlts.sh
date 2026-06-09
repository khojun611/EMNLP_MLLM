#!/bin/bash
set -e

cd /workspace/Hi-SAM

# ============================================
# Hi-SAM (SAM-TS) baseline training on MLT_S
# - pixel-level stroke segmentation
# - no text prompt / no hierarchical detection
# ============================================

NUM_GPUS=${NUM_GPUS:-1}
MODEL_TYPE=${MODEL_TYPE:-vit_l}
SAM_CKPT=/workspace/Hi-SAM/pretrained_checkpoint/sam_vit_l_0b3195.pth
OUTPUT_DIR=/workspace/Hi-SAM/work_dirs/sam_ts_l_mlts
MAX_EPOCH=${MAX_EPOCH:-70}
BATCH_SIZE=${BATCH_SIZE:-1}

mkdir -p "$OUTPUT_DIR"

echo "============================================"
echo "  Train SAM-TS on MLT_S"
echo "  GPUs:        $NUM_GPUS"
echo "  model-type:  $MODEL_TYPE"
echo "  checkpoint:  $SAM_CKPT"
echo "  output:      $OUTPUT_DIR"
echo "  max-epoch:   $MAX_EPOCH"
echo "  batch-size:  $BATCH_SIZE (per GPU)"
echo "============================================"

python -m torch.distributed.launch --nproc_per_node=$NUM_GPUS train.py \
    --checkpoint "$SAM_CKPT" \
    --model-type "$MODEL_TYPE" \
    --output "$OUTPUT_DIR" \
    --train_datasets mlts_train \
    --val_datasets mlts_val \
    --batch_size_train "$BATCH_SIZE" \
    --max_epoch_num "$MAX_EPOCH" \
    --find_unused_params

echo ""
echo "Done. Checkpoints saved to: $OUTPUT_DIR"
