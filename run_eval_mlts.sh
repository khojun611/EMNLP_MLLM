#!/bin/bash
set -e

cd /workspace/Hi-SAM

# ============================================
# Hi-SAM (SAM-TS) evaluation / inference on MLT_S
#
# Usage:
#   bash run_eval_mlts.sh                # uses default CHECKPOINT below
#   CHECKPOINT=/path/to/your.pth bash run_eval_mlts.sh
#   MODE=demo  bash run_eval_mlts.sh     # save predicted mask PNGs only
#   MODE=eval  bash run_eval_mlts.sh     # compute fgIoU / F-score
# ============================================

NUM_GPUS=${NUM_GPUS:-1}
MODEL_TYPE=${MODEL_TYPE:-vit_l}
CHECKPOINT=${CHECKPOINT:-/workspace/Hi-SAM/work_dirs/sam_ts_l_mlts/best_model.pth}
MODE=${MODE:-eval}

IM_DIR=/workspace/Hi-SAM/MLT_S/validation_images_new
GT_DIR=/workspace/Hi-SAM/MLT_S/255_test
SAVE_DIR=/workspace/Hi-SAM/results/mlts_inference/masks

echo "============================================"
echo "  Hi-SAM eval on MLT_S"
echo "  mode:        $MODE"
echo "  GPUs:        $NUM_GPUS"
echo "  model-type:  $MODEL_TYPE"
echo "  checkpoint:  $CHECKPOINT"
echo "============================================"

if [ "$MODE" = "eval" ]; then
    # ----- Quantitative evaluation (fgIoU / F-score) -----
    python -m torch.distributed.launch --nproc_per_node=$NUM_GPUS train.py \
        --checkpoint "$CHECKPOINT" \
        --model-type "$MODEL_TYPE" \
        --val_datasets mlts_val \
        --eval

elif [ "$MODE" = "demo" ]; then
    # ----- Save predicted mask PNGs (sliding window) -----
    mkdir -p "$SAVE_DIR"
    CUDA_VISIBLE_DEVICES=0 python demo_hisam.py \
        --checkpoint "$CHECKPOINT" \
        --model-type "$MODEL_TYPE" \
        --input "$IM_DIR" \
        --output "$SAVE_DIR" \
        --patch_mode
    echo ""
    echo "Done. Predicted masks saved to: $SAVE_DIR"

else
    echo "Unknown MODE: $MODE  (use 'eval' or 'demo')"
    exit 1
fi
