#!/bin/bash
set -e

cd /workspace/Hi-SAM

CHECKPOINT=/workspace/Hi-SAM/pretrained_checkpoint/sam_tss_l_textseg.pth
IM_DIR=/workspace/Hi-SAM/MLT_S/validation_images_new
GT_DIR=/workspace/Hi-SAM/MLT_S/255_test
TEXT_PROMPT_DIR=/workspace/Hi-SAM/MLT_S/validation_images_new_gpt
SAVE_DIR=/workspace/Hi-SAM/results/mlts_pretrained_sam_tss_l_textseg/masks

mkdir -p "$SAVE_DIR"

echo "============================================"
echo "  Hi-SAM (SAM-TSS ViT-L, TextSeg-pretrained) on MLT_S"
echo "  checkpoint: $CHECKPOINT"
echo "  im-dir:     $IM_DIR"
echo "  gt-dir:     $GT_DIR"
echo "  prompt-dir: $TEXT_PROMPT_DIR"
echo "  save-dir:   $SAVE_DIR"
echo "============================================"

CUDA_VISIBLE_DEVICES=0 python eval_textseg_test.py \
    --checkpoint "$CHECKPOINT" \
    --model-type vit_l \
    --im-dir "$IM_DIR" \
    --gt-dir "$GT_DIR" \
    --gt-ext .png \
    --text-prompt-dir "$TEXT_PROMPT_DIR" \
    --text-encoder clip \
    --text-mode progressive \
    --text-prompt-len 12 \
    --text-fusion gated \
    --save-dir "$SAVE_DIR"

echo ""
echo "Done. Predicted masks saved to: $SAVE_DIR"
