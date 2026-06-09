#!/bin/bash
python eval_textseg_test.py \
    --checkpoint work_dirs/mlts_fusion_gated/MLT_S-val_best.pth \
    --model-type vit_l \
    --im-dir /workspace/Hi-SAM/MLT_S/validation_images_new \
    --gt-dir /workspace/Hi-SAM/MLT_S/255_test \
    --gt-ext .png \
    --text-prompt-dir /workspace/Hi-SAM/MLT_S/validation_images_new_gpt \
    --text-encoder clip \
    --text-mode progressive \
    --text-prompt-len 12 \
    --text-fusion gated \
    --save-dir results/mlts_fusion_gated/masks \
    --save-text-attn-dir results/mlts_fusion_gated/attn_maps \
    --save-text-token-attn-dir results/mlts_fusion_gated/token_attn
