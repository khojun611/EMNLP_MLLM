#!/bin/bash
python eval_textseg_test.py \
    --checkpoint /workspace/Hi-SAM/pretrained_checkpoint/sam_tss_l_textseg.pth \
    --model-type vit_l \
    --im-dir /workspace/Hi-SAM/MLT_S/validation_images_new \
    --gt-dir /workspace/Hi-SAM/MLT_S/255_test \
    --gt-ext .png \
    --text-prompt-dir /workspace/Hi-SAM/MLT_S/validation_images_new_gpt \
    --text-encoder clip \
    --text-mode progressive \
    --text-prompt-len 12 \
    --text-fusion gated \
    --save-dir results/mlts_pretrained/masks
