#!/bin/bash
# Inference + IoU evaluation for the newly trained TextSeg+GPT model.
# Uses Hi-SAM's local TextSeg test set (./datasets/TextSeg/test_*),
# GPT cues from detectron2 dataset folder.

cd "$(dirname "$0")"  # ensure CWD = Hi-SAM root

python eval_textseg_test.py \
    --checkpoint work_dirs/textseg_gpt_v2/TextSeg-val_best.pth \
    --model-type vit_h \
    --im-dir /workspace/Hi-SAM/datasets/TextSeg/test_images \
    --gt-dir /workspace/Hi-SAM/datasets/TextSeg/test_gt \
    --gt-ext .png \
    --gt-suffix _maskfg \
    --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test_gpt \
    --text-encoder clip \
    --text-mode progressive \
    --text-prompt-len 12 \
    --text-fusion gated \
    --save-dir results/textseg_gpt_v2/masks \
    --save-text-attn-dir results/textseg_gpt_v2/attn_maps \
    --save-text-token-attn-dir results/textseg_gpt_v2/token_attn
