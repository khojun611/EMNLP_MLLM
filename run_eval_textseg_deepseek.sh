#!/bin/bash
python eval_textseg_test.py \
    --checkpoint work_dirs/textseg_deepseek/TextSeg-val_best.pth \
    --model-type vit_l \
    --im-dir /workspace/Hi-SAM/datasets/TextSeg/test_images \
    --gt-dir /workspace/Hi-SAM/datasets/TextSeg/test_gt \
    --gt-ext .png \
    --gt-suffix _maskfg \
    --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test_deepseek \
    --text-encoder clip \
    --text-mode progressive \
    --text-prompt-len 12 \
    --text-fusion gated \
    --save-dir results/textseg_deepseek/masks
