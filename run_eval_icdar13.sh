#!/bin/bash
python eval_textseg_test.py \
    --checkpoint work_dirs/icdar13_gemini/ICDAR13-test_best.pth \
    --model-type vit_l \
    --im-dir /workspace/detectron2/projects/PointRend/dataset/icdar13_final/ICDAR_test \
    --gt-dir /workspace/detectron2/projects/PointRend/dataset/icdar13_final/ICDAR_seg_test_255 \
    --gt-ext .png \
    --gt-prefix gt_ \
    --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/icdar13_final/ICDAR_test_gemini \
    --text-encoder clip \
    --text-mode progressive \
    --save-dir results/icdar13/masks \
    --save-text-attn-dir results/icdar13/attn_maps \
    --save-text-token-attn-dir results/icdar13/token_attn
