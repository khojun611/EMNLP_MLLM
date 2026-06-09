#!/bin/bash
python eval_textseg_test.py \
    --checkpoint work_dirs/TextSeg-val_best_progressive.pth \
    --model-type vit_l \
    --im-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test \
    --gt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/seg_test \
    --gt-ext .png \
    --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test_gemini \
    --text-encoder clip \
    --text-mode progressive \
    --save-dir results/progressive2/masks \
    --save-text-attn-dir results/progressive2/attn_maps \
    --save-text-token-attn-dir results/progressive2/token_attn
