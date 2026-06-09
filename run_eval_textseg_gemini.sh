#!/bin/bash
python eval_textseg_test.py \
    --checkpoint work_dirs/textseg_gemini/TextSeg-val_best.pth \
    --model-type vit_l \
    --im-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test \
    --gt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/seg_test \
    --gt-ext .png \
    --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test_gemini \
    --text-encoder clip \
    --text-mode progressive \
    --save-dir results/textseg_gemini/masks \
    --save-text-attn-dir results/textseg_gemini/attn_maps \
    --save-text-token-attn-dir results/textseg_gemini/token_attn
