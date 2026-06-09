#!/bin/bash
python eval_textseg_test.py \
    --checkpoint work_dirs/textseg_gpt2/TextSeg-val_best.pth \
    --model-type vit_h \
    --im-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test \
    --gt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/seg_test \
    --gt-ext .png \
    --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test_gpt \
    --text-encoder clip \
    --text-mode progressive \
    --text-prompt-len 12 \
    --save-dir results/textseg_gpt2/masks \
    --save-text-attn-dir results/textseg_gpt2/attn_maps \
    --save-text-token-attn-dir results/textseg_gpt2/token_attn
