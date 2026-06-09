#!/bin/bash
python eval_textseg_test.py \
    --checkpoint work_dirs/totaltext_gemini/TextSeg-val_best.pth \
    --model-type vit_h \
    --im-dir /workspace/detectron2/projects/PointRend/dataset/total-text/Images/Test \
    --gt-dir /workspace/detectron2/projects/PointRend/dataset/total-text/label/Test_255 \
    --gt-ext .png \
    --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/total-text/Images/Test_gemini \
    --text-encoder clip \
    --text-mode progressive \
    --save-dir results/totaltext/masks \
    --save-text-attn-dir results/totaltext/attn_maps \
    --save-text-token-attn-dir results/totaltext/token_attn
