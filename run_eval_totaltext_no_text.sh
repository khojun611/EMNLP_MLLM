#!/bin/bash
python eval_textseg_test.py \
    --checkpoint pretrained_checkpoint/sam_tss_h_totaltext.pth \
    --model-type vit_h \
    --im-dir /workspace/detectron2/projects/PointRend/dataset/total-text/Images/Test \
    --gt-dir /workspace/detectron2/projects/PointRend/dataset/total-text/label/Test_255 \
    --gt-ext .png \
    --text-encoder clip \
    --text-mode progressive \
    --save-dir results/totaltext_baseline/masks \
    --save-text-attn-dir results/totaltext_baseline/attn_maps \
    --save-text-token-attn-dir results/totaltext_baseline/token_attn
