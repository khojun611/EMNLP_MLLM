#!/bin/bash
# TextSeg + GPT MLLM cues, training on host paths.
#
# Images/GT: Hi-SAM's local copy (./datasets/TextSeg/{train,val}_{images,gt})
#            resolved automatically because train.py's `textseg_train` /
#            `textseg_val` configs use relative `./datasets/TextSeg/...` paths.
# GPT cues : detectron2 dataset folder (unchanged from before).
#
# Run from the Hi-SAM root directory so the relative dataset paths resolve.

cd "$(dirname "$0")"  # ensure CWD = Hi-SAM root

python train.py \
    --checkpoint /workspace/Hi-SAM/pretrained_checkpoint/sam_tss_h_textseg.pth \
    --model-type vit_h \
    --train_datasets textseg_train \
    --val_datasets textseg_val \
    --train_text_prompt_dir /workspace/detectron2/projects/PointRend/dataset/Textseg/train_gpt \
    --val_text_prompt_dir   /workspace/detectron2/projects/PointRend/dataset/Textseg/valid_gpt \
    --debug_text_feed \
    --debug_text_every 20 \
    --text_encoder clip \
    --text_mode progressive \
    --text_prompt_len 12 \
    --text_fusion gated \
    --output work_dirs/textseg_gpt_v2/
