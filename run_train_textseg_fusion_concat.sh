#!/bin/bash
python train.py \
    --checkpoint /workspace/Hi-SAM/pretrained_checkpoint/sam_tss_h_textseg.pth \
    --model-type vit_h \
    --train_datasets textseg_train \
    --val_datasets textseg_val \
    --train_text_prompt_dir /workspace/detectron2/projects/PointRend/dataset/Textseg/train_gpt \
    --val_text_prompt_dir /workspace/detectron2/projects/PointRend/dataset/Textseg/valid_gpt \
    --debug_text_feed --debug_text_every 20 \
    --text_encoder clip \
    --text_mode progressive \
    --text_prompt_len 12 \
    --text_fusion concat \
    --max_epoch_num 20 \
    --output work_dirs/textseg_fusion_concat/
