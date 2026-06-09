#!/bin/bash
python train.py \
    --checkpoint /workspace/Hi-SAM/pretrained_checkpoint/sam_tss_l_textseg.pth \
    --model-type vit_l \
    --train_datasets mlts_train \
    --val_datasets mlts_val \
    --train_text_prompt_dir /workspace/Hi-SAM/MLT_S/training_images_new_gpt \
    --val_text_prompt_dir /workspace/Hi-SAM/MLT_S/validation_images_new_gpt \
    --debug_text_feed --debug_text_every 20 \
    --text_encoder clip \
    --text_mode progressive \
    --text_prompt_len 12 \
    --text_fusion concat \
    --max_epoch_num 20 \
    --output work_dirs/mlts_fusion_concat/
