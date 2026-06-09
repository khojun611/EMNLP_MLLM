#!/bin/bash
python train.py --checkpoint pretrained_checkpoint/sam_tss_l_textseg.pth --model-type vit_l --train_datasets icdar13_train --val_datasets icdar13_test --text_encoder clip --text_mode progressive --output work_dirs/icdar13_no_text/
