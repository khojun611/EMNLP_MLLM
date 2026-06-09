#!/bin/bash
python train.py --checkpoint pretrained_checkpoint/sam_tss_l_textseg.pth --model-type vit_l --train_datasets textseg_train --val_datasets textseg_val --output work_dirs/no_text/
