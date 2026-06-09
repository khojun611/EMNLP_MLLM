#!/bin/bash
python eval_textseg_test.py --checkpoint work_dirs/no_text/TextSeg-val_best.pth --model-type vit_l --im-dir datasets/TextSeg/test_images --gt-dir datasets/TextSeg/test_gt --save-dir output/no_text/masks
