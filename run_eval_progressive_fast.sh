#!/bin/bash
python eval_textseg_test.py --checkpoint work_dirs/TextSeg-val_best_progressive.pth --model-type vit_l --im-dir datasets/TextSeg/test_images --gt-dir datasets/TextSeg/test_gt --text-prompt-dir /workspace/detectron2/projects/PointRend/dataset/Textseg/test_txt --text-encoder clip --text-mode progressive --save-dir output/progressive_fast_masks
