"""Compute fgIoU between predicted masks and TextSeg GT.

Pred filename:  aXXXXX.png
GT   filename:  aXXXXX_maskfg.png
Both are 0/255 binary (Hi-SAM's pre-binarized test_gt).
"""
import argparse
import os

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="/workspace/Hi-SAM/results/textseg_gpt/masks")
    ap.add_argument("--gt-dir",   default="/workspace/Hi-SAM/datasets/TextSeg/test_gt")
    ap.add_argument("--gt-suffix", default="_maskfg")
    args = ap.parse_args()

    total_inter = 0
    total_union = 0
    per_image = []
    missing = []

    for fname in sorted(os.listdir(args.pred_dir)):
        if not fname.endswith(".png"):
            continue
        stem = fname[:-4]
        gt_path = os.path.join(args.gt_dir, f"{stem}{args.gt_suffix}.png")
        if not os.path.exists(gt_path):
            missing.append(fname)
            continue

        pred = np.array(Image.open(os.path.join(args.pred_dir, fname))) > 127
        gt   = np.array(Image.open(gt_path)) > 127

        if pred.shape != gt.shape:
            pred_img = Image.open(os.path.join(args.pred_dir, fname)).resize(
                (gt.shape[1], gt.shape[0]), Image.NEAREST)
            pred = np.array(pred_img) > 127

        inter = np.logical_and(pred, gt).sum()
        union = np.logical_or(pred, gt).sum()
        total_inter += inter
        total_union += union
        if union > 0:
            per_image.append(inter / union)

    dataset_fgiou = total_inter / total_union if total_union > 0 else 0.0
    mean_fgiou = float(np.mean(per_image)) if per_image else 0.0

    print(f"pred dir         : {args.pred_dir}")
    print(f"gt dir           : {args.gt_dir}")
    print(f"images evaluated : {len(per_image)}")
    print(f"missing GT       : {len(missing)}")
    print(f"dataset fgIoU    : {dataset_fgiou*100:.4f}%   (sum-inter / sum-union)")
    print(f"mean    fgIoU    : {mean_fgiou*100:.4f}%   (per-image avg)")


if __name__ == "__main__":
    main()
