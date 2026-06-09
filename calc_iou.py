"""
Compute IoU between predicted masks and GT masks.

Edit PRED_DIR and GT_DIR below, then run:
    python calc_iou.py
"""

import os
import cv2
import numpy as np

# ── 경로 설정 ──────────────────────────────────────────────
PRED_DIR = "outputs/masks"
GT_DIR   = "/workspace/detectron2/projects/PointRend/dataset/Textseg/seg_test"
GT_EXT   = ".png"   # GT 파일 확장자
GT_PREFIX = ""      # GT 파일명 prefix  (예: "gt_")
GT_SUFFIX = "_maskfg"      # GT 파일명 suffix  (예: "_GT", "_maskfg")
# ──────────────────────────────────────────────────────────

def load_binary(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return (img > 127).astype(np.uint8)

def compute_stats(pred, gt):
    """Returns per-image TP, FP, FN, TN for both text(1) and background(0)."""
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum())
    return tp, fp, fn, tn

def main():
    pred_files = sorted(f for f in os.listdir(PRED_DIR) if f.endswith(".png"))
    if not pred_files:
        print(f"No prediction files found in {PRED_DIR}")
        return

    # accumulate global confusion matrix
    total_tp = total_fp = total_fn = total_tn = 0
    # per-image iou lists for text and background
    text_iou_list = []
    bg_iou_list   = []
    missing = []

    for fname in pred_files:
        stem = os.path.splitext(fname)[0]
        gt_path = os.path.join(GT_DIR, f"{GT_PREFIX}{stem}{GT_SUFFIX}{GT_EXT}")
        if not os.path.exists(gt_path):
            missing.append(stem)
            continue

        pred = load_binary(os.path.join(PRED_DIR, fname))
        gt   = load_binary(gt_path)
        if pred is None or gt is None:
            missing.append(stem)
            continue

        if pred.shape != gt.shape:
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)

        pred = pred.astype(bool)
        gt   = gt.astype(bool)
        tp, fp, fn, tn = compute_stats(pred, gt)
        total_tp += tp; total_fp += fp; total_fn += fn; total_tn += tn

        # per-image text IoU
        text_union = tp + fp + fn
        text_iou_list.append(tp / text_union if text_union > 0 else 1.0)

        # per-image background IoU
        bg_union = tn + fn + fp
        bg_iou_list.append(tn / bg_union if bg_union > 0 else 1.0)

    if not text_iou_list:
        print("No matched pairs found.")
        return

    n = len(text_iou_list)

    # global (dataset-level) IoU
    g_text_iou = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 1.0
    g_bg_iou   = total_tn / (total_tn + total_fn + total_fp) if (total_tn + total_fn + total_fp) > 0 else 1.0
    g_miou     = (g_text_iou + g_bg_iou) / 2

    # image-averaged IoU
    mean_text_iou = float(np.mean(text_iou_list))
    mean_bg_iou   = float(np.mean(bg_iou_list))
    mean_miou     = (mean_text_iou + mean_bg_iou) / 2

    # global F-score (text class)
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    fscore    = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"Matched: {n}  Missing GT: {len(missing)}")
    print(f"{'Metric':<25} {'Image-avg':>10}  {'Global':>10}")
    print(f"{'Text IoU':<25} {mean_text_iou:>10.4f}  {g_text_iou:>10.4f}")
    print(f"{'Background IoU':<25} {mean_bg_iou:>10.4f}  {g_bg_iou:>10.4f}")
    print(f"{'mIoU':<25} {mean_miou:>10.4f}  {g_miou:>10.4f}")
    print(f"{'Text F-score (global)':<25} {'':>10}  {fscore:>10.4f}")
    if missing:
        print(f"Missing examples (first 10): {missing[:10]}")

if __name__ == "__main__":
    main()
