import os
import numpy as np
import torch
from PIL import Image
from hi_sam.evaluation import Evaluator


# pred_dir = '/workspace/Hi-SAM/output/progressive_fast_masks'
pred_dir = '/workspace/Hi-SAM/results/textseg_gpt/masks'
gt_dir   = '/workspace/Hi-SAM/datasets/TextSeg/test_gt'

ev = Evaluator('TextSeg-test', args=None, distributed=False)
ev.reset()

fnames = sorted(f for f in os.listdir(pred_dir) if f.endswith('.png') and os.path.isfile(os.path.join(pred_dir, f)))
matched = 0
for fname in fnames:
    stem     = fname.replace('.png', '')
    gt_fname = stem + '_maskfg.png'
    gt_path   = os.path.join(gt_dir, gt_fname)
    pred_path = os.path.join(pred_dir, fname)
    if not os.path.exists(gt_path):
        continue

    gt_ori = np.array(Image.open(gt_path).convert('L'))
    gt     = (gt_ori > 0).astype(np.uint8) * 255  # dataloader와 동일
    pred   = (np.array(Image.open(pred_path).convert('L')) > 127).astype(np.uint8)

    # eval_textseg_test와 동일하게: [1, 1, H, W] torch tensor
    gt_t      = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0)
    pred_t    = torch.from_numpy(pred).unsqueeze(0).unsqueeze(0)
    ignore_t  = torch.zeros_like(gt_t, dtype=torch.uint8)  # TextSeg는 ignore 없음

    # process(up_masks, hr_masks, labels, ignore_mask)
    ev.process(pred_t, pred_t, gt_t, ignore_t)
    matched += 1

print(f'matched images: {matched}')
results = ev.evaluate()
print("Evaluation results:")
for k, v in results.items():
    print(f"  {k}: {v:.4f}")
