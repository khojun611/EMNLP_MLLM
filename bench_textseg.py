"""
Benchmark pure inference time for Hi-SAM on a dataset.
Measures only model forward pass (no data loading, no postprocessing, no saving).
"""
import argparse
import os
import time
from types import SimpleNamespace

import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader

from hi_sam.modeling.build import model_registry
from hi_sam.data.dataloader import OnlineDataset, get_im_gt_name_dict, eval_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Hi-SAM inference time")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-type", default="vit_l")
    parser.add_argument("--im-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--im-ext", default=".jpg")
    parser.add_argument("--gt-ext", default=".png")
    parser.add_argument("--gt-prefix", default="")
    parser.add_argument("--gt-suffix", default="")
    parser.add_argument("--text-prompt-dir", default="")
    parser.add_argument("--text-encoder", default="clip", choices=["clip", "blip2"])
    parser.add_argument("--text-mode", default="progressive")
    parser.add_argument("--text-prompt-len", type=int, default=0)
    parser.add_argument("--text-fusion", default="gated", choices=["gated", "concat", "mul", "film"])
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations (excluded from timing)")
    parser.add_argument("--repeat", type=int, default=3, help="Number of full passes over dataset")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()

    # Build model
    build_args = SimpleNamespace(
        checkpoint=args.checkpoint,
        model_type=args.model_type,
        hier_det=False,
        attn_layers=1,
        prompt_len=12,
    )
    OnlineDataset.text_encoder_mode = args.text_encoder
    build_args.text_feat_dim = 768 if args.text_encoder == "blip2" else 512
    build_args.text_prompt_len = args.text_prompt_len
    build_args.text_fusion = args.text_fusion

    model = model_registry[args.model_type](args=build_args)
    model = model.to(args.device).eval()
    model.image_encoder.text_mode = args.text_mode

    # Build dataset
    ds_cfg = {
        "name": "TextSeg-test",
        "im_dir": args.im_dir,
        "gt_dir": args.gt_dir,
        "im_ext": args.im_ext,
        "gt_ext": args.gt_ext,
        "gt_prefix": args.gt_prefix,
        "gt_suffix": args.gt_suffix,
    }
    if args.text_prompt_dir:
        ds_cfg["text_dir"] = args.text_prompt_dir

    name_im_gt_list = get_im_gt_name_dict([ds_cfg], flag="test")
    dataset = OnlineDataset(
        name_im_gt_list,
        transform=transforms.Compose(eval_transforms),
        eval_ori_resolution=True,
    )
    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    num_images = len(dataset)
    print(f"Dataset: {num_images} images")
    print(f"Warmup: {args.warmup} iters, Repeat: {args.repeat} passes")
    print(f"Model: {args.model_type}, Fusion: {args.text_fusion}, Device: {args.device}")
    print()

    # --- Warmup ---
    print("Warming up...")
    warmup_iter = iter(dataloader)
    for wi in range(args.warmup):
        try:
            batch = next(warmup_iter)
        except StopIteration:
            warmup_iter = iter(dataloader)
            batch = next(warmup_iter)

        inputs = batch["image"]
        batched_input = []
        for b_i in range(inputs.shape[0]):
            item = {"image": inputs[b_i].to(args.device).contiguous(),
                    "original_size": batch["ori_label"][b_i].shape[-2:]}
            if "semantic_feat" in batch:
                item["semantic_feat"] = batch["semantic_feat"][b_i].to(args.device)
                item["style_feat"] = batch["style_feat"][b_i].to(args.device)
                item["location_feat"] = batch["location_feat"][b_i].to(args.device)
            batched_input.append(item)
        model(batched_input, multimask_output=False)
    torch.cuda.synchronize()
    print(f"Warmup done.\n")

    # --- Benchmark ---
    times_per_image = []

    for r in range(args.repeat):
        pass_times = []
        for batch in dataloader:
            inputs = batch["image"]
            batched_input = []
            for b_i in range(inputs.shape[0]):
                item = {"image": inputs[b_i].to(args.device).contiguous(),
                        "original_size": batch["ori_label"][b_i].shape[-2:]}
                if "semantic_feat" in batch:
                    item["semantic_feat"] = batch["semantic_feat"][b_i].to(args.device)
                    item["style_feat"] = batch["style_feat"][b_i].to(args.device)
                    item["location_feat"] = batch["location_feat"][b_i].to(args.device)
                batched_input.append(item)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(batched_input, multimask_output=False)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            pass_times.append(t1 - t0)

        avg = np.mean(pass_times)
        std = np.std(pass_times)
        total = np.sum(pass_times)
        fps = num_images / total
        times_per_image.extend(pass_times)
        print(f"  Pass {r+1}/{args.repeat}: {avg*1000:.1f} ± {std*1000:.1f} ms/img, "
              f"FPS={fps:.2f}, total={total:.2f}s")

    # --- Summary ---
    all_avg = np.mean(times_per_image)
    all_std = np.std(times_per_image)
    all_fps = 1.0 / all_avg
    print(f"\n{'='*50}")
    print(f"  Avg inference: {all_avg*1000:.1f} ± {all_std*1000:.1f} ms/img")
    print(f"  FPS: {all_fps:.2f}")
    print(f"  Total images measured: {len(times_per_image)}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
