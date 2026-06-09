"""
Measure FLOPs and inference time for Hi-SAM with/without text cross-attention.
"""
import argparse
import time
from types import SimpleNamespace

import torch
import numpy as np

from hi_sam.modeling.build import model_registry


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-type", default="vit_l")
    parser.add_argument("--text-encoder", default="clip", choices=["clip", "blip2"])
    parser.add_argument("--text-prompt-len", type=int, default=0)
    parser.add_argument("--text-fusion", default="gated", choices=["gated", "concat", "mul", "film"])
    parser.add_argument("--text-mode", default="progressive")
    parser.add_argument("--with-text", action="store_true", help="Include text cross-attention")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def count_flops_fvcore(model, batched_input):
    """Try fvcore for FLOPs counting."""
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, (batched_input, False))
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        total = flops.total()
        return total
    except ImportError:
        print("[WARN] fvcore not installed. pip install fvcore")
        return None
    except Exception as e:
        print(f"[WARN] FLOPs counting failed: {e}")
        return None


def format_flops(flops):
    if flops is None:
        return "N/A"
    if flops >= 1e12:
        return f"{flops/1e12:.2f} TFLOPs"
    elif flops >= 1e9:
        return f"{flops/1e9:.2f} GFLOPs"
    else:
        return f"{flops/1e6:.2f} MFLOPs"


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
    build_args.text_injection = args.with_text
    build_args.text_feat_dim = 768 if args.text_encoder == "blip2" else 512
    build_args.text_prompt_len = args.text_prompt_len if args.with_text else 0
    build_args.text_fusion = args.text_fusion

    model = model_registry[args.model_type](args=build_args)
    model = model.to(args.device).eval()
    model.image_encoder.text_mode = args.text_mode

    # Count params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    mode = "WITH text" if args.with_text else "WITHOUT text (base)"
    print(f"Mode: {mode}")
    print(f"Model: {args.model_type}, Fusion: {args.text_fusion}")
    print(f"Total params: {total_params/1e6:.1f}M")
    print(f"Trainable params: {trainable_params/1e6:.1f}M")
    print()

    # Dummy input (1024x1024)
    dummy_image = torch.randn(3, 1024, 1024, device=args.device)
    item = {
        "image": dummy_image,
        "original_size": (1024, 1024),
    }
    if args.with_text:
        text_dim = build_args.text_feat_dim
        item["semantic_feat"] = torch.randn(77, text_dim, device=args.device)
        item["style_feat"] = torch.randn(77, text_dim, device=args.device)
        item["location_feat"] = torch.randn(77, text_dim, device=args.device)
    batched_input = [item]

    # FLOPs
    print("Counting FLOPs...")
    flops = count_flops_fvcore(model, batched_input)
    print(f"FLOPs: {format_flops(flops)}")
    print()

    # Warmup
    print(f"Warming up ({args.warmup} iters)...")
    for _ in range(args.warmup):
        model(batched_input, multimask_output=False)
    torch.cuda.synchronize()

    # Benchmark
    print(f"Benchmarking ({args.repeat} iters)...")
    times = []
    for _ in range(args.repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(batched_input, multimask_output=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg = np.mean(times) * 1000
    std = np.std(times) * 1000
    fps = 1000.0 / avg

    print(f"\n{'='*50}")
    print(f"  Mode: {mode}")
    print(f"  FLOPs: {format_flops(flops)}")
    print(f"  Params: {total_params/1e6:.1f}M (trainable: {trainable_params/1e6:.1f}M)")
    print(f"  Inference: {avg:.1f} ± {std:.1f} ms/img")
    print(f"  FPS: {fps:.2f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
