import argparse
import json
import os
from types import SimpleNamespace

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from hi_sam.data.dataloader import get_im_gt_name_dict, OnlineDataset, eval_transforms
from hi_sam.evaluation import Evaluator
from hi_sam.modeling.build import model_registry

try:
    import clip
    from clip.simple_tokenizer import SimpleTokenizer
except Exception:
    clip = None
    SimpleTokenizer = None


def parse_args():
    parser = argparse.ArgumentParser("Evaluate Hi-SAM on TextSeg test set")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model-type", type=str, default="vit_l", choices=["vit_h", "vit_l", "vit_b", "vit_s", "vit_t"])
    parser.add_argument("--im-dir", type=str, default="./datasets/TextSeg/test_images")
    parser.add_argument("--gt-dir", type=str, default="./datasets/TextSeg/test_gt")
    parser.add_argument("--im-ext", type=str, default=".jpg")
    parser.add_argument("--gt-ext", type=str, default=".png")
    parser.add_argument("--gt-prefix", type=str, default="", help="GT filename prefix, e.g. 'gt_' for gt_img_100.png")
    parser.add_argument("--gt-suffix", type=str, default="", help="GT filename suffix before ext, e.g. '_GT' for 100_GT.png")
    parser.add_argument("--text-prompt-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-dir", type=str, default="")
    parser.add_argument(
        "--save-text-attn-dir",
        type=str,
        default="",
        help="Directory to save text-visual cross-attention heatmaps and overlays.",
    )
    parser.add_argument(
        "--attn-overlay-alpha",
        type=float,
        default=0.45,
        help="Overlay weight for attention heatmap visualization.",
    )
    parser.add_argument(
        "--debug-text-feed",
        action="store_true",
        help="Print text feature shapes/stats during inference to verify text is fed.",
    )
    parser.add_argument(
        "--save-text-token-attn-dir",
        type=str,
        default="",
        help="Directory to save token-level text attention scores per block.",
    )
    parser.add_argument(
        "--text-token-topk",
        type=int,
        default=12,
        help="Top-k tokens to save for token-level text attention.",
    )
    parser.add_argument(
        "--text-mode",
        type=str,
        default="progressive",
        choices=["progressive", "all_style", "all_semantic", "all_location"],
        help="Text injection mode for image encoder blocks. "
             "'progressive' (default): semantic->style->location. "
             "'all_style/semantic/location': inject the same text type into all last-N blocks.",
    )
    parser.add_argument(
        "--text-encoder",
        type=str,
        default="clip",
        choices=["clip", "blip2"],
        help="Text encoder backend. clip (default, 512-dim) or blip2 (768-dim Q-Former).",
    )
    parser.add_argument(
        "--text-prompt-len",
        type=int,
        default=0,
        help="Number of learnable prompt tokens (must match training setting).",
    )
    parser.add_argument(
        "--text-fusion",
        type=str,
        default="gated",
        choices=["gated", "concat", "mul", "film"],
        help="Fusion op for text cross-attention output (must match training setting).",
    )
    return parser.parse_args()


def save_mask(mask_bool, out_path):
    mask = (mask_bool.astype(np.uint8) * 255)
    Image.fromarray(mask).save(out_path)


def save_text_attn_maps(
    text_attn_maps,
    sample_idx,
    image_path,
    out_dir,
    stem,
    input_size_hw,
    model_img_size=1024,
    alpha=0.45,
):
    if not text_attn_maps:
        return
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        return
    h, w = image_bgr.shape[:2]

    for entry in text_attn_maps:
        attn = entry.get("attn", None)
        blk_idx = entry.get("block_index", -1)
        text_type = entry.get("text_type", "unknown")
        if attn is None or attn.dim() not in (3, 4) or sample_idx >= attn.shape[0]:
            continue

        # Attention weights: [B, num_heads, HW, T_text] (new PyTorch)
        #                  or [B, HW, T_text] (old PyTorch, heads averaged)
        if attn.dim() == 4:
            score = attn[sample_idx].mean(dim=0).max(dim=-1).values  # [HW]
        else:
            score = attn[sample_idx].max(dim=-1).values  # [HW]
        n_tokens = int(score.numel())
        side = int(round(n_tokens ** 0.5))
        if side * side != n_tokens:
            continue
        score = score.reshape(side, side).detach().float().cpu().numpy()
        score = score - score.min()
        denom = score.max()
        if denom > 0:
            score = score / denom


        # Align with mask postprocess: 64x64 -> 1024x1024 -> remove pad -> original size.
        score = cv2.resize(score, (model_img_size, model_img_size), interpolation=cv2.INTER_CUBIC)
        in_h, in_w = int(input_size_hw[0]), int(input_size_hw[1])
        in_h = max(1, min(in_h, model_img_size))
        in_w = max(1, min(in_w, model_img_size))
        score = score[:in_h, :in_w]
        score = cv2.resize(score, (w, h), interpolation=cv2.INTER_CUBIC)
        score_u8 = np.clip(score * 255.0, 0, 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(score_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image_bgr, 1.0 - alpha, heatmap, alpha, 0.0)

        cv2.imwrite(os.path.join(out_dir, f"{stem}_blk{blk_idx:02d}_attn.png"), heatmap)
        cv2.imwrite(os.path.join(out_dir, f"{stem}_blk{blk_idx:02d}_overlay.png"), overlay)


def _decode_clip_token_ids(token_ids):
    if SimpleTokenizer is None:
        return [f"id_{int(t)}" for t in token_ids]
    tok = SimpleTokenizer()
    out = []
    for tid in token_ids:
        tid = int(tid)
        if tid == 0:
            out.append("<pad>")
        else:
            piece = tok.decode([tid]).strip()
            out.append(piece if piece else f"id_{tid}")
    return out


def _tokenize_text_for_scores(text, token_count):
    if clip is None:
        labels = [f"tok_{i:02d}" for i in range(token_count)]
        return labels
    token_ids = clip.tokenize([text], truncate=True)[0].tolist()
    if len(token_ids) < token_count:
        token_ids = token_ids + [0] * (token_count - len(token_ids))
    token_ids = token_ids[:token_count]
    return _decode_clip_token_ids(token_ids)


def save_text_token_attn_scores(
    text_attn_maps,
    sample_idx,
    stem,
    out_dir,
    raw_text_triplet,
    topk=12,
):
    if not text_attn_maps:
        return
    os.makedirs(out_dir, exist_ok=True)
    text_map = {
        "semantic": raw_text_triplet.get("semantic", ""),
        "style": raw_text_triplet.get("style", ""),
        "location": raw_text_triplet.get("location", ""),
    }

    for entry in text_attn_maps:
        attn = entry.get("attn", None)
        blk_idx = entry.get("block_index", -1)
        text_type = entry.get("text_type", "unknown")
        if attn is None or attn.dim() not in (3, 4) or sample_idx >= attn.shape[0]:
            continue

        # [heads, HW, T] -> [T]  (4D: new PyTorch)
        # [HW, T] -> [T]         (3D: old PyTorch, heads averaged)
        if attn.dim() == 4:
            token_scores_t = attn[sample_idx].mean(dim=0).max(dim=0).values  # [T]
        else:
            token_scores_t = attn[sample_idx].max(dim=0).values  # [T]
        token_scores_t = token_scores_t - token_scores_t.min()
        denom = token_scores_t.max()
        if denom > 0:
            token_scores_t = token_scores_t / denom
        token_scores = token_scores_t.detach().float().cpu().numpy()
        t = int(token_scores.shape[0])
        token_labels = _tokenize_text_for_scores(text_map.get(text_type, ""), t)

        order = np.argsort(-token_scores)
        k = min(max(1, int(topk)), t)
        top_ids = order[:k]
        top = [
            {
                "rank": int(i + 1),
                "token_index": int(idx),
                "token": str(token_labels[idx]),
                "score": float(token_scores[idx]),
            }
            for i, idx in enumerate(top_ids)
        ]

        payload = {
            "image": stem,
            "block_index": int(blk_idx),
            "text_type": text_type,
            "raw_text": text_map.get(text_type, ""),
            "topk": top,
        }
        json_path = os.path.join(out_dir, f"{stem}_blk{blk_idx:02d}_{text_type}_topk.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        fig_h = max(3, 0.28 * k + 1.4)
        fig, ax = plt.subplots(figsize=(9, fig_h))
        y = np.arange(k)
        vals = [payload["topk"][i]["score"] for i in range(k)]
        lbls = [f'{payload["topk"][i]["token_index"]}: {payload["topk"][i]["token"]}' for i in range(k)]
        ax.barh(y, vals, color="#2c7fb8")
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Attention score")
        ax.set_title(f"{stem} | blk{blk_idx:02d} | {text_type}")
        fig.tight_layout()
        png_path = os.path.join(out_dir, f"{stem}_blk{blk_idx:02d}_{text_type}_topk.png")
        fig.savefig(png_path, dpi=180)
        plt.close(fig)

        # Token highlight visualization: color-coded text as PNG
        raw_text = text_map.get(text_type, "")
        hl_path = os.path.join(out_dir, f"{stem}_blk{blk_idx:02d}_{text_type}_highlight.png")
        _save_token_highlight_png(
            png_path=hl_path,
            token_scores=token_scores,
            raw_text=raw_text,
            token_count=t,
            title=f"{stem} | blk{blk_idx:02d} | {text_type}",
        )


def _score_to_color(score: float):
    """Map score in [0, 1] to an RGB color.
    0.0  -> red   (#d73027)  low attention
    0.5  -> white (#ffffff)  neutral
    1.0  -> green (#1a9850)  high attention
    Uses a red-white-green diverging colormap.
    """
    if score >= 0.5:
        t = (score - 0.5) * 2.0  # [0, 1]
        r = int(round(255 * (1.0 - t) + 26 * t))
        g = int(round(255 * (1.0 - t) + 152 * t))
        b = int(round(255 * (1.0 - t) + 80 * t))
    else:
        t = score * 2.0  # [0, 1]
        r = int(round(215 * (1.0 - t) + 255 * t))
        g = int(round(48 * (1.0 - t) + 255 * t))
        b = int(round(39 * (1.0 - t) + 255 * t))
    return r, g, b


def _save_token_highlight_png(png_path, token_scores, raw_text, token_count, title=""):
    """Render each CLIP token as a color-highlighted patch and save as PNG.
    High attention -> green, neutral -> white, low attention -> red.
    """
    if clip is None:
        return

    token_ids = clip.tokenize([raw_text], truncate=True)[0].tolist()
    if len(token_ids) < token_count:
        token_ids = token_ids + [0] * (token_count - len(token_ids))
    token_ids = token_ids[:token_count]
    token_labels = _decode_clip_token_ids(token_ids)

    # Collect (label, score) pairs, skip padding
    tokens = [
        (label, float(score))
        for label, score in zip(token_labels, token_scores)
        if label != "<pad>"
    ]
    if not tokens:
        return

    fig, ax = plt.subplots(figsize=(12, max(2.0, len(tokens) * 0.38 + 1.8)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=8)

    # Layout: wrap tokens across rows
    fig_width_inch = 12
    char_width = 0.013   # approximate fraction of figure width per character
    pad_frac = 0.012     # horizontal padding between tokens
    row_height = 0.09    # fraction of figure height per row
    margin_x = 0.02
    margin_top = 0.88

    x, y = margin_x, margin_top
    for label, score in tokens:
        r, g, b = _score_to_color(score)
        bg_color = (r / 255, g / 255, b / 255)
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        fg_color = "black" if luminance > 128 else "white"

        token_width = len(label) * char_width + pad_frac * 2
        if x + token_width > 1.0 - margin_x:
            x = margin_x
            y -= row_height

        ax.text(
            x + token_width / 2, y,
            label,
            ha="center", va="center",
            fontsize=11, fontfamily="monospace", color=fg_color,
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor=bg_color,
                edgecolor="none",
            ),
            transform=ax.transAxes,
        )
        x += token_width + pad_frac

    # Legend at bottom
    legend_y = max(0.04, y - row_height * 1.5)
    legend_x = margin_x
    for val, lbl in [(1.0, "high"), (0.75, "0.75"), (0.5, "neutral"), (0.25, "0.25"), (0.0, "low")]:
        r, g, b = _score_to_color(val)
        bg_color = (r / 255, g / 255, b / 255)
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        fg_color = "black" if luminance > 128 else "white"
        ax.text(
            legend_x, legend_y, lbl,
            ha="left", va="center",
            fontsize=8, fontfamily="monospace", color=fg_color,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=bg_color, edgecolor="none"),
            transform=ax.transAxes,
        )
        legend_x += len(lbl) * char_width + pad_frac * 3

    fig.tight_layout()
    fig.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="#f5f5f5")
    plt.close(fig)


@torch.no_grad()
def main():
    args = parse_args()

    build_args = SimpleNamespace(
        checkpoint=args.checkpoint,
        model_type=args.model_type,
        hier_det=False,
        attn_layers=1,
        prompt_len=12,
    )

    from hi_sam.data.dataloader import OnlineDataset
    OnlineDataset.text_encoder_mode = args.text_encoder
    build_args.text_feat_dim = 768 if args.text_encoder == "blip2" else 512
    build_args.text_prompt_len = args.text_prompt_len
    build_args.text_fusion = args.text_fusion
    print(f"[text_encoder] '{args.text_encoder}' (text_feat_dim={build_args.text_feat_dim}, text_prompt_len={build_args.text_prompt_len})")

    model = model_registry[args.model_type](args=build_args)
    model = model.to(args.device)
    model.eval()

    # Set text injection mode (runtime switch, no rebuild needed)
    model.image_encoder.text_mode = args.text_mode
    if args.text_mode != "progressive":
        print(f"[text_mode] Using '{args.text_mode}' for all last-N injection blocks.")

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
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    evaluator = Evaluator("TextSeg-test", args=None, distributed=False)
    evaluator.reset()

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    if args.save_text_attn_dir:
        os.makedirs(args.save_text_attn_dir, exist_ok=True)
    if args.save_text_token_attn_dir:
        os.makedirs(args.save_text_token_attn_dir, exist_ok=True)

    for batch in tqdm(dataloader, total=len(dataloader), desc="Infer"):
        inputs = batch["image"]
        labels_ori = batch["ori_label"]
        ignore_mask = batch.get("ignore_mask", None)
        if args.text_prompt_dir:
            for b_i in range(inputs.shape[0]):
                im_path = batch["ori_im_path"][b_i]
                stem = os.path.splitext(os.path.basename(im_path))[0]
                txt_path = os.path.join(args.text_prompt_dir, f"{stem}.txt")
                print(f"[TextPrompt] image={stem} path={txt_path} exists={os.path.exists(txt_path)}")

        batched_input = []
        for b_i in range(inputs.shape[0]):
            item = {
                "image": inputs[b_i].to(args.device).contiguous(),
                "original_size": labels_ori[b_i].shape[-2:],
            }
            if "semantic_feat" in batch:
                item["semantic_feat"] = batch["semantic_feat"][b_i].to(args.device)
                item["style_feat"] = batch["style_feat"][b_i].to(args.device)
                item["location_feat"] = batch["location_feat"][b_i].to(args.device)
                if args.debug_text_feed:
                    sem = item["semantic_feat"]
                    sty = item["style_feat"]
                    loc = item["location_feat"]
                    print(
                        "[TextFeed] "
                        f"sem_shape={tuple(sem.shape)} sem_abs_mean={float(sem.abs().mean()):.6f} "
                        f"sty_shape={tuple(sty.shape)} sty_abs_mean={float(sty.abs().mean()):.6f} "
                        f"loc_shape={tuple(loc.shape)} loc_abs_mean={float(loc.abs().mean()):.6f}"
                    )
            batched_input.append(item)

        text_attn_maps = []
        if args.save_text_attn_dir:
            outputs = model(batched_input, multimask_output=False, return_text_attn=True)
            _, up_masks, _, _, hr_masks, _, text_attn_maps = outputs
        else:
            _, up_masks, _, _, hr_masks, _ = model(batched_input, multimask_output=False)

        evaluator.process(
            up_masks.cpu(),
            hr_masks.cpu(),
            labels_ori,
            ignore_mask if ignore_mask is not None else None,
        )

        if args.save_dir or args.save_text_attn_dir:
            for b_i in range(up_masks.shape[0]):
                im_path = batch["ori_im_path"][b_i]
                stem = os.path.splitext(os.path.basename(im_path))[0]
                if args.save_dir:
                    save_mask(up_masks[b_i, 0].cpu().numpy(), os.path.join(args.save_dir, f"{stem}.png"))
                if args.save_text_attn_dir:
                    save_text_attn_maps(
                        text_attn_maps=text_attn_maps,
                        sample_idx=b_i,
                        image_path=im_path,
                        out_dir=args.save_text_attn_dir,
                        stem=stem,
                        input_size_hw=inputs[b_i].shape[-2:],
                        model_img_size=getattr(model.image_encoder, "img_size", 1024),
                        alpha=args.attn_overlay_alpha,
                    )
                if args.save_text_token_attn_dir:
                    raw_text_triplet = {
                        "semantic": batch["semantic_text"][b_i] if "semantic_text" in batch else "",
                        "style": batch["style_text"][b_i] if "style_text" in batch else "",
                        "location": batch["location_text"][b_i] if "location_text" in batch else "",
                    }
                    save_text_token_attn_scores(
                        text_attn_maps=text_attn_maps,
                        sample_idx=b_i,
                        stem=stem,
                        out_dir=args.save_text_token_attn_dir,
                        raw_text_triplet=raw_text_triplet,
                        topk=args.text_token_topk,
                    )

    results = evaluator.evaluate()
    print("Evaluation results for TextSeg-test:")
    for k, v in results.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
