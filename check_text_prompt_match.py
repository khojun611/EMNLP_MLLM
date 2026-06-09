#!/usr/bin/env python3
import argparse
import glob
import os


def parse_args():
    parser = argparse.ArgumentParser("Check image/txt stem matching for TextSeg prompts")
    parser.add_argument("--im-dir", type=str, default="./datasets/TextSeg/test_images")
    parser.add_argument("--im-ext", type=str, default=".jpg")
    parser.add_argument(
        "--text-prompt-dir",
        type=str,
        default="/workspace/detectron2/projects/PointRend/dataset/Textseg/test_txt",
    )
    parser.add_argument("--show-first", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    im_paths = glob.glob(os.path.join(args.im_dir, f"*{args.im_ext}"))
    txt_paths = glob.glob(os.path.join(args.text_prompt_dir, "*.txt"))

    im_stems = {os.path.splitext(os.path.basename(p))[0] for p in im_paths}
    txt_stems = {os.path.splitext(os.path.basename(p))[0] for p in txt_paths}

    missing_txt = sorted(im_stems - txt_stems)
    extra_txt = sorted(txt_stems - im_stems)

    print(f"images: {len(im_stems)}")
    print(f"text prompts: {len(txt_stems)}")
    print(f"missing txt for images: {len(missing_txt)}")
    print(f"extra txt not used: {len(extra_txt)}")
    print(f"match ratio: {(len(im_stems) - len(missing_txt))}/{len(im_stems)}")

    n = max(0, args.show_first)
    if n > 0:
        print(f"first {n} missing txt stems: {missing_txt[:n]}")
        print(f"first {n} extra txt stems: {extra_txt[:n]}")


if __name__ == "__main__":
    main()
