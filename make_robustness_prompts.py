#!/usr/bin/env python3
"""
Create corrupted text-prompt directories for MLLM robustness ablation.

Source format (per image stem):
    <stem>.txt
    line 1 -> location
    line 2 -> style
    line 3+ -> semantic (joined)

We preserve the 3-line structure so Hi-SAM's parser still works
(`hi_sam/data/dataloader.py:_read_text_triplet`).

Generated directories (next to the source):
    <src>_empty             : 3 empty lines per file
    <src>_random            : 3 lines of random gibberish, deterministic by seed
    <src>_shuffled          : each image gets another image's full triplet
    <src>_shuf_location     : only location bucket shuffled, style/semantic clean
    <src>_shuf_style        : only style bucket shuffled
    <src>_shuf_semantic     : only semantic bucket shuffled
    <src>_drop_location     : location set to "", style/semantic clean
    <src>_drop_style        : style set to ""
    <src>_drop_semantic     : semantic set to ""

Usage:
    python make_robustness_prompts.py \\
        --src /workspace/detectron2/projects/PointRend/dataset/Textseg/test_gpt \\
        --seed 42
"""
import argparse
import os
import random
import string
from pathlib import Path


# A small pool of plausible "wrong" tokens so random cues look like text descriptions.
WORD_POOL = (
    "north south east west top bottom left right corner edge center "
    "red blue green yellow white black bold italic cursive serif sans "
    "neon glowing painted printed handwritten metal wooden plastic glass "
    "STOP GO EXIT OPEN CLOSED SALE HELLO WORLD CAFE SHOP BANK HOTEL"
).split()


def random_line(rng, n_words=8):
    return " ".join(rng.choice(WORD_POOL) for _ in range(n_words))


def write_triplet(path: Path, loc: str, sty: str, sem: str):
    path.write_text(
        f"1. {loc}\n2. {sty}\n3. {sem}\n",
        encoding="utf-8",
    )


def read_triplet(path: Path):
    if not path.exists():
        return "", "", ""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # strip "1. " / "2. " / "3. " prefixes if present
    def strip_pref(s):
        s = s.lstrip()
        for pre in ("1. ", "2. ", "3. "):
            if s.startswith(pre):
                return s[len(pre):]
        # also handle just "1." with no space
        for pre in ("1.", "2.", "3."):
            if s.startswith(pre):
                return s[len(pre):].lstrip()
        return s
    loc = strip_pref(lines[0]) if len(lines) > 0 else ""
    sty = strip_pref(lines[1]) if len(lines) > 1 else ""
    sem = " ".join([strip_pref(lines[2])] + [strip_pref(x) for x in lines[3:]]) if len(lines) > 2 else ""
    return loc, sty, sem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, type=str,
                        help="Path to the clean MLLM prompt dir, e.g. .../test_gpt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", type=str, default="all",
                        help="Comma-separated subset of: empty,random,shuffled,"
                             "shuf_location,shuf_style,shuf_semantic,"
                             "drop_location,drop_style,drop_semantic. 'all' = everything.")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    assert src.is_dir(), f"src not found: {src}"

    parent = src.parent
    base_name = src.name

    files = sorted(p for p in src.iterdir() if p.suffix == ".txt")
    stems = [p.stem for p in files]
    print(f"[src] {src}  ({len(files)} files)")

    # Read all clean triplets once
    triplets = {p.stem: read_triplet(p) for p in files}

    rng = random.Random(args.seed)
    all_variants = [
        "empty", "random", "shuffled",
        "shuf_location", "shuf_style", "shuf_semantic",
        "drop_location", "drop_style", "drop_semantic",
    ]
    selected = all_variants if args.variants == "all" else [v.strip() for v in args.variants.split(",")]

    # --- empty ---
    if "empty" in selected:
        out = parent / f"{base_name}_empty"
        out.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            write_triplet(out / f"{stem}.txt", "", "", "")
        print(f"  -> {out.name}  (empty triplets)")

    # --- random gibberish ---
    if "random" in selected:
        out = parent / f"{base_name}_random"
        out.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            write_triplet(out / f"{stem}.txt",
                          random_line(rng, 8),
                          random_line(rng, 8),
                          random_line(rng, 12))
        print(f"  -> {out.name}  (random plausible-looking cues)")

    # --- shuffled (full triplet swapped between images) ---
    if "shuffled" in selected:
        out = parent / f"{base_name}_shuffled"
        out.mkdir(parents=True, exist_ok=True)
        donor_stems = stems.copy()
        rng.shuffle(donor_stems)
        # Make sure no image maps to its own triplet (derangement attempt).
        for i in range(len(stems)):
            if donor_stems[i] == stems[i]:
                j = (i + 1) % len(stems)
                donor_stems[i], donor_stems[j] = donor_stems[j], donor_stems[i]
        for stem, donor in zip(stems, donor_stems):
            loc, sty, sem = triplets[donor]
            write_triplet(out / f"{stem}.txt", loc, sty, sem)
        print(f"  -> {out.name}  (full triplet from another image)")

    # --- per-bucket shuffles ---
    def per_bucket_shuffle(bucket_idx, tag):
        out = parent / f"{base_name}_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        donor_stems = stems.copy()
        rng2 = random.Random(args.seed + bucket_idx + 1)
        rng2.shuffle(donor_stems)
        for i in range(len(stems)):
            if donor_stems[i] == stems[i]:
                j = (i + 1) % len(stems)
                donor_stems[i], donor_stems[j] = donor_stems[j], donor_stems[i]
        for stem, donor in zip(stems, donor_stems):
            clean = list(triplets[stem])
            donor_triplet = triplets[donor]
            clean[bucket_idx] = donor_triplet[bucket_idx]
            write_triplet(out / f"{stem}.txt", clean[0], clean[1], clean[2])
        print(f"  -> {out.name}  (only bucket {bucket_idx} shuffled)")

    if "shuf_location" in selected:
        per_bucket_shuffle(0, "shuf_location")
    if "shuf_style" in selected:
        per_bucket_shuffle(1, "shuf_style")
    if "shuf_semantic" in selected:
        per_bucket_shuffle(2, "shuf_semantic")

    # --- per-bucket drops ---
    def per_bucket_drop(bucket_idx, tag):
        out = parent / f"{base_name}_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            clean = list(triplets[stem])
            clean[bucket_idx] = ""
            write_triplet(out / f"{stem}.txt", clean[0], clean[1], clean[2])
        print(f"  -> {out.name}  (only bucket {bucket_idx} dropped)")

    if "drop_location" in selected:
        per_bucket_drop(0, "drop_location")
    if "drop_style" in selected:
        per_bucket_drop(1, "drop_style")
    if "drop_semantic" in selected:
        per_bucket_drop(2, "drop_semantic")

    print()
    print("DONE.")


if __name__ == "__main__":
    main()
