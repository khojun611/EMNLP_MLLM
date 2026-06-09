"""
Generate location/style/semantic text prompts for all images in one or more folders using GPT vision.
Saves one .txt file per image (same stem) with 3 lines: location, style, semantic.

Usage:
    python generate_text_prompts.py \
        --img-dir datasets/TextSeg/test_images datasets/TextSeg/train_images \
        --api-key YOUR_OPENAI_API_KEY \
        --img-ext .jpg
"""

import argparse
import base64
import os
import time

import openai


PROMPT = """You are an OCR engine.

Identify ALL text elements in the image and combine the extracted information using commas or 'and'.

1. Display the locations of all text in the image.
Template: 1. The text located at the <location 1>, <location 2>, and <location 3>.

2. Display the color, texture, font, and style information of all text in the respective order.
Template: 2. The text with <style 1>, <style 2>, and <style 3>.

3. Accurately read and output all text in the image in the respective order.
Template: 3. The text reading '<recognized text 1>', '<recognized text 2>', and '<recognized text 3>'.

Respond strictly in the following numbered format (no extra words, formatting, or explanation)."""

# Set your API key via the OPENAI_API_KEY env var, or pass --api-key.
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "")
DEFAULT_MAX_OUTPUT_TOKENS = 10000


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_response_text(response) -> str:
    texts = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) == "output_text" and getattr(content, "text", None):
                texts.append(content.text.strip())
    return "\n".join(text for text in texts if text).strip()


def query_gpt(client, image_path: str, model: str = "gpt-5-mini", max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS) -> str:
    b64 = encode_image(image_path)
    ext = os.path.splitext(image_path)[-1].lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": PROMPT},
                    {
                        "type": "input_image",
                        "image_url": f"data:{mime};base64,{b64}",
                        "detail": "auto",
                    },
                ],
            }
        ],
        max_output_tokens=max_output_tokens,
    )
    result = (response.output_text or "").strip()
    if not result:
        result = extract_response_text(response)
    if not result:
        raise ValueError(
            f"Model returned empty text output. incomplete_details={response.incomplete_details} error={response.error}"
        )
    return result


def parse_img_exts(img_ext_arg: str):
    if img_ext_arg.strip() in ("*", "all"):
        return None
    return tuple(
        ext if ext.startswith(".") else f".{ext}"
        for ext in (part.strip().lower() for part in img_ext_arg.split(","))
        if ext
    )


def is_supported_image(filename: str, img_exts) -> bool:
    if img_exts is None:
        return filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    return filename.lower().endswith(img_exts)


def build_default_out_dir(img_dir: str) -> str:
    img_dir_norm = os.path.normpath(img_dir)
    img_dir_name = os.path.basename(img_dir_norm)
    img_dir_parent = os.path.dirname(img_dir_norm)
    return os.path.join(img_dir_parent, f"{img_dir_name}_gpt")


def process_image_dir(client, img_dir: str, out_dir: str, img_exts, model: str, sleep: float, overwrite: bool, max_output_tokens: int):
    os.makedirs(out_dir, exist_ok=True)

    images = sorted(
        f for f in os.listdir(img_dir)
        if is_supported_image(f, img_exts)
    )
    print(f"Found {len(images)} images in {img_dir}")

    success, skip, fail = 0, 0, 0
    for fname in images:
        stem = os.path.splitext(fname)[0]
        out_path = os.path.join(out_dir, f"{stem}.txt")

        if os.path.exists(out_path) and not overwrite:
            skip += 1
            continue

        img_path = os.path.join(img_dir, fname)
        try:
            result = query_gpt(client, img_path, model=model, max_output_tokens=max_output_tokens)
            lines = [l.strip() for l in result.splitlines() if l.strip()]
            while len(lines) < 3:
                lines.append("")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines[:3]) + "\n")
            print(f"[OK] {stem}")
            success += 1
        except Exception as e:
            print(f"[FAIL] {stem}: {e}")
            fail += 1

        time.sleep(sleep)

    print(f"Done for {img_dir}. success={success} skipped={skip} failed={fail}\n")
    return success, skip, fail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-dir", nargs="+", required=True, help="One or more folders with input images")
    parser.add_argument(
        "--out-dir",
        help="Folder to save .txt files for a single input folder (default: <img-dir parent>/<img-dir name>_gpt)",
    )
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="OpenAI API key")
    parser.add_argument(
        "--img-ext",
        default=".jpg,.jpeg,.png",
        help="Comma-separated image extensions, or '*' for common formats (default: .jpg,.jpeg,.png)",
    )
    parser.add_argument("--model", default="gpt-5-mini", help="OpenAI model (default: gpt-5-mini)")
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        help=f"Max output tokens for the model response (default: {DEFAULT_MAX_OUTPUT_TOKENS})",
    )
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between requests")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing txt files")
    args = parser.parse_args()

    if args.out_dir is not None and len(args.img_dir) != 1:
        raise ValueError("--out-dir can only be used with a single --img-dir")
    if not args.api_key:
        raise ValueError("OpenAI API key is required. Set DEFAULT_API_KEY or pass --api-key.")

    client = openai.OpenAI(api_key=args.api_key)
    img_exts = parse_img_exts(args.img_ext)
    total_success, total_skip, total_fail = 0, 0, 0

    for img_dir in args.img_dir:
        out_dir = args.out_dir if args.out_dir is not None else build_default_out_dir(img_dir)
        success, skip, fail = process_image_dir(
            client=client,
            img_dir=img_dir,
            out_dir=out_dir,
            img_exts=img_exts,
            model=args.model,
            sleep=args.sleep,
            overwrite=args.overwrite,
            max_output_tokens=args.max_output_tokens,
        )
        total_success += success
        total_skip += skip
        total_fail += fail

    print(f"All folders done. success={total_success} skipped={total_skip} failed={total_fail}")


if __name__ == "__main__":
    main()
