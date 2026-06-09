#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python "${SCRIPT_DIR}/generate_text_prompts.py" \
  --img-dir \
  "/home/iris/detectron2/projects/PointRend/dataset/Textseg/train" \
  "/home/iris/detectron2/projects/PointRend/dataset/Textseg/valid" \
  "/home/iris/detectron2/projects/PointRend/dataset/Textseg/test" \
  "/home/iris/detectron2/projects/PointRend/dataset/total-text/Images/Train" \
  "/home/iris/detectron2/projects/PointRend/dataset/total-text/Images/Test" \
  "/home/iris/detectron2/projects/PointRend/dataset/icdar13_final/ICDAR13_train" \
  "/home/iris/detectron2/projects/PointRend/dataset/icdar13_final/ICDAR_test" \
  --img-ext ".jpg,.jpeg,.png" \
  "$@"
