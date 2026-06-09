#!/bin/bash
# MLLM robustness ablation for the GPT-trained Hi-SAM model on TextSeg test.
#
# Trained with CLEAN gpt cues (run_train_textseg_gpt.sh) — same checkpoint reused.
# Each block below feeds a different corrupted prompt dir at inference only.
#
# Run once before:
#   python make_robustness_prompts.py \
#       --src /workspace/detectron2/projects/PointRend/dataset/Textseg/test_gpt \
#       --seed 42
#
# Resulting prompt dirs (created by the helper):
#   test_gpt              clean (reference)
#   test_gpt_empty        all 3 buckets empty
#   test_gpt_random       random gibberish
#   test_gpt_shuffled     full triplet swapped with another image
#   test_gpt_shuf_location  only location bucket shuffled
#   test_gpt_shuf_style     only style bucket shuffled
#   test_gpt_shuf_semantic  only semantic bucket shuffled
#   test_gpt_drop_location  only location dropped to ""
#   test_gpt_drop_style     only style dropped to ""
#   test_gpt_drop_semantic  only semantic dropped to ""
#
# Each condition writes masks to a distinct results/ subfolder. Then read off
# the printed mIoU/F1 to fill the ablation table.

set -e
cd "$(dirname "$0")"  # ensure CWD = Hi-SAM root

CKPT=work_dirs/textseg_gpt_v2/TextSeg-val_best.pth
MODEL=vit_h
IM_DIR=/workspace/Hi-SAM/datasets/TextSeg/test_images
GT_DIR=/workspace/Hi-SAM/datasets/TextSeg/test_gt
PROMPT_ROOT=/workspace/detectron2/projects/PointRend/dataset/Textseg
RESULT_ROOT=results/ablation_robustness_gpt_v2

# Common eval flags (must match training)
COMMON_FLAGS="--checkpoint ${CKPT} \
              --model-type ${MODEL} \
              --im-dir ${IM_DIR} \
              --gt-dir ${GT_DIR} \
              --gt-ext .png \
              --gt-suffix _maskfg \
              --text-encoder clip \
              --text-mode progressive \
              --text-prompt-len 12 \
              --text-fusion gated"

run_one() {
    local TAG=$1            # name shown in logs / save-dir
    local PROMPT_DIR=$2     # path to prompt dir; "" -> no-cue (text path disabled)
    local OUT="${RESULT_ROOT}/${TAG}"
    mkdir -p "${OUT}"
    echo "============================================================"
    echo "  [${TAG}]  prompts: ${PROMPT_DIR:-<no prompts>}"
    echo "  -> ${OUT}"
    echo "============================================================"
    if [[ -z "${PROMPT_DIR}" ]]; then
        python eval_textseg_test.py ${COMMON_FLAGS} \
            --save-dir "${OUT}/masks" \
            2>&1 | tee "${OUT}/eval.log"
    else
        python eval_textseg_test.py ${COMMON_FLAGS} \
            --text-prompt-dir "${PROMPT_DIR}" \
            --save-dir "${OUT}/masks" \
            2>&1 | tee "${OUT}/eval.log"
    fi
}

# ----- main matrix -----

# (A) References
run_one  clean             "${PROMPT_ROOT}/test_gpt"
run_one  no_cue            ""

# (B) Full-corruption (all 3 buckets)
run_one  empty             "${PROMPT_ROOT}/test_gpt_empty"
run_one  random            "${PROMPT_ROOT}/test_gpt_random"
run_one  shuffled          "${PROMPT_ROOT}/test_gpt_shuffled"

# (C) Single-bucket shuffles (which bucket is the model relying on?)
run_one  shuf_location     "${PROMPT_ROOT}/test_gpt_shuf_location"
run_one  shuf_style        "${PROMPT_ROOT}/test_gpt_shuf_style"
run_one  shuf_semantic     "${PROMPT_ROOT}/test_gpt_shuf_semantic"

# (D) Single-bucket drops (how much does each bucket contribute?)
run_one  drop_location     "${PROMPT_ROOT}/test_gpt_drop_location"
run_one  drop_style        "${PROMPT_ROOT}/test_gpt_drop_style"
run_one  drop_semantic     "${PROMPT_ROOT}/test_gpt_drop_semantic"

echo ""
echo "All ablation runs done. Logs: ${RESULT_ROOT}/<tag>/eval.log"
echo "Tip:  grep -E 'mIoU|fgIoU|F-?score' ${RESULT_ROOT}/*/eval.log"
