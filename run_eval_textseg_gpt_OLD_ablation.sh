#!/bin/bash
# MLLM robustness ablation using the OLD textseg_gpt ckpt (ViT-L),
# which has healthy text_gate values (0.085~0.113).
#
# Code is restored to CURRENT mapping (location->style->semantic).
# This ablation isolates: with a checkpoint where text contributed,
# does the model respond to corrupted text at inference time?

set -e
cd "$(dirname "$0")"

CKPT=work_dirs/textseg_gpt/TextSeg-val_best.pth
MODEL=vit_l

# Detect docker vs host environment automatically.
if [[ -d "/workspace/Hi-SAM/datasets/TextSeg/test_images" ]]; then
    BASE_HI_SAM=/workspace/Hi-SAM
    BASE_DETECTRON=/workspace/detectron2
else
    BASE_HI_SAM=/home/iris/Hi-SAM
    BASE_DETECTRON=/home/iris/detectron2
fi

IM_DIR=${BASE_HI_SAM}/datasets/TextSeg/test_images
GT_DIR=${BASE_HI_SAM}/datasets/TextSeg/test_gt
PROMPT_ROOT=${BASE_DETECTRON}/projects/PointRend/dataset/Textseg
RESULT_ROOT=results/ablation_robustness_gpt_OLD

# OLD ckpt was trained with prompt_len=0 — must match here, otherwise
# learnable prompts get randomly re-initialized and inject noise.
COMMON_FLAGS="--checkpoint ${CKPT} \
              --model-type ${MODEL} \
              --im-dir ${IM_DIR} \
              --gt-dir ${GT_DIR} \
              --gt-ext .png \
              --gt-suffix _maskfg \
              --text-encoder clip \
              --text-mode progressive \
              --text-prompt-len 0 \
              --text-fusion gated"

run_one() {
    local TAG=$1
    local PROMPT_DIR=$2
    local OUT="${RESULT_ROOT}/${TAG}"
    mkdir -p "${OUT}"
    echo "============================================================"
    echo "  [${TAG}]  prompts: ${PROMPT_DIR:-<no prompts>}"
    echo "  -> ${OUT}"
    echo "============================================================"
    if [[ -z "${PROMPT_DIR}" ]]; then
        python eval_textseg_test.py ${COMMON_FLAGS} \
            --save-dir "${OUT}/masks" 2>&1 | tee "${OUT}/eval.log"
    else
        python eval_textseg_test.py ${COMMON_FLAGS} \
            --text-prompt-dir "${PROMPT_DIR}" \
            --save-dir "${OUT}/masks" 2>&1 | tee "${OUT}/eval.log"
    fi
}

# ---- A. References ----
run_one  clean             "${PROMPT_ROOT}/test_gpt"
run_one  no_cue            ""

# ---- B. Full-corruption ----
run_one  empty             "${PROMPT_ROOT}/test_gpt_empty"
run_one  random            "${PROMPT_ROOT}/test_gpt_random"
run_one  shuffled          "${PROMPT_ROOT}/test_gpt_shuffled"

# ---- C. Single-bucket shuffles ----
run_one  shuf_location     "${PROMPT_ROOT}/test_gpt_shuf_location"
run_one  shuf_style        "${PROMPT_ROOT}/test_gpt_shuf_style"
run_one  shuf_semantic     "${PROMPT_ROOT}/test_gpt_shuf_semantic"

# ---- D. Single-bucket drops ----
run_one  drop_location     "${PROMPT_ROOT}/test_gpt_drop_location"
run_one  drop_style        "${PROMPT_ROOT}/test_gpt_drop_style"
run_one  drop_semantic     "${PROMPT_ROOT}/test_gpt_drop_semantic"

echo ""
echo "All ablation runs done. Logs: ${RESULT_ROOT}/<tag>/eval.log"
