#!/bin/bash
echo "============================================"
echo "  Base (without text cross-attention)"
echo "============================================"
python bench_flops.py \
    --checkpoint /workspace/Hi-SAM/pretrained_checkpoint/sam_tss_l_textseg.pth \
    --model-type vit_l \
    --text-encoder clip \
    --text-prompt-len 12 \
    --text-fusion gated \
    --warmup 10 \
    --repeat 100

echo ""
echo "============================================"
echo "  With text cross-attention"
echo "============================================"
python bench_flops.py \
    --checkpoint /workspace/Hi-SAM/pretrained_checkpoint/sam_tss_l_textseg.pth \
    --model-type vit_l \
    --text-encoder clip \
    --text-prompt-len 12 \
    --text-fusion gated \
    --text-mode progressive \
    --with-text \
    --warmup 10 \
    --repeat 100
