#!/bin/bash
# FA2 Bridge vs Q32_K32 benchmark comparison
# Usage: bash bench_fa2_vs_q32.sh [NUM_SAMPLES]

cd "$(dirname "$0")"
N=${1:-256}

TORCH_LIB="/data/fwsr/glm-asr/GLM-ASR/venv/lib/python3.12/site-packages/torch/lib"
CUDA12_LIB="/usr/local/cuda-12/targets/x86_64-linux/lib"
export LD_LIBRARY_PATH="$TORCH_LIB:$CUDA12_LIB:$LD_LIBRARY_PATH"

MODEL="/data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq"
MEL="/data/fwsr/glm-asr/output/mel_filters.bin"
ENGINE="./glm_asr_infer"

echo "========================================="
echo "  Q32_K32 (GLMASR_ENCODER_FA_PV_MMA_Q32_K32=1)"
echo "  $N samples"
echo "========================================="
GLMASR_ENCODER_FA_PIPELINED=1 \
GLMASR_ENCODER_FA_PV_MMA_Q32_K32=1 \
GLMASR_ENCODER_FA_LONG_MIN_SEQ=1 \
GLMASR_ENCODER_FA_MIN_SEQ=1 \
GLMASR_ENCODER_FA_MEDIUM_MIN_SEQ=1 \
GLMASR_VRAM_UTIL=0.9 GLMASR_MAX_SEQS=256 GLMASR_PROFILE=1 \
python3 eval_batch_test.py \
  --engine "$ENGINE" --model "$MODEL" --mel "$MEL" \
  --start 9 --num "$N" \
  2>/tmp/q32k32_profile.log \
  | grep -E "TOTAL|INFER|RTFx|encoder_attn|ERROR"

echo ""
echo "========================================="
echo "  FA2 Bridge (GLMASR_ENCODER_FA_VLLM=1)"
echo "  $N samples"
echo "========================================="
GLMASR_ENCODER_FA_VLLM=1 \
GLMASR_VRAM_UTIL=0.9 GLMASR_MAX_SEQS=256 GLMASR_PROFILE=1 \
python3 eval_batch_test.py \
  --engine "$ENGINE" --model "$MODEL" --mel "$MEL" \
  --start 9 --num "$N" \
  2>/tmp/fa2_profile.log \
  | grep -E "TOTAL|INFER|RTFx|encoder_attn|ERROR"

echo ""
echo "=== Profile logs ==="
echo "  Q32_K32: /tmp/q32k32_profile.log"
echo "  FA2:     /tmp/fa2_profile.log"
