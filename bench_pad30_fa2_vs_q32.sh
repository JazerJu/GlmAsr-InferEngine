#!/bin/bash
# FA2 Bridge vs Q32_K32 on 256 padded-to-30s audio files
cd "$(dirname "$0")"

PCM_DIR="/tmp/pad30s"
MODEL="/data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq"
MEL="/data/fwsr/glm-asr/output/mel_filters.bin"
ENGINE="./glm_asr_infer"
N=256

TORCH_LIB="/data/fwsr/glm-asr/GLM-ASR/venv/lib/python3.12/site-packages/torch/lib"
CUDA12_LIB="/usr/local/cuda-12/targets/x86_64-linux/lib"
export LD_LIBRARY_PATH="$TORCH_LIB:$CUDA12_LIB:$LD_LIBRARY_PATH"

run_bench() {
    local label="$1"
    shift
    local env_vars="$@"
    
    echo "=== $label ==="
    
    TMPF=$(mktemp)
    {
        echo "LOAD $MODEL"
        echo "MEL $MEL"
        echo "BATCH $N"
        ls "$PCM_DIR"/pad30_*.pcm | sort | head -$N
        echo "RUN"
    } > "$TMPF"
    
    t0=$(date +%s.%N)
    
    ok=0; errs=0
    while IFS= read -r line; do
        if [ "$line" != "READY" ] && [ -n "$line" ]; then
            if echo "$line" | grep -q "^OK"; then
                ok=$((ok + 1))
            else
                errs=$((errs + 1))
            fi
        fi
    done < <(env $env_vars "$ENGINE" --daemon < "$TMPF" 2>/tmp/_bench_stderr_$$.log)
    
    t1=$(date +%s.%N)
    dt=$(echo "$t1 - $t0" | bc)
    
    echo "  OK=$ok ERR=$errs"
    echo "  Total: ${dt}s"
    echo "  Avg: $(echo "scale=2; $dt / $N * 1000" | bc) ms/sample"
    echo "  Stderr: /tmp/_bench_stderr_$$.log"
    echo ""
}

run_bench "Q32_K32" \
  GLMASR_ENCODER_FA_PIPELINED=1 \
  GLMASR_ENCODER_FA_PV_MMA_Q32_K32=1 \
  GLMASR_ENCODER_FA_LONG_MIN_SEQ=1 \
  GLMASR_ENCODER_FA_MIN_SEQ=1 \
  GLMASR_VRAM_UTIL=0.9 GLMASR_MAX_SEQS=256

run_bench "FA2 Bridge" \
  GLMASR_ENCODER_FA_VLLM=1 \
  GLMASR_VRAM_UTIL=0.9 GLMASR_MAX_SEQS=256
