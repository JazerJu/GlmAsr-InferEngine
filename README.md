# GLM-ASR Infer-engine

CUDA C inference engine for `GLM-ASR-Nano-2512` (BF16) on RTX 50 series GPUs.

## Current path

- BF16 weights (best performance)
- cuBLAS bf16 GEMM + vLLM FA2 thin wrapper for encoder attention
- NVFP4 path available but slower without w4a16 quantization

## Build

```bash
make clean && make
bash build_thin_wrapper.sh  # FA2 thin wrapper (required for best encoder perf)
```

## Run

```bash
MODEL_BF16=/data/.cache/huggingface/hub/models--zai-org--GLM-ASR-Nano-2512/snapshots/61ba4e0b3309b6656edea3e93e419f7bd5c61957

./glm_asr_infer \
  --model $MODEL_BF16 \
  --audio /data/fwsr/glm-asr/audio_raw.bin \
  --mel-filters /data/fwsr/glm-asr/mel_filters.bin
```

## Input format

- `--audio`: float32 PCM, mono, 16 kHz, raw binary
- `--mel-filters`: float32 mel filter bank binary

## cut.wav test flow

Convert `cut.wav` to a 16 kHz mp3 test file:

```bash
ffmpeg -y \
  -i /data/fwsr/glm-asr/GLM-ASR/cut.wav \
  -ar 16000 -ac 1 \
  /data/fwsr/glm-asr/GLM-ASR/cut_16k.mp3
```

Decode that mp3 into the raw float32 PCM format required by the engine:

```bash
ffmpeg -y \
  -i /data/fwsr/glm-asr/GLM-ASR/cut_16k.mp3 \
  -f f32le -ac 1 -ar 16000 \
  /data/fwsr/glm-asr/GLM-ASR/cut_16k_f32le.bin
```

Run on the converted test input:

```bash
./glm_asr_infer \
  --model $MODEL_BF16 \
  --audio /data/fwsr/glm-asr/GLM-ASR/cut_16k_f32le.bin \
  --mel-filters /data/fwsr/glm-asr/mel_filters.bin
```

Expected phrase for this test clip: `Claude Code`.

## Benchmarks

Best results (BF16 model, FA2 thin wrapper, RTX 5070 Ti):

| Test | Time | RTFx |
|------|------|------|
| Pad30s 256 enc-only | 11.2s | 686x |
| Full 2611 LibriSpeech | 45.9s | 417x |

See `AGENTS.md` for full benchmark commands and NSYS profiling instructions.
