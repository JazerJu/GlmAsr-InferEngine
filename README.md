# GLM-ASR Infer-engine

CUDA C inference engine for `glm-asr-nvfp4-awq` on RTX 50 series GPUs.

## Current path

- Packed FP4 weights
- GPU dequantization to bf16
- cuBLAS bf16 GEMM

This is the stable baseline before native NVFP4/CUTLASS GEMM work.

## Build

```bash
make clean && make
```

## Run

```bash
./glm_asr_infer \
  --model /data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq \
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

Run the baseline kernel on the converted test input:

```bash
./glm_asr_infer \
  --model /data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq \
  --audio /data/fwsr/glm-asr/GLM-ASR/cut_16k_f32le.bin \
  --mel-filters /data/fwsr/glm-asr/mel_filters.bin
```

Expected phrase for this test clip: `Claude Code`.

## Next target

After validating the bf16 baseline, the next step is native NVFP4/CUTLASS GEMM integration for the decoder path.
