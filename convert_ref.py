import safetensors.torch
import torch

try:
    data = safetensors.torch.load_file("/data/fwsr/glm-asr/GLM-ASR/vllm_audio_bf16.safetensors")
    for k, v in data.items():
        print(f"{k}: {v.shape}")
        with open("audio_ref.bin", "wb") as f:
            f.write(v.cpu().view(torch.uint8).numpy().tobytes())
except Exception as e:
    print(e)
