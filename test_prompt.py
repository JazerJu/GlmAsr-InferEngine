from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("/data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4", trust_remote_code=True)
messages = [
    {
        "role": "user",
        "content": [
            {"type": "audio"},
            {"type": "text", "text": "can you transcribe the speech into a written format?"},
        ],
    }
]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
print("String prompt:", repr(prompt))

tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
print("Tokens:", tokens[:15], "...", tokens[-15:])
