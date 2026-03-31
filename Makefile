NVCC     = /usr/local/cuda-12.8/bin/nvcc
CUDA_INC = /usr/local/cuda-12.8/include
CC       = gcc
CFLAGS   = -O2 -Wall -Iinclude -I$(CUDA_INC)
NVFLAGS  = -O2 -arch=sm_120 -Iinclude --compiler-options "-Wall -Wno-unused-function"
LDFLAGS  = -L/usr/local/cuda-12.8/lib64 -lcublas -lcublasLt -lcufft -lcudart -lm

BUILD    = build
TARGET   = glm_asr_infer

C_SRC    = src/main.c src/audio_io.c src/safetensors.c src/tokenizer.c src/model.c src/engine.c src/kv_pool.c src/sequence.c src/scheduler.c
CU_SRC   = cuda/kernels.cu cuda/mel.cu cuda/encoder.cu cuda/decoder.cu cuda/nvfp4_cutlass.cu cuda/paged_kv.cu

C_OBJ    = $(patsubst src/%.c,$(BUILD)/%.o,$(C_SRC))
CU_OBJ   = $(patsubst cuda/%.cu,$(BUILD)/%.cu.o,$(CU_SRC))

all: $(BUILD) $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/%.cu.o: cuda/%.cu
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(TARGET): $(C_OBJ) $(CU_OBJ)
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD) $(TARGET)

run: $(TARGET)
	./$(TARGET) \
		--model /data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq \
		--audio /data/fwsr/glm-asr/audio_raw.bin \
		--mel-filters /data/fwsr/glm-asr/mel_filters.bin

.PHONY: all clean run
