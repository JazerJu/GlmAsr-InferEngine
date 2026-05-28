NVCC     = /usr/local/cuda-12.8/bin/nvcc
CUDA_INC = /usr/local/cuda-12.8/include
CC       = gcc
CXX      = g++
CFLAGS   = -O2 -Wall -Iinclude -I$(CUDA_INC)
CXXFLAGS = -O2 -Wall -I$(CUDA_INC)
NVFLAGS  = -O2 -std=c++17 -arch=sm_120 -Iinclude --compiler-options "-Wall -Wno-unused-function"
TORCH_RPATH = /data/fwsr/glm-asr/GLM-ASR/venv/lib/python3.12/site-packages/torch/lib
LDFLAGS  = -L/usr/local/cuda-12.8/lib64 -lcublas -lcublasLt -lcufft -lcudart -lcuda -lm -ldl
LDRPATH  = -Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker $(TORCH_RPATH)

BUILD    = build
TARGET   = glm_asr_infer
THIN_TARGET = $(BUILD)/libthin_fa2_wrapper.so
BENCH_TARGET = encoder_attn_bench
BENCH_SRC    = encoder_attn_bench.cu
BENCH_OBJ    = $(BUILD)/encoder_attn_bench.o
TMA_BENCH_TARGET = tma_copy_bench
TMA_BENCH_SRC    = tma_copy_bench.cu
TMA_BENCH_OBJ    = $(BUILD)/tma_copy_bench.o

C_SRC    = src/main.c src/audio_io.c src/safetensors.c src/tokenizer.c src/model.c src/engine.c src/kv_pool.c src/sequence.c src/scheduler.c
CU_SRC   = cuda/kernels.cu cuda/mel.cu cuda/encoder.cu cuda/decoder.cu cuda/nvfp4_cutlass.cu cuda/paged_kv.cu
EXTRA_C  = cuda/flash_fwd_vllm.c

C_OBJ    = $(patsubst src/%.c,$(BUILD)/%.o,$(C_SRC))
CU_OBJ   = $(patsubst cuda/%.cu,$(BUILD)/%.cu.o,$(CU_SRC))
EXTRA_OBJ= $(BUILD)/flash_fwd_vllm.o

all: $(BUILD) $(THIN_TARGET) $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/flash_fwd_vllm.o: cuda/flash_fwd_vllm.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(THIN_TARGET): cuda/thin_wrapper.cpp | $(BUILD)
	$(CXX) -shared -fPIC $(CXXFLAGS) -o $@ $< -L/usr/local/cuda-12.8/lib64 -lcudart -ldl

$(BUILD)/%.cu.o: cuda/%.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BENCH_OBJ): $(BENCH_SRC)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(TMA_BENCH_OBJ): $(TMA_BENCH_SRC)
	$(NVCC) $(NVFLAGS) -std=c++17 -c $< -o $@

$(TARGET): $(C_OBJ) $(CU_OBJ) $(EXTRA_OBJ)
	$(NVCC) $(NVFLAGS) $^ -o $@ $(LDFLAGS) $(LDRPATH)

$(BENCH_TARGET): $(BUILD) $(BENCH_OBJ) $(BUILD)/encoder.cu.o $(BUILD)/kernels.cu.o $(EXTRA_OBJ)
	$(NVCC) $(NVFLAGS) $(BENCH_OBJ) $(BUILD)/encoder.cu.o $(BUILD)/kernels.cu.o $(EXTRA_OBJ) -o $@ $(LDFLAGS)

bench: $(BENCH_TARGET)

$(TMA_BENCH_TARGET): $(BUILD) $(TMA_BENCH_OBJ)
	$(NVCC) $(NVFLAGS) $(TMA_BENCH_OBJ) -o $@ $(LDFLAGS) -lcuda

tma-bench: $(TMA_BENCH_TARGET)

clean:
	rm -rf $(BUILD) $(TARGET) $(BENCH_TARGET) $(TMA_BENCH_TARGET)

run: $(TARGET)
	./$(TARGET) \
		--model /data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq \
		--audio /data/fwsr/glm-asr/audio_raw.bin \
		--mel-filters /data/fwsr/glm-asr/mel_filters.bin

.PHONY: all bench tma-bench clean run
