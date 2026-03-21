# GLM-ASR NVFP4 Inference Engine — 开发文档

## 项目目标

构建一个**纯 CUDA C 推理引擎**（独立二进制文件），用于 GLM-ASR NVFP4 模型（`glm-asr-nvfp4-awq`），可在任意 RTX 50 系列（Blackwell SM120）GPU 上运行。

核心要求：
1. 加载 safetensors（FP4 权重）和 tokenizer
2. 处理原始 PCM 音频（float32, 16kHz）→ mel 频谱（CUDA）→ 转录
3. 使用 W4A4 计算：权重以 FP4 存储，在 cuBLAS GEMM 前反量化为 bf16，**无需 CUTLASS**
4. 输出路径：`/data/fwsr/glm-asr/Infer-engine/glm_asr_infer`

---

## 仓库文件结构

```
Infer-engine/
├── Makefile                          # nvcc -arch=sm_120, CUDA 12.8, links cuBLAS/cuFFT/cudart
├── include/
│   ├── types.h                      # Tensor, ModelConfig, WeightStore, KVCache, DTYPE_* 枚举, CHECK/CUDA_CHECK 宏
│   ├── safetensors.h                # safetensors_load/free API 声明
│   ├── tokenizer.h                  # tokenizer_load/decode API 声明
│   ├── model.h                      # Model 结构体, model_load/free 声明
│   ├── engine.h                     # Engine 结构体, engine_transcribe API 声明
│   └── cuda_kernels.h               # 所有 CUDA kernel 的 C-compatible extern 声明（使用 uint16_t* 而非 __nv_bfloat16*）
├── src/
│   ├── main.c                       # 入口点，CLI 参数解析
│   ├── safetensors.c                # 解析 safetensors 格式（JSON header + mmap 数据）
│   ├── tokenizer.c                  # BPE decode，ByteLevel GPT-2 mapping
│   ├── model.c                      # config.json 解析器，模型加载，cuBLAS 初始化
│   └── engine.c                     # 完整推理流水线编排
└── cuda/
    ├── kernels.cuh                  # CUDA kernel 声明（extern "C" 块）
    ├── kernels.cu                   # 工具 kernel：fp4_dequant, rmsnorm, layernorm, gelu, silu, rope,
    │                                 # embedding, residual_add, concat_4frames, bf16_linear, fp4_linear,
    │                                 # softmax_inplace, transpose_2d, conv1d_forward (cuBLAS-based),
    │                                 # lm_head_argmax, kv_cache_alloc/free
    ├── mel.cu                       # Mel 频谱图（从 mel_profile_v3.cu 改编）
    ├── encoder.cu                   # 32 层音频 encoder 前向传播（双向注意力）
    └── decoder.cu                   # 28 层 Llama decoder 前向传播（FP4 权重，GQA，KV cache）
```

---

## 架构决策

### 为什么不用 CUTLASS 做 W4A4
- 用户目标：任意 50 系列 GPU 的可移植二进制
- CUTLASS FP4 kernel 需要 Blackwell SM100+，但 cuBLAS bf16 GEMM 任意 GPU 都支持
- 方案：FP4 权重以 uint8 打包加载 → GEMM 前在 GPU 上反量化为 bf16 → 标准 cuBLAS bf16 matmul
- 内存权衡：644MB safetensors → 反量化后约 2.5GB bf16（仍可放入 16GB VRAM）

### 模型前向流程
```
PCM float32 [480597 samples, 30s]
  → mel_spectrogram (cuFFT R2C)      → [128, 3000] bf16
  → conv1d_forward (cuBLAS GEMM×3)   → [1280, 3000] bf16
  → gelu_inplace
  → conv1d_forward (cuBLAS GEMM×3)   → [1280, 1500] bf16  (stride=2)
  → gelu_inplace
  → transpose_2d                      → [1500, 1280] bf16
  → encoder_forward (32 层)           → [1500, 1280] bf16
  → concat_4frames                    → [375, 5120] bf16
  → Projector Linear (bf16)          → [375, 2048] bf16
  → embed tokens + inject audio       → [seq, 2048] bf16
  → decoder_prefill (28 层)           → prefill logits
  → autoregressive decode loop        → token IDs
  → tokenizer_decode                  → UTF-8 text
```

### Flash Attention 最大 Prefill 长度
- 原始文档只考虑了 Decoder（~400-500 tokens）
- **Encoder 更大**：30s 音频 → 3000 mel frames → conv2 stride=2 → **1500 encoder tokens**
- 因此 Flash Attention 必须在 Encoder 中处理最多 **1500** 序列长度

---

## 已完成工作

### 构建系统
- Makefile 目标 SM120 (RTX 5070 Ti), CUDA 12.8
- nvcc 混合编译 C (.c) + CUDA (.cu)
- C 文件通过 `-I/usr/local/cuda-12.8/include` 引入 cuda_runtime.h

### C 头文件与类型
- `include/types.h`：核心数据结构，`ws_get`/`ws_get_const` 权重查找，`CHECK`/`CUDA_CHECK` 宏
- `include/cuda_kernels.h`：**C-compatible extern 声明**（使用 `uint16_t*` 而非 `__nv_bfloat16*`）— 这是链接成功的关键

### Safetensors 加载器 (`src/safetensors.c`)
- 读取 8 字节 header_size (little-endian)，然后解析 JSON 元数据
- 每个 tensor：cudaMalloc GPU 内存，fseek+read 数据区
- dtype 映射："BF16"→DTYPE_BF16, "U8"→DTYPE_UINT8, "F32"→DTYPE_FP32, "F8_E4M3"→DTYPE_FP8
- 从 `glm-asr-nvfp4-awq/model.safetensors` 加载 **1361 个 tensor**
- JSON 解析器：`strstr` 查找 keys，`skip_value` 处理嵌套对象，正确处理逗号

### Tokenizer (`src/tokenizer.c`)
- 解析 `tokenizer.json`（嵌套 BPE model，vocab + added_tokens）
- `parse_vocab`：提取 string→id 映射，反向为 id→string（59246 条目）
- `parse_added_tokens`：处理特殊 token（17 条，ids 59247-59263）
- ByteLevel BPE decode：GPT-2 byte mapping，Ġ→空格处理

### Config 解析器 (`src/model.c`)
- `model_config_from_json`：用 `strstr` 解析各 section key + `parse_nested_int` 解析值
- 正确解析：enc_hidden=1280, enc_layers=32, enc_heads=20, enc_head_dim=64, enc_ffn=5120, dec_hidden=2048, dec_layers=28, dec_heads=16, dec_kv_heads=4, vocab_size=59264, audio_token_id=59260

### CUDA Kernels (`cuda/kernels.cu`)
- **fp4_dequant_to_bf16**：uint8→2×FP4 E2M1（查表），应用 block_scale (FP8 E4M3) × global_scale
- **rmsnorm**：warp shuffle 归约，bf16 计算
- **layernorm**：可选 bias，行级
- **gelu_inplace / silu_inplace / silu_elementwise_mul**：bf16 逐元素
- **rope_encoder**：部分 rotary（0.5 factor），head_dim=64
- **rope_decoder**：完整 rotary，head_dim=128，带 pos_offset
- **embedding_lookup / residual_add / concat_4frames**：内存操作
- **softmax_inplace**：CUDA kernel + warp shuffle（替换了损坏的 CPU 循环）
- **transpose_2d**：合并的 2D 转置
- **bf16_linear**：cublasGemmEx wrapper (CUBLAS_OP_T, CUBLAS_COMPUTE_32F, bf16)
- **fp4_linear**：反量化 → bf16_linear（W4A4 计算路径）
- **conv1d_forward**：**基于 cuBLAS**（见下文）
- **lm_head_argmax**：argmax over vocab logits
- **kv_cache_alloc/free**：KV cache GPU 内存

### Conv1d 实现 (`cuda/kernels.cu`)
- **严重 bug**：朴素三重循环 kernel 导致 Xorg GPU 看门狗超时
- **修复**：重写为 im2col + cuBLAS GEMM：
  - `strided_copy_kernel`：每次 GEMM 调用提取一个移位 slice
  - `extract_conv_weight_slice`：收集当前 kernel 位置的权重 slice
  - 每次 conv1d 调用 3× cublasGemmEx
  - `add_bias_2d_kernel`：GEMM 后 bias 加法
  - cuBLAS handle 每次调用创建/销毁（对 2 个 conv 层可接受）

### Mel 频谱图 (`cuda/mel.cu`)
- 从 `mel_profile_v3.cu` 改编
- 输入：GPU 上的 float32 PCM，GPU 上的转置 mel_filters [201, 128] float32
- 输出：[128, 3000] bf16 mel 频谱图，30s 音频 3000 frames
- 使用 cuFFT R2C batched plan，CUB max reduction，window kernel，mel 矩阵乘法
- **bug fix**：`MAX_SAMPLES = 3000*160+400 = 480400`，但 `audio_raw.bin` 有 480597 samples → 取两者较小值

### Encoder Forward (`cuda/encoder.cu`)
- 32 层双向 transformer encoder
- **bug fix**：移除损坏的 CPU softmax 循环 → 替换为 `softmax_inplace` CUDA kernel
- **bug fix**：cuBLAS compute type `CUDA_R_16BF` → `CUBLAS_COMPUTE_32F`，alpha/beta `bf16` → `float`
- **bug fix**：权重名 `out_proj` → `o_proj`（匹配 safetensors）
- **bug fix**：layernorm 名 `final_layer_norm` → `post_attention_layernorm`
- **bug fix**：添加所有 bias 查找
- **bug fix**：`d_hidden_buf` 分配从 `enc_hidden` 增至 `enc_ffn=5120`（用于 FFN）
- **bug fix**：`encoder_forward` 接收转置后的 `[seq, 1280]`（engine.c 在调用前做了 conv→transpose）
- cuBLAS batched strided GEMM 用于 attention Q@K^T 和 softmax@V
- RoPE 部分 rotary（0.5 factor）作用于 Q 和 K

### Engine Pipeline (`src/engine.c`)
- 完整流水线：PCM 上传 → mel → conv1 → gelu → conv2 → gelu → transpose → encoder → concat → projector → embed → decoder prefill → 自回归循环 → decode
- **bug fix**：`max_audio_frames` 设为 3000（mel frames），而非 1500
- **bug fix**：`num_mel_bins` 默认为 0 → 需 model.c config 解析修复
- Conv 层：使用 cuBLAS 调用 `conv1d_forward`（不再有看门狗超时）
- 每步后 `cudaDeviceSynchronize` + 错误检查

### 链接修复
- **bug fix**：`extern "C"` 包装 — .cu 文件中的 CUDA 函数需要 extern "C" 因为它们被 C 代码调用
- **bug fix**：设备内置 `warpSize` → `#define WARP_SIZE 32`（分离编译链接错误）
- **bug fix**：重复函数定义（encoder_forward/decoder_prefill 同时在 kernels.cu stubs 和 encoder.cu/decoder.cu 中）→ 从 kernels.cu 移除 stubs
- **bug fix**：`kernels.cu` 未包含 `kernels.cuh` → 直接添加 `extern "C"` 包装

### 调试基础设施
- `fprintf(stderr, ...)` 每步后打印（stderr 无缓冲，立即刷新）
- `cudaGetErrorString` 检查每个 cudaMalloc/cudaMemcpy/cudaDeviceSynchronize
- `nvidia-smi` 检查 GPU 内存
- `compute-sanitizer --tool memcheck` 检查 CUDA 内存错误

---

## 已知 Bug 与修复过程

### 1. Conv1d cuBLAS 重写（已修复 ✅）

**问题**：朴素三重循环 kernel 在 Xorg GPU 看门狗下超时（>5s）。

**症状**：`conv1` 成功，`conv2` 开始后立即超时，`timeout: the monitored command dumped core`。

**调试过程**：
1. 添加 `fprintf` + `fflush` 每步追踪
2. 确认所有 GEMM 返回 `status=0`（成功）
3. 确认 `w_slice freed / shifted freed / cublas destroyed` 都打印
4. 确认 `gelu conv2 done / conv1_out freed / transpose done / conv2_out freed` 都打印
5. 确认 encoder_forward 返回
6. 确认 concat_4frames 完成
7. 确认 linear_1 和 linear_2 完成

**修复**：重写为 im2col + 3× cuBLAS GEMM per conv1d 层。

### 2. Config 解析器 (`src/model.c`)

**问题**：`parse_nested_int` 在遇到 `rope_parameters` 内部 `}` 时就退出了，没解析到 `vocab_size`（最后一个字段）。

**根因**：
1. `parse_nested_int` 没有追踪 brace depth → 在嵌套对象处提前退出
2. `parse_nested_int` 修改了指针，多个字段共享 `tmp` → 后续字段得到错误值
3. `audio_token_id` strncmp 长度错误（15 vs 16）
4. 顶层 `vocab_size` 未单独解析

**修复**：
- 添加 brace-depth 追踪
- 每个 section 用独立指针 `const char *sec = ...`
- vocab_size 单独解析

### 3. Tokenizer added_tokens（未完成 ⚠️）

**问题**：`parse_added_tokens` 解析失败，17 个 token（ids 59247-59263）缺失。

**根因**：`strstr(json, "\"added_tokens\":")` 找到 section，但数组解析未填充 lookup 表。

**影响**：特殊 token 如 `<|endoftext|>` 无法正确解码。

### 4. Conv1d 内存溢出（已修复 ✅）

**问题**：engine.c 中 `conv2_out_len = (conv1_out_len + 2 * 1 - 3) / 2 + 1` 公式在 `conv1_out_len=3000` 时得 `1499`，但 conv1d_forward 内部公式得 `1500`，导致 buffer 略小。

**修复**：统一使用公式 `(seq + 2*pad - kernel) / stride + 1`。实际调试中确认两个公式都给出 1500（因为 3000 是偶数），但 buffer 大小应严格匹配函数内部计算值。

### 5. Decoder dequant_buf 大小（已确认 ✅）

**问题**：decoder_prefill 崩溃，怀疑 dequant_buf 太小的 M/N/K 混淆。

**根因**：调试输出确认 dequant_buf 分配为 `dec_ffn × dec_hidden = 6144 × 2048`，fp4_linear 中当 K=2048 时访问 `dequant_buf[m*K + k]`，这是正确的。

**确认**：decoder_prefill 调用 fp4_linear 的参数顺序是 `(handle, out, dequant_buf, x, weight, ...)`，fp4_linear 内部 `fp4_dequant_to_bf16(dequant_buf, w_packed, ...)` 在 dequant_buf 中填充反量化权重，然后 `bf16_linear(handle, out, x, dequant_buf, ...)` 用 dequant_buf 做 GEMM — 这个流程是正确的。

### 6. Encoder Q/K/V layout for batched GEMM（未测试 ⚠️）

**状态**：`d_q_buf` 和 `d_k_buf` 存储为 `[seq, hidden]` where `hidden = 20 * 64 = 1280`。cuBLAS batched GEMM 用 `CUBLAS_OP_T` 和 strides，假设每个 head 内 Q[h] 在偏移 `h*head_dim`。RoPE 原位修改 Q 和 K — stride layout 必须一致。

**状态**：encoder_forward 还未完成成功运行。

### 7. FP4 反量化流水线（已编译，未测试 ⚠️）

**状态**：`fp4_linear` 调用 `fp4_dequant_to_bf16` 在 `dequant_buf` 上，然后 `bf16_linear`。`pre_quant_scale` 是可选的（仅某些层如 `o_proj` 有）。

---

## 当前测试输出

```
Loaded audio: 480597 samples (30.04 seconds)
Loaded 1361 tensors from .../glm-asr-nvfp4-awq/model.safetensors
Loaded 59246 vocab entries
WARNING: Missing piece for id 59247 ... 59263
Loaded mel filters: 201 x 128
engine_transcribe: samples=480597, enc_hidden=1280, vocab=59264
cudaMalloc d_pcm: no error
cudaMemcpy d_pcm: no error
mel done: n_frames=3000
Starting conv layers...
conv1 done, starting conv2...
conv2 done
transpose done
Model config loaded:
  Encoder: hidden=1280, layers=32, heads=20, ffn=5120
  Decoder: hidden=2048, layers=28, heads=16, kv_heads=4, ffn=6144
  Vocab: 59264, audio_token: 59260, pad_token: 59260
Encoder input: [1500, 1280]
encoder_forward returned
concat_4frames done
proj1 allocated: 375 x 4096
linear_1 done
linear_2 done
decoder_prefill: total_seq=380 dec_hidden=2048
[crashes inside decoder_prefill — fp4_linear 或 attention kernel 需要调试]
```

---

## 调试方法总结

### 逐步隔离法
通过在每个关键步骤后添加 `fprintf(stderr, "...\n"); fflush(stderr);` 配合 `cudaDeviceSynchronize()`，可以精确定位崩溃位置。

### 进程状态判断
- `timeout: the monitored command dumped core`：进程被外部看门狗杀死（>5s GPU 操作）
- `Segmentation fault`：CPU 端空指针/越界访问
- `cudaError`：GPU 内存操作失败

### 崩溃位置追踪
通过在以下位置添加 debug 输出，可以逐步缩小范围：
1. conv1d_forward 内部（GEMM 前/GEMM 后/memcpy/allocate）
2. engine.c 中 conv1 → conv2 → transpose → encoder → concat → linear_1 → linear_2 → decoder_prefill 每步之后
3. decoder_prefill 内部每层 self-attention / MLP 各阶段

---

## CLI 用法

```bash
./glm_asr_infer --model /path/to/glm-asr-nvfp4-awq \
                --audio /path/to/audio_raw.bin \
                --mel-filters /path/to/mel_filters.bin
```

- `audio_raw.bin`：float32 PCM，16kHz，单声道
- `mel_filters.bin`：201×128 float32（已转置）

---

## 参考数据文件
- Model: `/data/fwsr/glm-asr/GLM-ASR/glm-asr-nvfp4-awq/`
- Audio: `/data/fwsr/glm-asr/audio_raw.bin` (480597 float32 samples, 30.04s @ 16kHz)
- Mel filters: `/data/fwsr/glm-asr/mel_filters.bin` (201×128 float32, transposed)

---

## 下一步（优先级顺序）

1. **调试 decoder_prefill** — 精确定位 fp4_linear 或 attention 中的崩溃
2. **测试 projector + decoder prefill** — 完成完整 prefill pass
3. **自回归 decode loop** — 实现 token-by-token 生成与 KV cache
4. **修复 tokenizer added_tokens** — 调试 `parse_added_tokens`
5. **端到端测试** — 与 Python reference 比对输出
6. **清理 debug prints** — 移除所有 `fprintf(stderr, ...)` 调试语句
7. **Profile and optimize** — attention kernels, KV cache, 内存复用
