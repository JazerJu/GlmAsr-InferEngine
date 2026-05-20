# GLM-ASR 推理引擎笔记

## 1. Encoder 架构细节

### 输入形状（30s 音频）

| 阶段 | 形状 | 说明 |
|------|------|------|
| 原始 PCM | (480000,) | 30s x 16000 Hz |
| Mel 频谱图 | (128, 3000) | 128 mel bins, 3000 帧 |
| Conv1D (stride=1) | (1280, 3000) | 128->1280, 保持 3000 帧 |
| Conv2D (stride=**2**) | (1280, **1500**) | **3000->1500**，stride=2 减半 |
| **Encoder** | **(1500, 1280)** | 32 层双向 attention |

Encoder 看到的是 **1500 个 token，每个维度 1280**（不是 20x64 的三维张量，20 heads x 64 dim 的拆分在 attention 内部做）。

### Half-RoPE（Encoder，每层都有）

- `partial_rotary_factor = 0.5`
- `head_dim = 64`，旋转前 32 维，后 32 维不变
- 16 对 (i, i+16) 配对旋转，`rotate_half` 约定
- **32 层每一层都做 Half-RoPE**

```c
// encoder.cu:794 — 每层循环内调用
rope_encoder(q_slice, k_slice, seq_len, num_heads, head_dim, 0.5f);
```

### Decoder RoPE（每层都有）

- Full RoPE，head_dim=128，全部 128 维旋转
- 28 层每一层都做，Q 和 K 都旋转
- 标准 Llama 风格

### Encoder vs Decoder 对比

| | Encoder | Decoder |
|---|---|---|
| 层数 | 32 | 28 |
| RoPE 类型 | Half-RoPE (factor=0.5) | Full RoPE |
| head_dim | 64，旋转前 32 维 | 128，全部旋转 |
| heads | 20 | 16 query / 4 KV (GQA) |
| FFN 激活 | GELU | SiLU (gate) |

---

## 2. 不用 cuDNN FA4 而手搓 Attention Kernel 的原因

### Encoder 端

- cuDNN SDPA 接受的是**已做过 RoPE 的 Q/K**，RoPE 仍需自己算
- Encoder 的 Half-RoPE（partial rotary factor=0.5）cuDNN 不原生支持
- 当前手写 kernel 已有 simple 和 pipelined 两个版本，通过 env var 控制
- cuDNN 可作为可选后端替代手写 kernel + cuBLAS fallback，但收益有限

### Decoder 端

- GQA (16q/4kv) + paged KV (vLLM block layout) cuDNN 不直接支持
- cuDNN 的 paged attention API 与项目自定义的 KV pool 布局不兼容
- cuDNN 对单 token decode 场景优化不足

### cuDNN 额外代价

- `libcudnn.so` 约 700-900 MB 磁盘空间
- 增加分发体量，且当前项目未使用 cuDNN

---

## 3. 编译与分发

### 运行时依赖

| DLL | 大小 | 来源 |
|-----|------|------|
| `cublas64_12.dll` | ~100 MB | CUDA Toolkit bin/ |
| `cublasLt64_12.dll` | ~600-700 MB | CUDA Toolkit bin/ |
| `cufft64_11.dll` | ~250 MB | CUDA Toolkit bin/ |
| `cudart64_12.dll` | ~712 KB | CUDA Toolkit bin/，或用 `-cudart=static` 静态链接 |

**总计约 1 GB 的 DLL。**

### Windows 编译需要

- CUDA Toolkit 12.8（含 nvcc + 头文件 + .lib）
- Visual Studio 2019/2022（MSVC 编译器）
- Makefile 需改用 nmake 或换 CMake

### Windows 纯运行需要

- **只需 NVIDIA Driver + 上述 3-4 个 DLL**，不需要装 CUDA Toolkit
- DLL 放在 exe 旁边或加入 PATH 即可

### 多 GPU 架构支持

默认 `-arch=sm_120` 只支持 RTX 50 系。支持 30/40 系需改为：

```makefile
NVFLAGS = -O2 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120
```

NVFP4 权重格式只是存储格式，默认路径是软件 dequant 到 BF16 再走 cuBLAS，**30/40 系完全能用**。原生 FP4 CUTLASS 路径（`GLMASR_USE_CUTLASS_NVFP4=1`）才是 Blackwell 专属。

---

## 4. whisper-standalone-win 与 VideoCaptioner 的实践

### whisper-standalone-win 的"小"是假象

| 包 | 大小 | 内容 |
|----|------|------|
| Whisper-Faster (CPU exe) | 87.7 MB | 只有 exe，不含 CUDA DLL |
| cuBLAS + cuDNN CUDA12 DLLs | 849 MB | 单独下载 |
| Faster-Whisper-XXL (全包) | **1.42 GB** | exe + CUDA DLL + cuDNN |

"小"的秘诀是把 CUDA DLL 拆成单独下载，跟 Full-Whisper-XXL 完整包一样大。

### VideoCaptioner 的依赖策略

- **不用** Python `faster_whisper` 包，而是 `subprocess` 调外部 exe
- pip install 本体只有 ~12 MB，不含任何 CUDA 东西
- GUI 设置页引导用户从 ModelScope 下载 Faster-Whisper-XXL 全包（1.35 GB）
- 解压到 `resource/bin`，把目录加进 PATH
- **完全不管理 CUDA DLL**，全甩给下载包

### 对本项目的启示

最省事的做法：**exe + 3 个 DLL 打一个 zip（~1 GB）**，跟 Faster-Whisper-XXL 一样分发。

---

## 5. 驱动要求

### CUDA 12.8 驱动门槛

| 含义 | Windows 最低驱动 |
|------|----------------|
| CUDA 12.8 GA 配套驱动 | **570.65** |
| CUDA 12.8 Update 1 配套驱动 | **572.61** |

**不是 GPU 型号的问题，是驱动版本的问题。**

- RTX 3060 + 驱动 596.21 → ✅ 能跑
- RTX 5090 + 驱动 550.x → ❌ 跑不了

### 各 CUDA 12.x 版本最低驱动

| CUDA 版本 | Windows 最低驱动 |
|-----------|----------------|
| 12.0 GA | 527.41 |
| 12.1 GA | 531.14 |
| 12.2 GA | 536.25 |
| 12.3 GA | 545.84 |
| 12.4 GA | 551.61 |
| 12.5 GA | 555.85 |
| 12.6 GA | 560.76 |
| 12.8 GA | 570.65 |
| 12.8 Update 1 | 572.61 |

### 对活跃玩家的判断

- Steam 会自动推送 NVIDIA 驱动更新
- 鸣潮等游戏也会提示更新驱动
- 活跃玩家大概率在 570+ 以上
- 建议：exe 启动时检查 `cudaDriverGetVersion()`，低于 570 就提示更新

---

## 6. 共用 Faster-Whisper-XXL 运行时的可能性

把 exe 放到 Faster-Whisper-XXL 目录下：

| DLL | 你的项目 | FW-XXL | 能共用？ |
|-----|---------|--------|---------|
| cublas64_12.dll | 需要 | 需要 | ✅ |
| cublasLt64_12.dll | 需要 | 需要 | ✅ |
| cudart64_12.dll | 需要 | 需要 | ✅ |
| cufft64_11.dll | **需要** | 不需要 | ❌ 要自己补 |
| cudnn64_*.dll | 不需要 | 需要 | 不冲突 |

**结论：只差一个 cufft64_11.dll。** 但需注意 CUDA 小版本兼容性（soname `12` 对 `12` 匹配即可）。

---

## 7. 当前项目 Flash Attention 状态

分支 `flash-attn-sm120`，已实现：

- **Simple kernel**：在线 softmax tiling，8 warp x 2 rows/warp
- **Pipelined kernel**：动态 shared memory，128 K-tile，流水线加载
- **cuBLAS fallback**：短序列或 FA 被禁用时回退
- **Microbench**：`encoder_attn_bench.cu` 独立测试
- **Env var 控制**：
  - `GLMASR_ENCODER_FA_ENABLE=1`（默认开）
  - `GLMASR_ENCODER_FA_PIPELINED=0`（默认关）
  - `GLMASR_ENCODER_FA_MIN_SEQ=1500`（序列长度门槛）
  - `GLMASR_ENCODER_FA_FORCE_FALLBACK=0`（强制回退）
  - `GLMASR_ENCODER_FA_COMPARE_ONCE=0`（对比验证）
