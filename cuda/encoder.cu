/*
 * GLM-ASR Encoder Forward Pass CUDA Implementation
 * 32-layer audio encoder with bidirectional attention
 */

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda/barrier>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include "kernels.cuh"
#include "flash_fwd_vllm.h"
#include "../include/types.h"

#define MAX_SEQ_LEN 3000
#define WARP_SIZE 32

using encoder_tma_barrier_t = cuda::barrier<cuda::thread_scope_block>;
namespace encoder_cde = cuda::device::experimental;

// Device memory for scratch buffers
static __nv_bfloat16 *d_q_buf = NULL;
static __nv_bfloat16 *d_k_buf = NULL;
static __nv_bfloat16 *d_v_buf = NULL;
static __nv_bfloat16 *d_qkv_buf = NULL;
static __nv_bfloat16 *d_qk_buf = NULL;
static __nv_bfloat16 *d_attn_buf = NULL;
static __nv_bfloat16 *d_attn_out = NULL;
static __nv_bfloat16 *d_hidden_buf = NULL;
static int *d_encoder_seq_lens = NULL;
static int *d_encoder_seq_offsets = NULL;
static int *d_encoder_row_pos = NULL;
static CUtensorMap *d_encoder_tma_k_map = NULL;
static CUtensorMap *d_encoder_tma_v_map = NULL;
static float *d_softmax_max = NULL;
static float *d_softmax_sum = NULL;
static bool buffers_allocated = false;
static int encoder_row_capacity = 0;
static int encoder_attn_seq_capacity = 0;
static ScratchProfileStats encoder_scratch_stats = {};
static EncoderAttentionProfileStats encoder_attention_stats = {};
static size_t encoder_qkv_bytes = 0;
static size_t encoder_qkv_fused_out_bytes = 0;
static size_t encoder_attn_matrix_bytes = 0;
static size_t encoder_attn_out_bytes = 0;
static size_t encoder_hidden_ffn_bytes = 0;
static size_t encoder_softmax_bytes = 0;
static size_t encoder_seq_meta_bytes = 0;
static size_t encoder_row_pos_bytes = 0;
static const void *encoder_tma_cached_k = NULL;
static const void *encoder_tma_cached_v = NULL;
static int encoder_tma_cached_seq_len = 0;
static int encoder_tma_cached_hidden_dim = 0;
#define ENCODER_MAX_LAYERS 64
static __nv_bfloat16 *d_encoder_qkv_fused_w[ENCODER_MAX_LAYERS] = {};
static __nv_bfloat16 *d_encoder_qkv_fused_b[ENCODER_MAX_LAYERS] = {};

static void encoder_note_alloc(size_t bytes) {
    encoder_scratch_stats.alloc_calls++;
    encoder_scratch_stats.alloc_bytes += (uint64_t)bytes;
    encoder_scratch_stats.current_bytes += (uint64_t)bytes;
    if (encoder_scratch_stats.current_bytes > encoder_scratch_stats.peak_bytes) {
        encoder_scratch_stats.peak_bytes = encoder_scratch_stats.current_bytes;
    }
}

static void encoder_note_free(size_t bytes) {
    encoder_scratch_stats.free_calls++;
    encoder_scratch_stats.free_bytes += (uint64_t)bytes;
    if (encoder_scratch_stats.current_bytes >= (uint64_t)bytes) {
        encoder_scratch_stats.current_bytes -= (uint64_t)bytes;
    } else {
        encoder_scratch_stats.current_bytes = 0;
    }
}

static void encoder_qkv_fused_cache_free(void) {
    for (int layer = 0; layer < ENCODER_MAX_LAYERS; layer++) {
        if (d_encoder_qkv_fused_w[layer] != NULL) {
            cudaFree(d_encoder_qkv_fused_w[layer]);
            d_encoder_qkv_fused_w[layer] = NULL;
        }
        if (d_encoder_qkv_fused_b[layer] != NULL) {
            cudaFree(d_encoder_qkv_fused_b[layer]);
            d_encoder_qkv_fused_b[layer] = NULL;
        }
    }
}

static void encoder_attention_note_fa(int seq_len, int num_heads, int used_pipeline) {
    if (seq_len <= 0 || num_heads <= 0) {
        return;
    }

    encoder_attention_stats.fa_calls++;
    if (used_pipeline) {
        encoder_attention_stats.fa_pipeline_calls++;
    } else {
        encoder_attention_stats.fa_simple_calls++;
    }
    encoder_attention_stats.fa_rows += (uint64_t)seq_len;
    encoder_attention_stats.fa_score_elems +=
        (uint64_t)seq_len * (uint64_t)seq_len * (uint64_t)num_heads;
}

static void encoder_attention_note_cublas(int seq_len, int num_heads) {
    if (seq_len <= 0 || num_heads <= 0) {
        return;
    }

    encoder_attention_stats.cublas_calls++;
    encoder_attention_stats.cublas_rows += (uint64_t)seq_len;
    encoder_attention_stats.cublas_score_elems +=
        (uint64_t)seq_len * (uint64_t)seq_len * (uint64_t)num_heads;
}

static void encoder_attention_note_compare(void) {
    encoder_attention_stats.compare_calls++;
}

static void free_encoder_buffers(void);

#define ENCODER_FA_HEAD_DIM 64
#define ENCODER_FA_HEAD_PAIRS (ENCODER_FA_HEAD_DIM / 2)
#define ENCODER_FA_WARPS 8
#define ENCODER_FA_THREADS (ENCODER_FA_WARPS * WARP_SIZE)
#define ENCODER_FA_SUBGROUP_SIZE (WARP_SIZE / 2)
#define ENCODER_FA_ROWS_PER_WARP 2
#define ENCODER_FA_Q_TILE (ENCODER_FA_WARPS * ENCODER_FA_ROWS_PER_WARP)
#define ENCODER_FA_PIPE_WARPS 20
#define ENCODER_FA_PIPE_THREADS (ENCODER_FA_PIPE_WARPS * WARP_SIZE)
#define ENCODER_FA_PIPE_ROWS_PER_WARP 2
#define ENCODER_FA_PIPE_Q_TILE (ENCODER_FA_PIPE_WARPS * ENCODER_FA_PIPE_ROWS_PER_WARP)
#define ENCODER_FA_HEAD_QUADS (ENCODER_FA_HEAD_PAIRS / 2)
#define ENCODER_FA_HEAD_OCTETS (ENCODER_FA_HEAD_PAIRS / 4)
#define ENCODER_FA_PIPE_PAD 4
#define ENCODER_FA_SIMPLE_K_TILE 64
#define ENCODER_FA_PIPE_K_TILE 64
#define ENCODER_FA_MMA_SCORE_K_TILE 16
#define ENCODER_FA_WS_K_TILE 32
#define ENCODER_FA_WS_SCORE_TILE 16
#define ENCODER_FA_WS_Q_TILE ENCODER_FA_Q_TILE
#define ENCODER_FA_WS_THREADS ENCODER_FA_THREADS
#define ENCODER_FA_WS_CONSUMER_WARPS (ENCODER_FA_WARPS - 1)
#define ENCODER_FA_WS_ROWS (ENCODER_FA_WS_CONSUMER_WARPS * ENCODER_FA_ROWS_PER_WARP)
#define ENCODER_FA_WS_SCORE_STRIDE ENCODER_FA_WS_K_TILE
#define ENCODER_FA_PV_MMA_K_TILE 16
#define ENCODER_FA_PV_MMA_WARPS 8
#define ENCODER_FA_PV_MMA_THREADS (ENCODER_FA_PV_MMA_WARPS * WARP_SIZE)
#define ENCODER_FA_PV_MMA_SCORE_TILE 16
#define ENCODER_FA_PV_MMA_SCORE_STRIDE (ENCODER_FA_PV_MMA_K_TILE + 8)
#define ENCODER_FA_PV_MMA_K_STRIDE (ENCODER_FA_HEAD_DIM + 8)
#define ENCODER_FA_PV_MMA_N_TILE 16
#define ENCODER_FA_PV_MMA_N_WARPS (ENCODER_FA_HEAD_DIM / ENCODER_FA_PV_MMA_N_TILE)
#define ENCODER_FA_PV_MMA_PROB_STRIDE (ENCODER_FA_PV_MMA_K_TILE + 8)
#define ENCODER_FA_PV_MMA_ACC_STRIDE (ENCODER_FA_HEAD_DIM + 8)
#define ENCODER_FA_Q32_TILE 32
#define ENCODER_FA_Q32_WARPS 8
#define ENCODER_FA_Q32_THREADS (ENCODER_FA_Q32_WARPS * WARP_SIZE)
#define ENCODER_FA_Q32_ROW_BLOCK 16
#define ENCODER_FA_Q32_PV_WARPS (2 * ENCODER_FA_PV_MMA_N_WARPS)
#define ENCODER_FA_Q32_SCORE_STRIDE ENCODER_FA_PV_MMA_SCORE_STRIDE
#define ENCODER_FA_Q32_PROB_STRIDE ENCODER_FA_PV_MMA_PROB_STRIDE
#define ENCODER_FA_Q32_ACC_STRIDE ENCODER_FA_PV_MMA_ACC_STRIDE
#define ENCODER_FA_Q32_V_PAD ENCODER_FA_PIPE_PAD
#define ENCODER_FA_Q32_K32_K_TILE 32
#define ENCODER_FA_Q32_K32_K_STRIDE ENCODER_FA_PV_MMA_K_STRIDE
#define ENCODER_FA_Q32_K32_V_PAD ENCODER_FA_Q32_V_PAD
#define ENCODER_FA_Q32_K32_SCORE_STRIDE (ENCODER_FA_Q32_K32_K_TILE + 8)
#define ENCODER_FA_Q32_K32_PROB_STRIDE (ENCODER_FA_Q32_K32_K_TILE + 8)
#define ENCODER_FA_Q32_TMA_WARPS 9
#define ENCODER_FA_Q32_TMA_THREADS (ENCODER_FA_Q32_TMA_WARPS * WARP_SIZE)
#define ENCODER_FA_Q32_TMA_CONSUMER_WARPS (ENCODER_FA_Q32_TMA_WARPS - 1)
#define ENCODER_FA_Q32_TMA_K_TILE 32
#define ENCODER_FA_Q32_TMA_BYTES (ENCODER_FA_Q32_TMA_K_TILE * ENCODER_FA_HEAD_DIM * (int)sizeof(__nv_bfloat16) * 2)
#define ENCODER_FA_Q32_TMA_SCORE_STRIDE ENCODER_FA_Q32_TMA_K_TILE
#define ENCODER_FA_Q32_TMA_PROB_STRIDE ENCODER_FA_Q32_TMA_K_TILE
#define ENCODER_FA_FA2_Q_TILE 64
#define ENCODER_FA_FA2_K_TILE 128
#define ENCODER_FA_FA2_WARPS 8
#define ENCODER_FA_FA2_THREADS (ENCODER_FA_FA2_WARPS * WARP_SIZE)
#define ENCODER_FA_FA2_ROW_BLOCK 16
#define ENCODER_FA_FA2_SCORE_TILE 16
#define ENCODER_FA_FA2_K_STRIDE (ENCODER_FA_HEAD_DIM + 8)
#define ENCODER_FA_FA2_V_PAD ENCODER_FA_PIPE_PAD
#define ENCODER_FA_FA2_PROB_STRIDE (ENCODER_FA_FA2_K_TILE + 8)
#define ENCODER_FA_FA2_QK_WARPS 4
#define ENCODER_FA_FA2_PV_WARPS ENCODER_FA_FA2_WARPS
#define ENCODER_FA_FA2_N_TILE 32
#define ENCODER_FA_FA2_N_SUBS 2
#define ENCODER_FA_DEFAULT_MIN_SEQ 1500
#define ENCODER_FA_DEFAULT_LONG_MIN_SEQ ENCODER_FA_DEFAULT_MIN_SEQ
#define ENCODER_FA_DEFAULT_SMEM_LIMIT (99 * 1024)
#define ENCODER_QK_MMA_TILE 16
#define ENCODER_QK_MMA_WARPS 8
#define ENCODER_QK_MMA_THREADS (ENCODER_QK_MMA_WARPS * WARP_SIZE)
__device__ __constant__ float k_encoder_rope_inv_freq_even[8] = {
    1.000000000000f, 0.316227766017f, 0.100000000000f, 0.031622776602f,
    0.010000000000f, 0.003162277660f, 0.001000000000f, 0.000316227766f
};
__device__ __constant__ float k_encoder_rope_inv_freq_odd[8] = {
    0.562341325190f, 0.177827941004f, 0.056234132519f, 0.017782794100f,
    0.005623413252f, 0.001778279410f, 0.000562341325f, 0.000177827941f
};

static int encoder_env_int_bounded(const char *name, int default_value, int min_value, int max_value) {
    const char *env = getenv(name);
    char *endptr;
    long parsed;

    if (env == NULL || env[0] == '\0') {
        return default_value;
    }

    parsed = strtol(env, &endptr, 10);
    if (endptr == env || *endptr != '\0' || parsed < (long)min_value || parsed > (long)max_value) {
        return default_value;
    }

    return (int)parsed;
}

static int encoder_fa_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_ENABLE", 1, 0, 1);
    }
    return cached;
}

static int encoder_fa_force_fallback(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_FORCE_FALLBACK", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_pipelined_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_PIPELINED", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_mma_score_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_MMA_SCORE", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_ws_tma_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_WS_TMA", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_pv_mma_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_PV_MMA", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_pv_mma_2pass_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_PV_MMA_2PASS", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_pv_mma_q32_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_PV_MMA_Q32", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_pv_mma_q32_k16_reg_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_PV_MMA_Q32_K16_REG", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_pv_mma_q32_k32_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_PV_MMA_Q32_K32", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_mma_batched_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_BATCHED", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_pv_mma_q32_tma_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_PV_MMA_Q32_TMA", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_fa2_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_FA2", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_vllm_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_VLLM", 0, 0, 1);
    }
    return cached;
}

static int encoder_qkv_fused_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_QKV_FUSED", 1, 0, 1);
    }
    return cached;
}

static int encoder_fa_compare_once_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_COMPARE_ONCE", 0, 0, 1);
    }
    return cached;
}

static int encoder_fa_compare_once_pending(void) {
    static int pending = -1;
    if (pending < 0) {
        pending = encoder_fa_compare_once_enabled();
    }
    if (pending > 0) {
        pending = 0;
        return 1;
    }
    return 0;
}

static int encoder_fa_legacy_min_seq_len(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = encoder_env_int_bounded("GLMASR_ENCODER_FA_MIN_SEQ",
                                         ENCODER_FA_DEFAULT_MIN_SEQ,
                                         1,
                                         MAX_SEQ_LEN);
    }
    return cached;
}

static int encoder_fa_medium_min_seq_len(void) {
    static int cached = -1;
    const char *env;
    char *endptr;
    long parsed;

    if (cached >= 0) {
        return cached;
    }

    env = getenv("GLMASR_ENCODER_FA_MEDIUM_MIN_SEQ");
    if (env == NULL || env[0] == '\0') {
        cached = encoder_fa_legacy_min_seq_len();
        return cached;
    }

    parsed = strtol(env, &endptr, 10);
    if (endptr == env || *endptr != '\0') {
        cached = encoder_fa_legacy_min_seq_len();
        return cached;
    }
    if (parsed < 1) {
        parsed = 1;
    }
    if (parsed > MAX_SEQ_LEN) {
        parsed = MAX_SEQ_LEN;
    }
    cached = (int)parsed;
    return cached;
}

static int encoder_fa_long_min_seq_len(void) {
    static int cached = -1;
    int medium_min;
    const char *env;
    char *endptr;
    long parsed;

    if (cached >= 0) {
        return cached;
    }

    medium_min = encoder_fa_medium_min_seq_len();
    env = getenv("GLMASR_ENCODER_FA_LONG_MIN_SEQ");
    if (env == NULL || env[0] == '\0') {
        cached = ENCODER_FA_DEFAULT_LONG_MIN_SEQ;
    } else {
        parsed = strtol(env, &endptr, 10);
        if (endptr == env || *endptr != '\0') {
            cached = ENCODER_FA_DEFAULT_LONG_MIN_SEQ;
        } else {
            if (parsed < 1) {
                parsed = 1;
            }
            if (parsed > MAX_SEQ_LEN) {
                parsed = MAX_SEQ_LEN;
            }
            cached = (int)parsed;
        }
    }

    if (cached < medium_min) {
        cached = medium_min;
    }
    return cached;
}

static int encoder_fa_smem_limit_bytes(void) {
    static int cached = -1;
    int device = 0;
    int smem_limit = 0;
    cudaError_t st;

    if (cached >= 0) {
        return cached;
    }

    st = cudaGetDevice(&device);
    if (st == cudaSuccess) {
        st = cudaDeviceGetAttribute(&smem_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    }
    if (st != cudaSuccess || smem_limit <= 0) {
        smem_limit = ENCODER_FA_DEFAULT_SMEM_LIMIT;
    }

    cached = smem_limit;
    return cached;
}

static size_t encoder_fa_simple_required_smem_bytes(void) {
    return (size_t)ENCODER_FA_SIMPLE_K_TILE * (size_t)(ENCODER_FA_HEAD_PAIRS + 1) *
           sizeof(__nv_bfloat162) * 2;
}

static size_t encoder_fa_pipeline_required_smem_bytes(void) {
    size_t pipe_tile_elems = (size_t)ENCODER_FA_PIPE_K_TILE *
                             (size_t)(ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD);
    return pipe_tile_elems * sizeof(__nv_bfloat162) * 4;
}

static size_t encoder_qk_mma_required_smem_bytes(void) {
    size_t qk_tile_bf16 = (size_t)ENCODER_QK_MMA_TILE * ENCODER_FA_HEAD_DIM;
    size_t score_tile_f32 = (size_t)ENCODER_QK_MMA_TILE * ENCODER_QK_MMA_TILE;
    return qk_tile_bf16 * sizeof(__nv_bfloat16) * (size_t)(1 + ENCODER_QK_MMA_WARPS) +
           score_tile_f32 * sizeof(float) * (size_t)ENCODER_QK_MMA_WARPS;
}

static int encoder_qk_mma_supported(void) {
    static int cached = -1;
    int major = 0;
    int minor = 0;
    cudaError_t st;

    if (cached >= 0) {
        return cached;
    }

    st = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    if (st == cudaSuccess) {
        st = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    }
    if (st != cudaSuccess) {
        cached = 0;
        return cached;
    }

    cached = (major > 8 || (major == 8 && minor >= 0)) ? 1 : 0;
    return cached;
}

static int encoder_fa_common_eligible(int hidden_dim, int num_heads, int head_dim) {
    if (!encoder_fa_enabled() || encoder_fa_force_fallback()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || num_heads <= 0 || hidden_dim <= 0) {
        return 0;
    }
    if (hidden_dim < num_heads * head_dim) {
        return 0;
    }
    return 1;
}

static int encoder_fa_simple_can_implement(int seq_len,
                                           int hidden_dim,
                                           int num_heads,
                                           int head_dim) {
    if (!encoder_fa_common_eligible(hidden_dim, num_heads, head_dim)) {
        return 0;
    }
    if (seq_len < encoder_fa_medium_min_seq_len()) {
        return 0;
    }
    if ((size_t)encoder_fa_smem_limit_bytes() < encoder_fa_simple_required_smem_bytes()) {
        return 0;
    }
    return 1;
}

static int encoder_fa_pipeline_can_implement(int seq_len,
                                             int hidden_dim,
                                             int num_heads,
                                             int head_dim) {
    if (!encoder_fa_pipelined_enabled()) {
        return 0;
    }
    if (!encoder_fa_common_eligible(hidden_dim, num_heads, head_dim)) {
        return 0;
    }
    if (seq_len < encoder_fa_long_min_seq_len()) {
        return 0;
    }
    if ((size_t)encoder_fa_smem_limit_bytes() < encoder_fa_pipeline_required_smem_bytes()) {
        return 0;
    }
    return 1;
}

__device__ __forceinline__ void encoder_rope_partial_pair(float2 in_low,
                                                           float2 in_high,
                                                           int seq_pos,
                                                           int pair_idx,
                                                           float2 *out_low,
                                                           float2 *out_high) {
    float sin0;
    float cos0;
    float sin1;
    float cos1;
    float theta0 = (float)seq_pos * k_encoder_rope_inv_freq_even[pair_idx];
    float theta1 = (float)seq_pos * k_encoder_rope_inv_freq_odd[pair_idx];
    __sincosf(theta0, &sin0, &cos0);
    __sincosf(theta1, &sin1, &cos1);

    out_low->x = in_low.x * cos0 - in_high.x * sin0;
    out_low->y = in_low.y * cos1 - in_high.y * sin1;
    out_high->x = in_high.x * cos0 + in_low.x * sin0;
    out_high->y = in_high.y * cos1 + in_low.y * sin1;
}

__device__ __forceinline__ float encoder_fa_fast_exp(float x) {
    float y;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
#else
    return __expf(x);
#endif
}

__global__ void encoder_qk_mma_tile_kernel(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    float *qk_out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)qk_out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    extern __shared__ __align__(16) unsigned char shmem_raw[];
    __nv_bfloat16 *sh_q = reinterpret_cast<__nv_bfloat16 *>(shmem_raw);
    __nv_bfloat16 *sh_k = sh_q + ENCODER_QK_MMA_TILE * ENCODER_FA_HEAD_DIM;
    float *sh_scores = reinterpret_cast<float *>(
        sh_k + (size_t)ENCODER_QK_MMA_WARPS * ENCODER_QK_MMA_TILE * ENCODER_FA_HEAD_DIM);
    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_tile_start = blockIdx.x * ENCODER_QK_MMA_TILE;
    int head = blockIdx.y;
    __nv_bfloat16 *sh_k_warp = sh_k + (size_t)warp * ENCODER_QK_MMA_TILE * ENCODER_FA_HEAD_DIM;
    float *sh_scores_warp = sh_scores + (size_t)warp * ENCODER_QK_MMA_TILE * ENCODER_QK_MMA_TILE;

    if (head >= num_heads || warp >= ENCODER_QK_MMA_WARPS) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_QK_MMA_TILE * ENCODER_FA_HEAD_DIM; idx += ENCODER_QK_MMA_THREADS) {
        int tile_row = idx / ENCODER_FA_HEAD_DIM;
        int dim = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_tile_start + tile_row;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);

        if (q_row < seq_len) {
            q_val = q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + dim];
        }
        sh_q[idx] = q_val;
    }
    __syncthreads();

    {
        int num_k_tiles = (seq_len + ENCODER_QK_MMA_TILE - 1) / ENCODER_QK_MMA_TILE;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                               ENCODER_QK_MMA_TILE,
                               ENCODER_QK_MMA_TILE,
                               ENCODER_QK_MMA_TILE,
                               __nv_bfloat16,
                               nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                               ENCODER_QK_MMA_TILE,
                               ENCODER_QK_MMA_TILE,
                               ENCODER_QK_MMA_TILE,
                               __nv_bfloat16,
                               nvcuda::wmma::col_major> b_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                               ENCODER_QK_MMA_TILE,
                               ENCODER_QK_MMA_TILE,
                               ENCODER_QK_MMA_TILE,
                               float> c_frag;

        for (int k_tile_idx = warp; k_tile_idx < num_k_tiles; k_tile_idx += ENCODER_QK_MMA_WARPS) {
            int k_tile_start = k_tile_idx * ENCODER_QK_MMA_TILE;

            for (int idx = lane; idx < ENCODER_QK_MMA_TILE * ENCODER_FA_HEAD_DIM; idx += WARP_SIZE) {
                int tile_row = idx / ENCODER_FA_HEAD_DIM;
                int dim = idx % ENCODER_FA_HEAD_DIM;
                int k_row = k_tile_start + tile_row;
                __nv_bfloat16 k_val = __float2bfloat16(0.0f);

                if (k_row < seq_len) {
                    k_val = k[(size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + dim];
                }
                sh_k_warp[idx] = k_val;
            }

            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                nvcuda::wmma::load_matrix_sync(a_frag, sh_q + d, ENCODER_FA_HEAD_DIM);
                nvcuda::wmma::load_matrix_sync(b_frag, sh_k_warp + d, ENCODER_FA_HEAD_DIM);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(sh_scores_warp,
                                            c_frag,
                                            ENCODER_QK_MMA_TILE,
                                            nvcuda::wmma::mem_row_major);

            for (int idx = lane; idx < ENCODER_QK_MMA_TILE * ENCODER_QK_MMA_TILE; idx += WARP_SIZE) {
                int q_off = idx / ENCODER_QK_MMA_TILE;
                int k_off = idx % ENCODER_QK_MMA_TILE;
                int q_row = q_tile_start + q_off;
                int k_row = k_tile_start + k_off;
                if (q_row < seq_len && k_row < seq_len) {
                    qk_out[((size_t)head * seq_len + (size_t)q_row) * seq_len + (size_t)k_row] =
                        sh_scores_warp[idx] * 0.125f;
                }
            }
        }
    }
#endif
}

__global__ void encoder_flash_attention_tile_kernel_simple(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
    __shared__ __nv_bfloat162 sh_k[ENCODER_FA_SIMPLE_K_TILE][ENCODER_FA_HEAD_PAIRS + 1];
    __shared__ __nv_bfloat162 sh_v[ENCODER_FA_SIMPLE_K_TILE][ENCODER_FA_HEAD_PAIRS + 1];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int lane16 = lane & (ENCODER_FA_SUBGROUP_SIZE - 1);
    int row_in_warp = lane / ENCODER_FA_SUBGROUP_SIZE;
    unsigned subgroup_mask = (row_in_warp == 0) ? 0x0000ffffu : 0xffff0000u;
    int head = blockIdx.y;
    int q_start = blockIdx.x * ENCODER_FA_Q_TILE;
    int q_idx = q_start + warp * ENCODER_FA_ROWS_PER_WARP + row_in_warp;

    if (head >= num_heads) {
        return;
    }

    float q0 = 0.0f;
    float q1 = 0.0f;
    float q2 = 0.0f;
    float q3 = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const float q_scale = 0.125f;

    if (q_idx < seq_len) {
        const __nv_bfloat16 *q_ptr = q + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const __nv_bfloat162 *q_pairs = reinterpret_cast<const __nv_bfloat162*>(q_ptr);
        int pair_idx = lane16 & 7;
        __nv_bfloat162 qv_low = q_pairs[pair_idx];
        __nv_bfloat162 qv_high = q_pairs[pair_idx + 8];
        __nv_bfloat162 qv1 = q_pairs[lane16 + ENCODER_FA_SUBGROUP_SIZE];
        float2 qf_low = __bfloat1622float2(qv_low);
        float2 qf_high = __bfloat1622float2(qv_high);
        float2 qf1 = __bfloat1622float2(qv1);
        float2 q_rot_low;
        float2 q_rot_high;

        encoder_rope_partial_pair(qf_low, qf_high, q_idx, pair_idx, &q_rot_low, &q_rot_high);

        if (lane16 < 8) {
            q0 = q_rot_low.x * q_scale;
            q1 = q_rot_low.y * q_scale;
        } else {
            q0 = q_rot_high.x * q_scale;
            q1 = q_rot_high.y * q_scale;
        }
        q2 = qf1.x * q_scale;
        q3 = qf1.y * q_scale;
    }

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_SIMPLE_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_SIMPLE_K_TILE) tile_len = ENCODER_FA_SIMPLE_K_TILE;

        int elems = tile_len * ENCODER_FA_HEAD_PAIRS;
        for (int idx = threadIdx.x; idx < elems; idx += ENCODER_FA_THREADS) {
            int tk = idx / ENCODER_FA_HEAD_PAIRS;
            int td = idx % ENCODER_FA_HEAD_PAIRS;
            const __nv_bfloat16 *k_ptr =
                k + (size_t)(k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr =
                v + (size_t)(k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat162 *k_pairs = reinterpret_cast<const __nv_bfloat162*>(k_ptr);
            const __nv_bfloat162 *v_pairs = reinterpret_cast<const __nv_bfloat162*>(v_ptr);

            if (td < 8) {
                float2 kf_low = __bfloat1622float2(k_pairs[td]);
                float2 kf_high = __bfloat1622float2(k_pairs[td + 8]);
                float2 k_rot_low;
                float2 k_rot_high;
                encoder_rope_partial_pair(kf_low, kf_high, k_start + tk, td, &k_rot_low, &k_rot_high);
                sh_k[tk][td] = __floats2bfloat162_rn(k_rot_low.x, k_rot_low.y);
                sh_k[tk][td + 8] = __floats2bfloat162_rn(k_rot_high.x, k_rot_high.y);
            } else if (td >= 16) {
                sh_k[tk][td] = k_pairs[td];
            }

            sh_v[tk][td] = v_pairs[td];
        }
        __syncthreads();

        if (q_idx < seq_len) {
            const __nv_bfloat162 *k_col0 = &sh_k[0][lane16];
            const __nv_bfloat162 *k_col1 = &sh_k[0][lane16 + ENCODER_FA_SUBGROUP_SIZE];
            const __nv_bfloat162 *v_col0 = &sh_v[0][lane16];
            const __nv_bfloat162 *v_col1 = &sh_v[0][lane16 + ENCODER_FA_SUBGROUP_SIZE];
#pragma unroll 4
            for (int tk = 0; tk < tile_len; tk++) {
                float2 kf0 = __bfloat1622float2(*k_col0);
                float2 kf1 = __bfloat1622float2(*k_col1);
                float score = fmaf(q0, kf0.x, q1 * kf0.y);
                score = fmaf(q2, kf1.x, score);
                score = fmaf(q3, kf1.y, score);
                for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                    score += __shfl_down_sync(subgroup_mask, score, offset, ENCODER_FA_SUBGROUP_SIZE);
                }
                score = __shfl_sync(subgroup_mask, score, 0, ENCODER_FA_SUBGROUP_SIZE);

                float beta;
                float alpha_norm;
                if (score > m) {
                    float alpha = encoder_fa_fast_exp(m - score);
                    float l_new = l * alpha + 1.0f;
                    float inv_l_new = __frcp_rn(l_new);
                    beta = inv_l_new;
                    alpha_norm = l * alpha * inv_l_new;
                    m = score;
                    l = l_new;
                } else {
                    float p = encoder_fa_fast_exp(score - m);
                    float l_new = l + p;
                    float inv_l_new = __frcp_rn(l_new);
                    beta = p * inv_l_new;
                    alpha_norm = l * inv_l_new;
                    l = l_new;
                }

                float2 vf0 = __bfloat1622float2(*v_col0);
                float2 vf1 = __bfloat1622float2(*v_col1);
                acc0 = fmaf(beta, vf0.x, acc0 * alpha_norm);
                acc1 = fmaf(beta, vf0.y, acc1 * alpha_norm);
                acc2 = fmaf(beta, vf1.x, acc2 * alpha_norm);
                acc3 = fmaf(beta, vf1.y, acc3 * alpha_norm);
                k_col0 += ENCODER_FA_HEAD_PAIRS + 1;
                k_col1 += ENCODER_FA_HEAD_PAIRS + 1;
                v_col0 += ENCODER_FA_HEAD_PAIRS + 1;
                v_col1 += ENCODER_FA_HEAD_PAIRS + 1;
            }
        }
        __syncthreads();
    }

    if (q_idx < seq_len) {
        __nv_bfloat16 *out_ptr = out + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        __nv_bfloat162 *out_pairs = reinterpret_cast<__nv_bfloat162*>(out_ptr);
        out_pairs[lane16] = __floats2bfloat162_rn(acc0, acc1);
        out_pairs[lane16 + ENCODER_FA_SUBGROUP_SIZE] = __floats2bfloat162_rn(acc2, acc3);
    }
}

__global__ void encoder_flash_attention_tile_kernel_mma_score(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[2][ENCODER_FA_MMA_SCORE_K_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat162 sh_v[2][ENCODER_FA_MMA_SCORE_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD];
    __shared__ __align__(16) float sh_scores[ENCODER_FA_Q_TILE][ENCODER_FA_MMA_SCORE_K_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int lane16 = lane & (ENCODER_FA_SUBGROUP_SIZE - 1);
    int row_in_warp = lane / ENCODER_FA_SUBGROUP_SIZE;
    int q_row_local = warp * ENCODER_FA_ROWS_PER_WARP + row_in_warp;
    int q_start = blockIdx.x * ENCODER_FA_Q_TILE;
    int q_idx = q_start + q_row_local;
    int head = blockIdx.y;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    if (head >= num_heads) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q_TILE * ENCODER_FA_HEAD_DIM; idx += ENCODER_FA_THREADS) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    __syncthreads();

    int stage = 0;
    int k_start = 0;
    int tile_len = seq_len < ENCODER_FA_MMA_SCORE_K_TILE ? seq_len : ENCODER_FA_MMA_SCORE_K_TILE;
    int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
    for (int idx = threadIdx.x; idx < tile_elems; idx += ENCODER_FA_THREADS) {
        int tk = idx / ENCODER_FA_HEAD_OCTETS;
        int td = idx % ENCODER_FA_HEAD_OCTETS;
        int k_row = k_start + tk;
        int bf16_col = td * 8;
        int pair_col = td * 4;
        const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
        const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
        __nv_bfloat16 *sh_k_dst = &sh_k[stage][tk][bf16_col];
        __nv_bfloat162 *sh_v_dst = &sh_v[stage][tk][pair_col];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
#else
        reinterpret_cast<uint4 *>(sh_k_dst)[0] = k_ptr_u4[td];
        reinterpret_cast<uint4 *>(sh_v_dst)[0] = v_ptr_u4[td];
#endif
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" : :);
    asm volatile("cp.async.wait_group 0;\n" : :);
#endif
    __syncthreads();

    while (1) {
        int next_k_start = k_start + ENCODER_FA_MMA_SCORE_K_TILE;
        int next_stage = stage ^ 1;
        int next_tile_len = 0;

        if (next_k_start < seq_len) {
            next_tile_len = seq_len - next_k_start;
            if (next_tile_len > ENCODER_FA_MMA_SCORE_K_TILE) next_tile_len = ENCODER_FA_MMA_SCORE_K_TILE;
            int next_elems = next_tile_len * ENCODER_FA_HEAD_OCTETS;
            for (int idx = threadIdx.x; idx < next_elems; idx += ENCODER_FA_THREADS) {
                int tk = idx / ENCODER_FA_HEAD_OCTETS;
                int td = idx % ENCODER_FA_HEAD_OCTETS;
                int k_row = next_k_start + tk;
                int bf16_col = td * 8;
                int pair_col = td * 4;
                const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
                const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
                __nv_bfloat16 *sh_k_dst = &sh_k[next_stage][tk][bf16_col];
                __nv_bfloat162 *sh_v_dst = &sh_v[next_stage][tk][pair_col];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
#else
                reinterpret_cast<uint4 *>(sh_k_dst)[0] = k_ptr_u4[td];
                reinterpret_cast<uint4 *>(sh_v_dst)[0] = v_ptr_u4[td];
#endif
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" : :);
#endif
        }

        if (warp == 0) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_MMA_SCORE_K_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_MMA_SCORE_K_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_MMA_SCORE_K_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   float> c_frag;

            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[0][d], ENCODER_FA_HEAD_DIM);
                nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[stage][0][d], ENCODER_FA_HEAD_DIM);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(&sh_scores[0][0],
                                            c_frag,
                                            ENCODER_FA_MMA_SCORE_K_TILE,
                                            nvcuda::wmma::mem_row_major);
        }
        __syncthreads();

        if (q_idx < seq_len) {
#pragma unroll
            for (int tk = 0; tk < ENCODER_FA_MMA_SCORE_K_TILE; tk++) {
                if (tk >= tile_len) break;
                float score = sh_scores[q_row_local][tk];
                float beta;
                float alpha_norm;
                if (score > m) {
                    float alpha = encoder_fa_fast_exp(m - score);
                    float l_new = l * alpha + 1.0f;
                    float inv_l_new = __frcp_rn(l_new);
                    beta = inv_l_new;
                    alpha_norm = l * alpha * inv_l_new;
                    m = score;
                    l = l_new;
                } else {
                    float p = encoder_fa_fast_exp(score - m);
                    float l_new = l + p;
                    float inv_l_new = __frcp_rn(l_new);
                    beta = p * inv_l_new;
                    alpha_norm = l * inv_l_new;
                    l = l_new;
                }

                float2 vf0 = __bfloat1622float2(sh_v[stage][tk][lane16]);
                float2 vf1 = __bfloat1622float2(sh_v[stage][tk][lane16 + ENCODER_FA_SUBGROUP_SIZE]);
                acc0 = fmaf(beta, vf0.x, acc0 * alpha_norm);
                acc1 = fmaf(beta, vf0.y, acc1 * alpha_norm);
                acc2 = fmaf(beta, vf1.x, acc2 * alpha_norm);
                acc3 = fmaf(beta, vf1.y, acc3 * alpha_norm);
            }
        }

        if (next_k_start >= seq_len) {
            break;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_group 0;\n" : :);
#endif
        __syncthreads();
        stage = next_stage;
        k_start = next_k_start;
        tile_len = next_tile_len;
    }

    if (q_idx < seq_len) {
        __nv_bfloat16 *out_ptr = out + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        __nv_bfloat162 *out_pairs = reinterpret_cast<__nv_bfloat162 *>(out_ptr);
        out_pairs[lane16] = __floats2bfloat162_rn(acc0, acc1);
        out_pairs[lane16 + ENCODER_FA_SUBGROUP_SIZE] = __floats2bfloat162_rn(acc2, acc3);
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_PV_MMA_THREADS, 5)
void encoder_flash_attention_tile_kernel_pv_mma(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[2][ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_PV_MMA_K_STRIDE];
    __shared__ __align__(16) __nv_bfloat162 sh_v[2][ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD];
    __shared__ __align__(16) float sh_scores[ENCODER_FA_Q_TILE][ENCODER_FA_PV_MMA_SCORE_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sh_prob[ENCODER_FA_Q_TILE][ENCODER_FA_PV_MMA_PROB_STRIDE];
    __shared__ __align__(16) float sh_acc[ENCODER_FA_Q_TILE][ENCODER_FA_PV_MMA_ACC_STRIDE];
    __shared__ float sh_m[ENCODER_FA_Q_TILE];
    __shared__ float sh_l[ENCODER_FA_Q_TILE];
    __shared__ float sh_alpha[ENCODER_FA_Q_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_start = blockIdx.x * ENCODER_FA_Q_TILE;
    int head = blockIdx.y;
    const int v_ld = (ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD) * 2;

    if (head >= num_heads) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        sh_acc[tq][td] = 0.0f;
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_Q_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
        sh_alpha[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int stage = 0;
    int k_start = 0;
    int tile_len = seq_len < ENCODER_FA_PV_MMA_K_TILE ? seq_len : ENCODER_FA_PV_MMA_K_TILE;
    int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
    for (int idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
        int tk = idx / ENCODER_FA_HEAD_OCTETS;
        int td = idx % ENCODER_FA_HEAD_OCTETS;
        int k_row = k_start + tk;
        int bf16_col = td * 8;
        int pair_col = td * 4;
        const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
        const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
        __nv_bfloat16 *sh_k_dst = &sh_k[stage][tk][bf16_col];
        __nv_bfloat162 *sh_v_dst = &sh_v[stage][tk][pair_col];
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
    }
    asm volatile("cp.async.commit_group;\n" : :);
    asm volatile("cp.async.wait_group 0;\n" : :);
    __syncthreads();

    while (1) {
        int next_k_start = k_start + ENCODER_FA_PV_MMA_K_TILE;
        int next_stage = stage ^ 1;
        int next_tile_len = 0;

        if (next_k_start < seq_len) {
            next_tile_len = seq_len - next_k_start;
            if (next_tile_len > ENCODER_FA_PV_MMA_K_TILE) {
                next_tile_len = ENCODER_FA_PV_MMA_K_TILE;
            }
            int next_elems = next_tile_len * ENCODER_FA_HEAD_OCTETS;
            for (int idx = threadIdx.x; idx < next_elems; idx += blockDim.x) {
                int tk = idx / ENCODER_FA_HEAD_OCTETS;
                int td = idx % ENCODER_FA_HEAD_OCTETS;
                int k_row = next_k_start + tk;
                int bf16_col = td * 8;
                int pair_col = td * 4;
                const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
                const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
                __nv_bfloat16 *sh_k_dst = &sh_k[next_stage][tk][bf16_col];
                __nv_bfloat162 *sh_v_dst = &sh_v[next_stage][tk][pair_col];
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
            }
            asm volatile("cp.async.commit_group;\n" : :);
        }

        if (warp == 0) {
            for (int sub = 0; sub < ENCODER_FA_PV_MMA_K_TILE; sub += ENCODER_FA_PV_MMA_SCORE_TILE) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                       ENCODER_FA_Q_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                       ENCODER_FA_Q_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::col_major> b_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                       ENCODER_FA_Q_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       float> c_frag;
                if (sub >= tile_len) {
                    break;
                }
                nvcuda::wmma::fill_fragment(c_frag, 0.0f);
                for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                    nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[0][d], ENCODER_FA_HEAD_DIM);
                    nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[stage][sub][d], ENCODER_FA_PV_MMA_K_STRIDE);
                    nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                }
                nvcuda::wmma::store_matrix_sync(&sh_scores[0][sub],
                                                c_frag,
                                                ENCODER_FA_PV_MMA_SCORE_STRIDE,
                                                nvcuda::wmma::mem_row_major);
            }
        }
        __syncthreads();

        for (int score_idx = threadIdx.x;
             score_idx < ENCODER_FA_Q_TILE * ENCODER_FA_PV_MMA_K_TILE;
             score_idx += blockDim.x) {
            int row = score_idx / ENCODER_FA_PV_MMA_K_TILE;
            int tk = score_idx & (ENCODER_FA_PV_MMA_K_TILE - 1);
            unsigned subgroup_mask = ((lane / ENCODER_FA_SUBGROUP_SIZE) == 0) ? 0x0000ffffu : 0xffff0000u;
            float old_m = sh_m[row];
            float old_l = sh_l[row];
            float score = (tk < tile_len) ? sh_scores[row][tk] : -INFINITY;
            float row_max = score;
            float new_m;
            float p = 0.0f;
            float p_sum;

#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                row_max = fmaxf(row_max, __shfl_xor_sync(subgroup_mask, row_max, offset));
            }
            new_m = fmaxf(old_m, row_max);
            if (tk < tile_len) {
                p = encoder_fa_fast_exp(score - new_m);
            }
            p_sum = p;
#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                p_sum += __shfl_xor_sync(subgroup_mask, p_sum, offset);
            }
            sh_prob[row][tk] = __float2bfloat16_rn(p);
            if (tk == 0) {
                float alpha = (old_l > 0.0f) ? encoder_fa_fast_exp(old_m - new_m) : 0.0f;
                sh_m[row] = new_m;
                sh_l[row] = old_l * alpha + p_sum;
                sh_alpha[row] = alpha;
            }
        }
        __syncthreads();

        for (int idx = threadIdx.x; idx < ENCODER_FA_Q_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
            int row = idx / ENCODER_FA_HEAD_DIM;
            int col = idx % ENCODER_FA_HEAD_DIM;
            sh_acc[row][col] *= sh_alpha[row];
        }
        __syncthreads();

        if (warp < ENCODER_FA_PV_MMA_N_WARPS) {
            int n_col = warp * ENCODER_FA_PV_MMA_N_TILE;
            const __nv_bfloat16 *sh_v_bf16 = reinterpret_cast<const __nv_bfloat16 *>(&sh_v[stage][0][0]);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> p_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> v_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   float> pv_frag;
            nvcuda::wmma::load_matrix_sync(pv_frag,
                                           &sh_acc[0][n_col],
                                           ENCODER_FA_PV_MMA_ACC_STRIDE,
                                           nvcuda::wmma::mem_row_major);
            for (int sub = 0; sub < ENCODER_FA_PV_MMA_K_TILE; sub += ENCODER_FA_PV_MMA_SCORE_TILE) {
                if (sub >= tile_len) {
                    break;
                }
                nvcuda::wmma::load_matrix_sync(p_frag, &sh_prob[0][sub], ENCODER_FA_PV_MMA_PROB_STRIDE);
                nvcuda::wmma::load_matrix_sync(v_frag, &sh_v_bf16[sub * v_ld + n_col], v_ld);
                nvcuda::wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }
            nvcuda::wmma::store_matrix_sync(&sh_acc[0][n_col],
                                            pv_frag,
                                            ENCODER_FA_PV_MMA_ACC_STRIDE,
                                            nvcuda::wmma::mem_row_major);
        }
        __syncthreads();

        if (next_k_start >= seq_len) {
            break;
        }
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();
        stage = next_stage;
        k_start = next_k_start;
        tile_len = next_tile_len;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int row = idx / ENCODER_FA_HEAD_DIM;
        int col = idx % ENCODER_FA_HEAD_DIM;
        int q_idx = q_start + row;
        if (q_idx < seq_len) {
            float inv_l = __frcp_rn(sh_l[row]);
            out[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                __float2bfloat16_rn(sh_acc[row][col] * inv_l);
        }
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_THREADS, 5)
void encoder_flash_attention_tile_kernel_pv_mma_2pass(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_PV_MMA_K_STRIDE];
    __shared__ __align__(16) __nv_bfloat162 sh_v[ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD];
    __shared__ __align__(16) float sh_scores[ENCODER_FA_Q_TILE][ENCODER_FA_PV_MMA_SCORE_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sh_prob[ENCODER_FA_Q_TILE][ENCODER_FA_PV_MMA_PROB_STRIDE];
    __shared__ __align__(16) float sh_acc[ENCODER_FA_Q_TILE][ENCODER_FA_PV_MMA_ACC_STRIDE];
    __shared__ float sh_m[ENCODER_FA_Q_TILE];
    __shared__ float sh_l[ENCODER_FA_Q_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_start = blockIdx.x * ENCODER_FA_Q_TILE;
    int head = blockIdx.y;
    const int v_ld = (ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD) * 2;

    if (head >= num_heads) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q_TILE * ENCODER_FA_HEAD_DIM; idx += ENCODER_FA_THREADS) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_Q_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_PV_MMA_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_PV_MMA_K_TILE) {
            tile_len = ENCODER_FA_PV_MMA_K_TILE;
        }
        int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
        for (int idx = threadIdx.x; idx < tile_elems; idx += ENCODER_FA_THREADS) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int k_row = k_start + tk;
            int bf16_col = td * 8;
            const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k[tk][bf16_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
        }
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();

        if (warp == 0) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   float> c_frag;
            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[0][d], ENCODER_FA_HEAD_DIM);
                nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[0][d], ENCODER_FA_PV_MMA_K_STRIDE);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(&sh_scores[0][0],
                                            c_frag,
                                            ENCODER_FA_PV_MMA_SCORE_STRIDE,
                                            nvcuda::wmma::mem_row_major);
        }
        __syncthreads();

        if (tile_len == ENCODER_FA_PV_MMA_K_TILE &&
            threadIdx.x < ENCODER_FA_Q_TILE * ENCODER_FA_PV_MMA_K_TILE) {
            int row = threadIdx.x / ENCODER_FA_PV_MMA_K_TILE;
            int tk = threadIdx.x & (ENCODER_FA_PV_MMA_K_TILE - 1);
            unsigned subgroup_mask = ((lane / ENCODER_FA_SUBGROUP_SIZE) == 0) ? 0x0000ffffu : 0xffff0000u;
            float old_m = sh_m[row];
            float old_l = sh_l[row];
            float score = sh_scores[row][tk];
            float row_max = score;
            float p_sum;

#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                row_max = fmaxf(row_max, __shfl_xor_sync(subgroup_mask, row_max, offset));
            }
            float new_m = fmaxf(old_m, row_max);
            float p = encoder_fa_fast_exp(score - new_m);
            p_sum = p;
#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                p_sum += __shfl_xor_sync(subgroup_mask, p_sum, offset);
            }
            if (tk == 0) {
                float alpha = (old_l > 0.0f) ? encoder_fa_fast_exp(old_m - new_m) : 0.0f;
                sh_m[row] = new_m;
                sh_l[row] = old_l * alpha + p_sum;
            }
        } else if (threadIdx.x < ENCODER_FA_Q_TILE * ENCODER_FA_PV_MMA_K_TILE) {
            int row = threadIdx.x / ENCODER_FA_PV_MMA_K_TILE;
            int tk = threadIdx.x & (ENCODER_FA_PV_MMA_K_TILE - 1);
            unsigned subgroup_mask = ((lane / ENCODER_FA_SUBGROUP_SIZE) == 0) ? 0x0000ffffu : 0xffff0000u;
            float old_m = sh_m[row];
            float old_l = sh_l[row];
            float score = (tk < tile_len) ? sh_scores[row][tk] : -INFINITY;
            float row_max = score;
            float p = 0.0f;
            float p_sum;

#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                row_max = fmaxf(row_max, __shfl_xor_sync(subgroup_mask, row_max, offset));
            }
            float new_m = fmaxf(old_m, row_max);
            if (tk < tile_len) {
                p = encoder_fa_fast_exp(score - new_m);
            }
            p_sum = p;
#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                p_sum += __shfl_xor_sync(subgroup_mask, p_sum, offset);
            }
            if (tk == 0) {
                float alpha = (old_l > 0.0f) ? encoder_fa_fast_exp(old_m - new_m) : 0.0f;
                sh_m[row] = new_m;
                sh_l[row] = old_l * alpha + p_sum;
            }
        }
        __syncthreads();
    }

    int n_col = warp * ENCODER_FA_PV_MMA_N_TILE;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                           ENCODER_FA_Q_TILE,
                           ENCODER_FA_PV_MMA_N_TILE,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           __nv_bfloat16,
                           nvcuda::wmma::row_major> p_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                           ENCODER_FA_Q_TILE,
                           ENCODER_FA_PV_MMA_N_TILE,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           __nv_bfloat16,
                           nvcuda::wmma::row_major> v_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                           ENCODER_FA_Q_TILE,
                           ENCODER_FA_PV_MMA_N_TILE,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           float> pv_frag;
    nvcuda::wmma::fill_fragment(pv_frag, 0.0f);

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_PV_MMA_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_PV_MMA_K_TILE) {
            tile_len = ENCODER_FA_PV_MMA_K_TILE;
        }
        int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
        for (int idx = threadIdx.x; idx < tile_elems; idx += ENCODER_FA_THREADS) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int k_row = k_start + tk;
            int bf16_col = td * 8;
            int pair_col = td * 4;
            const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k[tk][bf16_col];
            __nv_bfloat162 *sh_v_dst = &sh_v[tk][pair_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
        }
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();

            if (warp == 0) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                       ENCODER_FA_Q_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                       ENCODER_FA_Q_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::col_major> b_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                       ENCODER_FA_Q_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       float> c_frag;
                nvcuda::wmma::fill_fragment(c_frag, 0.0f);
                for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                    nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[0][d], ENCODER_FA_HEAD_DIM);
                    nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[0][d], ENCODER_FA_PV_MMA_K_STRIDE);
                    nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                }
                nvcuda::wmma::store_matrix_sync(&sh_scores[0][0],
                                                c_frag,
                                                ENCODER_FA_PV_MMA_SCORE_STRIDE,
                                                nvcuda::wmma::mem_row_major);
            }
            __syncthreads();

            if (tile_len == ENCODER_FA_PV_MMA_K_TILE &&
                threadIdx.x < ENCODER_FA_Q_TILE * ENCODER_FA_PV_MMA_K_TILE) {
                int row = threadIdx.x / ENCODER_FA_PV_MMA_K_TILE;
                int tk = threadIdx.x & (ENCODER_FA_PV_MMA_K_TILE - 1);
                float p = encoder_fa_fast_exp(sh_scores[row][tk] - sh_m[row]);
                sh_prob[row][tk] = __float2bfloat16_rn(p);
            } else if (threadIdx.x < ENCODER_FA_Q_TILE * ENCODER_FA_PV_MMA_K_TILE) {
                int row = threadIdx.x / ENCODER_FA_PV_MMA_K_TILE;
                int tk = threadIdx.x & (ENCODER_FA_PV_MMA_K_TILE - 1);
                float p = (tk < tile_len) ? encoder_fa_fast_exp(sh_scores[row][tk] - sh_m[row]) : 0.0f;
                sh_prob[row][tk] = __float2bfloat16_rn(p);
            }
            __syncthreads();

            if (warp < ENCODER_FA_PV_MMA_N_WARPS) {
                const __nv_bfloat16 *sh_v_bf16 = reinterpret_cast<const __nv_bfloat16 *>(&sh_v[0][0]);
            nvcuda::wmma::load_matrix_sync(p_frag, &sh_prob[0][0], ENCODER_FA_PV_MMA_PROB_STRIDE);
            nvcuda::wmma::load_matrix_sync(v_frag, &sh_v_bf16[n_col], v_ld);
            nvcuda::wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }
            __syncthreads();
        }

    if (warp < ENCODER_FA_PV_MMA_N_WARPS) {
        nvcuda::wmma::store_matrix_sync(&sh_acc[0][n_col],
                                        pv_frag,
                                        ENCODER_FA_PV_MMA_ACC_STRIDE,
                                        nvcuda::wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q_TILE * ENCODER_FA_HEAD_DIM; idx += ENCODER_FA_THREADS) {
        int row = idx / ENCODER_FA_HEAD_DIM;
        int col = idx % ENCODER_FA_HEAD_DIM;
        int q_idx = q_start + row;
        if (q_idx < seq_len) {
            float inv_l = __frcp_rn(sh_l[row]);
            out[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                __float2bfloat16_rn(sh_acc[row][col] * inv_l);
        }
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_Q32_THREADS, 4)
void encoder_flash_attention_tile_kernel_pv_mma_q32(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q32_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_PV_MMA_K_STRIDE];
    __shared__ __align__(16) __nv_bfloat162 sh_v[ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_V_PAD];
    __shared__ __align__(16) float sh_scores[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_SCORE_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sh_prob[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_PROB_STRIDE];
    __shared__ __align__(16) float sh_acc[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_ACC_STRIDE];
    __shared__ float sh_m[ENCODER_FA_Q32_TILE];
    __shared__ float sh_l[ENCODER_FA_Q32_TILE];
    __shared__ float sh_alpha[ENCODER_FA_Q32_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_start = blockIdx.x * ENCODER_FA_Q32_TILE;
    int head = blockIdx.y;
    const int v_ld = (ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_V_PAD) * 2;

    if (head >= num_heads) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q32_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        sh_acc[tq][td] = 0.0f;
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
        sh_alpha[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_PV_MMA_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_PV_MMA_K_TILE) {
            tile_len = ENCODER_FA_PV_MMA_K_TILE;
        }
        int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
        for (int idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int k_row = k_start + tk;
            int bf16_col = td * 8;
            int pair_col = td * 4;
            const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k[tk][bf16_col];
            __nv_bfloat162 *sh_v_dst = &sh_v[tk][pair_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
        }
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();

        if (warp < 2) {
            int row_base = warp * ENCODER_FA_Q32_ROW_BLOCK;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   float> c_frag;
            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[row_base][d], ENCODER_FA_HEAD_DIM);
                nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[0][d], ENCODER_FA_PV_MMA_K_STRIDE);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(&sh_scores[row_base][0],
                                            c_frag,
                                            ENCODER_FA_Q32_SCORE_STRIDE,
                                            nvcuda::wmma::mem_row_major);
        }
        __syncthreads();

        for (int score_idx = threadIdx.x;
             score_idx < ENCODER_FA_Q32_TILE * ENCODER_FA_PV_MMA_K_TILE;
             score_idx += blockDim.x) {
            int row = score_idx / ENCODER_FA_PV_MMA_K_TILE;
            int tk = score_idx & (ENCODER_FA_PV_MMA_K_TILE - 1);
            unsigned subgroup_mask = ((lane / ENCODER_FA_SUBGROUP_SIZE) == 0) ? 0x0000ffffu : 0xffff0000u;
            float old_m = sh_m[row];
            float old_l = sh_l[row];
            float score = (tk < tile_len) ? sh_scores[row][tk] : -INFINITY;
            float row_max = score;
            float p = 0.0f;
            float p_sum;

#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                row_max = fmaxf(row_max, __shfl_xor_sync(subgroup_mask, row_max, offset));
            }
            float new_m = fmaxf(old_m, row_max);
            if (tk < tile_len) {
                p = encoder_fa_fast_exp(score - new_m);
            }
            p_sum = p;
#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                p_sum += __shfl_xor_sync(subgroup_mask, p_sum, offset);
            }
            sh_prob[row][tk] = __float2bfloat16_rn(p);
            if (tk == 0) {
                float alpha = (old_l > 0.0f) ? encoder_fa_fast_exp(old_m - new_m) : 0.0f;
                sh_m[row] = new_m;
                sh_l[row] = old_l * alpha + p_sum;
                sh_alpha[row] = alpha;
            }
        }
        __syncthreads();

        if (warp < ENCODER_FA_Q32_PV_WARPS) {
            int row_base = (warp / ENCODER_FA_PV_MMA_N_WARPS) * ENCODER_FA_Q32_ROW_BLOCK;
            int n_col = (warp & (ENCODER_FA_PV_MMA_N_WARPS - 1)) * ENCODER_FA_PV_MMA_N_TILE;
            const __nv_bfloat16 *sh_v_bf16 = reinterpret_cast<const __nv_bfloat16 *>(&sh_v[0][0]);
            if (k_start != 0) {
                for (int idx = lane; idx < ENCODER_FA_Q32_ROW_BLOCK * ENCODER_FA_PV_MMA_N_TILE; idx += WARP_SIZE) {
                    int row = row_base + idx / ENCODER_FA_PV_MMA_N_TILE;
                    int col = n_col + idx % ENCODER_FA_PV_MMA_N_TILE;
                    sh_acc[row][col] *= sh_alpha[row];
                }
                __syncwarp();
            }
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> p_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> v_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   float> pv_frag;
            nvcuda::wmma::load_matrix_sync(pv_frag,
                                           &sh_acc[row_base][n_col],
                                           ENCODER_FA_Q32_ACC_STRIDE,
                                           nvcuda::wmma::mem_row_major);
            nvcuda::wmma::load_matrix_sync(p_frag, &sh_prob[row_base][0], ENCODER_FA_Q32_PROB_STRIDE);
            nvcuda::wmma::load_matrix_sync(v_frag, &sh_v_bf16[n_col], v_ld);
            nvcuda::wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            nvcuda::wmma::store_matrix_sync(&sh_acc[row_base][n_col],
                                            pv_frag,
                                            ENCODER_FA_Q32_ACC_STRIDE,
                                            nvcuda::wmma::mem_row_major);
        }
        __syncthreads();
    }

    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_alpha[threadIdx.x] = __frcp_rn(sh_l[threadIdx.x]);
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q32_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int row = idx / ENCODER_FA_HEAD_DIM;
        int col = idx % ENCODER_FA_HEAD_DIM;
        int q_idx = q_start + row;
        if (q_idx < seq_len) {
            out[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                __float2bfloat16_rn(sh_acc[row][col] * sh_alpha[row]);
        }
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_Q32_THREADS, 4)
void encoder_flash_attention_tile_kernel_pv_mma_q32_k32(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int q_stride,
    int k_stride,
    int v_stride,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)q_stride;
    (void)k_stride;
    (void)v_stride;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q32_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[ENCODER_FA_Q32_K32_K_TILE][ENCODER_FA_Q32_K32_K_STRIDE];
    __shared__ __align__(16) __nv_bfloat162 sh_v[ENCODER_FA_Q32_K32_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_K32_V_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_prob[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_K32_PROB_STRIDE];
    __shared__ float sh_m[ENCODER_FA_Q32_TILE];
    __shared__ float sh_l[ENCODER_FA_Q32_TILE];
    __shared__ float sh_alpha[ENCODER_FA_Q32_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_start = blockIdx.x * ENCODER_FA_Q32_TILE;
    int head = blockIdx.y;
    const int v_ld = (ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_K32_V_PAD) * 2;

    if (head >= num_heads) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q32_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * q_stride + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                           ENCODER_FA_Q32_ROW_BLOCK,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           ENCODER_QK_MMA_TILE,
                           __nv_bfloat16,
                           nvcuda::wmma::row_major> q_frag[ENCODER_FA_HEAD_DIM / ENCODER_QK_MMA_TILE];
    if (warp < 2) {
        int row_base = warp * ENCODER_FA_Q32_ROW_BLOCK;
#pragma unroll
        for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
            nvcuda::wmma::load_matrix_sync(q_frag[d / ENCODER_QK_MMA_TILE],
                                           &sh_q[row_base][d],
                                           ENCODER_FA_HEAD_DIM);
        }
    }

    int pv_row_base = (warp / ENCODER_FA_PV_MMA_N_WARPS) * ENCODER_FA_Q32_ROW_BLOCK;
    int pv_n_col = (warp & (ENCODER_FA_PV_MMA_N_WARPS - 1)) * ENCODER_FA_PV_MMA_N_TILE;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                           ENCODER_FA_Q32_ROW_BLOCK,
                           ENCODER_FA_PV_MMA_N_TILE,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           float> pv_frag;
    nvcuda::wmma::fill_fragment(pv_frag, 0.0f);

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_Q32_K32_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_Q32_K32_K_TILE) {
            tile_len = ENCODER_FA_Q32_K32_K_TILE;
        }
        int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
        for (int idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int k_row = k_start + tk;
            int bf16_col = td * 8;
            int pair_col = td * 4;
            const __nv_bfloat16 *k_ptr = k + (size_t)k_row * k_stride + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr = v + (size_t)k_row * v_stride + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k[tk][bf16_col];
            __nv_bfloat162 *sh_v_dst = &sh_v[tk][pair_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
        }
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();

        if (warp < 2) {
            int row_base = warp * ENCODER_FA_Q32_ROW_BLOCK;
            int lane_group = lane >> 2;
            unsigned row_group_mask = 0xFu << (lane_group * 4);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   float> c_frag[ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE];
#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_PV_MMA_SCORE_TILE;
                nvcuda::wmma::fill_fragment(c_frag[sub_idx], 0.0f);
                if (sub >= tile_len) {
                    continue;
                }
                for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                    nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[sub][d], ENCODER_FA_Q32_K32_K_STRIDE);
                    nvcuda::wmma::mma_sync(c_frag[sub_idx], q_frag[d / ENCODER_QK_MMA_TILE], b_frag, c_frag[sub_idx]);
                }
            }

            float row_max_low = -INFINITY;
            float row_max_high = -INFINITY;
#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_PV_MMA_SCORE_TILE;
#pragma unroll
                for (int frag_idx = 0; frag_idx < c_frag[sub_idx].num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
                    int tk = sub + local_col;
                    float score = (tk < tile_len) ? c_frag[sub_idx].x[frag_idx] : -INFINITY;
                    if (local_row < 8) {
                        row_max_low = fmaxf(row_max_low, score);
                    } else {
                        row_max_high = fmaxf(row_max_high, score);
                    }
                }
            }

#pragma unroll
            for (int offset = 2; offset > 0; offset >>= 1) {
                row_max_low = fmaxf(row_max_low, __shfl_xor_sync(row_group_mask, row_max_low, offset));
                row_max_high = fmaxf(row_max_high, __shfl_xor_sync(row_group_mask, row_max_high, offset));
            }

            float old_m_low = sh_m[row_base + lane_group];
            float old_l_low = sh_l[row_base + lane_group];
            float old_m_high = sh_m[row_base + lane_group + 8];
            float old_l_high = sh_l[row_base + lane_group + 8];
            float new_m_low = fmaxf(old_m_low, row_max_low);
            float new_m_high = fmaxf(old_m_high, row_max_high);
            float p_sum_low = 0.0f;
            float p_sum_high = 0.0f;

#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_PV_MMA_SCORE_TILE;
#pragma unroll
                for (int frag_idx = 0; frag_idx < c_frag[sub_idx].num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
                    int tk = sub + local_col;
                    float p = 0.0f;
                    if (tk < tile_len) {
                        float new_m = (local_row < 8) ? new_m_low : new_m_high;
                        p = encoder_fa_fast_exp(c_frag[sub_idx].x[frag_idx] - new_m);
                    }
                    sh_prob[row_base + local_row][tk] = __float2bfloat16_rn(p);
                    if (local_row < 8) {
                        p_sum_low += p;
                    } else {
                        p_sum_high += p;
                    }
                }
            }

#pragma unroll
            for (int offset = 2; offset > 0; offset >>= 1) {
                p_sum_low += __shfl_xor_sync(row_group_mask, p_sum_low, offset);
                p_sum_high += __shfl_xor_sync(row_group_mask, p_sum_high, offset);
            }

            if ((lane & 3) == 0) {
                float alpha_low = encoder_fa_fast_exp(old_m_low - new_m_low);
                float alpha_high = encoder_fa_fast_exp(old_m_high - new_m_high);
                sh_m[row_base + lane_group] = new_m_low;
                sh_l[row_base + lane_group] = old_l_low * alpha_low + p_sum_low;
                sh_alpha[row_base + lane_group] = alpha_low;
                sh_m[row_base + lane_group + 8] = new_m_high;
                sh_l[row_base + lane_group + 8] = old_l_high * alpha_high + p_sum_high;
                sh_alpha[row_base + lane_group + 8] = alpha_high;
            }
        }
        __syncthreads();

        if (warp < ENCODER_FA_Q32_PV_WARPS) {
            const __nv_bfloat16 *sh_v_bf16 = reinterpret_cast<const __nv_bfloat16 *>(&sh_v[0][0]);
            if (k_start != 0) {
                for (int frag_idx = 0; frag_idx < pv_frag.num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    pv_frag.x[frag_idx] *= sh_alpha[pv_row_base + local_row];
                }
            }
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> p_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> v_frag;
            for (int sub = 0; sub < ENCODER_FA_Q32_K32_K_TILE; sub += ENCODER_FA_PV_MMA_SCORE_TILE) {
                nvcuda::wmma::load_matrix_sync(p_frag, &sh_prob[pv_row_base][sub], ENCODER_FA_Q32_K32_PROB_STRIDE);
                nvcuda::wmma::load_matrix_sync(v_frag, &sh_v_bf16[sub * v_ld + pv_n_col], v_ld);
                nvcuda::wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_alpha[threadIdx.x] = __frcp_rn(sh_l[threadIdx.x]);
    }
    __syncthreads();

    if (warp < ENCODER_FA_Q32_PV_WARPS) {
        for (int frag_idx = 0; frag_idx < pv_frag.num_elements; frag_idx++) {
            int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
            int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
            int row = pv_row_base + local_row;
            int col = pv_n_col + local_col;
            int q_idx = q_start + row;
            if (q_idx < seq_len) {
                out[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                    __float2bfloat16_rn(pv_frag.x[frag_idx] * sh_alpha[row]);
            }
        }
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_FA2_THREADS, 1)
void encoder_flash_attention_tile_kernel_fa2(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int q_stride,
    int k_stride,
    int v_stride,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)q_stride;
    (void)k_stride;
    (void)v_stride;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_FA2_Q_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) union {
        __nv_bfloat16 k[ENCODER_FA_FA2_K_TILE][ENCODER_FA_FA2_K_STRIDE];
        __nv_bfloat16 prob[ENCODER_FA_FA2_Q_TILE][ENCODER_FA_FA2_PROB_STRIDE];
    } sh_k_prob;
    __shared__ __align__(16) __nv_bfloat162 sh_v[ENCODER_FA_FA2_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_FA2_V_PAD];
    __shared__ float sh_m[ENCODER_FA_FA2_Q_TILE];
    __shared__ float sh_l[ENCODER_FA_FA2_Q_TILE];
    __shared__ float sh_alpha[ENCODER_FA_FA2_Q_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_start = blockIdx.x * ENCODER_FA_FA2_Q_TILE;
    int head = blockIdx.y;
    const int v_ld = (ENCODER_FA_HEAD_PAIRS + ENCODER_FA_FA2_V_PAD) * 2;

    if (head >= num_heads) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_FA2_Q_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * q_stride + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_FA2_Q_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                           ENCODER_FA_FA2_ROW_BLOCK,
                           ENCODER_FA_FA2_SCORE_TILE,
                           ENCODER_QK_MMA_TILE,
                           __nv_bfloat16,
                           nvcuda::wmma::row_major> q_frag[ENCODER_FA_HEAD_DIM / ENCODER_QK_MMA_TILE];
    if (warp < ENCODER_FA_FA2_QK_WARPS) {
        int row_base = warp * ENCODER_FA_FA2_ROW_BLOCK;
#pragma unroll
        for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
            nvcuda::wmma::load_matrix_sync(q_frag[d / ENCODER_QK_MMA_TILE],
                                           &sh_q[row_base][d],
                                           ENCODER_FA_HEAD_DIM);
        }
    }

    int pv_row_base = (warp / 2) * ENCODER_FA_FA2_ROW_BLOCK;
    int pv_n_col = (warp & 1) * ENCODER_FA_FA2_N_TILE;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                           ENCODER_FA_FA2_ROW_BLOCK,
                           ENCODER_FA_FA2_SCORE_TILE,
                           ENCODER_FA_FA2_SCORE_TILE,
                           float> pv_frag[ENCODER_FA_FA2_N_SUBS];
#pragma unroll
    for (int n_sub = 0; n_sub < ENCODER_FA_FA2_N_SUBS; n_sub++) {
        nvcuda::wmma::fill_fragment(pv_frag[n_sub], 0.0f);
    }

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_FA2_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_FA2_K_TILE) {
            tile_len = ENCODER_FA_FA2_K_TILE;
        }
        int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
        for (int idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int k_row = k_start + tk;
            int bf16_col = td * 8;
            int pair_col = td * 4;
            const __nv_bfloat16 *k_ptr = k + (size_t)k_row * k_stride + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr = v + (size_t)k_row * v_stride + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k_prob.k[tk][bf16_col];
            __nv_bfloat162 *sh_v_dst = &sh_v[tk][pair_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
        }
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();

        if (warp < ENCODER_FA_FA2_QK_WARPS) {
            int row_base = warp * ENCODER_FA_FA2_ROW_BLOCK;
            int lane_group = lane >> 2;
            unsigned row_group_mask = 0xFu << (lane_group * 4);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_FA2_ROW_BLOCK,
                                   ENCODER_FA_FA2_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_FA2_ROW_BLOCK,
                                   ENCODER_FA_FA2_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   float> c_frag[ENCODER_FA_FA2_K_TILE / ENCODER_FA_FA2_SCORE_TILE];
#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_FA2_K_TILE / ENCODER_FA_FA2_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_FA2_SCORE_TILE;
                nvcuda::wmma::fill_fragment(c_frag[sub_idx], 0.0f);
                if (sub >= tile_len) {
                    continue;
                }
#pragma unroll
                for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                    nvcuda::wmma::load_matrix_sync(b_frag, &sh_k_prob.k[sub][d], ENCODER_FA_FA2_K_STRIDE);
                    nvcuda::wmma::mma_sync(c_frag[sub_idx], q_frag[d / ENCODER_QK_MMA_TILE], b_frag, c_frag[sub_idx]);
                }
            }

            float row_max_low = -INFINITY;
            float row_max_high = -INFINITY;
#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_FA2_K_TILE / ENCODER_FA_FA2_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_FA2_SCORE_TILE;
#pragma unroll
                for (int frag_idx = 0; frag_idx < c_frag[sub_idx].num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
                    int tk = sub + local_col;
                    float score = (tk < tile_len) ? c_frag[sub_idx].x[frag_idx] : -INFINITY;
                    if (local_row < 8) {
                        row_max_low = fmaxf(row_max_low, score);
                    } else {
                        row_max_high = fmaxf(row_max_high, score);
                    }
                }
            }

#pragma unroll
            for (int offset = 2; offset > 0; offset >>= 1) {
                row_max_low = fmaxf(row_max_low, __shfl_xor_sync(row_group_mask, row_max_low, offset));
                row_max_high = fmaxf(row_max_high, __shfl_xor_sync(row_group_mask, row_max_high, offset));
            }

            float old_m_low = sh_m[row_base + lane_group];
            float old_l_low = sh_l[row_base + lane_group];
            float old_m_high = sh_m[row_base + lane_group + 8];
            float old_l_high = sh_l[row_base + lane_group + 8];
            float new_m_low = fmaxf(old_m_low, row_max_low);
            float new_m_high = fmaxf(old_m_high, row_max_high);
            float p_sum_low = 0.0f;
            float p_sum_high = 0.0f;

#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_FA2_K_TILE / ENCODER_FA_FA2_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_FA2_SCORE_TILE;
#pragma unroll
                for (int frag_idx = 0; frag_idx < c_frag[sub_idx].num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
                    int tk = sub + local_col;
                    float p = 0.0f;
                    if (tk < tile_len) {
                        float new_m = (local_row < 8) ? new_m_low : new_m_high;
                        p = encoder_fa_fast_exp(c_frag[sub_idx].x[frag_idx] - new_m);
                    }
                    sh_k_prob.prob[row_base + local_row][tk] = __float2bfloat16_rn(p);
                    if (local_row < 8) {
                        p_sum_low += p;
                    } else {
                        p_sum_high += p;
                    }
                }
            }

#pragma unroll
            for (int offset = 2; offset > 0; offset >>= 1) {
                p_sum_low += __shfl_xor_sync(row_group_mask, p_sum_low, offset);
                p_sum_high += __shfl_xor_sync(row_group_mask, p_sum_high, offset);
            }

            if ((lane & 3) == 0) {
                float alpha_low = encoder_fa_fast_exp(old_m_low - new_m_low);
                float alpha_high = encoder_fa_fast_exp(old_m_high - new_m_high);
                sh_m[row_base + lane_group] = new_m_low;
                sh_l[row_base + lane_group] = old_l_low * alpha_low + p_sum_low;
                sh_alpha[row_base + lane_group] = alpha_low;
                sh_m[row_base + lane_group + 8] = new_m_high;
                sh_l[row_base + lane_group + 8] = old_l_high * alpha_high + p_sum_high;
                sh_alpha[row_base + lane_group + 8] = alpha_high;
            }
        }
        __syncthreads();

        if (warp < ENCODER_FA_FA2_PV_WARPS) {
            const __nv_bfloat16 *sh_v_bf16 = reinterpret_cast<const __nv_bfloat16 *>(&sh_v[0][0]);
            if (k_start != 0) {
#pragma unroll
                for (int n_sub = 0; n_sub < ENCODER_FA_FA2_N_SUBS; n_sub++) {
                    for (int frag_idx = 0; frag_idx < pv_frag[n_sub].num_elements; frag_idx++) {
                        int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                        pv_frag[n_sub].x[frag_idx] *= sh_alpha[pv_row_base + local_row];
                    }
                }
            }
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_FA2_ROW_BLOCK,
                                   ENCODER_FA_FA2_SCORE_TILE,
                                   ENCODER_FA_FA2_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> p_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_FA2_ROW_BLOCK,
                                   ENCODER_FA_FA2_SCORE_TILE,
                                   ENCODER_FA_FA2_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> v_frag;
            for (int sub = 0; sub < ENCODER_FA_FA2_K_TILE; sub += ENCODER_FA_FA2_SCORE_TILE) {
                nvcuda::wmma::load_matrix_sync(p_frag, &sh_k_prob.prob[pv_row_base][sub], ENCODER_FA_FA2_PROB_STRIDE);
#pragma unroll
                for (int n_sub = 0; n_sub < ENCODER_FA_FA2_N_SUBS; n_sub++) {
                    nvcuda::wmma::load_matrix_sync(v_frag, &sh_v_bf16[sub * v_ld + pv_n_col + n_sub * ENCODER_FA_FA2_SCORE_TILE], v_ld);
                    nvcuda::wmma::mma_sync(pv_frag[n_sub], p_frag, v_frag, pv_frag[n_sub]);
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < ENCODER_FA_FA2_Q_TILE) {
        sh_alpha[threadIdx.x] = __frcp_rn(sh_l[threadIdx.x]);
    }
    __syncthreads();

    if (warp < ENCODER_FA_FA2_PV_WARPS) {
#pragma unroll
        for (int n_sub = 0; n_sub < ENCODER_FA_FA2_N_SUBS; n_sub++) {
            for (int frag_idx = 0; frag_idx < pv_frag[n_sub].num_elements; frag_idx++) {
                int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
                int row = pv_row_base + local_row;
                int col = pv_n_col + n_sub * ENCODER_FA_FA2_SCORE_TILE + local_col;
                int q_idx = q_start + row;
                if (q_idx < seq_len) {
                    out[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                        __float2bfloat16_rn(pv_frag[n_sub].x[frag_idx] * sh_alpha[row]);
                }
            }
        }
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_Q32_THREADS, 4)
void encoder_flash_attention_tile_kernel_pv_mma_q32_k32_batched(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    const int *seq_lens,
    const int *seq_offsets,
    int num_seqs,
    int hidden_dim,
    int q_stride,
    int k_stride,
    int v_stride,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;(void)k;(void)v;(void)out;
    (void)seq_lens;(void)seq_offsets;(void)num_seqs;
    (void)hidden_dim;(void)q_stride;(void)k_stride;(void)v_stride;(void)num_heads;
#else
    int seq_idx = blockIdx.z;
    if (seq_idx >= num_seqs) return;
    int seq_len = seq_lens[seq_idx];
    int seq_offset = seq_offsets[seq_idx];

    const __nv_bfloat16 *q_seq = q + (size_t)seq_offset * q_stride;
    const __nv_bfloat16 *k_seq = k + (size_t)seq_offset * k_stride;
    const __nv_bfloat16 *v_seq = v + (size_t)seq_offset * v_stride;
    __nv_bfloat16 *out_seq = out + (size_t)seq_offset * hidden_dim;

    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q32_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[ENCODER_FA_Q32_K32_K_TILE][ENCODER_FA_Q32_K32_K_STRIDE];
    __shared__ __align__(16) __nv_bfloat162 sh_v[ENCODER_FA_Q32_K32_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_K32_V_PAD];
    __shared__ __align__(16) __nv_bfloat16 sh_prob[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_K32_PROB_STRIDE];
    __shared__ float sh_m[ENCODER_FA_Q32_TILE];
    __shared__ float sh_l[ENCODER_FA_Q32_TILE];
    __shared__ float sh_alpha[ENCODER_FA_Q32_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_start = blockIdx.x * ENCODER_FA_Q32_TILE;
    int head = blockIdx.y;
    const int v_ld = (ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_K32_V_PAD) * 2;

    if (head >= num_heads) {
        return;
    }
    if (q_start >= seq_len) return;

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q32_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        if (q_row < seq_len) {
            float qf = __bfloat162float(q_seq[(size_t)q_row * q_stride + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                           ENCODER_FA_Q32_ROW_BLOCK,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           ENCODER_QK_MMA_TILE,
                           __nv_bfloat16,
                           nvcuda::wmma::row_major> q_frag[ENCODER_FA_HEAD_DIM / ENCODER_QK_MMA_TILE];
    if (warp < 2) {
        int row_base = warp * ENCODER_FA_Q32_ROW_BLOCK;
#pragma unroll
        for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
            nvcuda::wmma::load_matrix_sync(q_frag[d / ENCODER_QK_MMA_TILE],
                                           &sh_q[row_base][d],
                                           ENCODER_FA_HEAD_DIM);
        }
    }

    int pv_row_base = (warp / ENCODER_FA_PV_MMA_N_WARPS) * ENCODER_FA_Q32_ROW_BLOCK;
    int pv_n_col = (warp & (ENCODER_FA_PV_MMA_N_WARPS - 1)) * ENCODER_FA_PV_MMA_N_TILE;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                           ENCODER_FA_Q32_ROW_BLOCK,
                           ENCODER_FA_PV_MMA_N_TILE,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           float> pv_frag;
    nvcuda::wmma::fill_fragment(pv_frag, 0.0f);

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_Q32_K32_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_Q32_K32_K_TILE) {
            tile_len = ENCODER_FA_Q32_K32_K_TILE;
        }
        int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
        for (int idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int k_row = k_start + tk;
            int bf16_col = td * 8;
            int pair_col = td * 4;
            const __nv_bfloat16 *k_ptr = k_seq + (size_t)k_row * k_stride + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr = v_seq + (size_t)k_row * v_stride + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k[tk][bf16_col];
            __nv_bfloat162 *sh_v_dst = &sh_v[tk][pair_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
        }
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();

        if (warp < 2) {
            int row_base = warp * ENCODER_FA_Q32_ROW_BLOCK;
            int lane_group = lane >> 2;
            unsigned row_group_mask = 0xFu << (lane_group * 4);
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   float> c_frag[ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE];
#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_PV_MMA_SCORE_TILE;
                nvcuda::wmma::fill_fragment(c_frag[sub_idx], 0.0f);
                if (sub >= tile_len) {
                    continue;
                }
                for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                    nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[sub][d], ENCODER_FA_Q32_K32_K_STRIDE);
                    nvcuda::wmma::mma_sync(c_frag[sub_idx], q_frag[d / ENCODER_QK_MMA_TILE], b_frag, c_frag[sub_idx]);
                }
            }

            float row_max_low = -INFINITY;
            float row_max_high = -INFINITY;
#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_PV_MMA_SCORE_TILE;
#pragma unroll
                for (int frag_idx = 0; frag_idx < c_frag[sub_idx].num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
                    int tk = sub + local_col;
                    float score = (tk < tile_len) ? c_frag[sub_idx].x[frag_idx] : -INFINITY;
                    if (local_row < 8) {
                        row_max_low = fmaxf(row_max_low, score);
                    } else {
                        row_max_high = fmaxf(row_max_high, score);
                    }
                }
            }

#pragma unroll
            for (int offset = 2; offset > 0; offset >>= 1) {
                row_max_low = fmaxf(row_max_low, __shfl_xor_sync(row_group_mask, row_max_low, offset));
                row_max_high = fmaxf(row_max_high, __shfl_xor_sync(row_group_mask, row_max_high, offset));
            }

            float old_m_low = sh_m[row_base + lane_group];
            float old_l_low = sh_l[row_base + lane_group];
            float old_m_high = sh_m[row_base + lane_group + 8];
            float old_l_high = sh_l[row_base + lane_group + 8];
            float new_m_low = fmaxf(old_m_low, row_max_low);
            float new_m_high = fmaxf(old_m_high, row_max_high);
            float p_sum_low = 0.0f;
            float p_sum_high = 0.0f;

#pragma unroll
            for (int sub_idx = 0; sub_idx < ENCODER_FA_Q32_K32_K_TILE / ENCODER_FA_PV_MMA_SCORE_TILE; sub_idx++) {
                int sub = sub_idx * ENCODER_FA_PV_MMA_SCORE_TILE;
#pragma unroll
                for (int frag_idx = 0; frag_idx < c_frag[sub_idx].num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
                    int tk = sub + local_col;
                    float p = 0.0f;
                    if (tk < tile_len) {
                        float new_m = (local_row < 8) ? new_m_low : new_m_high;
                        p = encoder_fa_fast_exp(c_frag[sub_idx].x[frag_idx] - new_m);
                    }
                    sh_prob[row_base + local_row][tk] = __float2bfloat16_rn(p);
                    if (local_row < 8) {
                        p_sum_low += p;
                    } else {
                        p_sum_high += p;
                    }
                }
            }

#pragma unroll
            for (int offset = 2; offset > 0; offset >>= 1) {
                p_sum_low += __shfl_xor_sync(row_group_mask, p_sum_low, offset);
                p_sum_high += __shfl_xor_sync(row_group_mask, p_sum_high, offset);
            }

            if ((lane & 3) == 0) {
                float alpha_low = encoder_fa_fast_exp(old_m_low - new_m_low);
                float alpha_high = encoder_fa_fast_exp(old_m_high - new_m_high);
                sh_m[row_base + lane_group] = new_m_low;
                sh_l[row_base + lane_group] = old_l_low * alpha_low + p_sum_low;
                sh_alpha[row_base + lane_group] = alpha_low;
                sh_m[row_base + lane_group + 8] = new_m_high;
                sh_l[row_base + lane_group + 8] = old_l_high * alpha_high + p_sum_high;
                sh_alpha[row_base + lane_group + 8] = alpha_high;
            }
        }
        __syncthreads();

        if (warp < ENCODER_FA_Q32_PV_WARPS) {
            const __nv_bfloat16 *sh_v_bf16 = reinterpret_cast<const __nv_bfloat16 *>(&sh_v[0][0]);
            if (k_start != 0) {
                for (int frag_idx = 0; frag_idx < pv_frag.num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    pv_frag.x[frag_idx] *= sh_alpha[pv_row_base + local_row];
                }
            }
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> p_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> v_mma_frag;
            for (int sub = 0; sub < ENCODER_FA_Q32_K32_K_TILE; sub += ENCODER_FA_PV_MMA_SCORE_TILE) {
                nvcuda::wmma::load_matrix_sync(p_frag, &sh_prob[pv_row_base][sub], ENCODER_FA_Q32_K32_PROB_STRIDE);
                nvcuda::wmma::load_matrix_sync(v_mma_frag, &sh_v_bf16[sub * v_ld + pv_n_col], v_ld);
                nvcuda::wmma::mma_sync(pv_frag, p_frag, v_mma_frag, pv_frag);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_alpha[threadIdx.x] = __frcp_rn(sh_l[threadIdx.x]);
    }
    __syncthreads();

    if (warp < ENCODER_FA_Q32_PV_WARPS) {
        for (int frag_idx = 0; frag_idx < pv_frag.num_elements; frag_idx++) {
            int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
            int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
            int row = pv_row_base + local_row;
            int col = pv_n_col + local_col;
            int q_idx = q_start + row;
            if (q_idx < seq_len) {
                out_seq[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                    __float2bfloat16_rn(pv_frag.x[frag_idx] * sh_alpha[row]);
            }
        }
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_Q32_THREADS, 4)
void encoder_flash_attention_tile_kernel_pv_mma_q32_k16_reg(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q32_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_PV_MMA_K_STRIDE];
    __shared__ __align__(16) __nv_bfloat162 sh_v[ENCODER_FA_PV_MMA_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_V_PAD];
    __shared__ __align__(16) float sh_scores[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_SCORE_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sh_prob[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_PROB_STRIDE];
    __shared__ float sh_m[ENCODER_FA_Q32_TILE];
    __shared__ float sh_l[ENCODER_FA_Q32_TILE];
    __shared__ float sh_alpha[ENCODER_FA_Q32_TILE];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int q_start = blockIdx.x * ENCODER_FA_Q32_TILE;
    int head = blockIdx.y;
    const int v_ld = (ENCODER_FA_HEAD_PAIRS + ENCODER_FA_Q32_V_PAD) * 2;

    if (head >= num_heads) {
        return;
    }

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q32_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
        sh_alpha[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int pv_row_base = (warp / ENCODER_FA_PV_MMA_N_WARPS) * ENCODER_FA_Q32_ROW_BLOCK;
    int pv_n_col = (warp & (ENCODER_FA_PV_MMA_N_WARPS - 1)) * ENCODER_FA_PV_MMA_N_TILE;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                           ENCODER_FA_Q32_ROW_BLOCK,
                           ENCODER_FA_PV_MMA_N_TILE,
                           ENCODER_FA_PV_MMA_SCORE_TILE,
                           float> pv_frag;
    nvcuda::wmma::fill_fragment(pv_frag, 0.0f);

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_PV_MMA_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_PV_MMA_K_TILE) {
            tile_len = ENCODER_FA_PV_MMA_K_TILE;
        }
        int tile_elems = tile_len * ENCODER_FA_HEAD_OCTETS;
        for (int idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int k_row = k_start + tk;
            int bf16_col = td * 8;
            int pair_col = td * 4;
            const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k[tk][bf16_col];
            __nv_bfloat162 *sh_v_dst = &sh_v[tk][pair_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
        }
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
        __syncthreads();

        if (warp < 2) {
            int row_base = warp * ENCODER_FA_Q32_ROW_BLOCK;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   ENCODER_QK_MMA_TILE,
                                   float> c_frag;
            nvcuda::wmma::fill_fragment(c_frag, 0.0f);
            for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[row_base][d], ENCODER_FA_HEAD_DIM);
                nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[0][d], ENCODER_FA_PV_MMA_K_STRIDE);
                nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
            }
            nvcuda::wmma::store_matrix_sync(&sh_scores[row_base][0],
                                            c_frag,
                                            ENCODER_FA_Q32_SCORE_STRIDE,
                                            nvcuda::wmma::mem_row_major);
        }
        __syncthreads();

        for (int score_idx = threadIdx.x;
             score_idx < ENCODER_FA_Q32_TILE * ENCODER_FA_PV_MMA_K_TILE;
             score_idx += blockDim.x) {
            int row = score_idx / ENCODER_FA_PV_MMA_K_TILE;
            int tk = score_idx & (ENCODER_FA_PV_MMA_K_TILE - 1);
            unsigned subgroup_mask = ((lane / ENCODER_FA_SUBGROUP_SIZE) == 0) ? 0x0000ffffu : 0xffff0000u;
            float old_m = sh_m[row];
            float old_l = sh_l[row];
            float score = (tk < tile_len) ? sh_scores[row][tk] : -INFINITY;
            float row_max = score;
            float p = 0.0f;
            float p_sum;

#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                row_max = fmaxf(row_max, __shfl_xor_sync(subgroup_mask, row_max, offset));
            }
            float new_m = fmaxf(old_m, row_max);
            if (tk < tile_len) {
                p = encoder_fa_fast_exp(score - new_m);
            }
            p_sum = p;
#pragma unroll
            for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                p_sum += __shfl_xor_sync(subgroup_mask, p_sum, offset);
            }
            sh_prob[row][tk] = __float2bfloat16_rn(p);
            if (tk == 0) {
                float alpha = (old_l > 0.0f) ? encoder_fa_fast_exp(old_m - new_m) : 0.0f;
                sh_m[row] = new_m;
                sh_l[row] = old_l * alpha + p_sum;
                sh_alpha[row] = alpha;
            }
        }
        __syncthreads();

        if (warp < ENCODER_FA_Q32_PV_WARPS) {
            const __nv_bfloat16 *sh_v_bf16 = reinterpret_cast<const __nv_bfloat16 *>(&sh_v[0][0]);
            if (k_start != 0) {
                for (int frag_idx = 0; frag_idx < pv_frag.num_elements; frag_idx++) {
                    int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
                    pv_frag.x[frag_idx] *= sh_alpha[pv_row_base + local_row];
                }
                __syncwarp();
            }
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> p_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                   ENCODER_FA_Q32_ROW_BLOCK,
                                   ENCODER_FA_PV_MMA_N_TILE,
                                   ENCODER_FA_PV_MMA_SCORE_TILE,
                                   __nv_bfloat16,
                                   nvcuda::wmma::row_major> v_frag;
            nvcuda::wmma::load_matrix_sync(p_frag, &sh_prob[pv_row_base][0], ENCODER_FA_Q32_PROB_STRIDE);
            nvcuda::wmma::load_matrix_sync(v_frag, &sh_v_bf16[pv_n_col], v_ld);
            nvcuda::wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
        }
        __syncthreads();
    }

    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_alpha[threadIdx.x] = __frcp_rn(sh_l[threadIdx.x]);
    }
    __syncthreads();

    if (warp < ENCODER_FA_Q32_PV_WARPS) {
        for (int frag_idx = 0; frag_idx < pv_frag.num_elements; frag_idx++) {
            int local_row = (lane >> 2) + ((frag_idx & 2) ? 8 : 0);
            int local_col = ((lane & 3) << 1) + (frag_idx & 1) + ((frag_idx & 4) ? 8 : 0);
            int row = pv_row_base + local_row;
            int col = pv_n_col + local_col;
            int q_idx = q_start + row;
            if (q_idx < seq_len) {
                out[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                    __float2bfloat16_rn(pv_frag.x[frag_idx] * sh_alpha[row]);
            }
        }
    }
#endif
}

__global__ __launch_bounds__(ENCODER_FA_Q32_TMA_THREADS, 4)
void encoder_flash_attention_tile_kernel_pv_mma_q32_tma(
    const __nv_bfloat16 *q,
    const CUtensorMap *k_map,
    const CUtensorMap *v_map,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 900)
    (void)q;
    (void)k_map;
    (void)v_map;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_Q32_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[ENCODER_FA_Q32_TMA_K_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_v[ENCODER_FA_Q32_TMA_K_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) float sh_scores[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_TMA_SCORE_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 sh_prob[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_TMA_PROB_STRIDE];
    __shared__ __align__(16) float sh_acc[ENCODER_FA_Q32_TILE][ENCODER_FA_Q32_ACC_STRIDE];
    __shared__ float sh_m[ENCODER_FA_Q32_TILE];
    __shared__ float sh_l[ENCODER_FA_Q32_TILE];
    __shared__ float sh_alpha[ENCODER_FA_Q32_TILE];
    __shared__ encoder_tma_barrier_t sh_tma_bar;
    __shared__ volatile int sh_tile_len;

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int consumer_warp = warp - 1;
    int q_start = blockIdx.x * ENCODER_FA_Q32_TILE;
    int head = blockIdx.y;
    if (head >= num_heads) {
        return;
    }

    if (threadIdx.x == 0) {
        init(&sh_tma_bar, ENCODER_FA_Q32_TMA_THREADS - WARP_SIZE);
        sh_tile_len = 0;
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q32_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        sh_acc[tq][td] = 0.0f;
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_m[threadIdx.x] = -INFINITY;
        sh_l[threadIdx.x] = 0.0f;
        sh_alpha[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int num_tiles = (seq_len + ENCODER_FA_Q32_TMA_K_TILE - 1) / ENCODER_FA_Q32_TMA_K_TILE;
    for (int tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        int k_start = tile_idx * ENCODER_FA_Q32_TMA_K_TILE;
        if (warp == 0 && lane == 0) {
            int next_tile_len = seq_len - k_start;
            if (next_tile_len > ENCODER_FA_Q32_TMA_K_TILE) {
                next_tile_len = ENCODER_FA_Q32_TMA_K_TILE;
            }
            cuda::device::barrier_expect_tx(sh_tma_bar, ENCODER_FA_Q32_TMA_BYTES);
            encoder_cde::cp_async_bulk_tensor_2d_global_to_shared(&sh_k[0][0],
                                                                  k_map,
                                                                  head * ENCODER_FA_HEAD_DIM,
                                                                  k_start,
                                                                  sh_tma_bar);
            encoder_cde::cp_async_bulk_tensor_2d_global_to_shared(&sh_v[0][0],
                                                                  v_map,
                                                                  head * ENCODER_FA_HEAD_DIM,
                                                                  k_start,
                                                                  sh_tma_bar);
            sh_tile_len = next_tile_len;
        }

        __syncthreads();
        if (warp > 0) {
            sh_tma_bar.arrive_and_wait();
            int tile_len = sh_tile_len;
            if (consumer_warp < 2) {
                int row_base = consumer_warp * ENCODER_FA_Q32_ROW_BLOCK;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                       ENCODER_FA_Q32_ROW_BLOCK,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                       ENCODER_FA_Q32_ROW_BLOCK,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::col_major> b_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                       ENCODER_FA_Q32_ROW_BLOCK,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       float> c_frag;
                for (int sub = 0; sub < ENCODER_FA_Q32_TMA_K_TILE; sub += ENCODER_FA_PV_MMA_SCORE_TILE) {
                    if (sub >= tile_len) {
                        break;
                    }
                    nvcuda::wmma::fill_fragment(c_frag, 0.0f);
                    for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                        nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[row_base][d], ENCODER_FA_HEAD_DIM);
                        nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[sub][d], ENCODER_FA_HEAD_DIM);
                        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                    }
                    nvcuda::wmma::store_matrix_sync(&sh_scores[row_base][sub],
                                                    c_frag,
                                                    ENCODER_FA_Q32_TMA_SCORE_STRIDE,
                                                    nvcuda::wmma::mem_row_major);
                }
            }
        }
        __syncthreads();

        if (warp > 0) {
            int tile_len = sh_tile_len;
            for (int score_idx = threadIdx.x - WARP_SIZE;
                 score_idx < ENCODER_FA_Q32_TILE * ENCODER_FA_Q32_TMA_K_TILE;
                 score_idx += ENCODER_FA_Q32_TMA_THREADS - WARP_SIZE) {
                int row = score_idx / ENCODER_FA_Q32_TMA_K_TILE;
                int tk = score_idx & (ENCODER_FA_Q32_TMA_K_TILE - 1);
                unsigned subgroup_mask = 0xffffffffu;
                float old_m = sh_m[row];
                float old_l = sh_l[row];
                float score = (tk < tile_len) ? sh_scores[row][tk] : -INFINITY;
                float row_max = score;
                float p = 0.0f;
                float p_sum;

#pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    row_max = fmaxf(row_max, __shfl_xor_sync(subgroup_mask, row_max, offset));
                }
                float new_m = fmaxf(old_m, row_max);
                if (tk < tile_len) {
                    p = encoder_fa_fast_exp(score - new_m);
                }
                p_sum = p;
#pragma unroll
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    p_sum += __shfl_xor_sync(subgroup_mask, p_sum, offset);
                }
                sh_prob[row][tk] = __float2bfloat16_rn(p);
                if (tk == 0) {
                    float alpha = (old_l > 0.0f) ? encoder_fa_fast_exp(old_m - new_m) : 0.0f;
                    sh_m[row] = new_m;
                    sh_l[row] = old_l * alpha + p_sum;
                    sh_alpha[row] = alpha;
                }
            }
        }
        __syncthreads();

        if (warp > 0) {
            if (consumer_warp < ENCODER_FA_Q32_PV_WARPS) {
                int row_base = (consumer_warp / ENCODER_FA_PV_MMA_N_WARPS) * ENCODER_FA_Q32_ROW_BLOCK;
                int n_col = (consumer_warp & (ENCODER_FA_PV_MMA_N_WARPS - 1)) * ENCODER_FA_PV_MMA_N_TILE;
                if (k_start != 0) {
                    for (int idx = lane; idx < ENCODER_FA_Q32_ROW_BLOCK * ENCODER_FA_PV_MMA_N_TILE; idx += WARP_SIZE) {
                        int row = row_base + idx / ENCODER_FA_PV_MMA_N_TILE;
                        int col = n_col + idx % ENCODER_FA_PV_MMA_N_TILE;
                        sh_acc[row][col] *= sh_alpha[row];
                    }
                    __syncwarp();
                }
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                       ENCODER_FA_Q32_ROW_BLOCK,
                                       ENCODER_FA_PV_MMA_N_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::row_major> p_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                       ENCODER_FA_Q32_ROW_BLOCK,
                                       ENCODER_FA_PV_MMA_N_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::row_major> v_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                       ENCODER_FA_Q32_ROW_BLOCK,
                                       ENCODER_FA_PV_MMA_N_TILE,
                                       ENCODER_FA_PV_MMA_SCORE_TILE,
                                       float> pv_frag;
                nvcuda::wmma::load_matrix_sync(pv_frag,
                                               &sh_acc[row_base][n_col],
                                               ENCODER_FA_Q32_ACC_STRIDE,
                                               nvcuda::wmma::mem_row_major);
                for (int sub = 0; sub < ENCODER_FA_Q32_TMA_K_TILE; sub += ENCODER_FA_PV_MMA_SCORE_TILE) {
                    nvcuda::wmma::load_matrix_sync(p_frag, &sh_prob[row_base][sub], ENCODER_FA_Q32_TMA_PROB_STRIDE);
                    nvcuda::wmma::load_matrix_sync(v_frag,
                                                   &sh_v[sub][n_col],
                                                   ENCODER_FA_HEAD_DIM);
                    nvcuda::wmma::mma_sync(pv_frag, p_frag, v_frag, pv_frag);
                }
                nvcuda::wmma::store_matrix_sync(&sh_acc[row_base][n_col],
                                                pv_frag,
                                                ENCODER_FA_Q32_ACC_STRIDE,
                                                nvcuda::wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    __syncthreads();
    if (threadIdx.x < ENCODER_FA_Q32_TILE) {
        sh_alpha[threadIdx.x] = __frcp_rn(sh_l[threadIdx.x]);
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < ENCODER_FA_Q32_TILE * ENCODER_FA_HEAD_DIM; idx += blockDim.x) {
        int row = idx / ENCODER_FA_HEAD_DIM;
        int col = idx % ENCODER_FA_HEAD_DIM;
        int q_idx = q_start + row;
        if (q_idx < seq_len) {
            out[(size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM + col] =
                __float2bfloat16_rn(sh_acc[row][col] * sh_alpha[row]);
        }
    }
#endif
}

__global__ void encoder_flash_attention_tile_kernel_ws_tma(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
    (void)q;
    (void)k;
    (void)v;
    (void)out;
    (void)seq_len;
    (void)hidden_dim;
    (void)num_heads;
#else
    __shared__ __align__(16) __nv_bfloat16 sh_q[ENCODER_FA_WS_Q_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat16 sh_k[2][ENCODER_FA_WS_K_TILE][ENCODER_FA_HEAD_DIM];
    __shared__ __align__(16) __nv_bfloat162 sh_v[2][ENCODER_FA_WS_K_TILE][ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD];
    __shared__ __align__(16) float sh_scores[2][ENCODER_FA_WS_Q_TILE][ENCODER_FA_WS_SCORE_STRIDE];
    __shared__ volatile int sh_score_epoch[2];
    __shared__ volatile unsigned int sh_done_mask[2];
    __shared__ volatile int sh_tile_len[2];

    const unsigned int full_done_mask = (1u << ENCODER_FA_WS_CONSUMER_WARPS) - 1u;
    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int lane16 = lane & (ENCODER_FA_SUBGROUP_SIZE - 1);
    int row_in_warp = lane / ENCODER_FA_SUBGROUP_SIZE;
    int head = blockIdx.y;
    int q_start = blockIdx.x * ENCODER_FA_WS_ROWS;
    int q_row_local = (warp > 0) ? ((warp - 1) * ENCODER_FA_ROWS_PER_WARP + row_in_warp) : 0;
    int q_idx = q_start + q_row_local;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    int num_tiles;

    if (head >= num_heads) {
        return;
    }

    if (threadIdx.x == 0) {
        sh_score_epoch[0] = 0;
        sh_score_epoch[1] = 0;
        sh_done_mask[0] = full_done_mask;
        sh_done_mask[1] = full_done_mask;
        sh_tile_len[0] = 0;
        sh_tile_len[1] = 0;
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < ENCODER_FA_WS_Q_TILE * ENCODER_FA_HEAD_DIM; idx += ENCODER_FA_WS_THREADS) {
        int tq = idx / ENCODER_FA_HEAD_DIM;
        int td = idx % ENCODER_FA_HEAD_DIM;
        int q_row = q_start + tq;
        __nv_bfloat16 q_val = __float2bfloat16(0.0f);
        if (q_row < seq_len) {
            float qf = __bfloat162float(q[(size_t)q_row * hidden_dim + head * ENCODER_FA_HEAD_DIM + td]);
            q_val = __float2bfloat16_rn(qf * 0.125f);
        }
        sh_q[tq][td] = q_val;
    }
    __syncthreads();

    num_tiles = (seq_len + ENCODER_FA_WS_K_TILE - 1) / ENCODER_FA_WS_K_TILE;
    if (num_tiles <= 0) {
        return;
    }

    if (warp == 0) {
        int tile_len0 = seq_len < ENCODER_FA_WS_K_TILE ? seq_len : ENCODER_FA_WS_K_TILE;
        int tile_elems0 = tile_len0 * ENCODER_FA_HEAD_OCTETS;
        for (int idx = lane; idx < tile_elems0; idx += WARP_SIZE) {
            int tk = idx / ENCODER_FA_HEAD_OCTETS;
            int td = idx % ENCODER_FA_HEAD_OCTETS;
            int bf16_col = td * 8;
            int pair_col = td * 4;
            const __nv_bfloat16 *k_ptr = k + (size_t)tk * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr = v + (size_t)tk * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
            __nv_bfloat16 *sh_k_dst = &sh_k[0][tk][bf16_col];
            __nv_bfloat162 *sh_v_dst = &sh_v[0][tk][pair_col];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
#else
            reinterpret_cast<uint4 *>(sh_k_dst)[0] = k_ptr_u4[td];
            reinterpret_cast<uint4 *>(sh_v_dst)[0] = v_ptr_u4[td];
#endif
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.commit_group;\n" : :);
        asm volatile("cp.async.wait_group 0;\n" : :);
#endif
        {
            for (int sub = 0; sub < ENCODER_FA_WS_K_TILE; sub += ENCODER_FA_WS_SCORE_TILE) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                       ENCODER_FA_WS_Q_TILE,
                                       ENCODER_FA_WS_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::row_major> a_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                       ENCODER_FA_WS_Q_TILE,
                                       ENCODER_FA_WS_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       __nv_bfloat16,
                                       nvcuda::wmma::col_major> b_frag;
                nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                       ENCODER_FA_WS_Q_TILE,
                                       ENCODER_FA_WS_SCORE_TILE,
                                       ENCODER_QK_MMA_TILE,
                                       float> c_frag;
                if (sub >= tile_len0) {
                    break;
                }
                nvcuda::wmma::fill_fragment(c_frag, 0.0f);
                for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                    nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[0][d], ENCODER_FA_HEAD_DIM);
                    nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[0][sub][d], ENCODER_FA_HEAD_DIM);
                    nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                }
                nvcuda::wmma::store_matrix_sync(&sh_scores[0][0][sub],
                                                c_frag,
                                                ENCODER_FA_WS_SCORE_STRIDE,
                                                nvcuda::wmma::mem_row_major);
            }
        }
        if (lane == 0) {
            sh_tile_len[0] = tile_len0;
            sh_done_mask[0] = 0u;
            __threadfence_block();
            sh_score_epoch[0] = 1;
        }
    }

    for (int tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        int stage = tile_idx & 1;
        int epoch = (tile_idx >> 1) + 1;

        if (warp == 0 && tile_idx + 1 < num_tiles) {
            int next_tile_idx = tile_idx + 1;
            int next_stage = stage ^ 1;
            int next_epoch = (next_tile_idx >> 1) + 1;
            int next_k_start = next_tile_idx * ENCODER_FA_WS_K_TILE;
            int next_tile_len = seq_len - next_k_start;
            int next_tile_elems;

            if (next_tile_len > ENCODER_FA_WS_K_TILE) {
                next_tile_len = ENCODER_FA_WS_K_TILE;
            }
            while (sh_done_mask[next_stage] != full_done_mask) {
            }
            next_tile_elems = next_tile_len * ENCODER_FA_HEAD_OCTETS;

            for (int idx = lane; idx < next_tile_elems; idx += WARP_SIZE) {
                int tk = idx / ENCODER_FA_HEAD_OCTETS;
                int td = idx % ENCODER_FA_HEAD_OCTETS;
                int k_row = next_k_start + tk;
                int bf16_col = td * 8;
                int pair_col = td * 4;
                const __nv_bfloat16 *k_ptr = k + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const __nv_bfloat16 *v_ptr = v + (size_t)k_row * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const uint4 *k_ptr_u4 = reinterpret_cast<const uint4 *>(k_ptr);
                const uint4 *v_ptr_u4 = reinterpret_cast<const uint4 *>(v_ptr);
                __nv_bfloat16 *sh_k_dst = &sh_k[next_stage][tk][bf16_col];
                __nv_bfloat162 *sh_v_dst = &sh_v[next_stage][tk][pair_col];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
#else
                reinterpret_cast<uint4 *>(sh_k_dst)[0] = k_ptr_u4[td];
                reinterpret_cast<uint4 *>(sh_v_dst)[0] = v_ptr_u4[td];
#endif
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" : :);
            asm volatile("cp.async.wait_group 0;\n" : :);
#endif
            {
                for (int sub = 0; sub < ENCODER_FA_WS_K_TILE; sub += ENCODER_FA_WS_SCORE_TILE) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a,
                                           ENCODER_FA_WS_Q_TILE,
                                           ENCODER_FA_WS_SCORE_TILE,
                                           ENCODER_QK_MMA_TILE,
                                           __nv_bfloat16,
                                           nvcuda::wmma::row_major> a_frag;
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b,
                                           ENCODER_FA_WS_Q_TILE,
                                           ENCODER_FA_WS_SCORE_TILE,
                                           ENCODER_QK_MMA_TILE,
                                           __nv_bfloat16,
                                           nvcuda::wmma::col_major> b_frag;
                    nvcuda::wmma::fragment<nvcuda::wmma::accumulator,
                                           ENCODER_FA_WS_Q_TILE,
                                           ENCODER_FA_WS_SCORE_TILE,
                                           ENCODER_QK_MMA_TILE,
                                           float> c_frag;
                    if (sub >= next_tile_len) {
                        break;
                    }
                    nvcuda::wmma::fill_fragment(c_frag, 0.0f);
                    for (int d = 0; d < ENCODER_FA_HEAD_DIM; d += ENCODER_QK_MMA_TILE) {
                        nvcuda::wmma::load_matrix_sync(a_frag, &sh_q[0][d], ENCODER_FA_HEAD_DIM);
                        nvcuda::wmma::load_matrix_sync(b_frag, &sh_k[next_stage][sub][d], ENCODER_FA_HEAD_DIM);
                        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
                    }
                    nvcuda::wmma::store_matrix_sync(&sh_scores[next_stage][0][sub],
                                                    c_frag,
                                                    ENCODER_FA_WS_SCORE_STRIDE,
                                                    nvcuda::wmma::mem_row_major);
                }
            }
            if (lane == 0) {
                sh_tile_len[next_stage] = next_tile_len;
                sh_done_mask[next_stage] = 0u;
                __threadfence_block();
                sh_score_epoch[next_stage] = next_epoch;
            }
        }

        if (warp > 0) {
            unsigned int done_bit = 1u << (unsigned int)(warp - 1);
            while (sh_score_epoch[stage] < epoch) {
            }
            if (q_idx < seq_len) {
                int tile_len = sh_tile_len[stage];
#pragma unroll
                for (int tk = 0; tk < ENCODER_FA_WS_K_TILE; tk++) {
                    if (tk >= tile_len) {
                        break;
                    }
                    float score = sh_scores[stage][q_row_local][tk];
                    float beta;
                    float alpha_norm;
                    if (score > m) {
                        float alpha = encoder_fa_fast_exp(m - score);
                        float l_new = l * alpha + 1.0f;
                        float inv_l_new = __frcp_rn(l_new);
                        beta = inv_l_new;
                        alpha_norm = l * alpha * inv_l_new;
                        m = score;
                        l = l_new;
                    } else {
                        float p = encoder_fa_fast_exp(score - m);
                        float l_new = l + p;
                        float inv_l_new = __frcp_rn(l_new);
                        beta = p * inv_l_new;
                        alpha_norm = l * inv_l_new;
                        l = l_new;
                    }

                    const __nv_bfloat162 *v_col0 = &sh_v[stage][tk][lane16];
                    const __nv_bfloat162 *v_col1 = &sh_v[stage][tk][lane16 + ENCODER_FA_SUBGROUP_SIZE];
                    float2 vf0 = __bfloat1622float2(*v_col0);
                    float2 vf1 = __bfloat1622float2(*v_col1);
                    acc0 = fmaf(beta, vf0.x, acc0 * alpha_norm);
                    acc1 = fmaf(beta, vf0.y, acc1 * alpha_norm);
                    acc2 = fmaf(beta, vf1.x, acc2 * alpha_norm);
                    acc3 = fmaf(beta, vf1.y, acc3 * alpha_norm);
                }
            }
            __syncwarp();
            if (lane == 0) {
                atomicOr((unsigned int *)&sh_done_mask[stage], done_bit);
            }
        }
    }

    if (warp > 0 && q_idx < seq_len) {
        __nv_bfloat16 *out_ptr = out + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        __nv_bfloat162 *out_pairs = reinterpret_cast<__nv_bfloat162 *>(out_ptr);
        out_pairs[lane16] = __floats2bfloat162_rn(acc0, acc1);
        out_pairs[lane16 + ENCODER_FA_SUBGROUP_SIZE] = __floats2bfloat162_rn(acc2, acc3);
    }
#endif
}

__global__ void encoder_flash_attention_tile_kernel_pipelined(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
    extern __shared__ __align__(16) unsigned char shmem_raw[];
    __nv_bfloat162 *shmem = reinterpret_cast<__nv_bfloat162*>(shmem_raw);
    const size_t stage_stride = (size_t)(ENCODER_FA_HEAD_PAIRS + ENCODER_FA_PIPE_PAD);
    const size_t stage_slice_elems = (size_t)ENCODER_FA_PIPE_K_TILE * stage_stride;
    __nv_bfloat162 *sh_k = shmem;
    __nv_bfloat162 *sh_v = shmem + (size_t)2 * stage_slice_elems;

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int lane16 = lane & (ENCODER_FA_SUBGROUP_SIZE - 1);
    int row_in_warp = lane / ENCODER_FA_SUBGROUP_SIZE;
    unsigned subgroup_mask = (row_in_warp == 0) ? 0x0000ffffu : 0xffff0000u;
    int head = blockIdx.y;
    int q_start = blockIdx.x * ENCODER_FA_PIPE_Q_TILE;
    int q_idx = q_start + warp * ENCODER_FA_PIPE_ROWS_PER_WARP + row_in_warp;

    if (head >= num_heads) {
        return;
    }

    float q0 = 0.0f;
    float q1 = 0.0f;
    float q2 = 0.0f;
    float q3 = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const float q_scale = 0.125f;

    if (q_idx < seq_len) {
        const __nv_bfloat16 *q_ptr = q + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const __nv_bfloat162 *q_pairs = reinterpret_cast<const __nv_bfloat162*>(q_ptr);
        __nv_bfloat162 qv0 = q_pairs[lane16];
        __nv_bfloat162 qv1 = q_pairs[lane16 + ENCODER_FA_SUBGROUP_SIZE];
        float2 qf0 = __bfloat1622float2(qv0);
        float2 qf1 = __bfloat1622float2(qv1);
        q0 = qf0.x * q_scale;
        q1 = qf0.y * q_scale;
        q2 = qf1.x * q_scale;
        q3 = qf1.y * q_scale;
    }

    int stage = 0;
    int k_start = 0;
    int tile_len = seq_len < ENCODER_FA_PIPE_K_TILE ? seq_len : ENCODER_FA_PIPE_K_TILE;
    int elems = tile_len * ENCODER_FA_HEAD_OCTETS;
    for (int idx = threadIdx.x; idx < elems; idx += ENCODER_FA_PIPE_THREADS) {
        int tk = idx / ENCODER_FA_HEAD_OCTETS;
        int td = idx % ENCODER_FA_HEAD_OCTETS;
        int pair_col = td * 4;
        const __nv_bfloat16 *k_ptr =
            k + (size_t)(k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const __nv_bfloat16 *v_ptr =
            v + (size_t)(k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        const uint4 *k_ptr_u4 = reinterpret_cast<const uint4*>(k_ptr);
        const uint4 *v_ptr_u4 = reinterpret_cast<const uint4*>(v_ptr);
        __nv_bfloat162 *sh_k_dst = sh_k + ((size_t)stage * (size_t)ENCODER_FA_PIPE_K_TILE + (size_t)tk) *
                                        stage_stride + (size_t)pair_col;
        __nv_bfloat162 *sh_v_dst = sh_v + ((size_t)stage * (size_t)ENCODER_FA_PIPE_K_TILE + (size_t)tk) *
                                        stage_stride + (size_t)pair_col;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
#else
        reinterpret_cast<uint4*>(sh_k_dst)[0] = k_ptr_u4[td];
        reinterpret_cast<uint4*>(sh_v_dst)[0] = v_ptr_u4[td];
#endif
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" : :);
    asm volatile("cp.async.wait_group 0;\n" : :);
#endif
    __syncthreads();

    while (1) {
        int next_k_start = k_start + ENCODER_FA_PIPE_K_TILE;
        int next_stage = stage ^ 1;
        int next_tile_len = 0;

        if (next_k_start < seq_len) {
            next_tile_len = seq_len - next_k_start;
            if (next_tile_len > ENCODER_FA_PIPE_K_TILE) next_tile_len = ENCODER_FA_PIPE_K_TILE;
            int next_elems = next_tile_len * ENCODER_FA_HEAD_OCTETS;
            for (int idx = threadIdx.x; idx < next_elems; idx += ENCODER_FA_PIPE_THREADS) {
                int tk = idx / ENCODER_FA_HEAD_OCTETS;
                int td = idx % ENCODER_FA_HEAD_OCTETS;
                int pair_col = td * 4;
                const __nv_bfloat16 *k_ptr =
                    k + (size_t)(next_k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const __nv_bfloat16 *v_ptr =
                    v + (size_t)(next_k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
                const uint4 *k_ptr_u4 = reinterpret_cast<const uint4*>(k_ptr);
                const uint4 *v_ptr_u4 = reinterpret_cast<const uint4*>(v_ptr);
                __nv_bfloat162 *sh_k_dst = sh_k + ((size_t)next_stage * (size_t)ENCODER_FA_PIPE_K_TILE + (size_t)tk) *
                                                stage_stride + (size_t)pair_col;
                __nv_bfloat162 *sh_v_dst = sh_v + ((size_t)next_stage * (size_t)ENCODER_FA_PIPE_K_TILE + (size_t)tk) *
                                                stage_stride + (size_t)pair_col;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_k_dst)), "l"(k_ptr_u4 + td));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"((unsigned)__cvta_generic_to_shared(sh_v_dst)), "l"(v_ptr_u4 + td));
#else
                reinterpret_cast<uint4*>(sh_k_dst)[0] = k_ptr_u4[td];
                reinterpret_cast<uint4*>(sh_v_dst)[0] = v_ptr_u4[td];
#endif
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\n" : :);
#endif
        }

        if (q_idx < seq_len) {
            const __nv_bfloat162 *k_tile_base =
                sh_k + ((size_t)stage * (size_t)ENCODER_FA_PIPE_K_TILE) * stage_stride;
            const __nv_bfloat162 *v_tile_base =
                sh_v + ((size_t)stage * (size_t)ENCODER_FA_PIPE_K_TILE) * stage_stride;
            const __nv_bfloat162 *k_col0 = k_tile_base + (size_t)lane16;
            const __nv_bfloat162 *k_col1 =
                k_tile_base + (size_t)(lane16 + ENCODER_FA_SUBGROUP_SIZE);
            const __nv_bfloat162 *v_col0 = v_tile_base + (size_t)lane16;
            const __nv_bfloat162 *v_col1 =
                v_tile_base + (size_t)(lane16 + ENCODER_FA_SUBGROUP_SIZE);
#pragma unroll 4
            for (int tk = 0; tk < tile_len; tk++) {
                float2 kf0 = __bfloat1622float2(*k_col0);
                float2 kf1 = __bfloat1622float2(*k_col1);
                float score = fmaf(q0, kf0.x, q1 * kf0.y);
                score = fmaf(q2, kf1.x, score);
                score = fmaf(q3, kf1.y, score);
                for (int offset = ENCODER_FA_SUBGROUP_SIZE / 2; offset > 0; offset >>= 1) {
                    score += __shfl_down_sync(subgroup_mask, score, offset, ENCODER_FA_SUBGROUP_SIZE);
                }
                score = __shfl_sync(subgroup_mask, score, 0, ENCODER_FA_SUBGROUP_SIZE);

                float beta;
                float alpha_norm;
                if (score > m) {
                    float alpha = encoder_fa_fast_exp(m - score);
                    float l_new = l * alpha + 1.0f;
                    float inv_l_new = __frcp_rn(l_new);
                    beta = inv_l_new;
                    alpha_norm = l * alpha * inv_l_new;
                    m = score;
                    l = l_new;
                } else {
                    float p = encoder_fa_fast_exp(score - m);
                    float l_new = l + p;
                    float inv_l_new = __frcp_rn(l_new);
                    beta = p * inv_l_new;
                    alpha_norm = l * inv_l_new;
                    l = l_new;
                }

                float2 vf0 = __bfloat1622float2(*v_col0);
                float2 vf1 = __bfloat1622float2(*v_col1);
                acc0 = fmaf(beta, vf0.x, acc0 * alpha_norm);
                acc1 = fmaf(beta, vf0.y, acc1 * alpha_norm);
                acc2 = fmaf(beta, vf1.x, acc2 * alpha_norm);
                acc3 = fmaf(beta, vf1.y, acc3 * alpha_norm);
                k_col0 += stage_stride;
                k_col1 += stage_stride;
                v_col0 += stage_stride;
                v_col1 += stage_stride;
            }
        }

        if (next_k_start >= seq_len) {
            break;
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm volatile("cp.async.wait_group 0;\n" : :);
#endif
        __syncthreads();
        stage = next_stage;
        k_start = next_k_start;
        tile_len = next_tile_len;
    }

    if (q_idx < seq_len) {
        __nv_bfloat16 *out_ptr = out + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        __nv_bfloat162 *out_pairs = reinterpret_cast<__nv_bfloat162*>(out_ptr);
        out_pairs[lane16] = __floats2bfloat162_rn(acc0, acc1);
        out_pairs[lane16 + ENCODER_FA_SUBGROUP_SIZE] = __floats2bfloat162_rn(acc2, acc3);
    }
}

static void allocate_encoder_buffers(int row_capacity, int attn_seq_capacity) {
    size_t qkv_bytes;
    size_t qkv_fused_out_bytes = 0;
    size_t attn_matrix_bytes;
    size_t attn_out_bytes;
    size_t hidden_ffn_bytes;
    size_t softmax_bytes;
    size_t seq_meta_bytes;
    size_t row_pos_bytes;

    if (buffers_allocated &&
        encoder_row_capacity >= row_capacity &&
        encoder_attn_seq_capacity >= attn_seq_capacity) {
        return;
    }

    if (buffers_allocated) {
        free_encoder_buffers();
    }

    int enc_hidden = 1280;
    int enc_heads = 20;
    int enc_head_dim = 64;
    int enc_ffn = 5120;

    (void) enc_head_dim;

    qkv_bytes = (size_t)row_capacity * enc_hidden * sizeof(__nv_bfloat16);
    if (encoder_qkv_fused_enabled()) {
        qkv_fused_out_bytes = 3 * qkv_bytes;
    }
    attn_matrix_bytes = (size_t)enc_heads * attn_seq_capacity * attn_seq_capacity * sizeof(__nv_bfloat16);
    attn_out_bytes = (size_t)row_capacity * enc_hidden * sizeof(__nv_bfloat16);
    hidden_ffn_bytes = (size_t)row_capacity * enc_ffn * sizeof(__nv_bfloat16);
    softmax_bytes = (size_t)attn_seq_capacity * enc_heads * sizeof(float);
    seq_meta_bytes = (size_t)row_capacity * sizeof(int);
    row_pos_bytes = (size_t)row_capacity * sizeof(int);
    encoder_qkv_bytes = qkv_bytes;
    encoder_qkv_fused_out_bytes = qkv_fused_out_bytes;
    encoder_attn_matrix_bytes = attn_matrix_bytes;
    encoder_attn_out_bytes = attn_out_bytes;
    encoder_hidden_ffn_bytes = hidden_ffn_bytes;
    encoder_softmax_bytes = softmax_bytes;
    encoder_seq_meta_bytes = seq_meta_bytes;
    encoder_row_pos_bytes = row_pos_bytes;
    encoder_row_capacity = row_capacity;
    encoder_attn_seq_capacity = attn_seq_capacity;

    // Q, K, V buffers: [seq, hidden]
    CUDA_CHECK(cudaMalloc(&d_q_buf, qkv_bytes));
    encoder_note_alloc(qkv_bytes);
    CUDA_CHECK(cudaMalloc(&d_k_buf, qkv_bytes));
    encoder_note_alloc(qkv_bytes);
    CUDA_CHECK(cudaMalloc(&d_v_buf, qkv_bytes));
    encoder_note_alloc(qkv_bytes);
    if (qkv_fused_out_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&d_qkv_buf, qkv_fused_out_bytes));
        encoder_note_alloc(qkv_fused_out_bytes);
    }
    CUDA_CHECK(cudaMalloc(&d_encoder_tma_k_map, sizeof(CUtensorMap)));
    CUDA_CHECK(cudaMalloc(&d_encoder_tma_v_map, sizeof(CUtensorMap)));

    // QK^T and attention: [heads, seq, seq]
    CUDA_CHECK(cudaMalloc(&d_qk_buf, attn_matrix_bytes));
    encoder_note_alloc(attn_matrix_bytes);
    CUDA_CHECK(cudaMalloc(&d_attn_buf, attn_matrix_bytes));
    encoder_note_alloc(attn_matrix_bytes);

    // Attention output: [seq, hidden]
    CUDA_CHECK(cudaMalloc(&d_attn_out, attn_out_bytes));
    encoder_note_alloc(attn_out_bytes);

    // Hidden and residual buffers: [seq, hidden]
    CUDA_CHECK(cudaMalloc(&d_hidden_buf, hidden_ffn_bytes));
    encoder_note_alloc(hidden_ffn_bytes);

    CUDA_CHECK(cudaMalloc(&d_encoder_seq_lens, seq_meta_bytes));
    encoder_note_alloc(seq_meta_bytes);
    CUDA_CHECK(cudaMalloc(&d_encoder_seq_offsets, seq_meta_bytes));
    encoder_note_alloc(seq_meta_bytes);
    CUDA_CHECK(cudaMalloc(&d_encoder_row_pos, row_pos_bytes));
    encoder_note_alloc(row_pos_bytes);

    // Softmax temp buffers
    CUDA_CHECK(cudaMalloc(&d_softmax_max, softmax_bytes));
    encoder_note_alloc(softmax_bytes);
    CUDA_CHECK(cudaMalloc(&d_softmax_sum, softmax_bytes));
    encoder_note_alloc(softmax_bytes);
    buffers_allocated = true;
}

static void free_encoder_buffers(void) {
    if (!buffers_allocated) return;

    cudaFree(d_q_buf);
    encoder_note_free(encoder_qkv_bytes);
    cudaFree(d_k_buf);
    encoder_note_free(encoder_qkv_bytes);
    cudaFree(d_v_buf);
    encoder_note_free(encoder_qkv_bytes);
    if (d_qkv_buf != NULL) {
        cudaFree(d_qkv_buf);
        encoder_note_free(encoder_qkv_fused_out_bytes);
    }
    cudaFree(d_encoder_tma_k_map);
    cudaFree(d_encoder_tma_v_map);
    cudaFree(d_qk_buf);
    encoder_note_free(encoder_attn_matrix_bytes);
    cudaFree(d_attn_buf);
    encoder_note_free(encoder_attn_matrix_bytes);
    cudaFree(d_attn_out);
    encoder_note_free(encoder_attn_out_bytes);
    cudaFree(d_hidden_buf);
    encoder_note_free(encoder_hidden_ffn_bytes);
    cudaFree(d_encoder_seq_lens);
    encoder_note_free(encoder_seq_meta_bytes);
    cudaFree(d_encoder_seq_offsets);
    encoder_note_free(encoder_seq_meta_bytes);
    cudaFree(d_encoder_row_pos);
    encoder_note_free(encoder_row_pos_bytes);
    cudaFree(d_softmax_max);
    encoder_note_free(encoder_softmax_bytes);
    cudaFree(d_softmax_sum);
    encoder_note_free(encoder_softmax_bytes);
    d_q_buf = NULL;
    d_k_buf = NULL;
    d_v_buf = NULL;
    d_qkv_buf = NULL;
    d_encoder_tma_k_map = NULL;
    d_encoder_tma_v_map = NULL;
    d_qk_buf = NULL;
    d_attn_buf = NULL;
    d_attn_out = NULL;
    d_hidden_buf = NULL;
    d_encoder_seq_lens = NULL;
    d_encoder_seq_offsets = NULL;
    d_encoder_row_pos = NULL;
    d_softmax_max = NULL;
    d_softmax_sum = NULL;
    encoder_qkv_bytes = 0;
    encoder_qkv_fused_out_bytes = 0;
    encoder_attn_matrix_bytes = 0;
    encoder_attn_out_bytes = 0;
    encoder_hidden_ffn_bytes = 0;
    encoder_softmax_bytes = 0;
    encoder_seq_meta_bytes = 0;
    encoder_row_pos_bytes = 0;
    encoder_row_capacity = 0;
    encoder_attn_seq_capacity = 0;
    encoder_tma_cached_k = NULL;
    encoder_tma_cached_v = NULL;
    encoder_tma_cached_seq_len = 0;
    encoder_tma_cached_hidden_dim = 0;
    encoder_qkv_fused_cache_free();

    buffers_allocated = false;
}

static int encoder_tma_check(CUresult result, const char *expr, const char *file, int line) {
    if (result != CUDA_SUCCESS) {
        const char *msg = NULL;
        cuGetErrorString(result, &msg);
        fprintf(stderr, "CUDA driver error %s:%d: %s (%s)\n",
                file, line, msg ? msg : "unknown", expr);
        return 0;
    }
    return 1;
}

#define ENCODER_CU_CHECK(call) do { \
    if (!encoder_tma_check((call), #call, __FILE__, __LINE__)) { \
        return 0; \
    } \
} while (0)

static int encoder_tma_encode_map(CUtensorMap *map, const __nv_bfloat16 *ptr, int hidden_dim) {
    cuuint64_t global_dim[2] = {(cuuint64_t)hidden_dim, (cuuint64_t)MAX_SEQ_LEN};
    cuuint64_t global_stride[1] = {(cuuint64_t)hidden_dim * (cuuint64_t)sizeof(__nv_bfloat16)};
    cuuint32_t box_dim[2] = {(cuuint32_t)ENCODER_FA_HEAD_DIM, (cuuint32_t)ENCODER_FA_Q32_TMA_K_TILE};
    cuuint32_t element_stride[2] = {1u, 1u};

    return encoder_tma_check(
        cuTensorMapEncodeTiled(map,
                               CU_TENSOR_MAP_DATA_TYPE_UINT16,
                               2,
                               (void *)ptr,
                               global_dim,
                               global_stride,
                               box_dim,
                               element_stride,
                               CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
        "cuTensorMapEncodeTiled",
        __FILE__,
        __LINE__);
}

static int encoder_tma_prepare_maps(const __nv_bfloat16 *k_slice,
                                    const __nv_bfloat16 *v_slice,
                                    int seq_len,
                                    int hidden_dim) {
    CUtensorMap h_k_map;
    CUtensorMap h_v_map;

    if (d_encoder_tma_k_map == NULL || d_encoder_tma_v_map == NULL) {
        return 0;
    }
    if (encoder_tma_cached_k == k_slice &&
        encoder_tma_cached_v == v_slice &&
        encoder_tma_cached_seq_len == seq_len &&
        encoder_tma_cached_hidden_dim == hidden_dim) {
        return 1;
    }

    if (!encoder_tma_encode_map(&h_k_map, k_slice, hidden_dim) ||
        !encoder_tma_encode_map(&h_v_map, v_slice, hidden_dim)) {
        return 0;
    }
    CUDA_CHECK(cudaMemcpy(d_encoder_tma_k_map, &h_k_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_encoder_tma_v_map, &h_v_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    encoder_tma_cached_k = k_slice;
    encoder_tma_cached_v = v_slice;
    encoder_tma_cached_seq_len = seq_len;
    encoder_tma_cached_hidden_dim = hidden_dim;
    return 1;
}

static size_t encoder_fa_pipeline_dynamic_smem_bytes(void) {
    return encoder_fa_pipeline_required_smem_bytes();
}

static int encoder_fa_configure_pipeline_kernel(void) {
    static int cached = -1;

    if (cached >= 0) {
        return cached;
    }

    size_t smem_bytes = encoder_fa_pipeline_dynamic_smem_bytes();
    if (smem_bytes > (size_t)INT_MAX) {
        cached = 0;
        return cached;
    }

    cudaError_t st = cudaFuncSetAttribute(
        encoder_flash_attention_tile_kernel_pipelined,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)smem_bytes);
    if (st != cudaSuccess) {
        fprintf(stderr,
                "ENCODER_FA_PIPELINED disable: set dynamic smem=%zu failed (%s)\n",
                smem_bytes,
                cudaGetErrorString(st));
        cached = 0;
        return cached;
    }

    (void)cudaFuncSetAttribute(encoder_flash_attention_tile_kernel_pipelined,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               100);

    cached = 1;
    return cached;
}

static void encoder_attention_flash_simple_launch(__nv_bfloat16 *q_slice,
                                                  __nv_bfloat16 *k_slice,
                                                  __nv_bfloat16 *v_slice,
                                                  __nv_bfloat16 *out_slice,
                                                  int seq_len,
                                                  int hidden_dim,
                                                  int num_heads) {
    dim3 block(ENCODER_FA_THREADS);
    dim3 grid((seq_len + ENCODER_FA_Q_TILE - 1) / ENCODER_FA_Q_TILE, num_heads);
    encoder_flash_attention_tile_kernel_simple<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
}

static int encoder_attention_flash_mma_score_launch(__nv_bfloat16 *q_slice,
                                                    __nv_bfloat16 *k_slice,
                                                    __nv_bfloat16 *v_slice,
                                                    __nv_bfloat16 *out_slice,
                                                    int seq_len,
                                                    int hidden_dim,
                                                    int num_heads,
                                                    int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 || num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_THREADS);
    grid = dim3((seq_len + ENCODER_FA_Q_TILE - 1) / ENCODER_FA_Q_TILE, num_heads);
    encoder_flash_attention_tile_kernel_mma_score<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_pv_mma_launch(__nv_bfloat16 *q_slice,
                                                 __nv_bfloat16 *k_slice,
                                                 __nv_bfloat16 *v_slice,
                                                 __nv_bfloat16 *out_slice,
                                                 int seq_len,
                                                 int hidden_dim,
                                                 int num_heads,
                                                 int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 || num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_PV_MMA_THREADS);
    grid = dim3((seq_len + ENCODER_FA_Q_TILE - 1) / ENCODER_FA_Q_TILE, num_heads);
    encoder_flash_attention_tile_kernel_pv_mma<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_pv_mma_2pass_launch(__nv_bfloat16 *q_slice,
                                                       __nv_bfloat16 *k_slice,
                                                       __nv_bfloat16 *v_slice,
                                                       __nv_bfloat16 *out_slice,
                                                       int seq_len,
                                                       int hidden_dim,
                                                       int num_heads,
                                                       int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 || num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_THREADS);
    grid = dim3((seq_len + ENCODER_FA_Q_TILE - 1) / ENCODER_FA_Q_TILE, num_heads);
    encoder_flash_attention_tile_kernel_pv_mma_2pass<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_pv_mma_q32_launch(__nv_bfloat16 *q_slice,
                                                     __nv_bfloat16 *k_slice,
                                                     __nv_bfloat16 *v_slice,
                                                     __nv_bfloat16 *out_slice,
                                                     int seq_len,
                                                     int hidden_dim,
                                                     int num_heads,
                                                     int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 || num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_Q32_THREADS);
    grid = dim3((seq_len + ENCODER_FA_Q32_TILE - 1) / ENCODER_FA_Q32_TILE, num_heads);
    encoder_flash_attention_tile_kernel_pv_mma_q32<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_pv_mma_q32_k32_launch(__nv_bfloat16 *q_slice,
                                                          __nv_bfloat16 *k_slice,
                                                          __nv_bfloat16 *v_slice,
                                                          __nv_bfloat16 *out_slice,
                                                         int seq_len,
                                                         int hidden_dim,
                                                         int q_stride,
                                                         int k_stride,
                                                         int v_stride,
                                                         int num_heads,
                                                         int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 ||
        q_stride < hidden_dim || k_stride < hidden_dim || v_stride < hidden_dim ||
        num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_Q32_THREADS);
    grid = dim3((seq_len + ENCODER_FA_Q32_TILE - 1) / ENCODER_FA_Q32_TILE, num_heads);
    encoder_flash_attention_tile_kernel_pv_mma_q32_k32<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim,
        q_stride, k_stride, v_stride, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_fa2_launch(__nv_bfloat16 *q_slice,
                                              __nv_bfloat16 *k_slice,
                                              __nv_bfloat16 *v_slice,
                                              __nv_bfloat16 *out_slice,
                                              int seq_len,
                                              int hidden_dim,
                                              int q_stride,
                                              int k_stride,
                                              int v_stride,
                                              int num_heads,
                                              int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 ||
        q_stride < hidden_dim || k_stride < hidden_dim || v_stride < hidden_dim ||
        num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_FA2_THREADS);
    grid = dim3((seq_len + ENCODER_FA_FA2_Q_TILE - 1) / ENCODER_FA_FA2_Q_TILE, num_heads);
    encoder_flash_attention_tile_kernel_fa2<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim,
        q_stride, k_stride, v_stride, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_pv_mma_q32_k16_reg_launch(__nv_bfloat16 *q_slice,
                                                              __nv_bfloat16 *k_slice,
                                                              __nv_bfloat16 *v_slice,
                                                             __nv_bfloat16 *out_slice,
                                                             int seq_len,
                                                             int hidden_dim,
                                                             int num_heads,
                                                             int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 || num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_Q32_THREADS);
    grid = dim3((seq_len + ENCODER_FA_Q32_TILE - 1) / ENCODER_FA_Q32_TILE, num_heads);
    encoder_flash_attention_tile_kernel_pv_mma_q32_k16_reg<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_pv_mma_q32_tma_launch(__nv_bfloat16 *q_slice,
                                                         __nv_bfloat16 *k_slice,
                                                         __nv_bfloat16 *v_slice,
                                                         __nv_bfloat16 *out_slice,
                                                         int seq_len,
                                                         int hidden_dim,
                                                         int num_heads,
                                                         int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 || num_heads <= 0) {
        return 0;
    }
    if (!encoder_tma_prepare_maps(k_slice, v_slice, seq_len, hidden_dim)) {
        return 0;
    }

    block = dim3(ENCODER_FA_Q32_TMA_THREADS);
    grid = dim3((seq_len + ENCODER_FA_Q32_TILE - 1) / ENCODER_FA_Q32_TILE, num_heads);
    encoder_flash_attention_tile_kernel_pv_mma_q32_tma<<<grid, block>>>(
        q_slice, d_encoder_tma_k_map, d_encoder_tma_v_map, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_ws_tma_launch(__nv_bfloat16 *q_slice,
                                                 __nv_bfloat16 *k_slice,
                                                 __nv_bfloat16 *v_slice,
                                                 __nv_bfloat16 *out_slice,
                                                 int seq_len,
                                                 int hidden_dim,
                                                 int num_heads,
                                                 int head_dim) {
    dim3 block;
    dim3 grid;

    if (q_slice == NULL || k_slice == NULL || v_slice == NULL || out_slice == NULL) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || seq_len <= 0 || hidden_dim <= 0 || num_heads <= 0) {
        return 0;
    }

    block = dim3(ENCODER_FA_WS_THREADS);
    grid = dim3((seq_len + ENCODER_FA_WS_ROWS - 1) / ENCODER_FA_WS_ROWS, num_heads);
    encoder_flash_attention_tile_kernel_ws_tma<<<grid, block>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static int encoder_attention_flash_pipeline_launch(__nv_bfloat16 *q_slice,
                                                   __nv_bfloat16 *k_slice,
                                                   __nv_bfloat16 *v_slice,
                                                   __nv_bfloat16 *out_slice,
                                                   int seq_len,
                                                   int hidden_dim,
                                                   int num_heads) {
    size_t dyn_smem_bytes;
    dim3 block;
    dim3 grid;

    if (!encoder_fa_configure_pipeline_kernel()) {
        return 0;
    }

    dyn_smem_bytes = encoder_fa_pipeline_dynamic_smem_bytes();
    block = dim3(ENCODER_FA_PIPE_THREADS);
    grid = dim3((seq_len + ENCODER_FA_PIPE_Q_TILE - 1) / ENCODER_FA_PIPE_Q_TILE, num_heads);
    encoder_flash_attention_tile_kernel_pipelined<<<grid, block, dyn_smem_bytes>>>(
        q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static void encoder_attention_cublas(cublasHandle_t handle,
                                     __nv_bfloat16 *q_slice,
                                     __nv_bfloat16 *k_slice,
                                     __nv_bfloat16 *v_slice,
                                     __nv_bfloat16 *out_slice,
                                     int seq_len,
                                     int hidden_dim,
                                     int num_heads,
                                     int head_dim) {
    float alpha_f = 1.0f / sqrtf((float)head_dim);
    float beta_f = 0.0f;
    float one_f = 1.0f;

    cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        seq_len, seq_len, head_dim,
        &alpha_f,
        k_slice, CUDA_R_16BF, hidden_dim, head_dim,
        q_slice, CUDA_R_16BF, hidden_dim, head_dim,
        &beta_f,
        d_qk_buf, CUDA_R_16BF, seq_len, seq_len * seq_len,
        num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
    );

    softmax_inplace(d_qk_buf, num_heads * seq_len, seq_len);

    cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        head_dim, seq_len, seq_len,
        &one_f,
        v_slice, CUDA_R_16BF, hidden_dim, head_dim,
        d_qk_buf, CUDA_R_16BF, seq_len, seq_len * seq_len,
        &beta_f,
        out_slice, CUDA_R_16BF, hidden_dim, head_dim,
        num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
    );
}

static void encoder_attention_qk_cublas(cublasHandle_t handle,
                                        __nv_bfloat16 *q_slice,
                                        __nv_bfloat16 *k_slice,
                                        float *qk_out,
                                        int seq_len,
                                        int hidden_dim,
                                        int num_heads,
                                        int head_dim) {
    float alpha_f = 1.0f / sqrtf((float)head_dim);
    float beta_f = 0.0f;

    cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        seq_len, seq_len, head_dim,
        &alpha_f,
        k_slice, CUDA_R_16BF, hidden_dim, head_dim,
        q_slice, CUDA_R_16BF, hidden_dim, head_dim,
        &beta_f,
        qk_out, CUDA_R_32F, seq_len, seq_len * seq_len,
        num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
    );
}

static int encoder_attention_qk_mma_launch(const __nv_bfloat16 *q_slice,
                                           const __nv_bfloat16 *k_slice,
                                           float *qk_out,
                                           int seq_len,
                                           int hidden_dim,
                                           int num_heads,
                                           int head_dim) {
    dim3 grid;
    dim3 block;
    size_t dyn_smem_bytes;

    if (q_slice == NULL || k_slice == NULL || qk_out == NULL) {
        return 0;
    }
    if (head_dim != ENCODER_FA_HEAD_DIM || num_heads <= 0 || hidden_dim <= 0 || seq_len <= 0) {
        return 0;
    }
    if (!encoder_qk_mma_supported()) {
        return 0;
    }

    dyn_smem_bytes = encoder_qk_mma_required_smem_bytes();
    block = dim3(ENCODER_QK_MMA_THREADS);
    grid = dim3((seq_len + ENCODER_QK_MMA_TILE - 1) / ENCODER_QK_MMA_TILE,
                num_heads,
                1);
    encoder_qk_mma_tile_kernel<<<grid, block, dyn_smem_bytes>>>(
        q_slice, k_slice, qk_out, seq_len, hidden_dim, num_heads);
    CUDA_CHECK(cudaGetLastError());
    return 1;
}

static float encoder_bf16_bits_to_float(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__global__ void encoder_rope_strided_kernel(__nv_bfloat16 *q,
                                            __nv_bfloat16 *k,
                                            int seq_len,
                                            int num_heads,
                                            int head_dim,
                                            int q_stride,
                                            int k_stride,
                                            float partial_factor) {
    int head_idx = blockIdx.x;
    int seq_idx = blockIdx.y;
    int dim_idx = threadIdx.x;

    if (head_idx >= num_heads || seq_idx >= seq_len || dim_idx >= head_dim) {
        return;
    }

    int rot_dim = (int)(head_dim * partial_factor);
    int half = rot_dim / 2;
    if (dim_idx >= half) {
        return;
    }

    float inv_freq = 1.0f / powf(10000.0f, (2.0f * dim_idx) / (float)rot_dim);
    float theta = seq_idx * inv_freq;
    float cos_v = cosf(theta);
    float sin_v = sinf(theta);

    if (q != NULL) {
        __nv_bfloat16 *q_head = q + (size_t)seq_idx * q_stride + head_idx * head_dim;
        float q0 = __bfloat162float(q_head[dim_idx]);
        float q1 = __bfloat162float(q_head[dim_idx + half]);
        q_head[dim_idx] = __float2bfloat16(q0 * cos_v - q1 * sin_v);
        q_head[dim_idx + half] = __float2bfloat16(q1 * cos_v + q0 * sin_v);
    }

    if (k != NULL) {
        __nv_bfloat16 *k_head = k + (size_t)seq_idx * k_stride + head_idx * head_dim;
        float k0 = __bfloat162float(k_head[dim_idx]);
        float k1 = __bfloat162float(k_head[dim_idx + half]);
        k_head[dim_idx] = __float2bfloat16(k0 * cos_v - k1 * sin_v);
        k_head[dim_idx + half] = __float2bfloat16(k1 * cos_v + k0 * sin_v);
    }
}

static void encoder_rope_maybe_strided(__nv_bfloat16 *q,
                                       __nv_bfloat16 *k,
                                       int seq_len,
                                       int hidden_dim,
                                       int num_heads,
                                       int head_dim,
                                       int q_stride,
                                       int k_stride) {
    if (q_stride == hidden_dim && k_stride == hidden_dim) {
        rope_encoder(q, k, seq_len, num_heads, head_dim, 0.5f);
        return;
    }

    dim3 block(head_dim);
    dim3 grid(num_heads, seq_len);
    encoder_rope_strided_kernel<<<grid, block>>>(q, k, seq_len, num_heads, head_dim,
                                                 q_stride, k_stride, 0.5f);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void encoder_fill_row_positions_kernel(const int *seq_lens,
                                                  const int *seq_offsets,
                                                  int *row_pos,
                                                  int num_seqs) {
    int seq_idx = blockIdx.x;
    int lane_idx = threadIdx.x;
    if (seq_idx >= num_seqs) {
        return;
    }

    int seq_len = seq_lens[seq_idx];
    int seq_offset = seq_offsets[seq_idx];
    for (int i = lane_idx; i < seq_len; i += blockDim.x) {
        row_pos[seq_offset + i] = i;
    }
}

static void encoder_prepare_row_positions(const int *seq_lens,
                                          const int *seq_offsets,
                                          int total_rows,
                                          int num_seqs) {
    if (num_seqs <= 0 || total_rows <= 0) {
        return;
    }

    CUDA_CHECK(cudaMemcpy(d_encoder_seq_lens, seq_lens,
                          (size_t)num_seqs * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_encoder_seq_offsets, seq_offsets,
                          (size_t)num_seqs * sizeof(int), cudaMemcpyHostToDevice));
    encoder_fill_row_positions_kernel<<<num_seqs, 256>>>(d_encoder_seq_lens,
                                                         d_encoder_seq_offsets,
                                                         d_encoder_row_pos,
                                                         num_seqs);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void encoder_rope_batched_strided_kernel(__nv_bfloat16 *q,
                                                    __nv_bfloat16 *k,
                                                    const int *row_pos,
                                                    int total_rows,
                                                    int num_heads,
                                                    int head_dim,
                                                    int q_stride,
                                                    int k_stride,
                                                    float partial_factor) {
    int head_idx = blockIdx.x;
    int row_idx = blockIdx.y;
    int dim_idx = threadIdx.x;

    if (head_idx >= num_heads || row_idx >= total_rows || dim_idx >= head_dim) {
        return;
    }

    int rot_dim = (int)(head_dim * partial_factor);
    int half = rot_dim / 2;
    if (dim_idx >= half) {
        return;
    }

    float inv_freq = (dim_idx & 1) ?
        k_encoder_rope_inv_freq_odd[dim_idx >> 1] :
        k_encoder_rope_inv_freq_even[dim_idx >> 1];
    float theta = row_pos[row_idx] * inv_freq;
    float cos_v = cosf(theta);
    float sin_v = sinf(theta);

    if (q != NULL) {
        __nv_bfloat16 *q_head = q + (size_t)row_idx * q_stride + head_idx * head_dim;
        float q0 = __bfloat162float(q_head[dim_idx]);
        float q1 = __bfloat162float(q_head[dim_idx + half]);
        q_head[dim_idx] = __float2bfloat16(q0 * cos_v - q1 * sin_v);
        q_head[dim_idx + half] = __float2bfloat16(q1 * cos_v + q0 * sin_v);
    }

    if (k != NULL) {
        __nv_bfloat16 *k_head = k + (size_t)row_idx * k_stride + head_idx * head_dim;
        float k0 = __bfloat162float(k_head[dim_idx]);
        float k1 = __bfloat162float(k_head[dim_idx + half]);
        k_head[dim_idx] = __float2bfloat16(k0 * cos_v - k1 * sin_v);
        k_head[dim_idx + half] = __float2bfloat16(k1 * cos_v + k0 * sin_v);
    }
}

static void encoder_rope_batched_strided(__nv_bfloat16 *q,
                                         __nv_bfloat16 *k,
                                         int total_rows,
                                         int num_heads,
                                         int head_dim,
                                         int q_stride,
                                         int k_stride) {
    if (total_rows <= 0) {
        return;
    }

    dim3 block(head_dim);
    dim3 grid(num_heads, total_rows);
    encoder_rope_batched_strided_kernel<<<grid, block>>>(q, k, d_encoder_row_pos,
                                                         total_rows, num_heads, head_dim,
                                                         q_stride, k_stride, 0.5f);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void encoder_copy_strided_hidden_kernel(const __nv_bfloat16 *src,
                                                   __nv_bfloat16 *dst,
                                                   int rows,
                                                   int hidden_dim,
                                                   int src_stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * hidden_dim;
    if (idx >= total) {
        return;
    }

    int row = idx / hidden_dim;
    int col = idx - row * hidden_dim;
    dst[idx] = src[(size_t)row * src_stride + col];
}

static void encoder_copy_strided_hidden(const __nv_bfloat16 *src,
                                        __nv_bfloat16 *dst,
                                        int rows,
                                        int hidden_dim,
                                        int src_stride) {
    int total = rows * hidden_dim;
    int block = 256;
    int grid = (total + block - 1) / block;

    encoder_copy_strided_hidden_kernel<<<grid, block>>>(src, dst, rows, hidden_dim, src_stride);
    CUDA_CHECK(cudaGetLastError());
}

static int encoder_qkv_fused_prepare_layer(const WeightStore *ws,
                                           int layer,
                                           int hidden_dim) {
    char name_buf[256];
    size_t weight_bytes;
    size_t bias_bytes;
    __nv_bfloat16 *fused_w = NULL;
    __nv_bfloat16 *fused_b = NULL;

    if (layer < 0 || layer >= ENCODER_MAX_LAYERS || hidden_dim <= 0) {
        return 0;
    }
    if (d_encoder_qkv_fused_w[layer] != NULL && d_encoder_qkv_fused_b[layer] != NULL) {
        return 1;
    }

    snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.weight", layer);
    const Tensor *qw = ws_get_const(ws, name_buf);
    snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.bias", layer);
    const Tensor *qb = ws_get_const(ws, name_buf);
    snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.k_proj.weight", layer);
    const Tensor *kw = ws_get_const(ws, name_buf);
    snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.weight", layer);
    const Tensor *vw = ws_get_const(ws, name_buf);
    snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.bias", layer);
    const Tensor *vb = ws_get_const(ws, name_buf);

    if (qw == NULL || kw == NULL || vw == NULL) {
        return 0;
    }

    weight_bytes = (size_t)hidden_dim * (size_t)hidden_dim * sizeof(__nv_bfloat16);
    bias_bytes = (size_t)hidden_dim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&fused_w, 3 * weight_bytes));
    CUDA_CHECK(cudaMalloc(&fused_b, 3 * bias_bytes));

    CUDA_CHECK(cudaMemcpy(fused_w, qw->data, weight_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(fused_w + (size_t)hidden_dim * hidden_dim,
                          kw->data, weight_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(fused_w + (size_t)2 * hidden_dim * hidden_dim,
                          vw->data, weight_bytes, cudaMemcpyDeviceToDevice));

    if (qb != NULL) {
        CUDA_CHECK(cudaMemcpy(fused_b, qb->data, bias_bytes, cudaMemcpyDeviceToDevice));
    } else {
        CUDA_CHECK(cudaMemset(fused_b, 0, bias_bytes));
    }
    CUDA_CHECK(cudaMemset(fused_b + hidden_dim, 0, bias_bytes));
    if (vb != NULL) {
        CUDA_CHECK(cudaMemcpy(fused_b + 2 * hidden_dim, vb->data, bias_bytes, cudaMemcpyDeviceToDevice));
    } else {
        CUDA_CHECK(cudaMemset(fused_b + 2 * hidden_dim, 0, bias_bytes));
    }

    d_encoder_qkv_fused_w[layer] = fused_w;
    d_encoder_qkv_fused_b[layer] = fused_b;
    return 1;
}

static void encoder_attention_compare_once(cublasHandle_t handle,
                                           __nv_bfloat16 *q_slice,
                                           __nv_bfloat16 *k_slice,
                                           __nv_bfloat16 *v_slice,
                                           __nv_bfloat16 *fa_out_slice,
                                           int seq_len,
                                           int hidden_dim,
                                           int q_stride,
                                           int k_stride,
                                           int v_stride,
                                           int num_heads,
                                           int head_dim,
                                           int inputs_are_rope_applied) {
    size_t elems = (size_t)seq_len * (size_t)hidden_dim;
    size_t bytes = elems * sizeof(__nv_bfloat16);
    __nv_bfloat16 *ref_out_slice = NULL;
    __nv_bfloat16 *q_ref_slice = NULL;
    __nv_bfloat16 *k_ref_slice = NULL;
    __nv_bfloat16 *v_ref_slice = NULL;
    __nv_bfloat16 *q_ref_input = q_slice;
    __nv_bfloat16 *k_ref_input = k_slice;
    __nv_bfloat16 *v_ref_input = v_slice;
    uint16_t *host_fa = NULL;
    uint16_t *host_ref = NULL;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    size_t max_idx = 0;
    float max_fa = 0.0f;
    float max_ref = 0.0f;

    if (elems == 0) {
        return;
    }

    encoder_attention_note_compare();

    if (q_stride != hidden_dim || k_stride != hidden_dim || v_stride != hidden_dim) {
        CUDA_CHECK(cudaMalloc(&q_ref_slice, bytes));
        CUDA_CHECK(cudaMalloc(&k_ref_slice, bytes));
        CUDA_CHECK(cudaMalloc(&v_ref_slice, bytes));
        encoder_copy_strided_hidden(q_slice, q_ref_slice, seq_len, hidden_dim, q_stride);
        encoder_copy_strided_hidden(k_slice, k_ref_slice, seq_len, hidden_dim, k_stride);
        encoder_copy_strided_hidden(v_slice, v_ref_slice, seq_len, hidden_dim, v_stride);
        q_ref_input = q_ref_slice;
        k_ref_input = k_ref_slice;
        v_ref_input = v_ref_slice;
    } else if (!inputs_are_rope_applied) {
        CUDA_CHECK(cudaMalloc(&q_ref_slice, bytes));
        CUDA_CHECK(cudaMalloc(&k_ref_slice, bytes));
        CUDA_CHECK(cudaMemcpy(q_ref_slice, q_slice, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(k_ref_slice, k_slice, bytes, cudaMemcpyDeviceToDevice));
        q_ref_input = q_ref_slice;
        k_ref_input = k_ref_slice;
    }

    if (!inputs_are_rope_applied) {
        rope_encoder(q_ref_input, k_ref_input, seq_len, num_heads, head_dim, 0.5f);
    }

    CUDA_CHECK(cudaMalloc(&ref_out_slice, bytes));
    encoder_attention_cublas(handle, q_ref_input, k_ref_input, v_ref_input, ref_out_slice,
                             seq_len, hidden_dim, num_heads, head_dim);
    CUDA_CHECK(cudaDeviceSynchronize());

    host_fa = (uint16_t *)malloc(bytes);
    host_ref = (uint16_t *)malloc(bytes);
    if (host_fa == NULL || host_ref == NULL) {
        fprintf(stderr, "ENCODER_FA_COMPARE alloc failed bytes=%zu\n", bytes);
        goto cleanup;
    }

    CUDA_CHECK(cudaMemcpy(host_fa, fa_out_slice, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_ref, ref_out_slice, bytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < elems; i++) {
        float fa = encoder_bf16_bits_to_float(host_fa[i]);
        float ref = encoder_bf16_bits_to_float(host_ref[i]);
        double d = fabs((double)fa - (double)ref);
        mean_abs += d;
        if (d > max_abs) {
            max_abs = d;
            max_idx = i;
            max_fa = fa;
            max_ref = ref;
        }
    }
    mean_abs /= (double)elems;

    fprintf(stderr,
            "ENCODER_FA_COMPARE seq_len=%d hidden=%d heads=%d head_dim=%d "
            "max_abs=%.6f mean_abs=%.6f idx=%zu fa=%.6f ref=%.6f\n",
            seq_len, hidden_dim, num_heads, head_dim,
            max_abs, mean_abs, max_idx, (double)max_fa, (double)max_ref);

cleanup:
    free(host_fa);
    free(host_ref);
    if (q_ref_slice != NULL) {
        cudaFree(q_ref_slice);
    }
    if (k_ref_slice != NULL) {
        cudaFree(k_ref_slice);
    }
    if (v_ref_slice != NULL) {
        cudaFree(v_ref_slice);
    }
    if (ref_out_slice != NULL) {
        cudaFree(ref_out_slice);
    }
}

static void encoder_attention_slice_batched(cublasHandle_t handle,
                                             __nv_bfloat16 *q_base,
                                             __nv_bfloat16 *k_base,
                                             __nv_bfloat16 *v_base,
                                             __nv_bfloat16 *out_base,
                                             const int *seq_lens,
                                             const int *seq_offsets,
                                             int num_seqs,
                                             int max_seq_len,
                                             int hidden_dim,
                                             int q_stride,
                                             int k_stride,
                                             int v_stride,
                                             int num_heads,
                                             int head_dim,
                                             int inputs_rope_applied) {
    if (num_seqs <= 0 || max_seq_len <= 0) return;
    if (!encoder_qk_mma_supported()) return;

    if (!inputs_rope_applied) {
        encoder_rope_batched_strided(q_base, k_base,
                                     max_seq_len * num_seqs,
                                     num_heads, head_dim, q_stride, k_stride);
    }

    dim3 block(ENCODER_FA_Q32_THREADS);
    dim3 grid((max_seq_len + ENCODER_FA_Q32_TILE - 1) / ENCODER_FA_Q32_TILE,
              num_heads,
              num_seqs);
    encoder_flash_attention_tile_kernel_pv_mma_q32_k32_batched<<<grid, block>>>(
        q_base, k_base, v_base, out_base,
        seq_lens, seq_offsets, num_seqs, hidden_dim,
        q_stride, k_stride, v_stride, num_heads);
    CUDA_CHECK(cudaGetLastError());
}

static void encoder_attention_slice(cublasHandle_t handle,
                                    __nv_bfloat16 *q_slice,
                                    __nv_bfloat16 *k_slice,
                                    __nv_bfloat16 *v_slice,
                                    __nv_bfloat16 *out_slice,
                                    int seq_len,
                                    int hidden_dim,
                                    int q_stride,
                                    int k_stride,
                                    int v_stride,
                                    int num_heads,
                                    int head_dim,
                                    int inputs_rope_applied) {
    int can_pipeline;
    int can_simple;
    int used_fa = 0;
    int used_pipeline = 0;
    int want_ws_tma = 0;
    int want_mma_score = 0;
    int want_pv_mma = 0;
    int want_pv_mma_2pass = 0;
    int want_pv_mma_q32 = 0;
    int want_pv_mma_q32_k16_reg = 0;
    int want_pv_mma_q32_k32 = 0;
    int want_pv_mma_q32_tma = 0;
    int want_fa2 = 0;
    int want_vllm = 0;
    int strided_inputs;

    if (seq_len <= 0) {
        return;
    }

    can_pipeline = encoder_fa_pipeline_can_implement(seq_len, hidden_dim, num_heads, head_dim);
    can_simple = encoder_fa_simple_can_implement(seq_len, hidden_dim, num_heads, head_dim);
    strided_inputs = (q_stride != hidden_dim || k_stride != hidden_dim || v_stride != hidden_dim);
    want_fa2 = can_pipeline && encoder_fa_fa2_enabled();
    want_vllm = encoder_fa_vllm_enabled() && flash_fwd_vllm_available();
    want_pv_mma_q32_tma = can_pipeline && encoder_fa_pv_mma_q32_tma_enabled();
    want_pv_mma_q32_k32 = can_pipeline && encoder_fa_pv_mma_q32_k32_enabled();
    want_pv_mma_q32_k16_reg = can_pipeline && encoder_fa_pv_mma_q32_k16_reg_enabled();
    want_pv_mma_q32 = can_pipeline && encoder_fa_pv_mma_q32_enabled();
    want_pv_mma_2pass = can_pipeline && encoder_fa_pv_mma_2pass_enabled();
    want_pv_mma = can_pipeline && encoder_fa_pv_mma_enabled();
    want_ws_tma = can_pipeline && encoder_fa_ws_tma_enabled();
    want_mma_score = can_pipeline && encoder_fa_mma_score_enabled();
    if (strided_inputs) {
        can_simple = 0;
        want_pv_mma_q32_tma = 0;
        want_pv_mma_q32_k16_reg = 0;
        want_pv_mma_q32 = 0;
        want_pv_mma_2pass = 0;
        want_pv_mma = 0;
        want_ws_tma = 0;
        want_mma_score = 0;
    }

    if (!used_fa && want_vllm) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = flash_fwd_vllm_launch(
            (void *)q_slice, (void *)k_slice, (void *)v_slice,
            (void *)out_slice, seq_len, hidden_dim,
            q_stride, k_stride, v_stride, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_fa2) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_fa2_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim,
            q_stride, k_stride, v_stride, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_pv_mma_q32_tma) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_pv_mma_q32_tma_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_pv_mma_q32_k32) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_pv_mma_q32_k32_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim,
            q_stride, k_stride, v_stride, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_pv_mma_q32_k16_reg) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_pv_mma_q32_k16_reg_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_pv_mma_q32) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_pv_mma_q32_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_pv_mma_2pass) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_pv_mma_2pass_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_pv_mma) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_pv_mma_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_ws_tma) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_ws_tma_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && want_mma_score) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_mma_score_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads, head_dim);
        used_fa = used_pipeline;
    }

    if (!used_fa && can_pipeline && encoder_fa_configure_pipeline_kernel()) {
        if (!inputs_rope_applied) {
            encoder_rope_maybe_strided(q_slice, k_slice, seq_len, hidden_dim, num_heads,
                                       head_dim, q_stride, k_stride);
        }
        used_pipeline = encoder_attention_flash_pipeline_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
        used_fa = used_pipeline;
    }

    if (!used_fa && can_simple) {
        encoder_attention_flash_simple_launch(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
        used_fa = 1;
        used_pipeline = 0;
    }

    if (used_fa) {
        int compare_once = encoder_fa_compare_once_pending();
        encoder_attention_note_fa(seq_len, num_heads, used_pipeline);
        if (compare_once) {
            encoder_attention_compare_once(handle, q_slice, k_slice, v_slice, out_slice,
                                           seq_len, hidden_dim, q_stride, k_stride, v_stride,
                                           num_heads, head_dim,
                                           inputs_rope_applied || used_pipeline);
        }
        return;
    }

    CHECK(q_stride == hidden_dim && k_stride == hidden_dim && v_stride == hidden_dim,
          "Strided encoder attention requires Q32_K32 FA path");
    if (!inputs_rope_applied) {
        rope_encoder(q_slice, k_slice, seq_len, num_heads, head_dim, 0.5f);
    }
    encoder_attention_note_cublas(seq_len, num_heads);
    encoder_attention_cublas(handle, q_slice, k_slice, v_slice, out_slice,
                             seq_len, hidden_dim, num_heads, head_dim);
}

static void encoder_forward_internal(
    cublasHandle_t handle,
    const WeightStore *ws,
    __nv_bfloat16 *hidden,
    int total_rows,
    int num_seqs,
    const int *seq_lens,
    const int *seq_offsets,
    int max_seq_len,
    const ModelConfig *cfg
) {
    int hidden_dim = cfg->enc_hidden;
    int num_layers = cfg->enc_layers;
    int num_heads = cfg->enc_heads;
    int head_dim = cfg->enc_head_dim;
    int ffn_dim = cfg->enc_ffn;
    char name_buf[256];
    __nv_bfloat16 *layer_out = hidden;

    allocate_encoder_buffers(total_rows, max_seq_len);
    encoder_prepare_row_positions(seq_lens, seq_offsets, total_rows, num_seqs);

    for (int layer = 0; layer < num_layers; layer++) {
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.input_layernorm.weight", layer);
        const Tensor *ln_w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.input_layernorm.bias", layer);
        const Tensor *ln_b = ws_get_const(ws, name_buf);
        CHECK(ln_w != NULL, "Weight not found: input_layernorm.weight layer %d", layer);
        layernorm(d_attn_out, layer_out,
                  (__nv_bfloat16 *)ln_w->data,
                  ln_b ? (__nv_bfloat16 *)ln_b->data : NULL,
                  1e-5, total_rows, hidden_dim);

        int use_qkv_fused = encoder_qkv_fused_enabled() &&
                            encoder_fa_pv_mma_q32_k32_enabled() &&
                            d_qkv_buf != NULL &&
                            encoder_qkv_fused_prepare_layer(ws, layer, hidden_dim);
        if (use_qkv_fused) {
            bf16_linear(handle, d_qkv_buf, d_attn_out, d_encoder_qkv_fused_w[layer],
                        d_encoder_qkv_fused_b[layer], total_rows, 3 * hidden_dim, hidden_dim);
            encoder_rope_batched_strided(d_qkv_buf, d_qkv_buf + hidden_dim,
                                         total_rows, num_heads, head_dim,
                                         3 * hidden_dim, 3 * hidden_dim);
        } else {
            snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.weight", layer);
            const Tensor *qw = ws_get_const(ws, name_buf);
            snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.bias", layer);
            const Tensor *qb = ws_get_const(ws, name_buf);
            bf16_linear(handle, d_q_buf, d_attn_out, (__nv_bfloat16 *)qw->data,
                        qb ? (__nv_bfloat16 *)qb->data : NULL, total_rows, hidden_dim, hidden_dim);

            snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.k_proj.weight", layer);
            const Tensor *kw = ws_get_const(ws, name_buf);
            bf16_linear(handle, d_k_buf, d_attn_out, (__nv_bfloat16 *)kw->data,
                        NULL, total_rows, hidden_dim, hidden_dim);

            snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.weight", layer);
            const Tensor *vw = ws_get_const(ws, name_buf);
            snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.bias", layer);
            const Tensor *vb = ws_get_const(ws, name_buf);
            bf16_linear(handle, d_v_buf, d_attn_out, (__nv_bfloat16 *)vw->data,
                        vb ? (__nv_bfloat16 *)vb->data : NULL, total_rows, hidden_dim, hidden_dim);
        }

        int use_batched_fa = encoder_fa_mma_batched_enabled() &&
                             encoder_fa_pv_mma_q32_k32_enabled() &&
                             num_seqs > 1;
        if (use_batched_fa) {
            __nv_bfloat16 *q_base = use_qkv_fused ? d_qkv_buf : d_q_buf;
            __nv_bfloat16 *k_base = use_qkv_fused ? d_qkv_buf + hidden_dim : d_k_buf;
            __nv_bfloat16 *v_base = use_qkv_fused ? d_qkv_buf + 2 * hidden_dim : d_v_buf;
            int qkv_stride = use_qkv_fused ? 3 * hidden_dim : hidden_dim;
            encoder_attention_slice_batched(handle, q_base, k_base, v_base, d_attn_out,
                                            d_encoder_seq_lens, d_encoder_seq_offsets,
                                            num_seqs, max_seq_len, hidden_dim,
                                            qkv_stride, qkv_stride, qkv_stride,
                                            num_heads, head_dim, use_qkv_fused);
        } else {
            for (int seq_idx = 0; seq_idx < num_seqs; seq_idx++) {
                int seq_len = seq_lens[seq_idx];
                int seq_offset = seq_offsets[seq_idx];
                __nv_bfloat16 *q_slice = use_qkv_fused ?
                    d_qkv_buf + (size_t)seq_offset * (size_t)(3 * hidden_dim) :
                    d_q_buf + (size_t)seq_offset * hidden_dim;
                __nv_bfloat16 *k_slice = use_qkv_fused ?
                    q_slice + hidden_dim :
                    d_k_buf + (size_t)seq_offset * hidden_dim;
                __nv_bfloat16 *v_slice = use_qkv_fused ?
                    q_slice + (size_t)2 * hidden_dim :
                    d_v_buf + (size_t)seq_offset * hidden_dim;
                __nv_bfloat16 *out_slice = d_attn_out + (size_t) seq_offset * hidden_dim;
                int qkv_stride = use_qkv_fused ? 3 * hidden_dim : hidden_dim;

                encoder_attention_slice(handle, q_slice, k_slice, v_slice, out_slice,
                                        seq_len, hidden_dim,
                                        qkv_stride, qkv_stride, qkv_stride,
                                        num_heads, head_dim, use_qkv_fused);
            }
        }

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.o_proj.weight", layer);
        const Tensor *ow = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.o_proj.bias", layer);
        const Tensor *ob = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_q_buf, d_attn_out, (__nv_bfloat16 *)ow->data,
                    NULL, total_rows, hidden_dim, hidden_dim);

        residual_add_bias(layer_out, d_q_buf, layer_out,
                          ob ? (__nv_bfloat16 *)ob->data : NULL,
                          total_rows, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.post_attention_layernorm.weight", layer);
        const Tensor *pln_w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.post_attention_layernorm.bias", layer);
        const Tensor *pln_b = ws_get_const(ws, name_buf);
        layernorm(d_attn_out, layer_out,
                  (__nv_bfloat16 *)pln_w->data,
                  pln_b ? (__nv_bfloat16 *)pln_b->data : NULL,
                  1e-5, total_rows, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc1.weight", layer);
        const Tensor *fc1w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc1.bias", layer);
        const Tensor *fc1b = ws_get_const(ws, name_buf);
        bf16_linear_gelu(handle, d_hidden_buf, d_attn_out, (__nv_bfloat16 *)fc1w->data,
                         fc1b ? (__nv_bfloat16 *)fc1b->data : NULL, total_rows, ffn_dim, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc2.weight", layer);
        const Tensor *fc2w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc2.bias", layer);
        const Tensor *fc2b = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_q_buf, d_hidden_buf, (__nv_bfloat16 *)fc2w->data,
                    NULL, total_rows, hidden_dim, ffn_dim);

        residual_add_bias(layer_out, d_q_buf, layer_out,
                          fc2b ? (__nv_bfloat16 *)fc2b->data : NULL,
                          total_rows, hidden_dim);
    }

    {
        const Tensor *norm_w = ws_get_const(ws, "audio_tower.norm.weight");
        const Tensor *norm_b = ws_get_const(ws, "audio_tower.norm.bias");
        layernorm(hidden, hidden,
                  (__nv_bfloat16 *)norm_w->data,
                  norm_b ? (__nv_bfloat16 *)norm_b->data : NULL,
                  1e-5, total_rows, hidden_dim);
    }
}

extern "C" void encoder_scratch_profile_reset(void) {
    memset(&encoder_scratch_stats, 0, sizeof(encoder_scratch_stats));
}

extern "C" void encoder_scratch_profile_get(ScratchProfileStats *out_stats) {
    if (out_stats == NULL) {
        return;
    }
    *out_stats = encoder_scratch_stats;
}

extern "C" void encoder_attention_profile_reset(void) {
    memset(&encoder_attention_stats, 0, sizeof(encoder_attention_stats));
}

extern "C" void encoder_attention_profile_get(EncoderAttentionProfileStats *out_stats) {
    if (out_stats == NULL) {
        return;
    }
    *out_stats = encoder_attention_stats;
}

extern "C" void encoder_attention_microbench(void *handle,
                                             int hidden_dim,
                                             int num_heads,
                                             int head_dim,
                                             const int *seq_lens,
                                             int n_seq_lens,
                                             int warmup_iters,
                                             int iters) {
    cublasHandle_t cublas_handle = (cublasHandle_t)handle;
    int max_seq = 0;
    size_t buf_bytes;
    size_t qk_buf_bytes;
    __nv_bfloat16 *q = NULL;
    __nv_bfloat16 *k = NULL;
    __nv_bfloat16 *v = NULL;
    __nv_bfloat16 *out = NULL;
    float *qk_cublas = NULL;
    float *qk_mma = NULL;
    cudaEvent_t start = NULL;
    cudaEvent_t stop = NULL;
    int simple_blocks_per_sm = 0;
    int pipeline_blocks_per_sm = 0;
    int mma_score_blocks_per_sm = 0;
    int ws_tma_blocks_per_sm = 0;
    int pv_mma_blocks_per_sm = 0;
    int pv_mma_2pass_blocks_per_sm = 0;
    int pv_mma_q32_blocks_per_sm = 0;
    int pv_mma_q32_k16_reg_blocks_per_sm = 0;
    int pv_mma_q32_k32_blocks_per_sm = 0;
    int pv_mma_q32_tma_blocks_per_sm = 0;
    int fa2_blocks_per_sm = 0;
    int qk_mma_blocks_per_sm = 0;
    int sm_count = 0;
    int pipeline_ready;
    int mma_score_ready;
    int ws_tma_ready;
    int pv_mma_ready;
    int pv_mma_2pass_ready;
    int pv_mma_q32_ready;
    int pv_mma_q32_k16_reg_ready;
    int pv_mma_q32_k32_ready;
    int pv_mma_q32_tma_ready;
    int fa2_ready;
    int qk_mma_ready;
    size_t simple_smem_bytes;
    size_t pipeline_smem_bytes;
    size_t qk_mma_smem_bytes;

    if (cublas_handle == NULL || seq_lens == NULL || n_seq_lens <= 0) {
        fprintf(stderr, "ENCODER_ATTN_BENCH invalid args\n");
        return;
    }
    if (hidden_dim <= 0 || num_heads <= 0 || head_dim <= 0) {
        fprintf(stderr, "ENCODER_ATTN_BENCH invalid dims hidden=%d heads=%d head_dim=%d\n",
                hidden_dim, num_heads, head_dim);
        return;
    }
    if (iters <= 0) {
        iters = 1;
    }
    if (warmup_iters < 0) {
        warmup_iters = 0;
    }

    for (int i = 0; i < n_seq_lens; i++) {
        if (seq_lens[i] > max_seq) {
            max_seq = seq_lens[i];
        }
    }
    if (max_seq <= 0) {
        fprintf(stderr, "ENCODER_ATTN_BENCH no positive seq_len\n");
        return;
    }

    simple_smem_bytes = encoder_fa_simple_required_smem_bytes();
    pipeline_smem_bytes = encoder_fa_pipeline_required_smem_bytes();
    qk_mma_smem_bytes = encoder_qk_mma_required_smem_bytes();
    pipeline_ready = encoder_fa_configure_pipeline_kernel();
    mma_score_ready = encoder_qk_mma_supported();
    ws_tma_ready = encoder_qk_mma_supported();
    pv_mma_ready = encoder_qk_mma_supported();
    pv_mma_2pass_ready = encoder_qk_mma_supported();
    pv_mma_q32_ready = encoder_qk_mma_supported();
    pv_mma_q32_k16_reg_ready = encoder_qk_mma_supported();
    pv_mma_q32_k32_ready = encoder_qk_mma_supported();
    pv_mma_q32_tma_ready = encoder_qk_mma_supported();
    fa2_ready = encoder_qk_mma_supported();
    qk_mma_ready = encoder_qk_mma_supported();
    buf_bytes = (size_t)max_seq * (size_t)hidden_dim * sizeof(__nv_bfloat16);
    qk_buf_bytes = (size_t)num_heads * (size_t)max_seq * (size_t)max_seq * sizeof(float);

    allocate_encoder_buffers(max_seq, max_seq);

    CUDA_CHECK(cudaMalloc(&q, buf_bytes));
    CUDA_CHECK(cudaMalloc(&k, buf_bytes));
    CUDA_CHECK(cudaMalloc(&v, buf_bytes));
    CUDA_CHECK(cudaMalloc(&out, buf_bytes));
    CUDA_CHECK(cudaMalloc(&qk_cublas, qk_buf_bytes));
    CUDA_CHECK(cudaMalloc(&qk_mma, qk_buf_bytes));
    CUDA_CHECK(cudaMemset(q, 0, buf_bytes));
    CUDA_CHECK(cudaMemset(k, 0, buf_bytes));
    CUDA_CHECK(cudaMemset(v, 0, buf_bytes));
    CUDA_CHECK(cudaMemset(out, 0, buf_bytes));
    CUDA_CHECK(cudaMemset(qk_cublas, 0, qk_buf_bytes));
    CUDA_CHECK(cudaMemset(qk_mma, 0, qk_buf_bytes));

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &simple_blocks_per_sm,
        encoder_flash_attention_tile_kernel_simple,
        ENCODER_FA_THREADS,
        0));
    if (pipeline_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &pipeline_blocks_per_sm,
            encoder_flash_attention_tile_kernel_pipelined,
            ENCODER_FA_PIPE_THREADS,
            pipeline_smem_bytes));
    }
    if (mma_score_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &mma_score_blocks_per_sm,
            encoder_flash_attention_tile_kernel_mma_score,
            ENCODER_FA_THREADS,
            0));
    }
    if (ws_tma_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &ws_tma_blocks_per_sm,
            encoder_flash_attention_tile_kernel_ws_tma,
            ENCODER_FA_WS_THREADS,
            0));
    }
    if (pv_mma_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &pv_mma_blocks_per_sm,
            encoder_flash_attention_tile_kernel_pv_mma,
            ENCODER_FA_PV_MMA_THREADS,
            0));
    }
    if (pv_mma_2pass_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &pv_mma_2pass_blocks_per_sm,
            encoder_flash_attention_tile_kernel_pv_mma_2pass,
            ENCODER_FA_THREADS,
            0));
    }
    if (pv_mma_q32_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &pv_mma_q32_blocks_per_sm,
            encoder_flash_attention_tile_kernel_pv_mma_q32,
            ENCODER_FA_Q32_THREADS,
            0));
    }
    if (pv_mma_q32_k16_reg_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &pv_mma_q32_k16_reg_blocks_per_sm,
            encoder_flash_attention_tile_kernel_pv_mma_q32_k16_reg,
            ENCODER_FA_Q32_THREADS,
            0));
    }
    if (pv_mma_q32_k32_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &pv_mma_q32_k32_blocks_per_sm,
            encoder_flash_attention_tile_kernel_pv_mma_q32_k32,
            ENCODER_FA_Q32_THREADS,
            0));
    }
    if (pv_mma_q32_tma_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &pv_mma_q32_tma_blocks_per_sm,
            encoder_flash_attention_tile_kernel_pv_mma_q32_tma,
            ENCODER_FA_Q32_TMA_THREADS,
            0));
    }
    if (fa2_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &fa2_blocks_per_sm,
            encoder_flash_attention_tile_kernel_fa2,
            ENCODER_FA_FA2_THREADS,
            0));
    }
    if (qk_mma_ready) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &qk_mma_blocks_per_sm,
            encoder_qk_mma_tile_kernel,
            ENCODER_QK_MMA_THREADS,
            qk_mma_smem_bytes));
    }
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));

    fprintf(stderr,
            "ENCODER_ATTN_BENCH config hidden=%d heads=%d head_dim=%d warmup=%d iters=%d "
            "simple_smem=%zu pipeline_smem=%zu pipeline_ready=%d sm_count=%d "
            "qk_mma_smem=%zu qk_mma_ready=%d mma_score_ready=%d ws_tma_ready=%d pv_mma_ready=%d pv_mma_2pass_ready=%d pv_mma_q32_ready=%d pv_mma_q32_k16_reg_ready=%d pv_mma_q32_k32_ready=%d pv_mma_q32_tma_ready=%d fa2_ready=%d "
            "occ_blocks_per_sm(simple=%d,pipeline=%d,mma_score=%d,ws_tma=%d,pv_mma=%d,pv_mma_2pass=%d,pv_mma_q32=%d,pv_mma_q32_k16_reg=%d,pv_mma_q32_k32=%d,pv_mma_q32_tma=%d,fa2=%d,qk_mma=%d)\n",
            hidden_dim, num_heads, head_dim, warmup_iters, iters,
            simple_smem_bytes, pipeline_smem_bytes, pipeline_ready, sm_count,
            qk_mma_smem_bytes, qk_mma_ready, mma_score_ready, ws_tma_ready, pv_mma_ready, pv_mma_2pass_ready, pv_mma_q32_ready, pv_mma_q32_k16_reg_ready, pv_mma_q32_k32_ready, pv_mma_q32_tma_ready, fa2_ready,
            simple_blocks_per_sm, pipeline_blocks_per_sm, mma_score_blocks_per_sm, ws_tma_blocks_per_sm, pv_mma_blocks_per_sm, pv_mma_2pass_blocks_per_sm, pv_mma_q32_blocks_per_sm, pv_mma_q32_k16_reg_blocks_per_sm, pv_mma_q32_k32_blocks_per_sm, pv_mma_q32_tma_blocks_per_sm, fa2_blocks_per_sm, qk_mma_blocks_per_sm);

    for (int idx = 0; idx < n_seq_lens; idx++) {
        int seq = seq_lens[idx];
        float cublas_ms = 0.0f;
        float cublas_rope_ms = 0.0f;
        float qk_cublas_ms = 0.0f;
        float qk_mma_ms = -1.0f;
        float simple_ms = 0.0f;
        float mma_score_ms = -1.0f;
        float ws_tma_ms = -1.0f;
        float pv_mma_ms = -1.0f;
        float pv_mma_2pass_ms = -1.0f;
        float pv_mma_q32_ms = -1.0f;
        float pv_mma_q32_k16_reg_ms = -1.0f;
        float pv_mma_q32_k32_ms = -1.0f;
        float pv_mma_q32_tma_ms = -1.0f;
        float fa2_ms = -1.0f;
        float pipeline_ms = -1.0f;
        float speedup_qk_mma = 0.0f;
        float speedup_simple = 0.0f;
        float speedup_mma_score = 0.0f;
        float speedup_ws_tma = 0.0f;
        float speedup_pv_mma = 0.0f;
        float speedup_pv_mma_2pass = 0.0f;
        float speedup_pv_mma_q32 = 0.0f;
        float speedup_pv_mma_q32_k16_reg = 0.0f;
        float speedup_pv_mma_q32_k32 = 0.0f;
        float speedup_pv_mma_q32_tma = 0.0f;
        float speedup_fa2 = 0.0f;
        float speedup_pipeline = 0.0f;

        if (seq <= 0 || seq > max_seq) {
            continue;
        }

        for (int i = 0; i < warmup_iters; i++) {
            encoder_attention_cublas(cublas_handle, q, k, v, out, seq, hidden_dim, num_heads, head_dim);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; i++) {
            encoder_attention_cublas(cublas_handle, q, k, v, out, seq, hidden_dim, num_heads, head_dim);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&cublas_ms, start, stop));
        cublas_ms /= (float)iters;

        for (int i = 0; i < warmup_iters; i++) {
            rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
            encoder_attention_cublas(cublas_handle, q, k, v, out, seq, hidden_dim, num_heads, head_dim);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; i++) {
            rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
            encoder_attention_cublas(cublas_handle, q, k, v, out, seq, hidden_dim, num_heads, head_dim);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&cublas_rope_ms, start, stop));
        cublas_rope_ms /= (float)iters;

        for (int i = 0; i < warmup_iters; i++) {
            encoder_attention_qk_cublas(cublas_handle, q, k, qk_cublas, seq, hidden_dim, num_heads, head_dim);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; i++) {
            encoder_attention_qk_cublas(cublas_handle, q, k, qk_cublas, seq, hidden_dim, num_heads, head_dim);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&qk_cublas_ms, start, stop));
        qk_cublas_ms /= (float)iters;

        if (qk_mma_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                (void)encoder_attention_qk_mma_launch(q, k, qk_mma, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                (void)encoder_attention_qk_mma_launch(q, k, qk_mma, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&qk_mma_ms, start, stop));
            qk_mma_ms /= (float)iters;
        }

        for (int i = 0; i < warmup_iters; i++) {
            encoder_attention_flash_simple_launch(q, k, v, out, seq, hidden_dim, num_heads);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < iters; i++) {
            encoder_attention_flash_simple_launch(q, k, v, out, seq, hidden_dim, num_heads);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&simple_ms, start, stop));
        simple_ms /= (float)iters;

        if (mma_score_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_mma_score_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_mma_score_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&mma_score_ms, start, stop));
            mma_score_ms /= (float)iters;
        }

        if (ws_tma_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_ws_tma_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_ws_tma_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&ws_tma_ms, start, stop));
            ws_tma_ms /= (float)iters;
        }

        if (pv_mma_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&pv_mma_ms, start, stop));
            pv_mma_ms /= (float)iters;
        }

        if (pv_mma_2pass_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_2pass_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_2pass_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&pv_mma_2pass_ms, start, stop));
            pv_mma_2pass_ms /= (float)iters;
        }

        if (pv_mma_q32_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&pv_mma_q32_ms, start, stop));
            pv_mma_q32_ms /= (float)iters;
        }

        if (pv_mma_q32_k16_reg_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_k16_reg_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_k16_reg_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&pv_mma_q32_k16_reg_ms, start, stop));
            pv_mma_q32_k16_reg_ms /= (float)iters;
        }

        if (pv_mma_q32_k32_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_k32_launch(q, k, v, out, seq, hidden_dim,
                                                                     hidden_dim, hidden_dim, hidden_dim,
                                                                     num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_k32_launch(q, k, v, out, seq, hidden_dim,
                                                                     hidden_dim, hidden_dim, hidden_dim,
                                                                     num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&pv_mma_q32_k32_ms, start, stop));
            pv_mma_q32_k32_ms /= (float)iters;
        }

        if (pv_mma_q32_tma_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_tma_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pv_mma_q32_tma_launch(q, k, v, out, seq, hidden_dim, num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&pv_mma_q32_tma_ms, start, stop));
            pv_mma_q32_tma_ms /= (float)iters;
        }

        if (fa2_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_fa2_launch(q, k, v, out, seq, hidden_dim,
                                                         hidden_dim, hidden_dim, hidden_dim,
                                                         num_heads, head_dim);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_fa2_launch(q, k, v, out, seq, hidden_dim,
                                                         hidden_dim, hidden_dim, hidden_dim,
                                                         num_heads, head_dim);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&fa2_ms, start, stop));
            fa2_ms /= (float)iters;
        }

        if (pipeline_ready) {
            for (int i = 0; i < warmup_iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pipeline_launch(q, k, v, out, seq, hidden_dim, num_heads);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) {
                rope_encoder(q, k, seq, num_heads, head_dim, 0.5f);
                (void)encoder_attention_flash_pipeline_launch(q, k, v, out, seq, hidden_dim, num_heads);
            }
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&pipeline_ms, start, stop));
            pipeline_ms /= (float)iters;
        }

        if (simple_ms > 0.0f) {
            speedup_simple = cublas_rope_ms / simple_ms;
        }
        if (mma_score_ms > 0.0f) {
            speedup_mma_score = cublas_rope_ms / mma_score_ms;
        }
        if (ws_tma_ms > 0.0f) {
            speedup_ws_tma = cublas_rope_ms / ws_tma_ms;
        }
        if (pv_mma_ms > 0.0f) {
            speedup_pv_mma = cublas_rope_ms / pv_mma_ms;
        }
        if (pv_mma_2pass_ms > 0.0f) {
            speedup_pv_mma_2pass = cublas_rope_ms / pv_mma_2pass_ms;
        }
        if (pv_mma_q32_ms > 0.0f) {
            speedup_pv_mma_q32 = cublas_rope_ms / pv_mma_q32_ms;
        }
        if (pv_mma_q32_k16_reg_ms > 0.0f) {
            speedup_pv_mma_q32_k16_reg = cublas_rope_ms / pv_mma_q32_k16_reg_ms;
        }
        if (pv_mma_q32_k32_ms > 0.0f) {
            speedup_pv_mma_q32_k32 = cublas_rope_ms / pv_mma_q32_k32_ms;
        }
        if (pv_mma_q32_tma_ms > 0.0f) {
            speedup_pv_mma_q32_tma = cublas_rope_ms / pv_mma_q32_tma_ms;
        }
        if (fa2_ms > 0.0f) {
            speedup_fa2 = cublas_rope_ms / fa2_ms;
        }
        if (pipeline_ms > 0.0f) {
            speedup_pipeline = cublas_rope_ms / pipeline_ms;
        }
        if (qk_mma_ms > 0.0f) {
            speedup_qk_mma = qk_cublas_ms / qk_mma_ms;
        }

        fprintf(stderr,
                "ENCODER_ATTN_BENCH seq=%d cublas_ms=%.4f cublas_rope_ms=%.4f simple_ms=%.4f simple_speedup=%.3fx "
                "mma_score_ms=%.4f mma_score_speedup=%.3fx "
                "ws_tma_ms=%.4f ws_tma_speedup=%.3fx "
                "pv_mma_ms=%.4f pv_mma_speedup=%.3fx "
                "pv_mma_2pass_ms=%.4f pv_mma_2pass_speedup=%.3fx "
                "pv_mma_q32_ms=%.4f pv_mma_q32_speedup=%.3fx "
                "pv_mma_q32_k16_reg_ms=%.4f pv_mma_q32_k16_reg_speedup=%.3fx "
                "pv_mma_q32_k32_ms=%.4f pv_mma_q32_k32_speedup=%.3fx "
                "pv_mma_q32_tma_ms=%.4f pv_mma_q32_tma_speedup=%.3fx "
                "fa2_ms=%.4f fa2_speedup=%.3fx "
                "pipeline_ms=%.4f pipeline_speedup=%.3fx "
                "qk_cublas_ms=%.4f qk_mma_ms=%.4f qk_mma_speedup=%.3fx\n",
                seq, cublas_ms, cublas_rope_ms, simple_ms, speedup_simple,
                mma_score_ms, speedup_mma_score,
                ws_tma_ms, speedup_ws_tma,
                pv_mma_ms, speedup_pv_mma,
                pv_mma_2pass_ms, speedup_pv_mma_2pass,
                pv_mma_q32_ms, speedup_pv_mma_q32,
                pv_mma_q32_k16_reg_ms, speedup_pv_mma_q32_k16_reg,
                pv_mma_q32_k32_ms, speedup_pv_mma_q32_k32,
                pv_mma_q32_tma_ms, speedup_pv_mma_q32_tma,
                fa2_ms, speedup_fa2,
                pipeline_ms, speedup_pipeline,
                qk_cublas_ms, qk_mma_ms, speedup_qk_mma);
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    if (start != NULL) {
        cudaEventDestroy(start);
    }
    if (stop != NULL) {
        cudaEventDestroy(stop);
    }
    if (q != NULL) {
        cudaFree(q);
    }
    if (k != NULL) {
        cudaFree(k);
    }
    if (v != NULL) {
        cudaFree(v);
    }
    if (out != NULL) {
        cudaFree(out);
    }
    if (qk_cublas != NULL) {
        cudaFree(qk_cublas);
    }
    if (qk_mma != NULL) {
        cudaFree(qk_mma);
    }
}

extern "C" void encoder_cleanup(void) {
    free_encoder_buffers();
}

/* softmax handled by softmax_inplace from kernels.cu */

extern "C"
void encoder_forward(
    cublasHandle_t handle,
    const WeightStore *ws,
    __nv_bfloat16 *hidden,
    int seq_len,
    const ModelConfig *cfg
) {
    const int seq_offsets[1] = {0};
    encoder_forward_internal(handle, ws, hidden,
                             seq_len, 1, &seq_len, seq_offsets,
                             seq_len, cfg);
}

extern "C"
void encoder_forward_packed(
    cublasHandle_t handle,
    const WeightStore *ws,
    __nv_bfloat16 *hidden,
    int total_rows,
    int num_seqs,
    const int *seq_lens,
    const int *seq_offsets,
    const ModelConfig *cfg
) {
    int max_seq_len = 0;

    for (int i = 0; i < num_seqs; i++) {
        if (seq_lens[i] > max_seq_len) {
            max_seq_len = seq_lens[i];
        }
    }

    encoder_forward_internal(handle, ws, hidden,
                             total_rows, num_seqs, seq_lens, seq_offsets,
                             max_seq_len, cfg);
}
