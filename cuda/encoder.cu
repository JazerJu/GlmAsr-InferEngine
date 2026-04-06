/*
 * GLM-ASR Encoder Forward Pass CUDA Implementation
 * 32-layer audio encoder with bidirectional attention
 */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.cuh"
#include "../include/types.h"

#define MAX_SEQ_LEN 3000
#define WARP_SIZE 32

// Device memory for scratch buffers
static __nv_bfloat16 *d_q_buf = NULL;
static __nv_bfloat16 *d_k_buf = NULL;
static __nv_bfloat16 *d_v_buf = NULL;
static __nv_bfloat16 *d_qk_buf = NULL;
static __nv_bfloat16 *d_attn_buf = NULL;
static __nv_bfloat16 *d_attn_out = NULL;
static __nv_bfloat16 *d_hidden_buf = NULL;
static __nv_bfloat16 *d_residual = NULL;
static float *d_softmax_max = NULL;
static float *d_softmax_sum = NULL;
static bool buffers_allocated = false;
static int encoder_row_capacity = 0;
static int encoder_attn_seq_capacity = 0;
static ScratchProfileStats encoder_scratch_stats = {};
static size_t encoder_qkv_bytes = 0;
static size_t encoder_attn_matrix_bytes = 0;
static size_t encoder_attn_out_bytes = 0;
static size_t encoder_hidden_ffn_bytes = 0;
static size_t encoder_residual_bytes = 0;
static size_t encoder_softmax_bytes = 0;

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

static void free_encoder_buffers(void);

#define ENCODER_FA_HEAD_DIM 64
#define ENCODER_FA_HEAD_PAIRS (ENCODER_FA_HEAD_DIM / 2)
#define ENCODER_FA_WARPS 8
#define ENCODER_FA_THREADS (ENCODER_FA_WARPS * WARP_SIZE)
#define ENCODER_FA_Q_TILE ENCODER_FA_WARPS
#define ENCODER_FA_K_TILE 64

__global__ void encoder_flash_attention_tile_kernel(
    const __nv_bfloat16 *q,
    const __nv_bfloat16 *k,
    const __nv_bfloat16 *v,
    __nv_bfloat16 *out,
    int seq_len,
    int hidden_dim,
    int num_heads)
{
    __shared__ __nv_bfloat162 sh_k[ENCODER_FA_K_TILE][ENCODER_FA_HEAD_PAIRS + 1];
    __shared__ __nv_bfloat162 sh_v[ENCODER_FA_K_TILE][ENCODER_FA_HEAD_PAIRS + 1];

    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x / WARP_SIZE;
    int head = blockIdx.y;
    int q_start = blockIdx.x * ENCODER_FA_Q_TILE;
    int q_idx = q_start + warp;

    if (head >= num_heads) {
        return;
    }

    float q0 = 0.0f;
    float q1 = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    const float q_scale = 0.125f;

    if (q_idx < seq_len) {
        const __nv_bfloat16 *q_ptr = q + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        __nv_bfloat162 qv = reinterpret_cast<const __nv_bfloat162*>(q_ptr)[lane];
        float2 qf = __bfloat1622float2(qv);
        q0 = qf.x * q_scale;
        q1 = qf.y * q_scale;
    }

    for (int k_start = 0; k_start < seq_len; k_start += ENCODER_FA_K_TILE) {
        int tile_len = seq_len - k_start;
        if (tile_len > ENCODER_FA_K_TILE) tile_len = ENCODER_FA_K_TILE;

        int elems = tile_len * ENCODER_FA_HEAD_PAIRS;
        for (int idx = threadIdx.x; idx < elems; idx += ENCODER_FA_THREADS) {
            int tk = idx / ENCODER_FA_HEAD_PAIRS;
            int td = idx % ENCODER_FA_HEAD_PAIRS;
            const __nv_bfloat16 *k_ptr =
                k + (size_t)(k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            const __nv_bfloat16 *v_ptr =
                v + (size_t)(k_start + tk) * hidden_dim + head * ENCODER_FA_HEAD_DIM;
            sh_k[tk][td] = reinterpret_cast<const __nv_bfloat162*>(k_ptr)[td];
            sh_v[tk][td] = reinterpret_cast<const __nv_bfloat162*>(v_ptr)[td];
        }
        __syncthreads();

        if (q_idx < seq_len) {
#pragma unroll 4
            for (int tk = 0; tk < tile_len; tk++) {
                float2 kf = __bfloat1622float2(sh_k[tk][lane]);
                float score = fmaf(q0, kf.x, q1 * kf.y);
                for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    score += __shfl_down_sync(0xFFFFFFFFu, score, offset);
                }
                score = __shfl_sync(0xFFFFFFFFu, score, 0);

                float m_new = fmaxf(m, score);
                float alpha = __expf(m - m_new);
                float p = __expf(score - m_new);
                float l_new = l * alpha + p;
                float inv_l_new = __frcp_rn(l_new);
                float beta = p * inv_l_new;
                float alpha_norm = (l > 0.0f) ? (l * alpha * inv_l_new) : 0.0f;

                float2 vf = __bfloat1622float2(sh_v[tk][lane]);
                acc0 = fmaf(beta, vf.x, acc0 * alpha_norm);
                acc1 = fmaf(beta, vf.y, acc1 * alpha_norm);
                m = m_new;
                l = l_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < seq_len) {
        __nv_bfloat16 *out_ptr = out + (size_t)q_idx * hidden_dim + head * ENCODER_FA_HEAD_DIM;
        reinterpret_cast<__nv_bfloat162*>(out_ptr)[lane] = __floats2bfloat162_rn(acc0, acc1);
    }
}

static void allocate_encoder_buffers(int row_capacity, int attn_seq_capacity) {
    size_t qkv_bytes;
    size_t attn_matrix_bytes;
    size_t attn_out_bytes;
    size_t hidden_ffn_bytes;
    size_t residual_bytes;
    size_t softmax_bytes;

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
    attn_matrix_bytes = (size_t)enc_heads * attn_seq_capacity * attn_seq_capacity * sizeof(__nv_bfloat16);
    attn_out_bytes = (size_t)row_capacity * enc_hidden * sizeof(__nv_bfloat16);
    hidden_ffn_bytes = (size_t)row_capacity * enc_ffn * sizeof(__nv_bfloat16);
    residual_bytes = (size_t)row_capacity * enc_hidden * sizeof(__nv_bfloat16);
    softmax_bytes = (size_t)attn_seq_capacity * enc_heads * sizeof(float);
    encoder_qkv_bytes = qkv_bytes;
    encoder_attn_matrix_bytes = attn_matrix_bytes;
    encoder_attn_out_bytes = attn_out_bytes;
    encoder_hidden_ffn_bytes = hidden_ffn_bytes;
    encoder_residual_bytes = residual_bytes;
    encoder_softmax_bytes = softmax_bytes;
    encoder_row_capacity = row_capacity;
    encoder_attn_seq_capacity = attn_seq_capacity;

    // Q, K, V buffers: [seq, hidden]
    CUDA_CHECK(cudaMalloc(&d_q_buf, qkv_bytes));
    encoder_note_alloc(qkv_bytes);
    CUDA_CHECK(cudaMalloc(&d_k_buf, qkv_bytes));
    encoder_note_alloc(qkv_bytes);
    CUDA_CHECK(cudaMalloc(&d_v_buf, qkv_bytes));
    encoder_note_alloc(qkv_bytes);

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
    CUDA_CHECK(cudaMalloc(&d_residual, residual_bytes));
    encoder_note_alloc(residual_bytes);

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
    cudaFree(d_qk_buf);
    encoder_note_free(encoder_attn_matrix_bytes);
    cudaFree(d_attn_buf);
    encoder_note_free(encoder_attn_matrix_bytes);
    cudaFree(d_attn_out);
    encoder_note_free(encoder_attn_out_bytes);
    cudaFree(d_hidden_buf);
    encoder_note_free(encoder_hidden_ffn_bytes);
    cudaFree(d_residual);
    encoder_note_free(encoder_residual_bytes);
    cudaFree(d_softmax_max);
    encoder_note_free(encoder_softmax_bytes);
    cudaFree(d_softmax_sum);
    encoder_note_free(encoder_softmax_bytes);

    d_q_buf = NULL;
    d_k_buf = NULL;
    d_v_buf = NULL;
    d_qk_buf = NULL;
    d_attn_buf = NULL;
    d_attn_out = NULL;
    d_hidden_buf = NULL;
    d_residual = NULL;
    d_softmax_max = NULL;
    d_softmax_sum = NULL;
    encoder_qkv_bytes = 0;
    encoder_attn_matrix_bytes = 0;
    encoder_attn_out_bytes = 0;
    encoder_hidden_ffn_bytes = 0;
    encoder_residual_bytes = 0;
    encoder_softmax_bytes = 0;
    encoder_row_capacity = 0;
    encoder_attn_seq_capacity = 0;

    buffers_allocated = false;
}

static void encoder_attention_slice(cublasHandle_t handle,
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

    if (seq_len <= 0) {
        return;
    }

    rope_encoder(q_slice, k_slice, seq_len, num_heads, head_dim, 0.5f);

    if (head_dim == ENCODER_FA_HEAD_DIM && seq_len >= 128) {
        dim3 block(ENCODER_FA_THREADS);
        dim3 grid((seq_len + ENCODER_FA_Q_TILE - 1) / ENCODER_FA_Q_TILE, num_heads);
        encoder_flash_attention_tile_kernel<<<grid, block>>>(
            q_slice, k_slice, v_slice, out_slice, seq_len, hidden_dim, num_heads);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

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

    for (int layer = 0; layer < num_layers; layer++) {
        int n = total_rows * hidden_dim;

        cudaMemcpy(d_residual, layer_out, (size_t) n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.input_layernorm.weight", layer);
        const Tensor *ln_w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.input_layernorm.bias", layer);
        const Tensor *ln_b = ws_get_const(ws, name_buf);
        CHECK(ln_w != NULL, "Weight not found: input_layernorm.weight layer %d", layer);
        layernorm(layer_out, layer_out,
                  (__nv_bfloat16 *)ln_w->data,
                  ln_b ? (__nv_bfloat16 *)ln_b->data : NULL,
                  1e-5, total_rows, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.weight", layer);
        const Tensor *qw = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.bias", layer);
        const Tensor *qb = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_q_buf, layer_out, (__nv_bfloat16 *)qw->data,
                    qb ? (__nv_bfloat16 *)qb->data : NULL, total_rows, hidden_dim, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.k_proj.weight", layer);
        const Tensor *kw = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_k_buf, layer_out, (__nv_bfloat16 *)kw->data,
                    NULL, total_rows, hidden_dim, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.weight", layer);
        const Tensor *vw = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.bias", layer);
        const Tensor *vb = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_v_buf, layer_out, (__nv_bfloat16 *)vw->data,
                    vb ? (__nv_bfloat16 *)vb->data : NULL, total_rows, hidden_dim, hidden_dim);

        for (int seq_idx = 0; seq_idx < num_seqs; seq_idx++) {
            int seq_len = seq_lens[seq_idx];
            int seq_offset = seq_offsets[seq_idx];
            __nv_bfloat16 *q_slice = d_q_buf + (size_t) seq_offset * hidden_dim;
            __nv_bfloat16 *k_slice = d_k_buf + (size_t) seq_offset * hidden_dim;
            __nv_bfloat16 *v_slice = d_v_buf + (size_t) seq_offset * hidden_dim;
            __nv_bfloat16 *out_slice = d_attn_out + (size_t) seq_offset * hidden_dim;

            encoder_attention_slice(handle, q_slice, k_slice, v_slice, out_slice,
                                    seq_len, hidden_dim, num_heads, head_dim);
        }

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.o_proj.weight", layer);
        const Tensor *ow = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.o_proj.bias", layer);
        const Tensor *ob = ws_get_const(ws, name_buf);
        bf16_linear(handle, layer_out, d_attn_out, (__nv_bfloat16 *)ow->data,
                    ob ? (__nv_bfloat16 *)ob->data : NULL, total_rows, hidden_dim, hidden_dim);

        residual_add(layer_out, layer_out, d_residual, n);

        cudaMemcpy(d_residual, layer_out, (size_t) n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.post_attention_layernorm.weight", layer);
        const Tensor *pln_w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.post_attention_layernorm.bias", layer);
        const Tensor *pln_b = ws_get_const(ws, name_buf);
        layernorm(layer_out, layer_out,
                  (__nv_bfloat16 *)pln_w->data,
                  pln_b ? (__nv_bfloat16 *)pln_b->data : NULL,
                  1e-5, total_rows, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc1.weight", layer);
        const Tensor *fc1w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc1.bias", layer);
        const Tensor *fc1b = ws_get_const(ws, name_buf);
        bf16_linear_gelu(handle, d_hidden_buf, layer_out, (__nv_bfloat16 *)fc1w->data,
                         fc1b ? (__nv_bfloat16 *)fc1b->data : NULL, total_rows, ffn_dim, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc2.weight", layer);
        const Tensor *fc2w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc2.bias", layer);
        const Tensor *fc2b = ws_get_const(ws, name_buf);
        bf16_linear(handle, layer_out, d_hidden_buf, (__nv_bfloat16 *)fc2w->data,
                    fc2b ? (__nv_bfloat16 *)fc2b->data : NULL, total_rows, hidden_dim, ffn_dim);

        residual_add(layer_out, layer_out, d_residual, n);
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
