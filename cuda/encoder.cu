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

static void allocate_encoder_buffers(int max_seq) {
    size_t qkv_bytes;
    size_t attn_matrix_bytes;
    size_t attn_out_bytes;
    size_t hidden_ffn_bytes;
    size_t residual_bytes;
    size_t softmax_bytes;

    if (buffers_allocated) return;

    int enc_hidden = 1280;
    int enc_heads = 20;
    int enc_head_dim = 64;
    int enc_ffn = 5120;

    (void) enc_head_dim;

    qkv_bytes = (size_t)max_seq * enc_hidden * sizeof(__nv_bfloat16);
    attn_matrix_bytes = (size_t)enc_heads * max_seq * max_seq * sizeof(__nv_bfloat16);
    attn_out_bytes = (size_t)max_seq * enc_hidden * sizeof(__nv_bfloat16);
    hidden_ffn_bytes = (size_t)max_seq * enc_ffn * sizeof(__nv_bfloat16);
    residual_bytes = (size_t)max_seq * enc_hidden * sizeof(__nv_bfloat16);
    softmax_bytes = (size_t)max_seq * enc_heads * sizeof(float);
    encoder_qkv_bytes = qkv_bytes;
    encoder_attn_matrix_bytes = attn_matrix_bytes;
    encoder_attn_out_bytes = attn_out_bytes;
    encoder_hidden_ffn_bytes = hidden_ffn_bytes;
    encoder_residual_bytes = residual_bytes;
    encoder_softmax_bytes = softmax_bytes;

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

static void free_encoder_buffers() {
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

    buffers_allocated = false;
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
    // Allocate buffers on first call
    allocate_encoder_buffers(cfg->max_audio_frames);

    int hidden_dim = cfg->enc_hidden;     // 1280
    int num_layers = cfg->enc_layers;     // 32
    int num_heads = cfg->enc_heads;       // 20
    int head_dim = cfg->enc_head_dim;     // 64
    int ffn_dim = cfg->enc_ffn;           // 5120

    char name_buf[256];
    const Tensor *t;

    (void) t;

    // Temporary buffer for layer output
    __nv_bfloat16 *layer_out = hidden;

    // Process each encoder layer
    for (int layer = 0; layer < num_layers; layer++) {
        // ===== Self-Attention Block =====

        // Store residual
        int n = seq_len * hidden_dim;
        cudaMemcpy(d_residual, layer_out, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);

        // 1. Input LayerNorm
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.input_layernorm.weight", layer);
        const Tensor *ln_w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.input_layernorm.bias", layer);
        const Tensor *ln_b = ws_get_const(ws, name_buf);
        CHECK(ln_w != NULL, "Weight not found: input_layernorm.weight layer %d", layer);
        layernorm(layer_out, layer_out,
                  (__nv_bfloat16 *)ln_w->data,
                  ln_b ? (__nv_bfloat16 *)ln_b->data : NULL,
                  1e-5, seq_len, hidden_dim);

        // 2. Q, K, V projections
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.weight", layer);
        const Tensor *qw = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.q_proj.bias", layer);
        const Tensor *qb = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_q_buf, layer_out, (__nv_bfloat16 *)qw->data,
                    qb ? (__nv_bfloat16 *)qb->data : NULL, seq_len, hidden_dim, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.k_proj.weight", layer);
        const Tensor *kw = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_k_buf, layer_out, (__nv_bfloat16 *)kw->data,
                    NULL, seq_len, hidden_dim, hidden_dim);

        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.weight", layer);
        const Tensor *vw = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.v_proj.bias", layer);
        const Tensor *vb = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_v_buf, layer_out, (__nv_bfloat16 *)vw->data,
                    vb ? (__nv_bfloat16 *)vb->data : NULL, seq_len, hidden_dim, hidden_dim);

        // 3. Apply RoPE (partial rotary, 0.5 factor)
        rope_encoder(d_q_buf, d_k_buf, seq_len, num_heads, head_dim, 0.5f);

        /* Q,K,V layout: [seq, hidden] where hidden = heads * head_dim
           heads are interleaved: position [s, h*head_dim + d]
           cuBLAS batched GEMM: Q[h]@K[h]^T for each head
           Q[h] row-major [seq, head_dim] at stride hidden, offset h*head_dim
           We use cublasGemmStridedBatchedEx with proper strides */
        float alpha_f = 1.0f / sqrtf((float)head_dim);
        float beta_f = 0.0f;
        float one_f = 1.0f;

        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            seq_len, seq_len, head_dim,
            &alpha_f,
            d_k_buf, CUDA_R_16BF, hidden_dim, head_dim,
            d_q_buf, CUDA_R_16BF, hidden_dim, head_dim,
            &beta_f,
            d_qk_buf, CUDA_R_16BF, seq_len, seq_len * seq_len,
            num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );

        softmax_inplace(d_qk_buf, num_heads * seq_len, seq_len);

        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            head_dim, seq_len, seq_len,
            &one_f,
            d_v_buf, CUDA_R_16BF, hidden_dim, head_dim,
            d_qk_buf, CUDA_R_16BF, seq_len, seq_len * seq_len,
            &beta_f,
            d_attn_out, CUDA_R_16BF, hidden_dim, head_dim,
            num_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );

        // 8. Out projection
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.o_proj.weight", layer);
        const Tensor *ow = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.self_attn.o_proj.bias", layer);
        const Tensor *ob = ws_get_const(ws, name_buf);
        bf16_linear(handle, layer_out, d_attn_out, (__nv_bfloat16 *)ow->data,
                    ob ? (__nv_bfloat16 *)ob->data : NULL, seq_len, hidden_dim, hidden_dim);

        // 9. Add residual
        residual_add(layer_out, layer_out, d_residual, n);

        // ===== FFN Block =====

        // Store residual again
        cudaMemcpy(d_residual, layer_out, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);

        // 10. FFN LayerNorm
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.post_attention_layernorm.weight", layer);
        const Tensor *pln_w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.post_attention_layernorm.bias", layer);
        const Tensor *pln_b = ws_get_const(ws, name_buf);
        layernorm(layer_out, layer_out,
                  (__nv_bfloat16 *)pln_w->data,
                  pln_b ? (__nv_bfloat16 *)pln_b->data : NULL,
                  1e-5, seq_len, hidden_dim);

        // 11. FC1: hidden -> ffn
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc1.weight", layer);
        const Tensor *fc1w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc1.bias", layer);
        const Tensor *fc1b = ws_get_const(ws, name_buf);
        bf16_linear(handle, d_hidden_buf, layer_out, (__nv_bfloat16 *)fc1w->data,
                    fc1b ? (__nv_bfloat16 *)fc1b->data : NULL, seq_len, ffn_dim, hidden_dim);

        // 12. GELU activation
        gelu_inplace(d_hidden_buf, seq_len * ffn_dim);

        // 13. FC2: ffn -> hidden
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc2.weight", layer);
        const Tensor *fc2w = ws_get_const(ws, name_buf);
        snprintf(name_buf, sizeof(name_buf), "audio_tower.layers.%d.mlp.fc2.bias", layer);
        const Tensor *fc2b = ws_get_const(ws, name_buf);
        bf16_linear(handle, layer_out, d_hidden_buf, (__nv_bfloat16 *)fc2w->data,
                    fc2b ? (__nv_bfloat16 *)fc2b->data : NULL, seq_len, hidden_dim, ffn_dim);

        // 14. Add residual
        residual_add(layer_out, layer_out, d_residual, n);

    }

    // Final LayerNorm
    const Tensor *norm_w = ws_get_const(ws, "audio_tower.norm.weight");
    const Tensor *norm_b = ws_get_const(ws, "audio_tower.norm.bias");
    layernorm(hidden, hidden,
              (__nv_bfloat16 *)norm_w->data,
              norm_b ? (__nv_bfloat16 *)norm_b->data : NULL,
              1e-5, seq_len, hidden_dim);
}
