/*
 * GLM-ASR Decoder Forward Pass CUDA Implementation
 * 28-layer decoder with FP4 weights and GQA attention
 *
 * Key layouts:
 *   Q after transpose : [q_heads, seq, head_dim]  in d_dec_q_buf
 *   K/V proj output   : [seq, kv_hidden]           (kv_hidden = kv_heads*head_dim)
 *   KV cache          : [seq, kv_hidden]           (same layout, easy append)
 *   attn scores       : [q_heads, query_len, key_len]
 *   attn output buf   : [q_heads, query_len, head_dim]
 */

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kernels.cuh"
#include "../include/kv_pool.h"
#include "../include/types.h"

/* ---- scratch buffer state ---- */
static __nv_bfloat16 *d_dec_q_buf     = NULL; /* [q_heads, max_seq, head_dim] */
static __nv_bfloat16 *d_dec_k_buf     = NULL; /* [max_seq, kv_hidden]         */
static __nv_bfloat16 *d_dec_v_buf     = NULL; /* [max_seq, kv_hidden]         */
static __nv_bfloat16 *d_dec_qk_buf    = NULL; /* [q_heads, max_seq, max_seq]  */
static __nv_bfloat16 *d_dec_kv_buf    = NULL; /* [max_seq, head_dim]  one-head temp */
static __nv_bfloat16 *d_dec_attn_buf  = NULL; /* [q_heads, max_seq, head_dim] */
static __nv_bfloat16 *d_dec_attn_out  = NULL; /* [max_seq, hidden_dim]        */
static __nv_bfloat16 *d_dec_hidden_buf= NULL; /* [max_seq, ffn_dim] also temp for Q proj */
static __nv_bfloat16 *d_dec_residual  = NULL; /* [max_seq, hidden_dim]        */
static __nv_bfloat16 *d_dec_gate_buf  = NULL; /* [max_seq, ffn_dim]           */
static __nv_bfloat16 *d_dec_up_buf    = NULL; /* [max_seq, ffn_dim]           */
static bool dec_buffers_allocated = false;

static bool prefer_nvfp4_cutlass()
{
    static int state = -1;
    if (state == -1) {
        const char *env = getenv("GLMASR_USE_CUTLASS_NVFP4");
        state = (env && env[0] && strcmp(env, "0") != 0) ? 1 : 0;
    }
    return state == 1;
}

static int should_compare_nvfp4_once()
{
    static int state = -1;
    if (state == -1) {
        const char *env = getenv("GLMASR_NVFP4_COMPARE_ONCE");
        state = (env && env[0] == '1') ? 1 : 0;
    }
    return state;
}

static void compare_nvfp4_once(cublasHandle_t handle,
                               __nv_bfloat16 *out,
                               __nv_bfloat16 *dequant_buf,
                               const __nv_bfloat16 *x,
                               const uint8_t *w,
                               const uint8_t *ws,
                               float input_scale,
                               float global_scale,
                               const __nv_bfloat16 *pre_quant_scale,
                               int M, int N, int K,
                               const char *tag)
{
    static int done = 0;
    if (done || !should_compare_nvfp4_once()) return;
    done = 1;

    __nv_bfloat16 *native_out = NULL;
    __nv_bfloat16 *fallback_out = NULL;
    __nv_bfloat16 *host_native = NULL;
    __nv_bfloat16 *host_fallback = NULL;
    size_t count = (size_t)M * N;
    size_t bytes = count * sizeof(__nv_bfloat16);
    double max_abs = 0.0;
    double mean_abs = 0.0;
    size_t max_idx = 0;

    if (cudaMalloc(&native_out, bytes) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&fallback_out, bytes) != cudaSuccess) goto cleanup;

    if (nvfp4_linear(handle, native_out, dequant_buf, x, w, ws, input_scale, global_scale,
                     pre_quant_scale, NULL, M, N, K) != 0) {
        fprintf(stderr, "NVFP4_COMPARE %s native_status=fail\n", tag);
        goto cleanup;
    }

    fp4_linear(handle, fallback_out, dequant_buf, x, w, ws, global_scale,
               pre_quant_scale, NULL, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    host_native = (__nv_bfloat16 *)malloc(bytes);
    host_fallback = (__nv_bfloat16 *)malloc(bytes);
    if (!host_native || !host_fallback) goto cleanup;

    CUDA_CHECK(cudaMemcpy(host_native, native_out, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_fallback, fallback_out, bytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < count; i++) {
        double a = (double)__bfloat162float(host_native[i]);
        double b = (double)__bfloat162float(host_fallback[i]);
        double d = fabs(a - b);
        mean_abs += d;
        if (d > max_abs) {
            max_abs = d;
            max_idx = i;
        }
    }
    mean_abs /= (double)count;
    fprintf(stderr,
            "NVFP4_COMPARE %s M=%d N=%d K=%d max_abs=%.6f mean_abs=%.6f idx=%zu native=%.6f fallback=%.6f\n",
            tag, M, N, K, max_abs, mean_abs, max_idx,
            (double)__bfloat162float(host_native[max_idx]),
            (double)__bfloat162float(host_fallback[max_idx]));
    CUDA_CHECK(cudaMemcpy(out, native_out, bytes, cudaMemcpyDeviceToDevice));

cleanup:
    if (host_native) free(host_native);
    if (host_fallback) free(host_fallback);
    if (native_out) cudaFree(native_out);
    if (fallback_out) cudaFree(fallback_out);
}

static void warn_nvfp4_cutlass_fallback()
{
    static int warned = 0;
    if (!warned) {
        fprintf(stderr, "GLMASR_USE_CUTLASS_NVFP4 requested but native path is not ready, falling back to bf16 dequant path\n");
        warned = 1;
    }
}

static void allocate_decoder_buffers(int max_seq, int hidden_dim, int ffn_dim,
                                     int q_heads, int kv_heads, int head_dim)
{
    if (dec_buffers_allocated) return;
    int kv_hidden = kv_heads * head_dim;

    CUDA_CHECK(cudaMalloc(&d_dec_q_buf,      (size_t)q_heads * max_seq * head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_k_buf,      (size_t)max_seq * kv_hidden          * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_v_buf,      (size_t)max_seq * kv_hidden          * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_qk_buf,     (size_t)q_heads * max_seq * max_seq  * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_kv_buf,     (size_t)max_seq * head_dim           * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_attn_buf,   (size_t)q_heads * max_seq * head_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_attn_out,   (size_t)max_seq * hidden_dim         * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_hidden_buf, (size_t)max_seq * ffn_dim            * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_residual,   (size_t)max_seq * hidden_dim         * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_gate_buf,   (size_t)max_seq * ffn_dim            * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dec_up_buf,     (size_t)max_seq * ffn_dim            * sizeof(__nv_bfloat16)));

    dec_buffers_allocated = true;
}

/* ---- helper kernels ---- */

/* Transpose [seq, n_heads, head_dim] → [n_heads, seq, head_dim] */
__global__ void transpose_seq_heads_kernel(
    __nv_bfloat16 *dst, const __nv_bfloat16 *src,
    int seq_len, int n_heads, int head_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * n_heads * head_dim) return;
    int s = idx / (n_heads * head_dim);
    int h = (idx / head_dim) % n_heads;
    int d = idx % head_dim;
    dst[(size_t)h * seq_len * head_dim + s * head_dim + d] =
        src[(size_t)s * n_heads * head_dim + h * head_dim + d];
}

/* Merge [n_heads, seq, head_dim] → [seq, n_heads*head_dim] */
__global__ void merge_attn_heads_kernel(
    __nv_bfloat16 *dst, const __nv_bfloat16 *src,
    int seq_len, int n_heads, int head_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * n_heads * head_dim) return;
    int s = idx / (n_heads * head_dim);
    int h = (idx / head_dim) % n_heads;
    int d = idx % head_dim;
    dst[(size_t)s * n_heads * head_dim + h * head_dim + d] =
        src[(size_t)h * seq_len * head_dim + s * head_dim + d];
}

/* Extract KV head: [seq, kv_heads, head_dim] → [seq, head_dim] */
__global__ void extract_kv_head_kernel(
    __nv_bfloat16 *dst, const __nv_bfloat16 *src,
    int seq_len, int kv_heads, int head_dim, int kv_head_idx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len * head_dim) return;
    int s = idx / head_dim;
    int d = idx % head_dim;
    dst[s * head_dim + d] =
        src[(size_t)s * kv_heads * head_dim + kv_head_idx * head_dim + d];
}

/* Causal mask: zero-out future positions in score slice [query_len, key_len]
 * q_offset = position of first query token in the full sequence */
__global__ void causal_mask_kernel(
    __nv_bfloat16 *scores, int query_len, int key_len, int q_offset)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= query_len * key_len) return;
    int q = idx / key_len;
    int k = idx % key_len;
    if (k > q_offset + q)
        scores[idx] = __float2bfloat16(-1e9f);
}

/* ---- GQA attention ---- */
/*
 * q_buf   : [q_heads, query_len, head_dim]   (heads-first)
 * k_cache : [key_len, kv_hidden]             (seq-first, kv_hidden = kv_heads*head_dim)
 * v_cache : [key_len, kv_hidden]
 * attn_out: [query_len, hidden_dim]          output
 * q_offset: abs position of first query token (for causal mask)
 */
static void gqa_attention(
    cublasHandle_t handle,
    __nv_bfloat16 *q_buf,
    const __nv_bfloat16 *k_cache,
    const __nv_bfloat16 *v_cache,
    __nv_bfloat16 *attn_out,
    int query_len, int key_len,
    int q_heads, int kv_heads, int head_dim,
    bool causal, int q_offset)
{
    const float scale = 1.0f / sqrtf((float)head_dim);
    const float alpha = scale, beta = 0.0f;
    const float a1 = 1.0f,    b1 = 0.0f;
    int q_ratio = q_heads / kv_heads;

    /* ---------- Q @ K^T ---------- */
    for (int h = 0; h < q_heads; h++) {
        int kv_h = h / q_ratio;
        __nv_bfloat16 *Q_h     = q_buf + (size_t)h * query_len * head_dim;
        __nv_bfloat16 *score_h = d_dec_qk_buf + (size_t)h * query_len * key_len;

        /* Extract K head kv_h → d_dec_kv_buf [key_len, head_dim] */
        int n_kv = key_len * head_dim;
        extract_kv_head_kernel<<<(n_kv+255)/256, 256>>>(
            d_dec_kv_buf, k_cache, key_len, kv_heads, head_dim, kv_h);
        CUDA_CHECK(cudaGetLastError());

        /*
         * score_h[query_len, key_len] = Q_h[query_len, head_dim] @ K_h^T[head_dim, key_len]
         * cuBLAS (col-major):  C^T = K^T @ Q → N, M, K: key_len, query_len, head_dim
         *   op_A=T (transpose K [key_len,head_dim] → [head_dim,key_len])
         *   op_B=N (Q [query_len,head_dim])
         */
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            key_len, query_len, head_dim,
            &alpha,
            d_dec_kv_buf, CUDA_R_16BF, head_dim,
            Q_h,          CUDA_R_16BF, head_dim,
            &beta,
            score_h,      CUDA_R_16BF, key_len,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cuBLAS Q@K^T failed head=%d: %d\n", h, st);
            exit(1);
        }

        /* Apply causal mask */
        if (causal) {
            int n_score = query_len * key_len;
            causal_mask_kernel<<<(n_score+255)/256, 256>>>(
                score_h, query_len, key_len, q_offset);
            CUDA_CHECK(cudaGetLastError());
        }

        /* Softmax over key_len dimension */
        softmax_inplace(score_h, query_len, key_len);
    }

    /* ---------- score @ V ---------- */
    for (int h = 0; h < q_heads; h++) {
        int kv_h = h / q_ratio;
        __nv_bfloat16 *score_h = d_dec_qk_buf + (size_t)h * query_len * key_len;
        __nv_bfloat16 *out_h   = d_dec_attn_buf + (size_t)h * query_len * head_dim;

        /* Extract V head kv_h → d_dec_kv_buf [key_len, head_dim] */
        int n_kv = key_len * head_dim;
        extract_kv_head_kernel<<<(n_kv+255)/256, 256>>>(
            d_dec_kv_buf, v_cache, key_len, kv_heads, head_dim, kv_h);
        CUDA_CHECK(cudaGetLastError());

        /*
         * out_h[query_len, head_dim] = score_h[query_len, key_len] @ V_h[key_len, head_dim]
         * cuBLAS (col-major): C^T = V^T @ score^T
         *   op_A=N (V [key_len,head_dim] as col-major [head_dim,key_len])
         *   op_B=N (score [query_len,key_len] as col-major [key_len,query_len])
         *   m=head_dim, n=query_len, k=key_len
         */
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            head_dim, query_len, key_len,
            &a1,
            d_dec_kv_buf, CUDA_R_16BF, head_dim,
            score_h,      CUDA_R_16BF, key_len,
            &b1,
            out_h,        CUDA_R_16BF, head_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "cuBLAS score@V failed head=%d: %d\n", h, st);
            exit(1);
        }
    }

    /* Merge [q_heads, query_len, head_dim] → [query_len, hidden_dim] */
    int total = query_len * q_heads * head_dim;
    merge_attn_heads_kernel<<<(total+255)/256, 256>>>(
        attn_out, d_dec_attn_buf, query_len, q_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

/* ---- weight lookup helpers ---- */
static inline const Tensor *wget(const WeightStore *ws, const char *name)
{
    const Tensor *t = ws_get_const(ws, name);
    if (!t) { fprintf(stderr, "Weight not found: %s\n", name); exit(1); }
    return t;
}
static inline const Tensor *wget_opt(const WeightStore *ws, const char *name)
{
    return ws_get_const(ws, name);
}

/* ---- fp4_linear wrapper with named weight lookup ---- */
static void fp4_proj(
    cublasHandle_t handle,
    __nv_bfloat16 *out, __nv_bfloat16 *dequant_buf,
    const __nv_bfloat16 *x,
    const WeightStore *ws,
    const char *w_name, const char *ws_name, const char *ws2_name,
    const char *in_name, const char *pre_name,
    int M, int N, int K,
    bool use_native_nvfp4)
{
    const Tensor *tw   = wget(ws, w_name);
    const Tensor *tws  = wget_opt(ws, ws_name);
    const Tensor *tws2 = wget_opt(ws, ws2_name);
    const Tensor *tin  = wget_opt(ws, in_name);
    const Tensor *tpre = wget_opt(ws, pre_name);

    float input_scale = 1.0f;
    float global_scale = 1.0f;
    if (tin) {
        CUDA_CHECK(cudaMemcpy(&input_scale, tin->data, sizeof(float),
                              cudaMemcpyDeviceToHost));
    }
    if (tws2) {
        /* weight_scale_2 is a single float on device — copy to host */
        CUDA_CHECK(cudaMemcpy(&global_scale, tws2->data, sizeof(float),
                              cudaMemcpyDeviceToHost));
    }

    if (use_native_nvfp4 && prefer_nvfp4_cutlass()) {
        compare_nvfp4_once(handle, out, dequant_buf, x,
                           (uint8_t *)tw->data,
                           tws ? (uint8_t *)tws->data : NULL,
                           input_scale,
                           global_scale,
                           tpre ? (__nv_bfloat16 *)tpre->data : NULL,
                           M, N, K, w_name);
        if (should_compare_nvfp4_once()) {
            return;
        }
        int status = nvfp4_linear(handle, out, dequant_buf, x,
                                  (uint8_t *)tw->data,
                                  tws ? (uint8_t *)tws->data : NULL,
                                  input_scale,
                                  global_scale,
                                  tpre ? (__nv_bfloat16 *)tpre->data : NULL,
                                  NULL,
                                  M, N, K);
        if (status == 0) {
            return;
        }
        warn_nvfp4_cutlass_fallback();
    }

    fp4_linear(handle, out, dequant_buf, x,
               (uint8_t *)tw->data,
               tws ? (uint8_t *)tws->data : NULL,
               global_scale,
               tpre ? (__nv_bfloat16 *)tpre->data : NULL,
               NULL,
               M, N, K);
}

static void get_paged_layer_cache(
    KVPool *pool,
    int layer,
    __nv_bfloat16 **k_base,
    __nv_bfloat16 **v_base)
{
    *k_base = (__nv_bfloat16 *)pool->k_cache + (size_t)layer * pool->layer_stride;
    *v_base = (__nv_bfloat16 *)pool->v_cache + (size_t)layer * pool->layer_stride;
}

extern "C" {

/* ---- decoder_prefill ---- */
void decoder_prefill(
    cublasHandle_t handle,
    const WeightStore *ws,
    __nv_bfloat16 *hidden,
    int seq_len,
    KVCache *kv,
    __nv_bfloat16 *dequant_buf,
    const ModelConfig *cfg)
{
    int hidden_dim  = cfg->dec_hidden;    /* 2048 */
    int num_layers  = cfg->dec_layers;    /* 28   */
    int num_heads   = cfg->dec_heads;     /* 16   */
    int num_kv_heads= cfg->dec_kv_heads;  /* 4    */
    int head_dim    = cfg->dec_head_dim;  /* 128  */
    int ffn_dim     = cfg->dec_ffn;       /* 6144 */
    int kv_hidden   = num_kv_heads * head_dim; /* 512 */

    allocate_decoder_buffers(kv->max_seq, hidden_dim, ffn_dim,
                             num_heads, num_kv_heads, head_dim);

    kv->seq_len = seq_len;

    __nv_bfloat16 *layer_out = hidden;
    char w[256], ws_n[256], ws2[256], in_s[256], pre[256];

    for (int layer = 0; layer < num_layers; layer++) {
        int n = seq_len * hidden_dim;

        /* ===== Self-Attention ===== */

        /* Save residual */
        CUDA_CHECK(cudaMemcpy(d_dec_residual, layer_out,
                              n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

        /* 1. Input RMSNorm */
        snprintf(w, sizeof(w), "language_model.model.layers.%d.input_layernorm.weight", layer);
        const Tensor *tw = wget(ws, w);
        rmsnorm(layer_out, layer_out, (__nv_bfloat16 *)tw->data, 1e-5f, seq_len, hidden_dim);

        /* 2. Q projection → d_dec_hidden_buf [seq, hidden_dim], layout [seq, q_heads, head_dim] */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.q_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.q_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.q_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.q_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.q_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_hidden_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, hidden_dim, true);

        /* 3. Apply RoPE to Q in [seq, q_heads, head_dim] */
        rope_decoder(d_dec_hidden_buf, NULL, 0, seq_len, num_heads, 0, head_dim);

        /* 4. Transpose Q: [seq, q_heads, head_dim] → [q_heads, seq, head_dim] */
        int total_q = seq_len * num_heads * head_dim;
        transpose_seq_heads_kernel<<<(total_q+255)/256, 256>>>(
            d_dec_q_buf, d_dec_hidden_buf, seq_len, num_heads, head_dim);
        CUDA_CHECK(cudaGetLastError());

        /* 5. K projection → d_dec_k_buf [seq, kv_hidden] */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.k_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.k_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.k_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.k_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.k_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_k_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, kv_hidden, hidden_dim, true);

        /* 6. Apply RoPE to K in [seq, kv_heads, head_dim] */
        rope_decoder(NULL, d_dec_k_buf, 0, seq_len, 0, num_kv_heads, head_dim);

        /* 7. V projection → d_dec_v_buf [seq, kv_hidden] */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.v_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.v_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.v_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.v_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.v_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_v_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, kv_hidden, hidden_dim, true);

        /* 8. Store K, V in cache (layout: [seq, kv_hidden]) */
        LayerKV *lkv = &kv->layers[layer];
        CUDA_CHECK(cudaMemcpy(lkv->k.data, d_dec_k_buf,
                              (size_t)seq_len * kv_hidden * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(lkv->v.data, d_dec_v_buf,
                              (size_t)seq_len * kv_hidden * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice));

        /* 9. GQA attention (causal, q_offset=0) */
        gqa_attention(handle, d_dec_q_buf,
                      (__nv_bfloat16 *)lkv->k.data,
                      (__nv_bfloat16 *)lkv->v.data,
                      d_dec_attn_out,
                      seq_len, seq_len,
                      num_heads, num_kv_heads, head_dim,
                      true, 0);

        /* 10. O projection */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.o_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.o_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.o_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.o_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.o_proj.pre_quant_scale", layer);
        fp4_proj(handle, layer_out, dequant_buf, d_dec_attn_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, hidden_dim, true);

        /* 11. Residual add */
        residual_add(layer_out, layer_out, d_dec_residual, n);

        /* ===== MLP ===== */

        CUDA_CHECK(cudaMemcpy(d_dec_residual, layer_out,
                              n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

        /* 12. Post-attention RMSNorm */
        snprintf(w, sizeof(w), "language_model.model.layers.%d.post_attention_layernorm.weight", layer);
        tw = wget(ws, w);
        rmsnorm(layer_out, layer_out, (__nv_bfloat16 *)tw->data, 1e-5f, seq_len, hidden_dim);

        /* 13. Gate projection */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.gate_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.gate_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.gate_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.gate_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.gate_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_gate_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, ffn_dim, hidden_dim, true);

        /* 14. Up projection */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.up_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.up_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.up_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.up_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.up_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_up_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, ffn_dim, hidden_dim, true);

        /* 15. SiLU(gate) * up */
        silu_elementwise_mul(d_dec_gate_buf, d_dec_up_buf, seq_len * ffn_dim);

        /* 16. Down projection */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.down_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.down_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.down_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.down_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.down_proj.pre_quant_scale", layer);
        fp4_proj(handle, layer_out, dequant_buf, d_dec_gate_buf, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, ffn_dim, true);

        /* 17. Residual add */
        residual_add(layer_out, layer_out, d_dec_residual, n);

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    /* Final RMSNorm */
    const Tensor *t_norm = wget(ws, "language_model.model.norm.weight");
    rmsnorm(hidden, hidden, (__nv_bfloat16 *)t_norm->data, 1e-5f, seq_len, hidden_dim);

    CUDA_CHECK(cudaDeviceSynchronize());
}

void decoder_prefill_paged(
    cublasHandle_t handle,
    const WeightStore *ws,
    __nv_bfloat16 *hidden,
    int seq_len,
    KVPool *pool,
    BlockTable *bt,
    __nv_bfloat16 *dequant_buf,
    const ModelConfig *cfg)
{
    KVCache temp_kv;
    LayerKV *temp_layers = (LayerKV *)calloc(cfg->dec_layers, sizeof(LayerKV));
    int first_block = bt->h_table[0];

    CHECK(temp_layers != NULL, "Failed to allocate temporary paged KV view");

    temp_kv.layers = temp_layers;
    temp_kv.seq_len = 0;
    temp_kv.max_seq = bt->num_blocks * pool->block_size;

    for (int layer = 0; layer < cfg->dec_layers; layer++) {
        __nv_bfloat16 *k_base = (__nv_bfloat16 *)pool->k_cache +
                                (size_t)layer * pool->layer_stride +
                                (size_t)first_block * pool->block_stride;
        __nv_bfloat16 *v_base = (__nv_bfloat16 *)pool->v_cache +
                                (size_t)layer * pool->layer_stride +
                                (size_t)first_block * pool->block_stride;
        temp_layers[layer].k.data = k_base;
        temp_layers[layer].v.data = v_base;
    }

    decoder_prefill(handle, ws, hidden, seq_len, &temp_kv, dequant_buf, cfg);
    free(temp_layers);
}

void decoder_decode_step(
    cublasHandle_t handle,
    const WeightStore *ws,
    __nv_bfloat16 *hidden,       /* single token [1, hidden_dim] */
    KVCache *kv,
    __nv_bfloat16 *dequant_buf,
    const ModelConfig *cfg)
{
    int hidden_dim   = cfg->dec_hidden;
    int num_layers   = cfg->dec_layers;
    int num_heads    = cfg->dec_heads;
    int num_kv_heads = cfg->dec_kv_heads;
    int head_dim     = cfg->dec_head_dim;
    int ffn_dim      = cfg->dec_ffn;
    int kv_hidden    = num_kv_heads * head_dim;
    int seq_len      = 1;
    int cached_len   = kv->seq_len;   /* tokens already in cache */

    __nv_bfloat16 *layer_out = hidden;
    char w[256], ws_n[256], ws2[256], in_s[256], pre[256];

    for (int layer = 0; layer < num_layers; layer++) {
        int n = seq_len * hidden_dim;

        /* ===== Self-Attention ===== */

        CUDA_CHECK(cudaMemcpy(d_dec_residual, layer_out,
                              n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

        snprintf(w, sizeof(w), "language_model.model.layers.%d.input_layernorm.weight", layer);
        const Tensor *tw = wget(ws, w);
        rmsnorm(layer_out, layer_out, (__nv_bfloat16 *)tw->data, 1e-5f, seq_len, hidden_dim);

        /* Q proj → d_dec_hidden_buf, rope, transpose → d_dec_q_buf */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.q_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.q_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.q_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.q_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.q_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_hidden_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, hidden_dim, true);
        rope_decoder(d_dec_hidden_buf, NULL, cached_len, seq_len, num_heads, 0, head_dim);
        int total_q = seq_len * num_heads * head_dim;
        transpose_seq_heads_kernel<<<(total_q+255)/256, 256>>>(
            d_dec_q_buf, d_dec_hidden_buf, seq_len, num_heads, head_dim);
        CUDA_CHECK(cudaGetLastError());

        /* K proj → d_dec_k_buf, rope */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.k_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.k_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.k_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.k_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.k_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_k_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, kv_hidden, hidden_dim, true);
        rope_decoder(NULL, d_dec_k_buf, cached_len, seq_len, 0, num_kv_heads, head_dim);

        /* V proj → d_dec_v_buf */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.v_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.v_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.v_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.v_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.v_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_v_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, kv_hidden, hidden_dim, true);

        /* Append K, V to cache at position cached_len */
        LayerKV *lkv = &kv->layers[layer];
        __nv_bfloat16 *k_cache_ptr = (__nv_bfloat16 *)lkv->k.data + (size_t)cached_len * kv_hidden;
        __nv_bfloat16 *v_cache_ptr = (__nv_bfloat16 *)lkv->v.data + (size_t)cached_len * kv_hidden;
        CUDA_CHECK(cudaMemcpy(k_cache_ptr, d_dec_k_buf,
                              (size_t)seq_len * kv_hidden * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(v_cache_ptr, d_dec_v_buf,
                              (size_t)seq_len * kv_hidden * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice));

        /* GQA attention (no causal mask for single new token) */
        int total_key = cached_len + seq_len;
        gqa_attention(handle, d_dec_q_buf,
                      (__nv_bfloat16 *)lkv->k.data,
                      (__nv_bfloat16 *)lkv->v.data,
                      d_dec_attn_out,
                      seq_len, total_key,
                      num_heads, num_kv_heads, head_dim,
                      false, cached_len);

        /* O projection */
        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.o_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.o_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.o_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.o_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.o_proj.pre_quant_scale", layer);
        fp4_proj(handle, layer_out, dequant_buf, d_dec_attn_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, hidden_dim, true);

        residual_add(layer_out, layer_out, d_dec_residual, n);

        /* ===== MLP ===== */

        CUDA_CHECK(cudaMemcpy(d_dec_residual, layer_out,
                              n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

        snprintf(w, sizeof(w), "language_model.model.layers.%d.post_attention_layernorm.weight", layer);
        tw = wget(ws, w);
        rmsnorm(layer_out, layer_out, (__nv_bfloat16 *)tw->data, 1e-5f, seq_len, hidden_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.gate_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.gate_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.gate_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.gate_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.gate_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_gate_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, ffn_dim, hidden_dim, true);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.up_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.up_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.up_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.up_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.up_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_up_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, ffn_dim, hidden_dim, true);

        silu_elementwise_mul(d_dec_gate_buf, d_dec_up_buf, seq_len * ffn_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.down_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.down_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.down_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.down_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.down_proj.pre_quant_scale", layer);
        fp4_proj(handle, layer_out, dequant_buf, d_dec_gate_buf, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, ffn_dim, true);

        residual_add(layer_out, layer_out, d_dec_residual, n);
    }

    const Tensor *t_norm = wget(ws, "language_model.model.norm.weight");
    rmsnorm(hidden, hidden, (__nv_bfloat16 *)t_norm->data, 1e-5f, seq_len, hidden_dim);

    kv->seq_len += 1;
    CUDA_CHECK(cudaDeviceSynchronize());
}

void decoder_decode_step_paged(
    cublasHandle_t handle,
    const WeightStore *ws,
    __nv_bfloat16 *hidden,
    KVPool *pool,
    BlockTable *bt,
    int *d_seq_lens,
    int seq_idx,
    __nv_bfloat16 *dequant_buf,
    const ModelConfig *cfg)
{
    int hidden_dim   = cfg->dec_hidden;
    int num_layers   = cfg->dec_layers;
    int num_heads    = cfg->dec_heads;
    int num_kv_heads = cfg->dec_kv_heads;
    int head_dim     = cfg->dec_head_dim;
    int ffn_dim      = cfg->dec_ffn;
    int kv_hidden    = num_kv_heads * head_dim;
    int seq_len      = 1;
    int cached_len   = 0;
    int64_t h_slot_mapping[1];
    int64_t *d_slot_mapping = NULL;
    __nv_bfloat16 *layer_out = hidden;
    char w[256], ws_n[256], ws2[256], in_s[256], pre[256];

    CUDA_CHECK(cudaMemcpy(&cached_len, d_seq_lens + seq_idx, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMalloc(&d_slot_mapping, sizeof(int64_t)));
    build_slot_mapping(bt->h_table, bt->num_blocks, cached_len, 1,
                       pool->block_size, h_slot_mapping, d_slot_mapping);

    for (int layer = 0; layer < num_layers; layer++) {
        __nv_bfloat16 *k_base = NULL;
        __nv_bfloat16 *v_base = NULL;
        __nv_bfloat16 *k_attn_base = NULL;
        __nv_bfloat16 *v_attn_base = NULL;
        int n = seq_len * hidden_dim;

        CUDA_CHECK(cudaMemcpy(d_dec_residual, layer_out,
                              n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

        snprintf(w, sizeof(w), "language_model.model.layers.%d.input_layernorm.weight", layer);
        const Tensor *tw = wget(ws, w);
        rmsnorm(layer_out, layer_out, (__nv_bfloat16 *)tw->data, 1e-5f, seq_len, hidden_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.q_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.q_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.q_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.q_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.q_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_hidden_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, hidden_dim, true);
        rope_decoder(d_dec_hidden_buf, NULL, cached_len, seq_len, num_heads, 0, head_dim);
        int total_q = seq_len * num_heads * head_dim;
        transpose_seq_heads_kernel<<<(total_q+255)/256, 256>>>(
            d_dec_q_buf, d_dec_hidden_buf, seq_len, num_heads, head_dim);
        CUDA_CHECK(cudaGetLastError());

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.k_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.k_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.k_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.k_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.k_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_k_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, kv_hidden, hidden_dim, true);
        rope_decoder(NULL, d_dec_k_buf, cached_len, seq_len, 0, num_kv_heads, head_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.v_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.v_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.v_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.v_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.v_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_v_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, kv_hidden, hidden_dim, true);

        get_paged_layer_cache(pool, layer, &k_base, &v_base);
        k_attn_base = k_base + (size_t)bt->h_table[0] * pool->block_stride;
        v_attn_base = v_base + (size_t)bt->h_table[0] * pool->block_stride;
        reshape_and_cache((uint16_t *)k_base, (uint16_t *)v_base,
                          (const uint16_t *)d_dec_k_buf, (const uint16_t *)d_dec_v_buf,
                          d_slot_mapping, seq_len, num_kv_heads, head_dim, pool->block_size);

        gqa_attention(handle, d_dec_q_buf,
                      k_attn_base,
                      v_attn_base,
                      d_dec_attn_out,
                      seq_len, cached_len + seq_len,
                      num_heads, num_kv_heads, head_dim,
                      false, cached_len);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.o_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.o_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.o_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.o_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.o_proj.pre_quant_scale", layer);
        fp4_proj(handle, layer_out, dequant_buf, d_dec_attn_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, hidden_dim, true);

        residual_add(layer_out, layer_out, d_dec_residual, n);

        CUDA_CHECK(cudaMemcpy(d_dec_residual, layer_out,
                              n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));

        snprintf(w, sizeof(w), "language_model.model.layers.%d.post_attention_layernorm.weight", layer);
        tw = wget(ws, w);
        rmsnorm(layer_out, layer_out, (__nv_bfloat16 *)tw->data, 1e-5f, seq_len, hidden_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.gate_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.gate_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.gate_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.gate_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.gate_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_gate_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, ffn_dim, hidden_dim, true);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.up_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.up_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.up_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.up_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.up_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_dec_up_buf, dequant_buf, layer_out, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, ffn_dim, hidden_dim, true);

        silu_elementwise_mul(d_dec_gate_buf, d_dec_up_buf, seq_len * ffn_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.down_proj.weight",     layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.down_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.down_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.down_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.down_proj.pre_quant_scale", layer);
        fp4_proj(handle, layer_out, dequant_buf, d_dec_gate_buf, ws,
                 w, ws_n, ws2, in_s, pre, seq_len, hidden_dim, ffn_dim, true);

        residual_add(layer_out, layer_out, d_dec_residual, n);
    }

    const Tensor *t_norm = wget(ws, "language_model.model.norm.weight");
    rmsnorm(hidden, hidden, (__nv_bfloat16 *)t_norm->data, 1e-5f, seq_len, hidden_dim);

    cached_len += 1;
    CUDA_CHECK(cudaMemcpy(d_seq_lens + seq_idx, &cached_len, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaFree(d_slot_mapping));
    CUDA_CHECK(cudaDeviceSynchronize());
}

void decoder_decode_step_batched(
    cublasHandle_t handle,
    const WeightStore *ws,
    bf16_t **query_ptrs,
    KVPool *pool,
    BlockTable *bts,
    int *d_seq_lens,
    int *h_seq_lens,
    int num_seqs,
    int *seq_indices,
    __nv_bfloat16 *dequant_buf,
    const ModelConfig *cfg)
{
    int hidden_dim   = cfg->dec_hidden;
    int num_layers   = cfg->dec_layers;
    int num_heads    = cfg->dec_heads;
    int num_kv_heads = cfg->dec_kv_heads;
    int head_dim     = cfg->dec_head_dim;
    int ffn_dim      = cfg->dec_ffn;
    int kv_hidden    = num_kv_heads * head_dim;
    size_t hidden_bytes;
    size_t ffn_bytes;
    size_t kv_bytes;
    size_t block_table_bytes;
    __nv_bfloat16 *d_hidden_batch = NULL;
    __nv_bfloat16 *d_residual_batch = NULL;
    __nv_bfloat16 *d_batched_query = NULL;
    __nv_bfloat16 *d_batched_k = NULL;
    __nv_bfloat16 *d_batched_v = NULL;
    __nv_bfloat16 *d_batched_attn = NULL;
    __nv_bfloat16 *d_gate_batch = NULL;
    __nv_bfloat16 *d_up_batch = NULL;
    int64_t *h_slot_mapping = NULL;
    int64_t *d_slot_mapping = NULL;
    int *h_total_seq_lens = NULL;
    int *d_total_seq_lens = NULL;
    int *d_batched_block_tables = NULL;
    char w[256], ws_n[256], ws2[256], in_s[256], pre[256];

    if (num_seqs <= 0) {
        return;
    }

    CHECK(query_ptrs != NULL, "decoder_decode_step_batched: query_ptrs is NULL");
    CHECK(pool != NULL, "decoder_decode_step_batched: pool is NULL");
    CHECK(bts != NULL, "decoder_decode_step_batched: bts is NULL");
    CHECK(d_seq_lens != NULL, "decoder_decode_step_batched: d_seq_lens is NULL");
    CHECK(h_seq_lens != NULL, "decoder_decode_step_batched: h_seq_lens is NULL");

    hidden_bytes = (size_t)num_seqs * hidden_dim * sizeof(__nv_bfloat16);
    ffn_bytes = (size_t)num_seqs * ffn_dim * sizeof(__nv_bfloat16);
    kv_bytes = (size_t)num_seqs * kv_hidden * sizeof(__nv_bfloat16);
    block_table_bytes = (size_t)num_seqs * pool->max_blocks_per_seq * sizeof(int);

    h_slot_mapping = (int64_t *)malloc((size_t)num_seqs * sizeof(int64_t));
    h_total_seq_lens = (int *)malloc((size_t)num_seqs * sizeof(int));
    CHECK(h_slot_mapping != NULL, "decoder_decode_step_batched: failed to allocate host slot mapping");
    CHECK(h_total_seq_lens != NULL, "decoder_decode_step_batched: failed to allocate host seq lens");

    CUDA_CHECK(cudaMalloc(&d_hidden_batch, hidden_bytes));
    CUDA_CHECK(cudaMalloc(&d_residual_batch, hidden_bytes));
    CUDA_CHECK(cudaMalloc(&d_batched_query, hidden_bytes));
    CUDA_CHECK(cudaMalloc(&d_batched_k, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_batched_v, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_batched_attn, hidden_bytes));
    CUDA_CHECK(cudaMalloc(&d_gate_batch, ffn_bytes));
    CUDA_CHECK(cudaMalloc(&d_up_batch, ffn_bytes));
    CUDA_CHECK(cudaMalloc(&d_slot_mapping, (size_t)num_seqs * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_total_seq_lens, (size_t)num_seqs * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_batched_block_tables, block_table_bytes));

    for (int seq = 0; seq < num_seqs; seq++) {
        int cached_len = h_seq_lens[seq];
        int logical_block;
        int table_row;
        const int *src_block_table;
        int *dst_block_table;

        CHECK(query_ptrs[seq] != NULL, "decoder_decode_step_batched: query_ptrs[%d] is NULL", seq);
        CHECK(bts[seq].h_table != NULL, "decoder_decode_step_batched: bts[%d].h_table is NULL", seq);
        CHECK(cached_len >= 0, "decoder_decode_step_batched: negative seq len for seq %d", seq);

        logical_block = cached_len / pool->block_size;
        CHECK(logical_block < bts[seq].num_blocks,
              "decoder_decode_step_batched: seq %d length %d exceeds %d allocated blocks",
              seq, cached_len, bts[seq].num_blocks);

        h_slot_mapping[seq] = (int64_t)bts[seq].h_table[logical_block] * (int64_t)pool->block_size +
                              (int64_t)(cached_len % pool->block_size);
        h_total_seq_lens[seq] = cached_len + 1;

        CUDA_CHECK(cudaMemcpy(d_hidden_batch + (size_t)seq * hidden_dim,
                              query_ptrs[seq],
                              (size_t)hidden_dim * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice));

        table_row = seq_indices ? seq_indices[seq] : bts[seq].seq_idx;
        CHECK(table_row >= 0 && table_row < pool->max_seqs,
              "decoder_decode_step_batched: invalid seq index %d for batch row %d",
              table_row, seq);
        src_block_table = pool->d_block_tables + (size_t)table_row * pool->max_blocks_per_seq;
        dst_block_table = d_batched_block_tables + (size_t)seq * pool->max_blocks_per_seq;
        CUDA_CHECK(cudaMemcpy(dst_block_table, src_block_table, block_table_bytes / (size_t)num_seqs,
                              cudaMemcpyDeviceToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_slot_mapping, h_slot_mapping,
                          (size_t)num_seqs * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_total_seq_lens, h_total_seq_lens,
                          (size_t)num_seqs * sizeof(int), cudaMemcpyHostToDevice));

    for (int layer = 0; layer < num_layers; layer++) {
        __nv_bfloat16 *k_base = NULL;
        __nv_bfloat16 *v_base = NULL;
        const Tensor *tw;

        CUDA_CHECK(cudaMemcpy(d_residual_batch, d_hidden_batch,
                              hidden_bytes, cudaMemcpyDeviceToDevice));

        snprintf(w, sizeof(w), "language_model.model.layers.%d.input_layernorm.weight", layer);
        tw = wget(ws, w);
        rmsnorm(d_hidden_batch, d_hidden_batch, (__nv_bfloat16 *)tw->data, 1e-5f, num_seqs, hidden_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.q_proj.weight", layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.q_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.q_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.q_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.q_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_batched_query, dequant_buf, d_hidden_batch, ws,
                 w, ws_n, ws2, in_s, pre, num_seqs, hidden_dim, hidden_dim, true);
        for (int seq = 0; seq < num_seqs; seq++) {
            rope_decoder(d_batched_query + (size_t)seq * hidden_dim, NULL,
                         h_seq_lens[seq], 1, num_heads, 0, head_dim);
        }

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.k_proj.weight", layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.k_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.k_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.k_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.k_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_batched_k, dequant_buf, d_hidden_batch, ws,
                 w, ws_n, ws2, in_s, pre, num_seqs, kv_hidden, hidden_dim, true);
        for (int seq = 0; seq < num_seqs; seq++) {
            rope_decoder(NULL, d_batched_k + (size_t)seq * kv_hidden,
                         h_seq_lens[seq], 1, 0, num_kv_heads, head_dim);
        }

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.v_proj.weight", layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.v_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.v_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.v_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.v_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_batched_v, dequant_buf, d_hidden_batch, ws,
                 w, ws_n, ws2, in_s, pre, num_seqs, kv_hidden, hidden_dim, true);

        get_paged_layer_cache(pool, layer, &k_base, &v_base);
        reshape_and_cache((uint16_t *)k_base, (uint16_t *)v_base,
                          (const uint16_t *)d_batched_k, (const uint16_t *)d_batched_v,
                          d_slot_mapping, num_seqs, num_kv_heads, head_dim, pool->block_size);

        paged_decode_attention((uint16_t *)d_batched_attn,
                               (const uint16_t *)d_batched_query,
                               (const uint16_t *)k_base,
                               (const uint16_t *)v_base,
                               d_batched_block_tables,
                               d_total_seq_lens,
                               num_seqs, num_heads,
                               num_kv_heads, head_dim,
                               pool->block_size, pool->max_blocks_per_seq);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.self_attn.o_proj.weight", layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.self_attn.o_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.self_attn.o_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.self_attn.o_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.self_attn.o_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_hidden_batch, dequant_buf, d_batched_attn, ws,
                 w, ws_n, ws2, in_s, pre, num_seqs, hidden_dim, hidden_dim, true);

        residual_add(d_hidden_batch, d_hidden_batch, d_residual_batch, num_seqs * hidden_dim);

        CUDA_CHECK(cudaMemcpy(d_residual_batch, d_hidden_batch,
                              hidden_bytes, cudaMemcpyDeviceToDevice));

        snprintf(w, sizeof(w), "language_model.model.layers.%d.post_attention_layernorm.weight", layer);
        tw = wget(ws, w);
        rmsnorm(d_hidden_batch, d_hidden_batch, (__nv_bfloat16 *)tw->data, 1e-5f, num_seqs, hidden_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.gate_proj.weight", layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.gate_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.gate_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.gate_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.gate_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_gate_batch, dequant_buf, d_hidden_batch, ws,
                 w, ws_n, ws2, in_s, pre, num_seqs, ffn_dim, hidden_dim, true);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.up_proj.weight", layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.up_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.up_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.up_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.up_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_up_batch, dequant_buf, d_hidden_batch, ws,
                 w, ws_n, ws2, in_s, pre, num_seqs, ffn_dim, hidden_dim, true);

        silu_elementwise_mul(d_gate_batch, d_up_batch, num_seqs * ffn_dim);

        snprintf(w,   sizeof(w),   "language_model.model.layers.%d.mlp.down_proj.weight", layer);
        snprintf(ws_n,sizeof(ws_n),"language_model.model.layers.%d.mlp.down_proj.weight_scale", layer);
        snprintf(ws2, sizeof(ws2), "language_model.model.layers.%d.mlp.down_proj.weight_scale_2", layer);
        snprintf(in_s,sizeof(in_s),"language_model.model.layers.%d.mlp.down_proj.input_scale", layer);
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.mlp.down_proj.pre_quant_scale", layer);
        fp4_proj(handle, d_hidden_batch, dequant_buf, d_gate_batch, ws,
                 w, ws_n, ws2, in_s, pre, num_seqs, hidden_dim, ffn_dim, true);

        residual_add(d_hidden_batch, d_hidden_batch, d_residual_batch, num_seqs * hidden_dim);
    }

    {
        const Tensor *t_norm = wget(ws, "language_model.model.norm.weight");
        rmsnorm(d_hidden_batch, d_hidden_batch, (__nv_bfloat16 *)t_norm->data, 1e-5f, num_seqs, hidden_dim);
    }

    for (int seq = 0; seq < num_seqs; seq++) {
        CUDA_CHECK(cudaMemcpy(query_ptrs[seq],
                              d_hidden_batch + (size_t)seq * hidden_dim,
                              (size_t)hidden_dim * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice));
        h_seq_lens[seq] = h_total_seq_lens[seq];
    }
    CUDA_CHECK(cudaMemcpy(d_seq_lens, h_total_seq_lens,
                          (size_t)num_seqs * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaFree(d_hidden_batch));
    CUDA_CHECK(cudaFree(d_residual_batch));
    CUDA_CHECK(cudaFree(d_batched_query));
    CUDA_CHECK(cudaFree(d_batched_k));
    CUDA_CHECK(cudaFree(d_batched_v));
    CUDA_CHECK(cudaFree(d_batched_attn));
    CUDA_CHECK(cudaFree(d_gate_batch));
    CUDA_CHECK(cudaFree(d_up_batch));
    CUDA_CHECK(cudaFree(d_slot_mapping));
    CUDA_CHECK(cudaFree(d_total_seq_lens));
    CUDA_CHECK(cudaFree(d_batched_block_tables));
    free(h_slot_mapping);
    free(h_total_seq_lens);

    CUDA_CHECK(cudaDeviceSynchronize());
}

}
