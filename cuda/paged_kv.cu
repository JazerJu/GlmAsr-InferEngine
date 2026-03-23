#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "../include/types.h"

#define WARP_SIZE 32
#define NEG_INF_F (-1.0e30f)

static __device__ __forceinline__ float warp_reduce_sum(float val)
{
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

static __device__ __forceinline__ float block_reduce_sum(float val)
{
    __shared__ float shared[WARP_SIZE];
    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();

    val = (threadIdx.x < num_warps) ? shared[lane] : 0.0f;
    if (warp == 0) {
        val = warp_reduce_sum(val);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        shared[0] = val;
    }
    __syncthreads();
    return shared[0];
}

static __device__ __forceinline__ size_t paged_kv_offset(
    int physical_block,
    int token_offset,
    int kv_head,
    int dim,
    int block_size,
    int num_kv_heads,
    int head_dim)
{
    return (((size_t)physical_block * block_size + token_offset) * num_kv_heads + kv_head) * head_dim + dim;
}

__global__ void reshape_and_cache_kernel(
    const bf16_t *key,
    const bf16_t *value,
    bf16_t *key_cache,
    bf16_t *value_cache,
    const int64_t *slot_mapping,
    int num_tokens,
    int num_kv_heads,
    int head_dim,
    int block_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_tokens * num_kv_heads * head_dim;
    if (idx >= total) return;

    int token_idx = idx / (num_kv_heads * head_dim);
    int kv_head = (idx / head_dim) % num_kv_heads;
    int dim = idx % head_dim;

    int64_t slot = slot_mapping[token_idx];
    int physical_block = (int)(slot / block_size);
    int token_offset = (int)(slot % block_size);
    size_t cache_idx = paged_kv_offset(physical_block, token_offset, kv_head, dim,
                                       block_size, num_kv_heads, head_dim);

    key_cache[cache_idx] = key[idx];
    value_cache[cache_idx] = value[idx];
}

__global__ void paged_decode_attention_kernel(
    bf16_t *out,
    const bf16_t *query,
    const bf16_t *key_cache,
    const bf16_t *value_cache,
    const int *block_tables,
    const int *seq_lens,
    int num_seqs,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float scale)
{
    int q_head = blockIdx.x;
    int seq_idx = blockIdx.y;
    int tid = threadIdx.x;

    if (seq_idx >= num_seqs || q_head >= num_q_heads) return;

    int seq_len = seq_lens[seq_idx];
    bf16_t *out_ptr = out + ((size_t)seq_idx * num_q_heads + q_head) * head_dim;
    if (seq_len <= 0) {
        if (tid < head_dim) {
            out_ptr[tid] = __float2bfloat16(0.0f);
        }
        return;
    }

    int q_per_kv = num_q_heads / num_kv_heads;
    int kv_head = q_head / q_per_kv;
    const bf16_t *q_ptr = query + ((size_t)seq_idx * num_q_heads + q_head) * head_dim;
    const int *block_table = block_tables + (size_t)seq_idx * max_blocks_per_seq;

    __shared__ float shared_score;

    float max_score = NEG_INF_F;
    for (int token_idx = 0; token_idx < seq_len; token_idx++) {
        int logical_block = token_idx / block_size;
        int token_offset = token_idx % block_size;
        int physical_block = block_table[logical_block];

        float partial = 0.0f;
        if (physical_block >= 0) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                size_t cache_idx = paged_kv_offset(physical_block, token_offset, kv_head, d,
                                                   block_size, num_kv_heads, head_dim);
                float qv = __bfloat162float(q_ptr[d]);
                float kv = __bfloat162float(key_cache[cache_idx]);
                partial += qv * kv;
            }
        }

        float score = block_reduce_sum(partial) * scale;
        if (tid == 0) {
            shared_score = (physical_block >= 0) ? score : NEG_INF_F;
        }
        __syncthreads();
        max_score = fmaxf(max_score, shared_score);
        __syncthreads();
    }

    float acc = 0.0f;
    float sum_exp = 0.0f;
    for (int token_idx = 0; token_idx < seq_len; token_idx++) {
        int logical_block = token_idx / block_size;
        int token_offset = token_idx % block_size;
        int physical_block = block_table[logical_block];

        float partial = 0.0f;
        if (physical_block >= 0) {
            for (int d = tid; d < head_dim; d += blockDim.x) {
                size_t cache_idx = paged_kv_offset(physical_block, token_offset, kv_head, d,
                                                   block_size, num_kv_heads, head_dim);
                float qv = __bfloat162float(q_ptr[d]);
                float kv = __bfloat162float(key_cache[cache_idx]);
                partial += qv * kv;
            }
        }

        float score = block_reduce_sum(partial) * scale;
        if (tid == 0) {
            float shifted = (physical_block >= 0) ? (score - max_score) : NEG_INF_F;
            shared_score = expf(shifted);
            sum_exp += shared_score;
        }
        __syncthreads();

        if (physical_block >= 0 && tid < head_dim) {
            size_t value_idx = paged_kv_offset(physical_block, token_offset, kv_head, tid,
                                               block_size, num_kv_heads, head_dim);
            acc += shared_score * __bfloat162float(value_cache[value_idx]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_score = sum_exp;
    }
    __syncthreads();
    float inv_sum = 1.0f / (shared_score + 1e-9f);
    if (tid < head_dim) {
        out_ptr[tid] = __float2bfloat16(acc * inv_sum);
    }
}

extern "C" void reshape_and_cache(
    uint16_t *key_cache,
    uint16_t *value_cache,
    const uint16_t *key,
    const uint16_t *value,
    const int64_t *slot_mapping,
    int num_tokens,
    int num_kv_heads,
    int head_dim,
    int block_size)
{
    int total = num_tokens * num_kv_heads * head_dim;
    int block = 256;
    int grid = (total + block - 1) / block;

    reshape_and_cache_kernel<<<grid, block>>>(
        (const bf16_t *)key,
        (const bf16_t *)value,
        (bf16_t *)key_cache,
        (bf16_t *)value_cache,
        slot_mapping,
        num_tokens,
        num_kv_heads,
        head_dim,
        block_size);
}

extern "C" void paged_decode_attention(
    uint16_t *out,
    const uint16_t *query,
    const uint16_t *key_cache,
    const uint16_t *value_cache,
    const int *block_tables,
    const int *seq_lens,
    int num_seqs,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq)
{
    dim3 grid(num_q_heads, num_seqs);
    int block = 128;
    float scale = 1.0f / sqrtf((float)head_dim);

    paged_decode_attention_kernel<<<grid, block>>>(
        (bf16_t *)out,
        (const bf16_t *)query,
        (const bf16_t *)key_cache,
        (const bf16_t *)value_cache,
        block_tables,
        seq_lens,
        num_seqs,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        max_blocks_per_seq,
        scale);
}
