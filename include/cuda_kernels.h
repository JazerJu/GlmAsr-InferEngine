#ifndef GLMASR_CUDA_KERNELS_H
#define GLMASR_CUDA_KERNELS_H

#include <stdint.h>

extern void mel_spectrogram(const float *pcm, int num_samples,
                            const float *mel_filters_transposed,
                            uint16_t *mel_out, int *out_frames);

extern void fp4_dequant_to_bf16(uint16_t *out,
                                const uint8_t *packed_w,
                                const uint8_t *block_scales,
                                float global_scale,
                                int rows, int cols);

extern void rmsnorm(uint16_t *out, const uint16_t *x,
                    const uint16_t *weight, float eps, int rows, int dim);

extern void layernorm(uint16_t *out, const uint16_t *x,
                      const uint16_t *weight, const uint16_t *bias,
                      float eps, int rows, int dim);

extern void gelu_inplace(uint16_t *x, int n);
extern void silu_inplace(uint16_t *x, int n);
extern void silu_elementwise_mul(uint16_t *gate, const uint16_t *up, int n);

extern void rope_encoder(uint16_t *q, uint16_t *k,
                         int seq_len, int num_heads, int head_dim,
                         float partial_factor);

extern void rope_decoder(uint16_t *q, uint16_t *k,
                         int pos_offset, int seq_len,
                         int q_heads, int kv_heads, int head_dim);

extern void embedding_lookup(uint16_t *out, const uint16_t *table,
                             const int *ids, int n, int dim);

extern void residual_add(uint16_t *out, const uint16_t *a,
                         const uint16_t *b, int n);

extern void concat_4frames(uint16_t *out, const uint16_t *in,
                           int seq_len, int dim);

extern void conv1d_forward(uint16_t *out, const uint16_t *input,
                           const uint16_t *weight, const uint16_t *bias,
                           int in_ch, int out_ch, int seq_len, int kernel_size,
                           int stride, int padding);

extern void transpose_2d(uint16_t *out, const uint16_t *in,
                         int rows, int cols);

extern void softmax_inplace(uint16_t *data, int rows, int cols);

extern void bf16_linear(void *handle,
                        uint16_t *out,
                        const uint16_t *x, const uint16_t *w,
                        const uint16_t *bias,
                        int M, int N, int K);

extern void swizzle_weight_scale(uint8_t *swizzled, const uint8_t *original,
                                 int N, int K_blocks);

extern void fp4_linear(void *handle,
                       uint16_t *out, uint16_t *dequant_buf,
                       const uint16_t *x,
                       const uint8_t *w_packed, const uint8_t *w_scales,
                       float w_global_scale,
                       const uint16_t *pre_quant_scale,
                       const uint16_t *bias,
                       int M, int N, int K);

extern int nvfp4_cutlass_available(void);

extern int nvfp4_linear(void *handle,
                        uint16_t *out, uint16_t *dequant_buf,
                        const uint16_t *x,
                        const uint8_t *w_packed, const uint8_t *w_scales,
                        float w_global_scale,
                        const uint16_t *pre_quant_scale,
                        const uint16_t *bias,
                        int M, int N, int K);

extern void encoder_forward(void *handle, const void *ws,
                            uint16_t *hidden, int seq_len,
                            const void *cfg);

extern void decoder_prefill(void *handle, const void *ws,
                            uint16_t *hidden, int seq_len,
                            void *kv, uint16_t *dequant_buf,
                            const void *cfg);

extern void decoder_decode_step(void *handle, const void *ws,
                                uint16_t *hidden,
                                void *kv, uint16_t *dequant_buf,
                                const void *cfg);

extern void lm_head_argmax(const uint16_t *hidden,
                           const uint16_t *lm_weight,
                           int dim, int vocab_size, int *out_token);

extern void kv_cache_alloc(void *kv, const void *cfg, int max_seq);
extern void kv_cache_free(void *kv);

#endif
