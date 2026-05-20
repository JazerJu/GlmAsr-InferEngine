#ifndef FLASH_FWD_VLLM_H
#define FLASH_FWD_VLLM_H

#ifdef __cplusplus
extern "C" {
#endif

int flash_fwd_vllm_available(void);
int flash_fwd_vllm_launch(
    void *q, void *k, void *v, void *out,
    int seq_len, int hidden_dim,
    int q_stride, int k_stride, int v_stride,
    int num_heads, int head_dim);

int flash_fwd_bridge_available(void);
int flash_fwd_bridge_launch(
    void *q, void *k, void *v, void *out,
    int seq_len, int num_heads, int head_dim,
    float softmax_scale);

#ifdef __cplusplus
}
#endif
#endif
