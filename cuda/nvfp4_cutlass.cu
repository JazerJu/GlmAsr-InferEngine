#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include "kernels.cuh"

#if __has_include(<cutlass/cutlass.h>)
#include <cutlass/cutlass.h>
#define GLMASR_HAS_CUTLASS_HEADERS 1
#else
#define GLMASR_HAS_CUTLASS_HEADERS 0
#endif

extern "C" int nvfp4_cutlass_available(void)
{
#if GLMASR_HAS_CUTLASS_HEADERS
    return 0;
#else
    return 0;
#endif
}

extern "C" int nvfp4_linear(cublasHandle_t handle,
                             __nv_bfloat16 *out, __nv_bfloat16 *dequant_buf,
                             const __nv_bfloat16 *x,
                             const uint8_t *w_packed, const uint8_t *w_scales,
                             float w_global_scale,
                             const __nv_bfloat16 *pre_quant_scale,
                             const __nv_bfloat16 *bias,
                             int M, int N, int K)
{
    (void)handle;
    (void)out;
    (void)dequant_buf;
    (void)x;
    (void)w_packed;
    (void)w_scales;
    (void)w_global_scale;
    (void)pre_quant_scale;
    (void)bias;
    (void)M;
    (void)N;
    (void)K;
    return -1;
}
