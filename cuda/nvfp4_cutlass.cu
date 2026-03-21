#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "kernels.cuh"

extern "C" int nvfp4_cutlass_available(void)
{
    return 0;
}

extern "C" int nvfp4_linear(void *unused_handle,
                             __nv_bfloat16 *out, __nv_bfloat16 *dequant_buf,
                             const __nv_bfloat16 *x,
                             const uint8_t *w_packed, const uint8_t *w_scales,
                             float w_global_scale,
                             const __nv_bfloat16 *pre_quant_scale,
                             const __nv_bfloat16 *bias,
                             int M, int N, int K)
{
    if (M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }

    cublasLtMatmulDesc_t matmulDesc = NULL;
    cublasLtMatrixLayout_t layoutA = NULL, layoutB = NULL, layoutC = NULL, layoutD = NULL;
    cublasLtMatmulPreference_t preference = NULL;
    cublasLtMatmulHeuristicResult_t heuristic;
    cublasLtHandle_t ltHandle;
    void *workspace = NULL;
    uint8_t *d_scales = NULL;
    uint8_t *h_scales_host = NULL;
    size_t workspaceSize = 128 * 1024 * 1024;
    int K_blocks = K / 16;
    int N_blocks = N / 16;
    size_t scaleBytes = (size_t)N_blocks * K_blocks;
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    float dummy_scale = 1.0f;
    float alpha = w_global_scale;
    float beta = 0.0f;
    int returnedResults = 0;
    cublasStatus_t status;
    cudaError_t err;

    status = cublasLtCreate(&ltHandle);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    err = cudaMalloc(&workspace, workspaceSize);
    if (err != cudaSuccess) goto cleanup;

    status = cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    status = cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;
    status = cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    status = cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;
    status = cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    status = cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_4F_E2M1, K, N, K);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;
    status = cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16BF, K, M, K);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;
    status = cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_16BF, N, M, N);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;
    status = cublasLtMatrixLayoutCreate(&layoutD, CUDA_R_16BF, N, M, N);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    status = cublasLtMatmulPreferenceCreate(&preference);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;
    status = cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &workspaceSize, sizeof(workspaceSize));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    status = cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &dummy_scale, sizeof(dummy_scale));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;
    status = cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                            &dummy_scale, sizeof(dummy_scale));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    status = cublasLtMatmulAlgoGetHeuristic(ltHandle, matmulDesc,
                                            layoutA, layoutB, layoutC, layoutD,
                                            preference, 1, &heuristic, &returnedResults);
    if (status != CUBLAS_STATUS_SUCCESS || returnedResults == 0) goto cleanup;

    err = cudaMalloc(&d_scales, scaleBytes);
    if (err != cudaSuccess) goto cleanup;

    h_scales_host = (uint8_t *)malloc(scaleBytes);
    if (!h_scales_host) goto cleanup;

    for (int nb = 0; nb < N_blocks; nb++) {
        for (int kb = 0; kb < K_blocks; kb++) {
            h_scales_host[nb * K_blocks + kb] = w_scales[kb * N_blocks + nb];
        }
    }
    err = cudaMemcpy(d_scales, h_scales_host, scaleBytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) goto cleanup;
    free(h_scales_host);
    h_scales_host = NULL;

    status = cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                            &d_scales, sizeof(d_scales));
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    status = cublasLtMatmul(ltHandle, matmulDesc,
                            &alpha,
                            w_packed, layoutA,
                            x, layoutB,
                            &beta,
                            out, layoutC,
                            out, layoutD,
                            &heuristic.algo,
                            workspace, workspaceSize, 0);
    if (status != CUBLAS_STATUS_SUCCESS) goto cleanup;

    cudaFree(d_scales);
    cudaFree(workspace);
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutC);
    cublasLtMatrixLayoutDestroy(layoutD);
    cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtDestroy(ltHandle);
    return 0;

cleanup:
    if (h_scales_host) free(h_scales_host);
    if (d_scales) cudaFree(d_scales);
    if (workspace) cudaFree(workspace);
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    if (layoutA) cublasLtMatrixLayoutDestroy(layoutA);
    if (layoutB) cublasLtMatrixLayoutDestroy(layoutB);
    if (layoutC) cublasLtMatrixLayoutDestroy(layoutC);
    if (layoutD) cublasLtMatrixLayoutDestroy(layoutD);
    if (matmulDesc) cublasLtMatmulDescDestroy(matmulDesc);
    cublasLtDestroy(ltHandle);
    return -1;
}
