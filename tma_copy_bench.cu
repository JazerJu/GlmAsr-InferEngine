#define __cccl_lib_experimental_ctk12_cp_async_exposure 1
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda/barrier>

#include <cstdio>
#include <cstdlib>
#include <cstdint>

#if defined(__CUDACC__)
#pragma nv_diag_suppress 20054
#endif

#define CHECK_CUDA(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

#define CHECK_CU(call) do { \
    CUresult err__ = (call); \
    if (err__ != CUDA_SUCCESS) { \
        const char *msg__ = NULL; \
        cuGetErrorString(err__, &msg__); \
        fprintf(stderr, "CUDA driver error %s:%d: %s\n", __FILE__, __LINE__, msg__ ? msg__ : "unknown"); \
        exit(1); \
    } \
} while (0)

#define HEAD_DIM 64
#define MAX_COLS 4096
#define THREADS 128

using barrier_t = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

template<int TILE_K>
__global__ void cp_async_pair_kernel(const uint16_t *k, const uint16_t *v, unsigned *out, int iters) {
    __shared__ __align__(16) uint16_t sh_k[TILE_K][HEAD_DIM];
    __shared__ __align__(16) uint16_t sh_v[TILE_K][HEAD_DIM];
    constexpr int vecs = TILE_K * HEAD_DIM / 8;
    unsigned acc = 0;

    for (int iter = 0; iter < iters; iter++) {
        int col = (iter * TILE_K) & (MAX_COLS - TILE_K);
        const uint4 *k4 = reinterpret_cast<const uint4 *>(k + col * HEAD_DIM);
        const uint4 *v4 = reinterpret_cast<const uint4 *>(v + col * HEAD_DIM);
        uint4 *sk4 = reinterpret_cast<uint4 *>(&sh_k[0][0]);
        uint4 *sv4 = reinterpret_cast<uint4 *>(&sh_v[0][0]);
        for (int idx = threadIdx.x; idx < vecs; idx += blockDim.x) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"((unsigned)__cvta_generic_to_shared(sk4 + idx)), "l"(k4 + idx));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                         "r"((unsigned)__cvta_generic_to_shared(sv4 + idx)), "l"(v4 + idx));
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        acc += sh_k[threadIdx.x & (TILE_K - 1)][(threadIdx.x * 17) & (HEAD_DIM - 1)];
        acc += sh_v[threadIdx.x & (TILE_K - 1)][(threadIdx.x * 19) & (HEAD_DIM - 1)];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[blockIdx.x] = acc;
    }
}

template<int TILE_K>
__global__ void tma_pair_kernel(const CUtensorMap *k_map, const CUtensorMap *v_map, unsigned *out, int iters) {
    __shared__ __align__(16) uint16_t sh_k[TILE_K][HEAD_DIM];
    __shared__ __align__(16) uint16_t sh_v[TILE_K][HEAD_DIM];
    __shared__ barrier_t bar;
    if (threadIdx.x == 0) {
        init(&bar, blockDim.x);
    }
    __syncthreads();

    unsigned acc = 0;
    for (int iter = 0; iter < iters; iter++) {
        int col = (iter * TILE_K) & (MAX_COLS - TILE_K);
        if (threadIdx.x == 0) {
            cuda::device::barrier_expect_tx(bar, TILE_K * HEAD_DIM * (int)sizeof(uint16_t) * 2);
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sh_k[0][0], k_map, 0, col, bar);
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sh_v[0][0], v_map, 0, col, bar);
        }
        bar.arrive_and_wait();
        acc += sh_k[threadIdx.x & (TILE_K - 1)][(threadIdx.x * 17) & (HEAD_DIM - 1)];
        acc += sh_v[threadIdx.x & (TILE_K - 1)][(threadIdx.x * 19) & (HEAD_DIM - 1)];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[blockIdx.x] = acc;
    }
}

static void encode_tma_map(CUtensorMap *map, const uint16_t *ptr, int tile_k) {
    cuuint64_t global_dim[2] = {HEAD_DIM, MAX_COLS};
    cuuint64_t global_stride[1] = {HEAD_DIM * sizeof(uint16_t)};
    cuuint32_t box_dim[2] = {HEAD_DIM, (cuuint32_t)tile_k};
    cuuint32_t element_stride[2] = {1, 1};
    CHECK_CU(cuTensorMapEncodeTiled(map,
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
                                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

template<int TILE_K>
static float run_cp_async(const uint16_t *k, const uint16_t *v, unsigned *out, int iters) {
    cudaEvent_t start, stop;
    float ms = 0.0f;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    cp_async_pair_kernel<TILE_K><<<1, THREADS>>>(k, v, out, 100);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start));
    cp_async_pair_kernel<TILE_K><<<1, THREADS>>>(k, v, out, iters);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return ms * 1000.0f / (float)iters;
}

template<int TILE_K>
static float run_tma(const CUtensorMap *k_map, const CUtensorMap *v_map, unsigned *out, int iters) {
    cudaEvent_t start, stop;
    float ms = 0.0f;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    tma_pair_kernel<TILE_K><<<1, THREADS>>>(k_map, v_map, out, 100);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start));
    tma_pair_kernel<TILE_K><<<1, THREADS>>>(k_map, v_map, out, iters);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return ms * 1000.0f / (float)iters;
}

template<int TILE_K>
static void bench_tile(const uint16_t *k, const uint16_t *v, unsigned *out, int iters) {
    CUtensorMap h_k_map, h_v_map;
    CUtensorMap *d_k_map = NULL;
    CUtensorMap *d_v_map = NULL;
    encode_tma_map(&h_k_map, k, TILE_K);
    encode_tma_map(&h_v_map, v, TILE_K);
    CHECK_CUDA(cudaMalloc(&d_k_map, sizeof(CUtensorMap)));
    CHECK_CUDA(cudaMalloc(&d_v_map, sizeof(CUtensorMap)));
    CHECK_CUDA(cudaMemcpy(d_k_map, &h_k_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v_map, &h_v_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice));

    float cp_us = run_cp_async<TILE_K>(k, v, out, iters);
    float tma_us = run_tma<TILE_K>(d_k_map, d_v_map, out, iters);
    int bytes = TILE_K * HEAD_DIM * (int)sizeof(uint16_t) * 2;
    fprintf(stderr,
            "TMA_COPY_BENCH tile_k=%d bytes=%d cp_async_us=%.4f tma_us=%.4f tma_vs_cp=%.3fx cp_GBps=%.1f tma_GBps=%.1f\n",
            TILE_K,
            bytes,
            cp_us,
            tma_us,
            cp_us / tma_us,
            (float)bytes / cp_us / 1000.0f,
            (float)bytes / tma_us / 1000.0f);

    CHECK_CUDA(cudaFree(d_k_map));
    CHECK_CUDA(cudaFree(d_v_map));
}

int main(int argc, char **argv) {
    int iters = 20000;
    if (argc > 1) {
        iters = atoi(argv[1]);
        if (iters <= 0) {
            iters = 20000;
        }
    }

    CHECK_CU(cuInit(0));
    uint16_t *k = NULL;
    uint16_t *v = NULL;
    unsigned *out = NULL;
    size_t bytes = (size_t)HEAD_DIM * MAX_COLS * sizeof(uint16_t);
    CHECK_CUDA(cudaMalloc(&k, bytes));
    CHECK_CUDA(cudaMalloc(&v, bytes));
    CHECK_CUDA(cudaMalloc(&out, sizeof(unsigned)));
    CHECK_CUDA(cudaMemset(k, 1, bytes));
    CHECK_CUDA(cudaMemset(v, 2, bytes));

    fprintf(stderr, "TMA_COPY_BENCH iters=%d head_dim=%d max_cols=%d threads=%d\n", iters, HEAD_DIM, MAX_COLS, THREADS);
    bench_tile<16>(k, v, out, iters);
    bench_tile<32>(k, v, out, iters);
    bench_tile<64>(k, v, out, iters);

    CHECK_CUDA(cudaFree(k));
    CHECK_CUDA(cudaFree(v));
    CHECK_CUDA(cudaFree(out));
    return 0;
}
