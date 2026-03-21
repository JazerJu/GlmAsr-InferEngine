/**
 * CUDA Mel Spectrogram Implementation for GLM-ASR
 * Adapted from mel_profile_v3.cu
 * 
 * Target: RTX 5070 Ti (SM120, Blackwell), CUDA 12.8
 * 
 * Input: float *pcm (GPU), int num_samples, float *mel_filters_transposed (GPU)
 * Output: __nv_bfloat16 *mel_out in shape [128, 3000] (pad short audio to 3000 frames)
 * 
 * Parameters: N_FFT=400, HOP=160, N_MELS=128, N_FRAMES=3000
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cufft.h>
#include <cmath>
#include <cub/cub.cuh>
#include <stdio.h>
#include <stdlib.h>
#include "../include/types.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// Mel spectrogram parameters
#define N_FFT 400
#define HOP 160
#define N_MELS 128
#define N_FRAMES 3000
#define N_FFT_HALF (N_FFT / 2 + 1)  // 201 for FFT size 400
#define MAX_SAMPLES (N_FRAMES * HOP + N_FFT)  // Maximum samples for 3000 frames

#define EPS 1e-10f
#define DB_RANGE 8.0f
#define SCALE 4.0f

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// Device mel filters (passed from host)
__device__ float d_mel_filters[N_MELS * N_FFT_HALF];

/* ============================================================================
 * Windowing kernel: Apply Hann window to audio frames
 * ============================================================================ */
__global__ void window_kernel(const float *audio, float *windowed, int num_samples, int n_frames) {
    int f = blockIdx.x;
    int t = threadIdx.x;
    
    if (f >= n_frames || t >= N_FFT) return;
    
    // Periodic Hann window
    float w = 0.5f * (1.0f - cosf(2.0f * M_PI * t / N_FFT));
    int idx = f * HOP + t - N_FFT / 2;
    
    // Pad with zeros if out of bounds
    float val = 0.0f;
    if (idx >= 0 && idx < num_samples) {
        val = audio[idx] * w;
    }
    windowed[f * N_FFT + t] = val;
}

/* ============================================================================
 * Mel spectrogram kernel: Apply mel filterbank to STFT output
 * Uses transposed filters for coalesced memory access
 * ============================================================================ */
__global__ void mel_kernel(const cufftComplex *stft, float *mel, int n_frames) {
    int f = blockIdx.x;
    int m = threadIdx.x;
    
    if (f >= n_frames || m >= N_MELS) return;
    
    float p = 0.0f;
    
    // Unroll loop for better performance
    #pragma unroll 4
    for (int k = 0; k < N_FFT_HALF; k++) {
        float re = stft[f * N_FFT_HALF + k].x;
        float im = stft[f * N_FFT_HALF + k].y;
        
        // Access transposed mel filters: [k * N_MELS + m] for coalesced access
        // Filters are stored as [N_FFT_HALF, N_MELS] = [201, 128]
        p += (re * re + im * im) * d_mel_filters[k * N_MELS + m];
    }
    
    // Store in transposed layout: [m * n_frames + f] for final output
    mel[m * n_frames + f] = log10f(p + EPS);
}

/* ============================================================================
 * Normalization kernel: Normalize mel spectrogram to [0, 1]
 * Uses global max for normalization
 * ============================================================================ */
__global__ void normalize_kernel(float *mel, const float *d_max_ptr, int n_frames) {
    int globalX = blockIdx.x * blockDim.x + threadIdx.x;
    int globalY = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (globalX >= n_frames || globalY >= N_MELS) return;
    
    float max_val = *d_max_ptr;
    int idx = globalY * n_frames + globalX;
    float val = mel[idx];
    
    // Clamping & Normalization
    val = fmaxf(val, max_val - DB_RANGE);
    val = (val + SCALE) / SCALE;
    
    mel[idx] = val;
}

/* ============================================================================
 * Float32 to BF16 conversion kernel
 * ============================================================================ */
__global__ void float_to_bf16_kernel(__nv_bfloat16 *out, const float *in, int n_frames) {
    int globalX = blockIdx.x * blockDim.x + threadIdx.x;
    int globalY = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (globalX >= n_frames || globalY >= N_MELS) return;
    
    int idx = globalY * n_frames + globalX;
    // Output is always [N_MELS, N_FRAMES] = [128, 3000]
    int out_idx = globalY * N_FRAMES + globalX;
    
    out[out_idx] = __float2bfloat16(in[idx]);
}

/* ============================================================================
 * Main mel spectrogram function
 * 
 * Input:
 *   - pcm: float array on GPU, raw audio samples
 *   - num_samples: number of audio samples
 *   - mel_filters_transposed: float array on GPU, shape [N_FFT_HALF, N_MELS] = [201, 128]
 *                           This is the transposed mel filterbank
 * 
 * Output:
 *   - mel_out: bf16 array on GPU, shape [N_MELS, N_FRAMES] = [128, 3000]
 *   - out_frames: actual number of frames computed
 * ============================================================================ */
extern "C"
void mel_spectrogram(const float *pcm, int num_samples,
                     const float *mel_filters_transposed,
                     __nv_bfloat16 *mel_out, int *out_frames) {
    // Calculate number of frames from num_samples
    int n_frames = (num_samples - N_FFT / 2) / HOP;
    if (n_frames < 0) n_frames = 0;
    if (n_frames > N_FRAMES) n_frames = N_FRAMES;
    
    *out_frames = n_frames;
    
    // Copy mel filters to device constant memory
    // Input is [N_FFT_HALF, N_MELS] = [201, 128], we need [N_FFT_HALF * N_MELS]
    CUDA_CHECK(cudaMemcpyToSymbol(d_mel_filters, mel_filters_transposed, 
                                   N_FFT_HALF * N_MELS * sizeof(float)));
    
    // Allocate GPU memory
    float *d_audio = NULL;
    float *d_windowed = NULL;
    cufftComplex *d_stft = NULL;
    float *d_mel = NULL;
    float *d_max = NULL;
    void *d_temp_storage = NULL;
    
    int windowed_size = n_frames * N_FFT * sizeof(float);
    int stft_size = n_frames * N_FFT_HALF * sizeof(cufftComplex);
    int mel_size = N_MELS * n_frames * sizeof(float);
    
    CUDA_CHECK(cudaMalloc(&d_audio, MAX_SAMPLES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_windowed, windowed_size));
    CUDA_CHECK(cudaMalloc(&d_stft, stft_size));
    CUDA_CHECK(cudaMalloc(&d_mel, mel_size));
    CUDA_CHECK(cudaMalloc(&d_max, sizeof(float)));
    
    // Copy audio to GPU
    // Pad with zeros if needed
    CUDA_CHECK(cudaMemset(d_audio, 0, MAX_SAMPLES * sizeof(float)));
    int copy_samples = num_samples < MAX_SAMPLES ? num_samples : MAX_SAMPLES;
    CUDA_CHECK(cudaMemcpy(d_audio, pcm, copy_samples * sizeof(float), cudaMemcpyDeviceToDevice));
    
    // CUB temp storage for max reduction
    size_t temp_storage_bytes = 0;
    cub::DeviceReduce::Max(d_temp_storage, temp_storage_bytes, d_mel, d_max, N_MELS * n_frames);
    CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    
    // Create cuFFT plan for R2C FFT
    cufftHandle plan;
    int n[] = {N_FFT};
    cufftPlanMany(&plan, 1, n, NULL, 1, N_FFT, NULL, 1, N_FFT_HALF, CUFFT_R2C, n_frames);
    
    // ========== Kernel Pipeline ==========
    
    // 1. Windowing: apply Hann window to each frame
    window_kernel<<<n_frames, N_FFT>>>(d_audio, d_windowed, num_samples, n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 2. FFT: R2C transform
    cufftExecR2C(plan, (cufftReal *)d_windowed, d_stft);
    CUDA_CHECK(cudaGetLastError());
    
    // 3. Mel filterbank: apply mel filters to STFT magnitude squared
    mel_kernel<<<n_frames, N_MELS>>>(d_stft, d_mel, n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 4. Find global max for normalization
    size_t temp_bytes = temp_storage_bytes;
    cub::DeviceReduce::Max(d_temp_storage, temp_bytes, d_mel, d_max, N_MELS * n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 5. Normalize mel spectrogram
    dim3 norm_block(32, 8);
    dim3 norm_grid((n_frames + norm_block.x - 1) / norm_block.x, 
                   (N_MELS + norm_block.y - 1) / norm_block.y);
    normalize_kernel<<<norm_grid, norm_block>>>(d_mel, d_max, n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 6. Convert float32 to bf16 and output
    // Output is always [N_MELS, N_FRAMES] = [128, 3000]
    dim3 conv_block(32, 8);
    dim3 conv_grid((n_frames + conv_block.x - 1) / conv_block.x,
                   (N_MELS + conv_block.y - 1) / conv_block.y);
    float_to_bf16_kernel<<<conv_grid, conv_block>>>(mel_out, d_mel, n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // ========== Cleanup ==========
    CUDA_CHECK(cudaFree(d_audio));
    CUDA_CHECK(cudaFree(d_windowed));
    CUDA_CHECK(cudaFree(d_stft));
    CUDA_CHECK(cudaFree(d_mel));
    CUDA_CHECK(cudaFree(d_max));
    CUDA_CHECK(cudaFree(d_temp_storage));
    cufftDestroy(plan);
}
