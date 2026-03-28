/**
 * CUDA Mel Spectrogram Implementation for GLM-ASR
 * Adapted from mel_profile_v3.cu
 * 
 * Target: RTX 5070 Ti (SM120, Blackwell), CUDA 12.8
 * 
 * Input: float *pcm (GPU), int num_samples, float *mel_filters_transposed (GPU)
 * Output: __nv_bfloat16 *mel_out in shape [128, n_frames] (n_frames computed from num_samples)
 * 
 * Parameters: N_FFT=400, HOP=160, N_MELS=128, max N_FRAMES=3000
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
#define MAX_SAMPLES (N_FRAMES * HOP + N_FFT)  // Capacity cap (unused at runtime now)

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

// Persistent mel workspace buffers
static float *mel_d_windowed = NULL;
static cufftComplex *mel_d_stft = NULL;
static float *mel_d_mel = NULL;
static float *mel_d_max = NULL;
static void *mel_d_cub_temp = NULL;
static size_t mel_cub_temp_bytes = 0;
static bool mel_buffers_allocated = false;

static void mel_allocate_buffers() {
    if (mel_buffers_allocated) return;

    CUDA_CHECK(cudaMalloc(&mel_d_windowed, (size_t)N_FRAMES * N_FFT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&mel_d_stft, (size_t)N_FRAMES * N_FFT_HALF * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&mel_d_mel, (size_t)N_MELS * N_FRAMES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&mel_d_max, sizeof(float)));

    mel_d_cub_temp = NULL;
    mel_cub_temp_bytes = 0;
    cub::DeviceReduce::Max(mel_d_cub_temp, mel_cub_temp_bytes,
                           mel_d_mel, mel_d_max, N_MELS * N_FRAMES);
    CUDA_CHECK(cudaMalloc(&mel_d_cub_temp, mel_cub_temp_bytes));
    mel_buffers_allocated = true;
}

extern "C" void mel_cleanup() {
    if (!mel_buffers_allocated) return;

    cudaFree(mel_d_windowed);
    cudaFree(mel_d_stft);
    cudaFree(mel_d_mel);
    cudaFree(mel_d_max);
    cudaFree(mel_d_cub_temp);
    mel_d_windowed = NULL;
    mel_d_stft = NULL;
    mel_d_mel = NULL;
    mel_d_max = NULL;
    mel_d_cub_temp = NULL;
    mel_cub_temp_bytes = 0;
    mel_buffers_allocated = false;
}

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
    // Output pitch matches actual n_frames (not max capacity)
    int out_idx = globalY * n_frames + globalX;
    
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
 *   - mel_out: bf16 array on GPU, shape [N_MELS, n_frames]
 *   - out_frames: actual number of frames computed (≤ N_FRAMES)
 * ============================================================================ */
extern "C"
void mel_spectrogram(const float *pcm, int num_samples,
                     const float *mel_filters_transposed,
                     __nv_bfloat16 *mel_out, int *out_frames) {
    mel_allocate_buffers();

    // Calculate actual number of frames from input length
    // Standard STFT: n_frames = floor((num_samples - N_FFT) / HOP) + 1
    int n_frames = (num_samples >= N_FFT) ? (num_samples - N_FFT) / HOP + 1 : 1;
    if (n_frames > N_FRAMES) n_frames = N_FRAMES;  // cap at max capacity
    
    *out_frames = n_frames;
    
    // Copy mel filters to device constant memory
    // Input is [N_FFT_HALF, N_MELS] = [201, 128], we need [N_FFT_HALF * N_MELS]
    CUDA_CHECK(cudaMemcpyToSymbol(d_mel_filters, mel_filters_transposed, 
                                   N_FFT_HALF * N_MELS * sizeof(float)));
    
    // Create cuFFT plan for R2C FFT
    cufftHandle plan;
    int n[] = {N_FFT};
    cufftPlanMany(&plan, 1, n, NULL, 1, N_FFT, NULL, 1, N_FFT_HALF, CUFFT_R2C, n_frames);
    
    // ========== Kernel Pipeline ==========
    
    // 1. Windowing: apply Hann window to each frame
    window_kernel<<<n_frames, N_FFT>>>(pcm, mel_d_windowed, num_samples, n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 2. FFT: R2C transform
    cufftExecR2C(plan, (cufftReal *)mel_d_windowed, mel_d_stft);
    CUDA_CHECK(cudaGetLastError());
    
    // 3. Mel filterbank: apply mel filters to STFT magnitude squared
    mel_kernel<<<n_frames, N_MELS>>>(mel_d_stft, mel_d_mel, n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 4. Find global max for normalization
    size_t temp_bytes = mel_cub_temp_bytes;
    cub::DeviceReduce::Max(mel_d_cub_temp, temp_bytes, mel_d_mel, mel_d_max, N_MELS * n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 5. Normalize mel spectrogram
    dim3 norm_block(32, 8);
    dim3 norm_grid((n_frames + norm_block.x - 1) / norm_block.x, 
                   (N_MELS + norm_block.y - 1) / norm_block.y);
    normalize_kernel<<<norm_grid, norm_block>>>(mel_d_mel, mel_d_max, n_frames);
    CUDA_CHECK(cudaGetLastError());
    
    // 6. Convert float32 to bf16 and output
    dim3 conv_block(32, 8);
    dim3 conv_grid((n_frames + conv_block.x - 1) / conv_block.x,
                   (N_MELS + conv_block.y - 1) / conv_block.y);
    float_to_bf16_kernel<<<conv_grid, conv_block>>>(mel_out, mel_d_mel, n_frames);
    CUDA_CHECK(cudaGetLastError());

    cufftDestroy(plan);
}
