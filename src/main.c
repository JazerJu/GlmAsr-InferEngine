#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "engine.h"
#include "types.h"

static void usage(const char *prog) {
    fprintf(stderr, "Usage: %s --model DIR --audio FILE --mel-filters FILE\n", prog);
    exit(1);
}

int main(int argc, char *argv[]) {
    const char *model_dir = NULL;
    const char *audio_path = NULL;
    const char *mel_filters_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (strcmp(argv[i], "--audio") == 0 && i + 1 < argc) {
            audio_path = argv[++i];
        } else if (strcmp(argv[i], "--mel-filters") == 0 && i + 1 < argc) {
            mel_filters_path = argv[++i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
        }
    }

    if (!model_dir || !audio_path || !mel_filters_path) {
        usage(argv[0]);
    }

    FILE *f = fopen(audio_path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: Cannot open audio file: %s\n", audio_path);
        return 1;
    }

    fseek(f, 0, SEEK_END);
    long audio_len = ftell(f);
    fseek(f, 0, SEEK_SET);

    int num_samples = audio_len / sizeof(float);
    float *pcm = malloc(audio_len);
    if (!pcm) {
        fprintf(stderr, "ERROR: Failed to allocate PCM buffer\n");
        fclose(f);
        return 1;
    }

    if (fread(pcm, sizeof(float), num_samples, f) != (size_t)num_samples) {
        fprintf(stderr, "ERROR: Failed to read PCM data\n");
        free(pcm);
        fclose(f);
        return 1;
    }
    fclose(f);

    fprintf(stderr, "Loaded audio: %d samples (%.2f seconds)\n", num_samples, num_samples / 16000.0f);

    Engine eng;
    memset(&eng, 0, sizeof(Engine));

    if (engine_init(&eng, model_dir) != 0) {
        fprintf(stderr, "ERROR: Failed to initialize engine\n");
        free(pcm);
        return 1;
    }

    FILE *mf = fopen(mel_filters_path, "rb");
    if (!mf) {
        fprintf(stderr, "ERROR: Cannot open mel filters: %s\n", mel_filters_path);
        engine_free(&eng);
        free(pcm);
        return 1;
    }

    fseek(mf, 0, SEEK_END);
    long mf_len = ftell(mf);
    fseek(mf, 0, SEEK_SET);

    int mel_rows = mf_len / sizeof(float) / 128;
    float *mel_host = malloc(mf_len);
    fread(mel_host, 1, mf_len, mf);
    fclose(mf);

    cudaMalloc(&eng.mel_filters.data, mf_len);
    cudaMemcpy(eng.mel_filters.data, mel_host, mf_len, cudaMemcpyHostToDevice);
    free(mel_host);

    eng.mel_filters.dtype = DTYPE_FP32;
    eng.mel_filters.ndim = 2;
    eng.mel_filters.shape[0] = mel_rows;
    eng.mel_filters.shape[1] = 128;
    eng.mel_filters.nbytes = mf_len;

    fprintf(stderr, "Loaded mel filters: %d x 128\n", mel_rows);

    char *text = engine_transcribe(&eng, pcm, num_samples);

    fprintf(stderr, "%s\n", text);

    free(text);
    engine_free(&eng);
    free(pcm);

    return 0;
}
