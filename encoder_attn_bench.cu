#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "include/cuda_kernels.h"

#define MAX_BENCH_SEQS 64

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--seqs CSV] [--warmup N] [--iters N] "
            "[--hidden N] [--heads N] [--head-dim N]\n"
            "Example: %s --seqs 512,768,1024,1280,1499 --warmup 20 --iters 100\n",
            prog, prog);
}

static int parse_int_arg(const char *s, int *out) {
    char *endptr = NULL;
    long v;

    if (s == NULL || s[0] == '\0' || out == NULL) {
        return 0;
    }

    v = strtol(s, &endptr, 10);
    if (endptr == s || *endptr != '\0' || v <= 0 || v > 1000000L) {
        return 0;
    }

    *out = (int)v;
    return 1;
}

static int parse_seq_csv(const char *csv, int *out, int max_out) {
    char *buf = NULL;
    char *saveptr = NULL;
    char *tok;
    int n = 0;

    if (csv == NULL || out == NULL || max_out <= 0) {
        return 0;
    }

    buf = strdup(csv);
    if (buf == NULL) {
        return 0;
    }

    for (tok = strtok_r(buf, ",", &saveptr);
         tok != NULL && n < max_out;
         tok = strtok_r(NULL, ",", &saveptr)) {
        int seq = 0;
        if (!parse_int_arg(tok, &seq)) {
            continue;
        }
        out[n++] = seq;
    }

    free(buf);
    return n;
}

int main(int argc, char **argv) {
    const char *seq_csv = "512,768,1024,1280,1499";
    int warmup = 20;
    int iters = 100;
    int hidden = 1280;
    int heads = 20;
    int head_dim = 64;
    int seq_lens[MAX_BENCH_SEQS];
    int n_seq_lens;
    cublasHandle_t handle = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seqs") == 0 && i + 1 < argc) {
            seq_csv = argv[++i];
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &warmup)) {
                fprintf(stderr, "Invalid --warmup\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &iters)) {
                fprintf(stderr, "Invalid --iters\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &hidden)) {
                fprintf(stderr, "Invalid --hidden\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--heads") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &heads)) {
                fprintf(stderr, "Invalid --heads\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--head-dim") == 0 && i + 1 < argc) {
            if (!parse_int_arg(argv[++i], &head_dim)) {
                fprintf(stderr, "Invalid --head-dim\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    n_seq_lens = parse_seq_csv(seq_csv, seq_lens, MAX_BENCH_SEQS);
    if (n_seq_lens <= 0) {
        fprintf(stderr, "No valid seq lens parsed from --seqs\n");
        return 1;
    }

    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cublasCreate failed\n");
        return 1;
    }

    fprintf(stderr,
            "Running encoder attention bench: hidden=%d heads=%d head_dim=%d warmup=%d iters=%d seqs=%s\n",
            hidden, heads, head_dim, warmup, iters, seq_csv);

    encoder_attention_microbench((void *)handle,
                                 hidden, heads, head_dim,
                                 seq_lens, n_seq_lens,
                                 warmup, iters);

    cublasDestroy(handle);
    return 0;
}
