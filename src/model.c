#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "model.h"
#include "safetensors.h"
#include "types.h"
#include "cuda_kernels.h"

/* Minimal JSON helpers (same style as safetensors.c) */
static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

static int64_t parse_json_int(const char *p, const char **end_out) {
    int64_t val = 0;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    while (*p >= '0' && *p <= '9') {
        val = val * 10 + (*p - '0');
        p++;
    }
    *end_out = p;
    return neg ? -val : val;
}

/* Parse nested object key:value */
static int64_t parse_nested_int(const char *p, const char *key, const char **end_out) {
    int depth = 0;
    while (*p) {
        if (*p == '{') { depth++; p++; continue; }
        if (*p == '}') { if (depth <= 1) break; depth--; p++; continue; }
        if (depth == 1 && *p == '"') {
            p++;
            int key_len = strlen(key);
            if (strncmp(p, key, key_len) == 0 && p[key_len] == '"') {
                p += key_len + 1;
                while (*p == ' ' || *p == ':') p++;
                return parse_json_int(p, end_out);
            }
            while (*p && *p != '"') p++;
            if (*p == '"') p++;
            continue;
        }
        p++;
    }
    *end_out = p;
    return 0;
}

void model_config_from_json(const char *path, ModelConfig *cfg) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "ERROR: Cannot open %s\n", path);
        exit(1);
    }

    /* Read entire file */
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *json = malloc(len + 1);
    fread(json, 1, len, f);
    json[len] = '\0';
    fclose(f);

    const char *p = json;

    /* Extract top-level values */
    p = skip_ws(p);

    const char *ati = strstr(json, "\"audio_token_id\"");
    if (ati) {
        ati += 16;
        ati = skip_ws(ati);
        if (*ati == ':') ati++;
        ati = skip_ws(ati);
        cfg->audio_token_id = (int)parse_json_int(ati, &ati);
    }
    const char *vs = strstr(json, "\"vocab_size\"");
    if (vs) {
        vs += 12;
        vs = skip_ws(vs);
        if (*vs == ':') vs++;
        vs = skip_ws(vs);
        cfg->vocab_size = (int)parse_json_int(vs, &vs);
    }

    /* Parse audio_config */
    const char *ac = strstr(json, "\"audio_config\"");
    if (ac) {
        const char *sec = strchr(ac, '{');
        const char *tmp;
        if (sec) {
            cfg->enc_hidden = (int)parse_nested_int(sec, "hidden_size", &tmp);
            cfg->enc_layers = (int)parse_nested_int(sec, "num_hidden_layers", &tmp);
            cfg->enc_heads = (int)parse_nested_int(sec, "num_attention_heads", &tmp);
            cfg->enc_head_dim = (int)parse_nested_int(sec, "head_dim", &tmp);
            cfg->enc_ffn = (int)parse_nested_int(sec, "intermediate_size", &tmp);
            cfg->num_mel_bins = (int)parse_nested_int(sec, "num_mel_bins", &tmp);
            cfg->max_audio_frames = (int)parse_nested_int(sec, "max_position_embeddings", &tmp);
        }
    }

    /* Parse text_config */
    const char *tc = strstr(json, "\"text_config\"");
    if (tc) {
        const char *sec = strchr(tc, '{');
        const char *tmp;
        if (sec) {
            cfg->dec_hidden = (int)parse_nested_int(sec, "hidden_size", &tmp);
            cfg->dec_layers = (int)parse_nested_int(sec, "num_hidden_layers", &tmp);
            cfg->dec_heads = (int)parse_nested_int(sec, "num_attention_heads", &tmp);
            cfg->dec_kv_heads = (int)parse_nested_int(sec, "num_key_value_heads", &tmp);
            cfg->dec_head_dim = (int)parse_nested_int(sec, "head_dim", &tmp);
            cfg->dec_ffn = (int)parse_nested_int(sec, "intermediate_size", &tmp);
            cfg->vocab_size = (int)parse_nested_int(sec, "vocab_size", &tmp);
        }
    }

    /* eos_token_id is an array in text_config */
    p = strstr(json, "\"eos_token_id\"");
    if (p) {
        p = strchr(p, '[');
        if (p) {
            p++;
            p = skip_ws(p);
            cfg->eos_ids[0] = (int)parse_json_int(p, &p);
            p = skip_ws(p);
            if (*p == ',') p++;
            p = skip_ws(p);
            cfg->eos_ids[1] = (int)parse_json_int(p, &p);
            p = skip_ws(p);
            if (*p == ',') p++;
            p = skip_ws(p);
            cfg->eos_ids[2] = (int)parse_json_int(p, &p);
            cfg->eos_ids[3] = -1;
        }
    }

    /* Set defaults not in config */
    cfg->proj_mid = 4096;
    cfg->max_audio_frames = 3000;
    cfg->pad_token_id = cfg->audio_token_id;
    cfg->max_new_tokens = 500;

    free(json);

    printf("Model config loaded:\n");
    printf("  Encoder: hidden=%d, layers=%d, heads=%d, ffn=%d\n",
           cfg->enc_hidden, cfg->enc_layers, cfg->enc_heads, cfg->enc_ffn);
    printf("  Decoder: hidden=%d, layers=%d, heads=%d, kv_heads=%d, ffn=%d\n",
           cfg->dec_hidden, cfg->dec_layers, cfg->dec_heads, cfg->dec_kv_heads, cfg->dec_ffn);
    printf("  Vocab: %d, audio_token: %d, pad_token: %d\n",
           cfg->vocab_size, cfg->audio_token_id, cfg->pad_token_id);
}

/* Swizzle all FP8 (DTYPE_FP8) weight_scale tensors in the weight store.
 * This applies the same swizzle_blockscale permutation as vLLM's CUTLASS kernel. */
static void swizzle_fp8_weights(WeightStore *ws) {
    for (int i = 0; i < ws->count; i++) {
        Tensor *t = &ws->tensors[i];
        if (t->dtype != DTYPE_FP8) continue;
        if (t->ndim != 2) continue;

        int N = (int)t->shape[0];
        int K_blocks = (int)t->shape[1];

        int N_padded = ((N + 127) / 128) * 128;
        int K_padded = ((K_blocks + 3) / 4) * 4;
        int64_t new_shape[2] = {N_padded, K_padded};
        size_t new_nbytes = (size_t)N_padded * K_padded;

        uint8_t *swizzled = NULL;
        cudaError_t err = cudaMalloc((void **)&swizzled, new_nbytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "cudaMalloc failed for swizzled scale: %s\n",
                    cudaGetErrorString(err));
            continue;
        }

        swizzle_weight_scale(swizzled, (uint8_t *)t->data, N, K_blocks);

        cudaFree(t->data);
        t->data = swizzled;
        t->shape[0] = new_shape[0];
        t->shape[1] = new_shape[1];
        t->ndim = 2;
        t->nbytes = new_nbytes;
    }
}

int model_load(Model *m, const char *model_dir) {
    char path[512];

    /* Build config.json path */
    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    model_config_from_json(path, &m->cfg);

    /* Build model.safetensors path */
    snprintf(path, sizeof(path), "%s/model.safetensors", model_dir);
    if (safetensors_load(path, &m->ws) != 0) {
        fprintf(stderr, "ERROR: Failed to load safetensors\n");
        return -1;
    }

    /* Swizzle FP8 weight scales to match CUTLASS kernel layout */
    /* DISABLED - causes wrong output: swizzle_fp8_weights(&m->ws); */

    /* Create cuBLAS handle */
    cublasHandle_t handle;
    cublasCreate(&handle);
    m->cublas = (void*)handle;

    /* Allocate dequant buffer: largest FP4 weight after dequant
     * gate_proj [6144, 2048] -> 6144*2048*2 = 25MB
     * Add margin for prequant_tmp: max_seq (1024) * max_dim (6144) * 2 = 12MB */
    size_t dequant_size = (size_t)m->cfg.dec_ffn * m->cfg.dec_hidden * sizeof(bf16_t) + 
                          1024 * (size_t)m->cfg.dec_ffn * sizeof(bf16_t);
    cudaMalloc(&m->dequant_buf.data, dequant_size);
    m->dequant_buf.dtype = DTYPE_BF16;
    m->dequant_buf.ndim = 2;
    m->dequant_buf.shape[0] = m->cfg.dec_ffn;
    m->dequant_buf.shape[1] = m->cfg.dec_hidden;
    m->dequant_buf.nbytes = dequant_size;

    /* Allocate KV cache: max 1024 tokens */
    kv_cache_alloc(&m->kv, &m->cfg, 1024);

    return 0;
}

void model_free(Model *m) {
    /* Free weight store */
    safetensors_free(&m->ws);

    /* Destroy cuBLAS handle */
    if (m->cublas) {
        cublasDestroy((cublasHandle_t)m->cublas);
        m->cublas = NULL;
    }

    /* Free dequant buffer */
    if (m->dequant_buf.data) {
        cudaFree(m->dequant_buf.data);
        m->dequant_buf.data = NULL;
    }

    /* Free KV cache */
    kv_cache_free(&m->kv);
}
