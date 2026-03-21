#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "engine.h"
#include "model.h"
#include "tokenizer.h"
#include "types.h"
#include "cuda_kernels.h"

int engine_init(Engine *eng, const char *model_dir) {
    eng->model = calloc(1, sizeof(Model));
    if (!eng->model) return -1;

    if (model_load(eng->model, model_dir) != 0) {
        free(eng->model);
        return -1;
    }

    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
    eng->tok = tokenizer_load(tok_path);
    if (!eng->tok) {
        fprintf(stderr, "WARNING: Failed to load tokenizer, continuing anyway\n");
    }

    memset(&eng->mel_filters, 0, sizeof(Tensor));

    return 0;
}

void engine_free(Engine *eng) {
    if (eng->model) {
        model_free(eng->model);
        free(eng->model);
        eng->model = NULL;
    }

    if (eng->tok) {
        tokenizer_free(eng->tok);
        eng->tok = NULL;
    }

    if (eng->mel_filters.data) {
        cudaFree(eng->mel_filters.data);
        memset(&eng->mel_filters, 0, sizeof(Tensor));
    }
}

static int is_eos(int token, const ModelConfig *cfg) {
    for (int i = 0; i < 4; i++) {
        if (cfg->eos_ids[i] < 0) break;
        if (token == cfg->eos_ids[i]) return 1;
    }
    return 0;
}

char *engine_transcribe(Engine *eng, const float *pcm, int num_samples) {
    Model *m = eng->model;
    cublasHandle_t handle = (cublasHandle_t)m->cublas;
    ModelConfig *cfg = &m->cfg;
    WeightStore *ws = &m->ws;
    fprintf(stderr, "engine_transcribe: samples=%d, enc_hidden=%d, vocab=%d\n",
            num_samples, cfg->enc_hidden, cfg->vocab_size);

    float *d_pcm = NULL;
    cudaError_t err;
    err = cudaMalloc((void**)&d_pcm, num_samples * sizeof(float));
    fprintf(stderr, "cudaMalloc d_pcm: %s\n", cudaGetErrorString(err));
    err = cudaMemcpy(d_pcm, pcm, num_samples * sizeof(float), cudaMemcpyHostToDevice);
    fprintf(stderr, "cudaMemcpy d_pcm: %s\n", cudaGetErrorString(err));

    int n_frames = 0;
    bf16_t *d_mel = NULL;
    cudaMalloc((void**)&d_mel, cfg->num_mel_bins * cfg->max_audio_frames * sizeof(bf16_t));

    fprintf(stderr, "calling mel_spectrogram: pcm=%p, mel_filters=%p, mel_out=%p\n",
            (void*)d_pcm, eng->mel_filters.data, (void*)d_mel);
    mel_spectrogram(d_pcm, num_samples,
                    (const float *)eng->mel_filters.data,
                    (void*)d_mel, &n_frames);
    fprintf(stderr, "mel done: n_frames=%d\n", n_frames);

    cudaFree(d_pcm);
    d_pcm = NULL;

    printf("Mel spectrogram: %d frames\n", n_frames);

    fprintf(stderr, "Starting conv layers...\n");
    Tensor *conv1_w = ws_get(ws, "audio_tower.conv1.weight");
    Tensor *conv1_b = ws_get(ws, "audio_tower.conv1.bias");
    fprintf(stderr, "conv1_w=%p conv1_b=%p\n", (void*)(conv1_w ? conv1_w->data : NULL), (void*)(conv1_b ? conv1_b->data : NULL));
    Tensor *conv2_w = ws_get(ws, "audio_tower.conv2.weight");
    Tensor *conv2_b = ws_get(ws, "audio_tower.conv2.bias");

    int conv1_out_len = n_frames;
    bf16_t *d_conv1_out = NULL;
    size_t conv1_size = (size_t)cfg->enc_hidden * conv1_out_len * sizeof(bf16_t);
    fprintf(stderr, "conv1 alloc: %zu bytes (%d x %d)\n", conv1_size, cfg->enc_hidden, conv1_out_len);
    err = cudaMalloc((void**)&d_conv1_out, conv1_size);
    fprintf(stderr, "conv1 malloc: %s, ptr=%p\n", cudaGetErrorString(err), (void*)d_conv1_out);
    fprintf(stderr, "conv1d_forward: in_ch=%d, out_ch=%d, seq=%d\n", cfg->num_mel_bins, cfg->enc_hidden, n_frames);
    conv1d_forward((void*)d_conv1_out, (void*)d_mel,
                   conv1_w->data, conv1_b->data,
                   cfg->num_mel_bins, cfg->enc_hidden, n_frames, 3, 1, 1);
    err = cudaDeviceSynchronize();
    fprintf(stderr, "conv1 sync: %s\n", cudaGetErrorString(err));
    gelu_inplace((void*)d_conv1_out, cfg->enc_hidden * conv1_out_len);
    err = cudaDeviceSynchronize();
    fprintf(stderr, "gelu sync: %s\n", cudaGetErrorString(err));
    cudaFree(d_mel);

    fprintf(stderr, "conv1 done, starting conv2...\n");
    int conv2_out_len = (conv1_out_len + 2 * 1 - 3) / 2 + 1;
    fprintf(stderr, "  DEBUG: conv1_out_len=%d conv2_out_len=%d\n", conv1_out_len, conv2_out_len);
    bf16_t *d_conv2_out = NULL;
    cudaMalloc((void**)&d_conv2_out, cfg->enc_hidden * conv2_out_len * sizeof(bf16_t));
    conv1d_forward((void*)d_conv2_out, (void*)d_conv1_out,
                   conv2_w->data, conv2_b->data,
                   cfg->enc_hidden, cfg->enc_hidden, conv1_out_len, 3, 2, 1);
    gelu_inplace((void*)d_conv2_out, cfg->enc_hidden * conv2_out_len);
    fprintf(stderr, "gelu conv2 done\n");
    fflush(stderr);
    cudaFree(d_conv1_out);
    fprintf(stderr, "conv1_out freed\n");
    fflush(stderr);

    int enc_seq_len = conv2_out_len;
    bf16_t *encoder_out = NULL;
    cudaMalloc((void**)&encoder_out, enc_seq_len * cfg->enc_hidden * sizeof(bf16_t));
    fprintf(stderr, "  transpose: enc_seq_len=%d enc_hidden=%d\n", enc_seq_len, cfg->enc_hidden);
    fflush(stderr);
    transpose_2d((void*)encoder_out, (void*)d_conv2_out, cfg->enc_hidden, enc_seq_len);
    fprintf(stderr, "  transpose done\n");
    fflush(stderr);
    cudaFree(d_conv2_out);
    fprintf(stderr, "  conv2_out freed\n");
    fflush(stderr);

    printf("Encoder input: [%d, %d]\n", enc_seq_len, cfg->enc_hidden);
    /* Debug: encoder input (after conv+transpose) first 4 values */
    {
        uint16_t hi[4];
        cudaMemcpy(hi, encoder_out, 4*sizeof(uint16_t), cudaMemcpyDeviceToHost);
        fprintf(stderr, "DEBUG enc_input[0,:4]:");
        for (int i = 0; i < 4; i++) {
            uint32_t f = (uint32_t)hi[i] << 16; float fv; memcpy(&fv, &f, 4);
            fprintf(stderr, " %.4f", fv);
        }
        fprintf(stderr, "\n"); fflush(stderr);
    }
    fflush(stdout);
    fprintf(stderr, "Calling encoder_forward...\n");
    fflush(stderr);
    encoder_forward(handle, ws, (void*)encoder_out, enc_seq_len, cfg);
    fprintf(stderr, "encoder_forward returned\n");
    fflush(stderr);
    /* Debug: encoder output first 4 values at position 0 */
    {
        uint16_t he[4];
        cudaMemcpy(he, encoder_out, 4*sizeof(uint16_t), cudaMemcpyDeviceToHost);
        fprintf(stderr, "DEBUG enc_out[0,:4]:");
        for (int i = 0; i < 4; i++) {
            uint32_t f = (uint32_t)he[i] << 16; float fv; memcpy(&fv, &f, 4);
            fprintf(stderr, " %.4f", fv);
        }
        fprintf(stderr, "\n"); fflush(stderr);
    }

    n_frames = enc_seq_len;

    int n_concat = n_frames / 4;
    bf16_t *concat_out = NULL;
    cudaMalloc((void**)&concat_out, n_concat * cfg->enc_hidden * 4 * sizeof(bf16_t));
    fprintf(stderr, "concat: n_concat=%d enc_hidden=%d n_frames=%d\n", n_concat, cfg->enc_hidden, n_frames);
    fflush(stderr);

    concat_4frames(concat_out, encoder_out, n_frames, cfg->enc_hidden);
    fprintf(stderr, "concat_4frames done\n");
    /* Debug: concat output first 4 values at position 0 */
    {
        uint16_t hc[4];
        cudaMemcpy(hc, concat_out, 4*sizeof(uint16_t), cudaMemcpyDeviceToHost);
        fprintf(stderr, "DEBUG concat[0,:4]:");
        for (int i = 0; i < 4; i++) {
            uint32_t f = (uint32_t)hc[i] << 16; float fv; memcpy(&fv, &f, 4);
            fprintf(stderr, " %.4f", fv);
        }
        fprintf(stderr, "\n"); fflush(stderr);
    }
    fflush(stderr);

    cudaFree(encoder_out);
    encoder_out = NULL;
    fprintf(stderr, "encoder_out freed\n");
    fflush(stderr);

    bf16_t *proj1 = NULL;
    cudaMalloc((void**)&proj1, n_concat * cfg->proj_mid * sizeof(bf16_t));
    fprintf(stderr, "proj1 allocated: %d x %d\n", n_concat, cfg->proj_mid);
    fflush(stderr);

    Tensor *w1 = ws_get(ws, "multi_modal_projector.linear_1.weight");
    Tensor *b1 = ws_get(ws, "multi_modal_projector.linear_1.bias");
    fprintf(stderr, "w1=%p b1=%p\n", w1 ? w1->data : NULL, b1 ? b1->data : NULL);
    fflush(stderr);
    bf16_linear(handle, proj1, concat_out,
                (const bf16_t *)w1->data, (const bf16_t *)b1->data,
                n_concat, cfg->proj_mid, cfg->enc_hidden * 4);
    fprintf(stderr, "linear_1 done\n");
    fflush(stderr);

    gelu_inplace(proj1, n_concat * cfg->proj_mid);
    fprintf(stderr, "proj1 gelu done\n");
    fflush(stderr);

    bf16_t *proj2 = NULL;
    cudaMalloc((void**)&proj2, n_concat * cfg->dec_hidden * sizeof(bf16_t));
    fprintf(stderr, "proj2 allocated: %d x %d\n", n_concat, cfg->dec_hidden);
    fflush(stderr);

    Tensor *w2 = ws_get(ws, "multi_modal_projector.linear_2.weight");
    Tensor *b2 = ws_get(ws, "multi_modal_projector.linear_2.bias");
    bf16_linear(handle, proj2, proj1,
                (const bf16_t *)w2->data, (const bf16_t *)b2->data,
                n_concat, cfg->dec_hidden, cfg->proj_mid);
    fprintf(stderr, "linear_2 done\n");
    fflush(stderr);

    cudaFree(proj1);
    proj1 = NULL;
    cudaFree(concat_out);
    concat_out = NULL;
    fprintf(stderr, "proj1 and concat freed\n");
    fflush(stderr);

    bf16_t *audio_embeds = proj2;
    /* Debug: check audio embeddings are non-zero */
    {
        uint16_t h_ae[8];
        cudaMemcpy(h_ae, audio_embeds, 8 * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        fprintf(stderr, "DEBUG audio_embeds[0:4]:");
        for (int i = 0; i < 4; i++) {
            uint32_t f = (uint32_t)h_ae[i] << 16; float fv; memcpy(&fv, &f, 4);
            fprintf(stderr, " %.4f", fv);
        }
        fprintf(stderr, "\n");
    }

    /* Use the actual computed concat count — matches the projected audio embeddings */
    int actual_audio_tokens = n_concat;

    /* GLM-ASR chat template (from processor.apply_transcription_request):
     *   <|user|> \n <|begin_of_audio|> [N×<|pad|>] <|end_of_audio|>
     *   <|user|> \n can you transcribe the speech into a written format? \n
     *   <|assistant|> \n
     *
     * Text prompt tokens for "can you transcribe the speech into a written format?":
     * 8705 455 1700 8091 283 16926 1636 261 8237 7099 63  (11 tokens)
     */
    static const int prompt_tokens[] = {
        8705, 455, 1700, 8091, 283, 16926, 1636, 261, 8237, 7099, 63
    };
    int prompt_len = (int)(sizeof(prompt_tokens) / sizeof(prompt_tokens[0]));

    int total_seq = 20 + actual_audio_tokens;

    int *h_input_ids = malloc(total_seq * sizeof(int));
    int pos = 0;
    h_input_ids[pos++] = 59248;  
    h_input_ids[pos++] = 59250;  
    h_input_ids[pos++] = 59253;  
    h_input_ids[pos++] = 10;     
    h_input_ids[pos++] = 59261;  
    for (int i = 0; i < actual_audio_tokens; i++)
        h_input_ids[pos++] = cfg->pad_token_id;  
    h_input_ids[pos++] = 59262;  
    h_input_ids[pos++] = 59253;  
    h_input_ids[pos++] = 10;     
    for (int i = 0; i < prompt_len; i++)
        h_input_ids[pos++] = prompt_tokens[i];
    h_input_ids[pos++] = 59254;  
    /* pos == total_seq */

    int *d_input_ids = NULL;
    cudaMalloc((void**)&d_input_ids, total_seq * sizeof(int));
    cudaMemcpy(d_input_ids, h_input_ids, total_seq * sizeof(int), cudaMemcpyHostToDevice);
    free(h_input_ids);

    Tensor *embed_tokens = ws_get(ws, "language_model.model.embed_tokens.weight");
    CHECK(embed_tokens != NULL, "embed_tokens weight not found");

    bf16_t *decoder_input = NULL;
    cudaMalloc((void**)&decoder_input, total_seq * cfg->dec_hidden * sizeof(bf16_t));

    embedding_lookup(decoder_input, (const bf16_t *)embed_tokens->data,
                     d_input_ids, total_seq, cfg->dec_hidden);
    cudaFree(d_input_ids);

    /* Optionally override audio embeddings with pre-computed reference */
    const char *ref_path = getenv("AUDIO_EMBEDS_REF");
    if (ref_path) {
        FILE *fp = fopen(ref_path, "rb");
        if (fp) {
            bf16_t *h_ref = malloc(actual_audio_tokens * cfg->dec_hidden * sizeof(bf16_t));
            size_t nr = fread(h_ref, sizeof(bf16_t), (size_t)actual_audio_tokens * cfg->dec_hidden, fp);
            fclose(fp);
            fprintf(stderr, "Loaded %zu ref embeds from %s\n", nr, ref_path);
            cudaFree(audio_embeds);
            bf16_t *d_ref = NULL;
            cudaMalloc((void**)&d_ref, actual_audio_tokens * cfg->dec_hidden * sizeof(bf16_t));
            cudaMemcpy(d_ref, h_ref, actual_audio_tokens * cfg->dec_hidden * sizeof(bf16_t), cudaMemcpyHostToDevice);
            free(h_ref);
            audio_embeds = d_ref;
        } else {
            fprintf(stderr, "WARNING: could not open %s, using computed embeds\n", ref_path);
        }
    }

    /* Inject audio embeddings at audio placeholder positions (start at index 5:
     * gmask=0, sop=1, user=2, nl=3, begin_audio=4, audio[0..N-1]=5..4+N) */
    for (int i = 0; i < actual_audio_tokens; i++) {
        cudaMemcpy(decoder_input + (5 + i) * cfg->dec_hidden,
                   audio_embeds + i * cfg->dec_hidden,
                   cfg->dec_hidden * sizeof(bf16_t),
                   cudaMemcpyDeviceToDevice);
    }
    cudaFree(audio_embeds);

    m->kv.seq_len = 0;

    fprintf(stderr, "decoder_prefill: total_seq=%d dec_hidden=%d\n", total_seq, cfg->dec_hidden);
    fflush(stderr);
    /* decoder_prefill modifies decoder_input in-place through all 28 layers + final norm */
    decoder_prefill(handle, ws, decoder_input, total_seq, &m->kv,
                    (bf16_t *)m->dequant_buf.data, cfg);
    fprintf(stderr, "decoder_prefill done\n");
    fflush(stderr);

    /* Debug: inspect last-token hidden state (bf16 as raw uint16) */
    {
        uint16_t h_debug[8];
        cudaMemcpy(h_debug, decoder_input + (size_t)(total_seq - 1) * cfg->dec_hidden,
                   8 * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        fprintf(stderr, "DEBUG hidden last_tok[0:8] raw uint16: "
                "%u %u %u %u %u %u %u %u\n",
                h_debug[0], h_debug[1], h_debug[2], h_debug[3],
                h_debug[4], h_debug[5], h_debug[6], h_debug[7]);
        /* bf16: float = ((raw >> 7) & 0xFF - 127) exponent, sign = raw>>15 */
        for (int i = 0; i < 4; i++) {
            uint32_t f = (uint32_t)h_debug[i] << 16;
            float fv;
            memcpy(&fv, &f, sizeof(float));
            fprintf(stderr, "  [%d] = %f\n", i, fv);
        }
        fflush(stderr);
    }

    int first_token = 0;
    Tensor *lm_head_w = ws_get(ws, "language_model.lm_head.weight");
    CHECK(lm_head_w != NULL, "lm_head weight not found");

    /* decoder_prefill already applied final norm; use last token position */
    lm_head_argmax(decoder_input + (size_t)(total_seq - 1) * cfg->dec_hidden,
                   (const bf16_t *)lm_head_w->data,
                   cfg->dec_hidden, cfg->vocab_size, &first_token);

    fprintf(stderr, "first_token=%d\n", first_token);
    fflush(stderr);

    int *generated_tokens = malloc(cfg->max_new_tokens * sizeof(int));
    int n_generated = 0;
    generated_tokens[0] = first_token;
    n_generated = 1;
    fprintf(stderr, "token[0]=%d\n", first_token);

    /* Autoregressive decode loop */
    if (!is_eos(first_token, cfg)) {
        for (int t = 1; t < cfg->max_new_tokens; t++) {
            bf16_t *embed = NULL;
            cudaMalloc((void**)&embed, cfg->dec_hidden * sizeof(bf16_t));

            /* Embed the last generated token — copy id to GPU first */
            int prev_id = generated_tokens[t - 1];
            int *d_single_id = NULL;
            cudaMalloc((void**)&d_single_id, sizeof(int));
            cudaMemcpy(d_single_id, &prev_id, sizeof(int), cudaMemcpyHostToDevice);
            embedding_lookup(embed, (const bf16_t *)embed_tokens->data,
                             d_single_id, 1, cfg->dec_hidden);
            cudaFree(d_single_id);

            /* decoder_decode_step updates embed in-place + applies final norm */
            decoder_decode_step(handle, ws, embed, &m->kv,
                                (bf16_t *)m->dequant_buf.data, cfg);

            lm_head_argmax(embed,
                           (const bf16_t *)lm_head_w->data,
                           cfg->dec_hidden, cfg->vocab_size, &generated_tokens[t]);

            cudaFree(embed);
            n_generated = t + 1;

            fprintf(stderr, "token[%d]=%d\n", t, generated_tokens[t]);
            if (is_eos(generated_tokens[t], cfg))
                break;
        }
    }

    cudaFree(decoder_input);

    int start_idx = 0;
    int end_idx = n_generated;
    if (end_idx > 0 && (generated_tokens[0] == 10 || generated_tokens[0] == cfg->pad_token_id)) {
        start_idx = 1;
    }
    while (end_idx > start_idx && is_eos(generated_tokens[end_idx - 1], cfg)) {
        end_idx--;
    }

    char *text = NULL;
    if (eng->tok) {
        text = tokenizer_decode(eng->tok, generated_tokens + start_idx, end_idx - start_idx);
    } else {
        text = malloc(32);
        sprintf(text, "[tokens: %d]", n_generated);
    }

    free(generated_tokens);

    return text;
}
