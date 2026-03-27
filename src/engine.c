#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "/usr/local/cuda-12.8/include/cuda_runtime.h"
#include "/usr/local/cuda-12.8/include/cublas_v2.h"

#include "engine.h"
#include "model.h"
#include "kv_pool.h"
#include "tokenizer.h"
#include "types.h"
#include "cuda_kernels.h"

#define ENGINE_MAX_SCHED_SEQS 64
#define ENGINE_MAX_BATCHED_TOKENS 8192

extern void decoder_decode_step_batched(
    cublasHandle_t handle,
    const WeightStore *ws,
    bf16_t **query_ptrs,
    KVPool *pool,
    BlockTable *bts,
    int *d_seq_lens,
    int *h_seq_lens,
    int num_seqs,
    int *seq_indices,
    bf16_t *dequant_buf,
    const ModelConfig *cfg);

static const int k_transcribe_prompt_tokens[] = {
    8705, 455, 1700, 8091, 283, 16926, 1636, 261, 8237, 7099, 63
};

static int is_eos(int token, const ModelConfig *cfg) {
    for (int i = 0; i < 4; i++) {
        if (cfg->eos_ids[i] < 0) break;
        if (token == cfg->eos_ids[i]) return 1;
    }
    return 0;
}

static int build_prompt_input_ids(const ModelConfig *cfg,
                                  int actual_audio_tokens,
                                  int **out_input_ids,
                                  int *out_total_seq) {
    int prompt_len = (int)(sizeof(k_transcribe_prompt_tokens) / sizeof(k_transcribe_prompt_tokens[0]));
    int total_seq = 19 + actual_audio_tokens;
    int *h_input_ids = malloc((size_t)total_seq * sizeof(int));
    int pos = 0;

    if (!h_input_ids) {
        return -1;
    }

    h_input_ids[pos++] = 59253;
    h_input_ids[pos++] = 10;
    h_input_ids[pos++] = 59261;
    for (int i = 0; i < actual_audio_tokens; i++) {
        h_input_ids[pos++] = cfg->pad_token_id;
    }
    h_input_ids[pos++] = 59262;
    h_input_ids[pos++] = 59253;
    h_input_ids[pos++] = 10;
    for (int i = 0; i < prompt_len; i++) {
        h_input_ids[pos++] = k_transcribe_prompt_tokens[i];
    }
    h_input_ids[pos++] = 59254;
    h_input_ids[pos++] = 10;

    *out_input_ids = h_input_ids;
    *out_total_seq = total_seq;
    return 0;
}

static char *decode_generated_text(Engine *eng, const int *generated_tokens, int n_generated) {
    ModelConfig *cfg = &eng->model->cfg;
    int start_idx = 0;
    int end_idx = n_generated;
    char *text = NULL;

    if (end_idx > 0 && (generated_tokens[0] == 10 || generated_tokens[0] == cfg->pad_token_id)) {
        start_idx = 1;
    }
    while (end_idx > start_idx && is_eos(generated_tokens[end_idx - 1], cfg)) {
        end_idx--;
    }

    if (eng->tok) {
        text = tokenizer_decode(eng->tok, generated_tokens + start_idx, end_idx - start_idx);
    } else {
        text = malloc(32);
        if (text) {
            sprintf(text, "[tokens: %d]", n_generated);
        }
    }

    return text;
}

static void prepare_single_request_kv_pool(Model *m) {
    int block_size;
    int max_audio_tokens;
    int max_total_tokens;
    int needed_blocks;

    if (!m->kv_pool) {
        return;
    }

    block_size = m->kv_pool->block_size > 0 ? m->kv_pool->block_size : KV_DEFAULT_BLOCK_SIZE;
    max_audio_tokens = ((m->cfg.max_audio_frames + 1) / 2) / 4;
    max_total_tokens = 19 + max_audio_tokens + m->cfg.max_new_tokens;
    needed_blocks = (max_total_tokens + block_size - 1) / block_size;

    if (needed_blocks < 4) {
        needed_blocks = 4;
    }
    if (m->kv_pool->num_blocks <= needed_blocks) {
        return;
    }

    kv_pool_free(m->kv_pool);
    m->kv_pool->max_seqs = 1;
    m->kv_pool->max_blocks_per_seq = needed_blocks;
    if (kv_pool_init(m->kv_pool, needed_blocks, block_size,
                     m->cfg.dec_layers, m->cfg.dec_kv_heads,
                     m->cfg.dec_head_dim) != 0) {
        fprintf(stderr, "WARNING: Failed to resize kv_pool, falling back to legacy KV path\n");
        free(m->kv_pool);
        m->kv_pool = NULL;
    }
}

static int prepare_scheduler_kv_pool(Model *m, int max_seqs) {
    int block_size;
    int max_audio_tokens;
    int max_total_tokens;
    int needed_blocks_per_seq;
    int total_blocks;

    if (!m->kv_pool) {
        return -1;
    }

    block_size = m->kv_pool->block_size > 0 ? m->kv_pool->block_size : KV_DEFAULT_BLOCK_SIZE;
    max_audio_tokens = ((m->cfg.max_audio_frames + 1) / 2) / 4;
    max_total_tokens = 19 + max_audio_tokens + m->cfg.max_new_tokens;
    needed_blocks_per_seq = (max_total_tokens + block_size - 1) / block_size;
    if (needed_blocks_per_seq < 4) {
        needed_blocks_per_seq = 4;
    }

    total_blocks = needed_blocks_per_seq * max_seqs;
    if (m->kv_pool->num_blocks > 0 && total_blocks > m->kv_pool->num_blocks) {
        total_blocks = m->kv_pool->num_blocks;
    }
    if (total_blocks < needed_blocks_per_seq) {
        total_blocks = needed_blocks_per_seq;
    }

    kv_pool_free(m->kv_pool);
    m->kv_pool->max_seqs = max_seqs;
    m->kv_pool->max_blocks_per_seq = needed_blocks_per_seq;
    if (kv_pool_init(m->kv_pool, total_blocks, block_size,
                     m->cfg.dec_layers, m->cfg.dec_kv_heads,
                     m->cfg.dec_head_dim) != 0) {
        fprintf(stderr, "WARNING: Failed to initialize scheduler KV pool\n");
        free(m->kv_pool);
        m->kv_pool = NULL;
        return -1;
    }

    return 0;
}

static bf16_t* encode_audio(Engine *eng, const float *pcm, int num_samples, int *out_n_audio_tokens) {
    Model *m = eng->model;
    cublasHandle_t handle = (cublasHandle_t)m->cublas;
    ModelConfig *cfg = &m->cfg;
    WeightStore *ws = &m->ws;
    float *d_pcm = NULL;
    bf16_t *d_mel = NULL;
    bf16_t *d_conv1_out = NULL;
    bf16_t *d_conv2_out = NULL;
    bf16_t *encoder_out = NULL;
    bf16_t *concat_out = NULL;
    bf16_t *proj1 = NULL;
    bf16_t *proj2 = NULL;
    int n_frames = 0;
    int conv1_out_len;
    int conv2_out_len;
    int enc_seq_len;
    int n_concat;
    int actual_mel_frames;
    int actual_enc_frames;
    int actual_audio_tokens;
    cudaError_t err;

    err = cudaMalloc((void**)&d_pcm, (size_t)num_samples * sizeof(float));
    CHECK(err == cudaSuccess, "cudaMalloc d_pcm failed: %s", cudaGetErrorString(err));
    err = cudaMemcpy(d_pcm, pcm, (size_t)num_samples * sizeof(float), cudaMemcpyHostToDevice);
    CHECK(err == cudaSuccess, "cudaMemcpy d_pcm failed: %s", cudaGetErrorString(err));

    cudaMalloc((void**)&d_mel, (size_t)cfg->num_mel_bins * cfg->max_audio_frames * sizeof(bf16_t));
    mel_spectrogram(d_pcm, num_samples,
                    (const float *)eng->mel_filters.data,
                    (void*)d_mel, &n_frames);

    cudaFree(d_pcm);
    d_pcm = NULL;

    Tensor *conv1_w = ws_get(ws, "audio_tower.conv1.weight");
    Tensor *conv1_b = ws_get(ws, "audio_tower.conv1.bias");
    Tensor *conv2_w = ws_get(ws, "audio_tower.conv2.weight");
    Tensor *conv2_b = ws_get(ws, "audio_tower.conv2.bias");

    conv1_out_len = n_frames;
    err = cudaMalloc((void**)&d_conv1_out, (size_t)cfg->enc_hidden * conv1_out_len * sizeof(bf16_t));
    CHECK(err == cudaSuccess, "cudaMalloc d_conv1_out failed: %s", cudaGetErrorString(err));
    conv1d_forward((void*)d_conv1_out, (void*)d_mel,
                   conv1_w->data, conv1_b->data,
                   cfg->num_mel_bins, cfg->enc_hidden, n_frames, 3, 1, 1);
    gelu_inplace((void*)d_conv1_out, cfg->enc_hidden * conv1_out_len);
    cudaFree(d_mel);
    d_mel = NULL;

    conv2_out_len = (conv1_out_len + 2 * 1 - 3) / 2 + 1;
    cudaMalloc((void**)&d_conv2_out, (size_t)cfg->enc_hidden * conv2_out_len * sizeof(bf16_t));
    conv1d_forward((void*)d_conv2_out, (void*)d_conv1_out,
                   conv2_w->data, conv2_b->data,
                   cfg->enc_hidden, cfg->enc_hidden, conv1_out_len, 3, 2, 1);
    gelu_inplace((void*)d_conv2_out, cfg->enc_hidden * conv2_out_len);
    cudaFree(d_conv1_out);
    d_conv1_out = NULL;

    enc_seq_len = conv2_out_len;
    cudaMalloc((void**)&encoder_out, (size_t)enc_seq_len * cfg->enc_hidden * sizeof(bf16_t));
    transpose_2d((void*)encoder_out, (void*)d_conv2_out, cfg->enc_hidden, enc_seq_len);
    cudaFree(d_conv2_out);
    d_conv2_out = NULL;
    encoder_forward(handle, ws, (void*)encoder_out, enc_seq_len, cfg);

    n_frames = enc_seq_len;
    n_concat = n_frames / 4;
    cudaMalloc((void**)&concat_out, (size_t)n_concat * cfg->enc_hidden * 4 * sizeof(bf16_t));
    concat_4frames(concat_out, encoder_out, n_frames, cfg->enc_hidden);

    cudaFree(encoder_out);
    encoder_out = NULL;

    cudaMalloc((void**)&proj1, (size_t)n_concat * cfg->proj_mid * sizeof(bf16_t));

    Tensor *w1 = ws_get(ws, "multi_modal_projector.linear_1.weight");
    Tensor *b1 = ws_get(ws, "multi_modal_projector.linear_1.bias");
    bf16_linear(handle, proj1, concat_out,
                (const bf16_t *)w1->data, (const bf16_t *)b1->data,
                n_concat, cfg->proj_mid, cfg->enc_hidden * 4);

    gelu_inplace(proj1, n_concat * cfg->proj_mid);

    cudaMalloc((void**)&proj2, (size_t)n_concat * cfg->dec_hidden * sizeof(bf16_t));

    Tensor *w2 = ws_get(ws, "multi_modal_projector.linear_2.weight");
    Tensor *b2 = ws_get(ws, "multi_modal_projector.linear_2.bias");
    bf16_linear(handle, proj2, proj1,
                (const bf16_t *)w2->data, (const bf16_t *)b2->data,
                n_concat, cfg->dec_hidden, cfg->proj_mid);

    cudaFree(proj1);
    proj1 = NULL;
    cudaFree(concat_out);
    concat_out = NULL;

    actual_mel_frames = num_samples / 160;
    if (actual_mel_frames > 3000) {
        actual_mel_frames = 3000;
    }
    actual_enc_frames = (actual_mel_frames + 1) / 2;
    actual_audio_tokens = actual_enc_frames / 4;
    if (actual_audio_tokens > n_concat) {
        actual_audio_tokens = n_concat;
    }

    *out_n_audio_tokens = actual_audio_tokens;
    return proj2;
}

static int prefill_sequence(Engine *eng,
                            Sequence *seq,
                            const Tensor *embed_tokens,
                            const Tensor *lm_head_w) {
    Model *m = eng->model;
    cublasHandle_t handle = (cublasHandle_t)m->cublas;
    ModelConfig *cfg = &m->cfg;
    WeightStore *ws = &m->ws;
    int total_seq = seq->num_prompt_tokens;
    int *d_input_ids = NULL;
    bf16_t *decoder_input = NULL;
    int first_token = 0;

    cudaMalloc((void**)&d_input_ids, (size_t)total_seq * sizeof(int));
    cudaMemcpy(d_input_ids, seq->prompt_token_ids,
               (size_t)total_seq * sizeof(int), cudaMemcpyHostToDevice);

    cudaMalloc((void**)&decoder_input, (size_t)total_seq * cfg->dec_hidden * sizeof(bf16_t));
    embedding_lookup(decoder_input, (const bf16_t *)embed_tokens->data,
                     d_input_ids, total_seq, cfg->dec_hidden);
    cudaFree(d_input_ids);
    d_input_ids = NULL;

    for (int i = 0; i < seq->num_audio_tokens; i++) {
        cudaMemcpy(decoder_input + (size_t)(3 + i) * cfg->dec_hidden,
                   seq->audio_embeds + (size_t)i * cfg->dec_hidden,
                   (size_t)cfg->dec_hidden * sizeof(bf16_t),
                   cudaMemcpyDeviceToDevice);
    }

    decoder_prefill_paged(handle, ws, decoder_input, total_seq,
                          m->kv_pool, &seq->bt,
                          (bf16_t *)m->dequant_buf.data, cfg);

    lm_head_argmax(decoder_input + (size_t)(total_seq - 1) * cfg->dec_hidden,
                   (const bf16_t *)lm_head_w->data,
                   cfg->dec_hidden, cfg->vocab_size, &first_token);

    seq->generated_ids[0] = first_token;
    seq->n_generated = 1;
    if (is_eos(first_token, cfg)) {
        seq->eos_reason = 1;
    } else if (seq->n_generated >= seq->max_new_tokens) {
        seq->eos_reason = 2;
    }

    cudaFree(decoder_input);
    if (seq->audio_embeds) {
        cudaFree(seq->audio_embeds);
        seq->audio_embeds = NULL;
    }

    return 0;
}

/* Forward declaration */
static int decode_batch(Engine *eng, ScheduleResult *sr,
                        const Tensor *embed_tokens, const Tensor *lm_head_w);

/*
 * Mixed batch handler - processes both prefill and decode sequences.
 * Prefill sequences: have input_len > 1 (prompt tokens)
 * Decode sequences: have input_len = 1 (single new token)
 */
static int mixed_batch(Engine *eng,
                       ScheduleResult *sr,
                       const Tensor *embed_tokens,
                       const Tensor *lm_head_w) {
    int num_prefill = 0;
    int num_decode = 0;

    /* Count prefill vs decode sequences */
    for (int i = 0; i < sr->num_seqs; i++) {
        if (sr->seq_input_lens[i] > 1) {
            num_prefill++;
        } else {
            num_decode++;
        }
    }

    /* Process prefill sequences first (they need full prompt embedding) */
    for (int i = 0; i < sr->num_seqs; i++) {
        if (sr->seq_input_lens[i] > 1) {
            prefill_sequence(eng, sr->seqs[i], embed_tokens, lm_head_w);
        }
    }

    /* Process decode sequences together (if any) */
    if (num_decode > 0) {
        ScheduleResult decode_sr;
        decode_sr.seqs = malloc(num_decode * sizeof(Sequence *));
        decode_sr.seq_input_lens = malloc(num_decode * sizeof(int));
        decode_sr.seq_cached_lens = malloc(num_decode * sizeof(int));
        decode_sr.num_seqs = 0;
        decode_sr.type = STEP_DECODE;

        for (int i = 0; i < sr->num_seqs; i++) {
            if (sr->seq_input_lens[i] == 1) {
                decode_sr.seqs[decode_sr.num_seqs] = sr->seqs[i];
                decode_sr.seq_input_lens[decode_sr.num_seqs] = sr->seq_input_lens[i];
                decode_sr.seq_cached_lens[decode_sr.num_seqs] = sr->seq_cached_lens[i];
                decode_sr.num_seqs++;
            }
        }

        decode_batch(eng, &decode_sr, embed_tokens, lm_head_w);

        free(decode_sr.seqs);
        free(decode_sr.seq_input_lens);
        free(decode_sr.seq_cached_lens);
    }

    return 0;
}

static int decode_batch(Engine *eng,
                        ScheduleResult *sr,
                        const Tensor *embed_tokens,
                        const Tensor *lm_head_w) {
    Model *m = eng->model;
    cublasHandle_t handle = (cublasHandle_t)m->cublas;
    ModelConfig *cfg = &m->cfg;
    WeightStore *ws = &m->ws;
    int num_seqs = sr->num_seqs;
    int *h_prev_ids = NULL;
    int *h_seq_lens = NULL;
    int *seq_indices = NULL;
    int *d_prev_ids = NULL;
    int *d_seq_lens = NULL;
    bf16_t *batch_queries = NULL;
    bf16_t **query_ptrs = NULL;
    BlockTable *batch_bts = NULL;

    if (num_seqs <= 0) {
        return 0;
    }

    h_prev_ids = malloc((size_t)num_seqs * sizeof(int));
    h_seq_lens = malloc((size_t)num_seqs * sizeof(int));
    seq_indices = malloc((size_t)num_seqs * sizeof(int));
    query_ptrs = malloc((size_t)num_seqs * sizeof(bf16_t *));
    batch_bts = malloc((size_t)num_seqs * sizeof(BlockTable));
    CHECK(h_prev_ids && h_seq_lens && seq_indices && query_ptrs && batch_bts,
          "Failed to allocate decode batch metadata");

    for (int i = 0; i < num_seqs; i++) {
        Sequence *seq = sr->seqs[i];
        h_prev_ids[i] = seq->generated_ids[seq->n_generated - 1];
        h_seq_lens[i] = seq->total_seq_len;
        seq_indices[i] = seq->seq_idx;
        batch_bts[i] = seq->bt;
    }

    cudaMalloc((void**)&d_prev_ids, (size_t)num_seqs * sizeof(int));
    cudaMalloc((void**)&d_seq_lens, (size_t)num_seqs * sizeof(int));
    cudaMalloc((void**)&batch_queries, (size_t)num_seqs * cfg->dec_hidden * sizeof(bf16_t));

    cudaMemcpy(d_prev_ids, h_prev_ids, (size_t)num_seqs * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_seq_lens, h_seq_lens, (size_t)num_seqs * sizeof(int), cudaMemcpyHostToDevice);

    embedding_lookup(batch_queries, (const bf16_t *)embed_tokens->data,
                     d_prev_ids, num_seqs, cfg->dec_hidden);
    for (int i = 0; i < num_seqs; i++) {
        query_ptrs[i] = batch_queries + (size_t)i * cfg->dec_hidden;
    }

    decoder_decode_step_batched(handle, ws, query_ptrs,
                                m->kv_pool, batch_bts,
                                d_seq_lens, h_seq_lens,
                                num_seqs, seq_indices,
                                (bf16_t *)m->dequant_buf.data, cfg);

    for (int i = 0; i < num_seqs; i++) {
        Sequence *seq = sr->seqs[i];
        int next_token = 0;

        lm_head_argmax(query_ptrs[i],
                       (const bf16_t *)lm_head_w->data,
                       cfg->dec_hidden, cfg->vocab_size, &next_token);
        seq->generated_ids[seq->n_generated] = next_token;
        if (is_eos(next_token, cfg)) {
            seq->eos_reason = 1;
        } else if (seq->n_generated + 1 >= seq->max_new_tokens) {
            seq->eos_reason = 2;
        }
    }

    cudaFree(d_prev_ids);
    cudaFree(d_seq_lens);
    cudaFree(batch_queries);
    free(h_prev_ids);
    free(h_seq_lens);
    free(seq_indices);
    free(query_ptrs);
    free(batch_bts);

    return 0;
}

static void finish_sequence(Engine *eng,
                            Sequence *seq,
                            EngineResult *results,
                            int *n_results,
                            int max_results) {
    if (seq->status == SEQ_FINISHED) {
        return;
    }

    if (!seq->output_text) {
        seq->output_text = decode_generated_text(eng, seq->generated_ids, seq->n_generated);
    }

    if (seq->audio_embeds) {
        cudaFree(seq->audio_embeds);
        seq->audio_embeds = NULL;
    }
    if (eng->model && eng->model->kv_pool && seq->bt.num_blocks > 0) {
        block_table_free(&seq->bt, eng->model->kv_pool);
        block_table_upload(&seq->bt);
    }

    seq->status = SEQ_FINISHED;
    eng->sequences_done++;

    if (results != NULL && n_results != NULL && *n_results < max_results) {
        results[*n_results].seq_id = seq->seq_id;
        results[*n_results].text = seq->output_text;
        seq->output_text = NULL;
        (*n_results)++;
    }
}

static void compact_running_sequences(Scheduler *sch) {
    int dst = 0;

    if (!sch) {
        return;
    }

    for (int src = 0; src < sch->running_len; src++) {
        Sequence *seq = sch->running[src];
        if (seq && seq->status != SEQ_FINISHED) {
            sch->running[dst++] = seq;
        }
    }
    for (int i = dst; i < sch->running_len; i++) {
        sch->running[i] = NULL;
    }
    sch->running_len = dst;
}

static int sequence_is_finished(const Sequence *seq, const ModelConfig *cfg) {
    if (!seq || seq->n_generated <= 0) {
        return 0;
    }

    if (seq->eos_reason != 0) {
        return 1;
    }
    if (seq->n_generated >= seq->max_new_tokens) {
        return 1;
    }
    return is_eos(seq->generated_ids[seq->n_generated - 1], cfg);
}

int engine_init(Engine *eng, const char *model_dir) {
    memset(eng, 0, sizeof(*eng));

    eng->model = calloc(1, sizeof(Model));
    if (!eng->model) return -1;

    if (model_load(eng->model, model_dir) != 0) {
        free(eng->model);
        eng->model = NULL;
        return -1;
    }

    {
        char tok_path[512];
        snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);
        eng->tok = tokenizer_load(tok_path);
        if (!eng->tok) {
            fprintf(stderr, "WARNING: Failed to load tokenizer, continuing anyway\n");
        }
    }

    memset(&eng->mel_filters, 0, sizeof(Tensor));
    eng->max_seqs = ENGINE_MAX_SCHED_SEQS;
    eng->sequences = calloc((size_t)eng->max_seqs, sizeof(Sequence));
    if (!eng->sequences) {
        engine_free(eng);
        return -1;
    }

    if (eng->model->kv_pool) {
        prepare_scheduler_kv_pool(eng->model, eng->max_seqs);
    }
    scheduler_init(&eng->scheduler, eng->model->kv_pool,
                   eng->max_seqs, ENGINE_MAX_BATCHED_TOKENS);

    return 0;
}

void engine_free(Engine *eng) {
    if (!eng) {
        return;
    }

    if (eng->sequences) {
        for (int i = 0; i < eng->next_seq_id; i++) {
            Sequence *seq = &eng->sequences[i];
            if (eng->model && eng->model->kv_pool && seq->bt.num_blocks > 0) {
                block_table_free(&seq->bt, eng->model->kv_pool);
            }
            if (seq->audio_embeds) {
                cudaFree(seq->audio_embeds);
                seq->audio_embeds = NULL;
            }
            seq_free(seq);
        }
        free(eng->sequences);
        eng->sequences = NULL;
    }

    scheduler_free(&eng->scheduler);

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

    eng->max_seqs = 0;
    eng->next_seq_id = 0;
    eng->sequences_ready = 0;
    eng->sequences_done = 0;
}

int engine_submit(Engine *eng, const float *pcm, int num_samples) {
    ModelConfig *cfg;
    Sequence *seq;
    bf16_t *audio_embeds;
    int actual_audio_tokens = 0;
    int *prompt_ids = NULL;
    int total_seq = 0;

    if (!eng || !eng->model || !eng->model->kv_pool) {
        return -1;
    }
    if (eng->next_seq_id >= eng->max_seqs) {
        return -1;
    }

    cfg = &eng->model->cfg;
    audio_embeds = encode_audio(eng, pcm, num_samples, &actual_audio_tokens);
    if (build_prompt_input_ids(cfg, actual_audio_tokens, &prompt_ids, &total_seq) != 0) {
        cudaFree(audio_embeds);
        return -1;
    }

    seq = &eng->sequences[eng->next_seq_id];
    seq_init(seq, eng->next_seq_id, cfg->max_new_tokens);
    seq->generated_ids = malloc((size_t)cfg->max_new_tokens * sizeof(int));
    if (!seq->generated_ids) {
        free(prompt_ids);
        cudaFree(audio_embeds);
        return -1;
    }

    seq_set_prompt(seq, prompt_ids, total_seq, actual_audio_tokens, audio_embeds);
    free(prompt_ids);

    scheduler_add(&eng->scheduler, seq);
    eng->sequences_ready++;
    eng->next_seq_id++;
    return seq->seq_id;
}

int engine_step(Engine *eng, EngineResult *results, int *n_results, int max_results) {
    Model *m;
    ModelConfig *cfg;
    Tensor *embed_tokens;
    Tensor *lm_head_w;
    ScheduleResult *sr;

    if (n_results) {
        *n_results = 0;
    }
    if (!eng || !eng->model) {
        return 1;
    }
    if (scheduler_is_finished(&eng->scheduler)) {
        return 1;
    }

    m = eng->model;
    cfg = &m->cfg;
    embed_tokens = ws_get(&m->ws, "language_model.model.embed_tokens.weight");
    lm_head_w = ws_get(&m->ws, "language_model.lm_head.weight");
    CHECK(embed_tokens != NULL, "embed_tokens weight not found");
    CHECK(lm_head_w != NULL, "lm_head weight not found");

    sr = scheduler_schedule(&eng->scheduler);
    if (!sr || sr->num_seqs == 0) {
        return 1;
    }

    /* Mixed batch: handle both prefill and decode sequences together */
    mixed_batch(eng, sr, embed_tokens, lm_head_w);

    scheduler_postprocess(&eng->scheduler, sr);

    for (int i = 0; i < eng->scheduler.running_len; i++) {
        Sequence *seq = eng->scheduler.running[i];
        if (sequence_is_finished(seq, cfg)) {
            finish_sequence(eng, seq, results, n_results, max_results);
        }
    }
    compact_running_sequences(&eng->scheduler);

    return scheduler_is_finished(&eng->scheduler) ? 1 : 0;
}

char *engine_transcribe(Engine *eng, const float *pcm, int num_samples) {
    Model *m = eng->model;
    cublasHandle_t handle = (cublasHandle_t)m->cublas;
    ModelConfig *cfg = &m->cfg;
    WeightStore *ws = &m->ws;
    int actual_audio_tokens = 0;
    bf16_t *audio_embeds;
    int *h_input_ids = NULL;
    int total_seq = 0;
    int *d_input_ids = NULL;
    bf16_t *decoder_input = NULL;
    int use_paged_kv;
    BlockTable bt;
    int *d_seq_lens = NULL;
    int first_token = 0;
    Tensor *embed_tokens;
    Tensor *lm_head_w;
    int *generated_tokens;
    int n_generated = 0;
    char *text;

    prepare_single_request_kv_pool(m);
    audio_embeds = encode_audio(eng, pcm, num_samples, &actual_audio_tokens);
    CHECK(build_prompt_input_ids(cfg, actual_audio_tokens, &h_input_ids, &total_seq) == 0,
          "Failed to build prompt token IDs");

    cudaMalloc((void**)&d_input_ids, (size_t)total_seq * sizeof(int));
    cudaMemcpy(d_input_ids, h_input_ids, (size_t)total_seq * sizeof(int), cudaMemcpyHostToDevice);
    free(h_input_ids);

    embed_tokens = ws_get(ws, "language_model.model.embed_tokens.weight");
    CHECK(embed_tokens != NULL, "embed_tokens weight not found");

    cudaMalloc((void**)&decoder_input, (size_t)total_seq * cfg->dec_hidden * sizeof(bf16_t));
    embedding_lookup(decoder_input, (const bf16_t *)embed_tokens->data,
                     d_input_ids, total_seq, cfg->dec_hidden);
    cudaFree(d_input_ids);

    for (int i = 0; i < actual_audio_tokens; i++) {
        cudaMemcpy(decoder_input + (size_t)(3 + i) * cfg->dec_hidden,
                   audio_embeds + (size_t)i * cfg->dec_hidden,
                   (size_t)cfg->dec_hidden * sizeof(bf16_t),
                   cudaMemcpyDeviceToDevice);
    }
    cudaFree(audio_embeds);

    use_paged_kv = m->kv_pool != NULL;
    memset(&bt, 0, sizeof(bt));

    if (use_paged_kv) {
        if (m->kv.layers) {
            kv_cache_free(&m->kv);
            m->kv.layers = NULL;
            m->kv.seq_len = 0;
            m->kv.max_seq = 0;
        }
        {
            int total_capacity = total_seq + cfg->max_new_tokens;
            int n_blocks = (total_capacity + m->kv_pool->block_size - 1) / m->kv_pool->block_size;
            block_table_init(&bt, m->kv_pool, 0);
            CHECK(block_table_alloc(&bt, m->kv_pool, n_blocks) == 0,
                  "Failed to allocate %d KV blocks", n_blocks);
            block_table_upload(&bt);
            cudaMalloc((void**)&d_seq_lens, sizeof(int));
            cudaMemcpy(d_seq_lens, &total_seq, sizeof(int), cudaMemcpyHostToDevice);

            decoder_prefill_paged(handle, ws, decoder_input, total_seq,
                                  m->kv_pool, &bt,
                                  (bf16_t *)m->dequant_buf.data, cfg);
        }
    } else {
        m->kv.seq_len = 0;
        decoder_prefill(handle, ws, decoder_input, total_seq, &m->kv,
                        (bf16_t *)m->dequant_buf.data, cfg);
    }

    lm_head_w = ws_get(ws, "language_model.lm_head.weight");
    CHECK(lm_head_w != NULL, "lm_head weight not found");

    lm_head_argmax(decoder_input + (size_t)(total_seq - 1) * cfg->dec_hidden,
                   (const bf16_t *)lm_head_w->data,
                   cfg->dec_hidden, cfg->vocab_size, &first_token);

    generated_tokens = malloc((size_t)cfg->max_new_tokens * sizeof(int));
    CHECK(generated_tokens != NULL, "Failed to allocate generated token buffer");
    generated_tokens[0] = first_token;
    n_generated = 1;

    if (!is_eos(first_token, cfg)) {
        for (int t = 1; t < cfg->max_new_tokens; t++) {
            bf16_t *embed = NULL;
            int prev_id = generated_tokens[t - 1];
            int *d_single_id = NULL;

            cudaMalloc((void**)&embed, (size_t)cfg->dec_hidden * sizeof(bf16_t));
            cudaMalloc((void**)&d_single_id, sizeof(int));
            cudaMemcpy(d_single_id, &prev_id, sizeof(int), cudaMemcpyHostToDevice);
            embedding_lookup(embed, (const bf16_t *)embed_tokens->data,
                             d_single_id, 1, cfg->dec_hidden);
            cudaFree(d_single_id);

            if (use_paged_kv) {
                decoder_decode_step_paged(handle, ws, embed,
                                          m->kv_pool, &bt, d_seq_lens, 0,
                                          (bf16_t *)m->dequant_buf.data, cfg);
            } else {
                decoder_decode_step(handle, ws, embed, &m->kv,
                                    (bf16_t *)m->dequant_buf.data, cfg);
            }

            lm_head_argmax(embed,
                           (const bf16_t *)lm_head_w->data,
                           cfg->dec_hidden, cfg->vocab_size, &generated_tokens[t]);

            cudaFree(embed);
            n_generated = t + 1;

            if (is_eos(generated_tokens[t], cfg)) {
                break;
            }
        }
    }

    cudaFree(decoder_input);
    if (d_seq_lens) {
        cudaFree(d_seq_lens);
    }
    if (bt.h_table) {
        block_table_free(&bt, m->kv_pool);
        free(bt.h_table);
    }

    text = decode_generated_text(eng, generated_tokens, n_generated);
    free(generated_tokens);
    return text;
}
