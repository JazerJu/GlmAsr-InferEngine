#ifndef GLMASR_ENGINE_H
#define GLMASR_ENGINE_H

#include "model.h"
#include "scheduler.h"
#include "tokenizer.h"

typedef struct {
    int   seq_id;
    char *text;
} EngineResult;

typedef struct {
    Model      *model;
    Tokenizer  *tok;
    Tensor      mel_filters;   /* [201, 128] bf16 on GPU, transposed for coalesced access */
    Scheduler   scheduler;
    Sequence   *sequences;
    int         max_seqs;
    int         next_seq_id;
    int         sequences_ready;
    int         sequences_done;

    float  *ws_d_pcm;
    bf16_t *ws_d_mel;
    bf16_t *ws_d_conv1;
    bf16_t *ws_d_conv2;
    bf16_t *ws_d_enc_out;
    bf16_t *ws_d_concat;
    bf16_t *ws_d_proj1;
    int    *ws_d_pf_ids;
    bf16_t *ws_d_pf_input;
    int    *ws_d_prev_ids;
    int    *ws_d_seq_lens;
    bf16_t *ws_d_batch_q;
    bf16_t *ws_d_embed;
    int    *ws_d_single_id;
    int    *ws_d_sr_seq_lens;
} Engine;

int   engine_init(Engine *eng, const char *model_dir);
void  engine_free(Engine *eng);
void  engine_reset_batch(Engine *eng);
int   engine_submit(Engine *eng, const float *pcm, int num_samples);
int   engine_step(Engine *eng, EngineResult *results, int *n_results, int max_results);

/*
 * Full pipeline: audio PCM float32 → transcribed text.
 * Caller must free() the returned string.
 */
char *engine_transcribe(Engine *eng, const float *pcm, int num_samples);

#endif
