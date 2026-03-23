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
} Engine;

int   engine_init(Engine *eng, const char *model_dir);
void  engine_free(Engine *eng);
int   engine_submit(Engine *eng, const float *pcm, int num_samples);
int   engine_step(Engine *eng, EngineResult *results, int *n_results, int max_results);

/*
 * Full pipeline: audio PCM float32 → transcribed text.
 * Caller must free() the returned string.
 */
char *engine_transcribe(Engine *eng, const float *pcm, int num_samples);

#endif
