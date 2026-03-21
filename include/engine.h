#ifndef GLMASR_ENGINE_H
#define GLMASR_ENGINE_H

#include "model.h"
#include "tokenizer.h"

typedef struct {
    Model      *model;
    Tokenizer  *tok;
    Tensor      mel_filters;   /* [201, 128] bf16 on GPU, transposed for coalesced access */
} Engine;

int   engine_init(Engine *eng, const char *model_dir);
void  engine_free(Engine *eng);

/*
 * Full pipeline: audio PCM float32 → transcribed text.
 * Caller must free() the returned string.
 */
char *engine_transcribe(Engine *eng, const float *pcm, int num_samples);

#endif
