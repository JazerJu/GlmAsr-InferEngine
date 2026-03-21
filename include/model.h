#ifndef GLMASR_MODEL_H
#define GLMASR_MODEL_H

#include "types.h"

typedef struct {
    ModelConfig  cfg;
    WeightStore  ws;
    KVCache      kv;
    void        *cublas;       /* cublasHandle_t, opaque in C */
    Tensor       dequant_buf;  /* reusable bf16 buffer for FP4 dequant */
} Model;

int   model_load(Model *m, const char *model_dir);
void  model_free(Model *m);

void  model_config_from_json(const char *path, ModelConfig *cfg);

#endif
