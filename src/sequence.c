#include "../include/sequence.h"

#include <stdlib.h>
#include <string.h>

void seq_init(Sequence *s, int seq_id, int max_new_tokens) {
    if (s == NULL) {
        return;
    }

    memset(s, 0, sizeof(*s));
    s->seq_id = seq_id;
    s->max_new_tokens = max_new_tokens;
    s->status = SEQ_WAITING;
    s->eos_reason = 0;
}

void seq_set_prompt(Sequence *s, const int *token_ids, int num_prompt,
                    int num_audio_tokens, bf16_t *audio_embeds_gpu) {
    if (s == NULL) {
        return;
    }

    free(s->prompt_token_ids);
    s->prompt_token_ids = NULL;

    if (token_ids != NULL && num_prompt > 0) {
        s->prompt_token_ids = (int *) malloc((size_t) num_prompt * sizeof(int));
        if (s->prompt_token_ids != NULL) {
            memcpy(s->prompt_token_ids, token_ids, (size_t) num_prompt * sizeof(int));
        }
    }

    s->num_prompt_tokens = num_prompt;
    s->num_audio_tokens = num_audio_tokens;
    s->audio_embeds = audio_embeds_gpu;
    s->n_generated = 0;
    s->eos_reason = 0;
}

void seq_free(Sequence *s) {
    if (s == NULL) {
        return;
    }

    free(s->prompt_token_ids);
    free(s->generated_ids);
    free(s->output_text);
    free(s->bt.h_table);

    memset(s, 0, sizeof(*s));
}
