#include "../include/scheduler.h"

#include <stdlib.h>
#include <string.h>

static int scheduler_required_blocks(const Scheduler *sch, const Sequence *seq) {
    int prefix_tokens;
    int remaining_new_tokens;

    if (sch == NULL || seq == NULL || sch->block_size <= 0) {
        return 0;
    }

    prefix_tokens = seq->total_seq_len > seq->num_prompt_tokens ?
                    seq->total_seq_len : seq->num_prompt_tokens;
    remaining_new_tokens = seq->max_new_tokens - seq->n_generated;
    if (remaining_new_tokens < 0) {
        remaining_new_tokens = 0;
    }

    return (prefix_tokens + remaining_new_tokens + sch->block_size - 1) / sch->block_size;
}

static int scheduler_prefill_tokens(const Sequence *seq) {
    if (seq == NULL) {
        return 0;
    }

    return seq->total_seq_len > seq->num_prompt_tokens ?
           seq->total_seq_len : seq->num_prompt_tokens;
}

static void scheduler_prepare_block_table(Sequence *seq, KVPool *pool) {
    if (seq == NULL || pool == NULL) {
        return;
    }

    if (seq->bt.h_table == NULL) {
        block_table_init(&seq->bt, pool, seq->seq_idx);
        return;
    }

    seq->bt.seq_idx = seq->seq_idx;
    seq->bt.max_blocks = pool->max_blocks_per_seq;
    seq->bt.num_blocks = 0;
    seq->bt.d_table = pool->d_block_tables + (size_t) seq->seq_idx * (size_t) pool->max_blocks_per_seq;
    memset(seq->bt.h_table, 0, (size_t) seq->bt.max_blocks * sizeof(*seq->bt.h_table));
}

static void scheduler_waiting_remove_front(Scheduler *sch) {
    if (sch == NULL || sch->waiting_len <= 0) {
        return;
    }

    if (sch->waiting_len > 1) {
        memmove(sch->waiting, sch->waiting + 1,
                (size_t) (sch->waiting_len - 1) * sizeof(*sch->waiting));
    }
    sch->waiting_len--;
}

static void scheduler_waiting_push_front(Scheduler *sch, Sequence *seq) {
    if (sch == NULL || seq == NULL || sch->waiting_len >= sch->max_seqs) {
        return;
    }

    if (sch->waiting_len > 0) {
        memmove(sch->waiting + 1, sch->waiting,
                (size_t) sch->waiting_len * sizeof(*sch->waiting));
    }
    sch->waiting[0] = seq;
    sch->waiting_len++;
}

static Sequence *scheduler_running_pop_last(Scheduler *sch) {
    Sequence *seq;

    if (sch == NULL || sch->running_len <= 0) {
        return NULL;
    }

    seq = sch->running[sch->running_len - 1];
    sch->running[sch->running_len - 1] = NULL;
    sch->running_len--;
    return seq;
}

static int scheduler_preempt_one(Scheduler *sch, Sequence *preferred) {
    Sequence *victim;

    if (sch == NULL || sch->running_len <= 0) {
        return 0;
    }

    if (sch->running_len == 1 && preferred != NULL) {
        victim = preferred;
        sch->running[0] = NULL;
        sch->running_len = 0;
    } else {
        victim = scheduler_running_pop_last(sch);
    }

    if (victim == NULL) {
        return 0;
    }

    block_table_free(&victim->bt, sch->pool);
    block_table_upload(&victim->bt);
    victim->status = SEQ_WAITING;
    scheduler_waiting_push_front(sch, victim);
    return 1;
}

static int scheduler_append_block(Sequence *seq, KVPool *pool) {
    int block_id;

    if (seq == NULL || pool == NULL || seq->bt.h_table == NULL ||
        seq->bt.num_blocks >= seq->bt.max_blocks) {
        return -1;
    }

    block_id = kv_pool_alloc_block(pool);
    if (block_id < 0) {
        return -1;
    }

    seq->bt.h_table[seq->bt.num_blocks++] = block_id;
    block_table_upload(&seq->bt);
    return 0;
}

void scheduler_init(Scheduler *sch, KVPool *pool,
                    int max_seqs, int max_batched_tokens) {
    if (sch == NULL) {
        return;
    }

    memset(sch, 0, sizeof(*sch));
    sch->waiting = (Sequence **) calloc((size_t) max_seqs, sizeof(*sch->waiting));
    sch->running = (Sequence **) calloc((size_t) max_seqs, sizeof(*sch->running));
    sch->pool = pool;
    sch->max_seqs = max_seqs;
    sch->max_batched_tokens = max_batched_tokens;
    sch->block_size = (pool != NULL) ? pool->block_size : 0;
}

void scheduler_free(Scheduler *sch) {
    if (sch == NULL) {
        return;
    }

    free(sch->waiting);
    free(sch->running);
    memset(sch, 0, sizeof(*sch));
}

void scheduler_add(Scheduler *sch, Sequence *seq) {
    static int next_seq_idx = 0;

    if (sch == NULL || seq == NULL || sch->waiting_len >= sch->max_seqs) {
        return;
    }

    seq->status = SEQ_WAITING;
    seq->seq_idx = next_seq_idx++;
    sch->waiting[sch->waiting_len++] = seq;
}

ScheduleResult *scheduler_schedule(Scheduler *sch) {
    static ScheduleResult result;
    static Sequence **result_seqs = NULL;
    static int result_capacity = 0;
    int num_batched;
    int i;

    if (sch == NULL) {
        return NULL;
    }

    if (result_capacity < sch->max_seqs) {
        Sequence **new_seqs = (Sequence **) realloc(result_seqs,
                                                    (size_t) sch->max_seqs * sizeof(*result_seqs));
        if (new_seqs == NULL) {
            return NULL;
        }
        result_seqs = new_seqs;
        result_capacity = sch->max_seqs;
    }

    result.seqs = result_seqs;
    result.num_seqs = 0;
    result.type = STEP_PREFILL;
    num_batched = 0;

    while (sch->waiting_len > 0 && sch->running_len < sch->max_seqs) {
        Sequence *seq = sch->waiting[0];
        int needed;
        int prefill_tokens;

        if (seq == NULL) {
            scheduler_waiting_remove_front(sch);
            continue;
        }

        prefill_tokens = scheduler_prefill_tokens(seq);
        if (num_batched + prefill_tokens > sch->max_batched_tokens) {
            break;
        }

        needed = scheduler_required_blocks(sch, seq);
        if (sch->pool == NULL || needed > sch->pool->free_top) {
            break;
        }

        scheduler_prepare_block_table(seq, sch->pool);
        if (block_table_alloc(&seq->bt, sch->pool, needed) != 0) {
            if (seq->bt.h_table != NULL) {
                memset(seq->bt.h_table, 0,
                       (size_t) seq->bt.max_blocks * sizeof(*seq->bt.h_table));
            }
            seq->bt.num_blocks = 0;
            break;
        }
        block_table_upload(&seq->bt);

        seq->status = SEQ_RUNNING;
        scheduler_waiting_remove_front(sch);
        sch->running[sch->running_len++] = seq;
        result.seqs[result.num_seqs++] = seq;
        num_batched += prefill_tokens;
    }

    if (result.num_seqs > 0) {
        return &result;
    }

    result.type = STEP_DECODE;
    for (i = 0; i < sch->running_len; ++i) {
        Sequence *seq = sch->running[i];
        int needed_blocks;

        if (seq == NULL || sch->block_size <= 0) {
            continue;
        }

        needed_blocks = (seq->total_seq_len + 1 + sch->block_size - 1) / sch->block_size;
        while (seq->bt.num_blocks < needed_blocks) {
            while (sch->pool != NULL && sch->pool->free_top <= 0) {
                if (sch->running_len > 1) {
                    if (!scheduler_preempt_one(sch, NULL)) {
                        break;
                    }
                } else {
                    if (!scheduler_preempt_one(sch, seq)) {
                        break;
                    }
                }
                if (i >= sch->running_len) {
                    break;
                }
                seq = sch->running[i];
                if (seq == NULL) {
                    break;
                }
            }

            if (i >= sch->running_len || seq == NULL) {
                break;
            }

            if (scheduler_append_block(seq, sch->pool) != 0) {
                break;
            }
        }
    }

    for (i = 0; i < sch->running_len; ++i) {
        result.seqs[i] = sch->running[i];
    }
    result.num_seqs = sch->running_len;
    return &result;
}

void scheduler_postprocess(Scheduler *sch, ScheduleResult *result) {
    int i;

    (void) sch;

    if (result == NULL) {
        return;
    }

    if (result->type == STEP_PREFILL) {
        for (i = 0; i < result->num_seqs; ++i) {
            Sequence *seq = result->seqs[i];
            if (seq != NULL) {
                seq->total_seq_len = scheduler_prefill_tokens(seq);
            }
        }
        return;
    }

    for (i = 0; i < result->num_seqs; ++i) {
        Sequence *seq = result->seqs[i];
        if (seq != NULL) {
            seq->total_seq_len++;
            seq->n_generated++;
        }
    }
}

int scheduler_is_finished(const Scheduler *sch) {
    if (sch == NULL) {
        return 1;
    }

    return sch->waiting_len == 0 && sch->running_len == 0;
}
