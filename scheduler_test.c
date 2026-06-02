#include "include/scheduler.h"

#include <stdio.h>
#include <string.h>

static int expect_true(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        return 0;
    }
    return 1;
}

static int test_sequence_prompt_copy(void) {
    Sequence seq;
    int prompt[] = {11, 22, 33, 44};

    seq_init(&seq, 7, 7, 12);
    seq_set_prompt(&seq, prompt, 4, 2, (bf16_t *) 0x1234);

    if (!expect_true(seq.seq_id == 7, "seq_init sets seq_id") ||
        !expect_true(seq.max_new_tokens == 12, "seq_init sets max_new_tokens") ||
        !expect_true(seq.status == SEQ_WAITING, "seq_init sets waiting status") ||
        !expect_true(seq.num_prompt_tokens == 4, "seq_set_prompt stores prompt length") ||
        !expect_true(seq.num_audio_tokens == 2, "seq_set_prompt stores audio token count") ||
        !expect_true(seq.audio_embeds == (bf16_t *) 0x1234, "seq_set_prompt stores embeds pointer") ||
        !expect_true(seq.prompt_token_ids != prompt, "seq_set_prompt copies prompt buffer") ||
        !expect_true(memcmp(seq.prompt_token_ids, prompt, sizeof(prompt)) == 0, "seq_set_prompt copies prompt contents") ||
        !expect_true(seq.total_seq_len == 0, "seq_set_prompt leaves total_seq_len for postprocess")) {
        seq_free(&seq);
        return 0;
    }

    seq_free(&seq);
    return 1;
}

static int init_pool(KVPool *pool, int num_blocks, int block_size, int max_seqs, int max_blocks_per_seq) {
    memset(pool, 0, sizeof(*pool));
    pool->max_seqs = max_seqs;
    pool->max_blocks_per_seq = max_blocks_per_seq;
    return kv_pool_init(pool, num_blocks, block_size, 1, 1, 1) == 0;
}

static int test_prefill_and_incremental_decode(void) {
    KVPool pool;
    Scheduler sch;
    Sequence a;
    Sequence b;
    int prompt_a[] = {1, 2, 3};
    int prompt_b[] = {4, 5, 6, 7};
    ScheduleResult *res;
    int ok = 1;

    if (!init_pool(&pool, 4, 4, 4, 4)) {
        fprintf(stderr, "FAIL: kv_pool_init for incremental decode test\n");
        return 0;
    }

    scheduler_init(&sch, &pool, 4, 8);

    seq_init(&a, 1, 0, 2);
    seq_init(&b, 2, 1, 1);
    seq_set_prompt(&a, prompt_a, 3, 0, NULL);
    seq_set_prompt(&b, prompt_b, 4, 0, NULL);

    scheduler_add(&sch, &a);
    scheduler_add(&sch, &b);

    res = scheduler_schedule(&sch);
    ok &= expect_true(res != NULL, "prefill returns a result");
    ok &= expect_true(res->type == STEP_PREFILL, "first schedule is prefill");
    ok &= expect_true(res->num_seqs == 2, "prefill admits both sequences");
    ok &= expect_true(pool.free_top == 2, "prefill reserves prefix blocks only");
    ok &= expect_true(a.bt.num_blocks == 1, "seq A reserves one prefix block");
    ok &= expect_true(b.bt.num_blocks == 1, "seq B reserves one prefix block");

    scheduler_postprocess(&sch, res);
    ok &= expect_true(a.total_seq_len == 3, "prefill postprocess sets seq A length") &&
          expect_true(b.total_seq_len == 4, "prefill postprocess sets seq B length");

    res = scheduler_schedule(&sch);
    ok &= expect_true(res != NULL, "decode returns a result");
    ok &= expect_true(res->type == STEP_DECODE, "second schedule is decode");
    ok &= expect_true(res->num_seqs == 2, "decode keeps both running before block boundary");
    ok &= expect_true(sch.waiting_len == 0, "decode does not preempt before block boundary");

    scheduler_free(&sch);
    seq_free(&a);
    seq_free(&b);
    kv_pool_free(&pool);
    return ok;
}

static int test_decode_preemption(void) {
    KVPool pool;
    Scheduler sch;
    Sequence a;
    Sequence b;
    ScheduleResult *res;
    int block_a;
    int block_b;
    int ok = 1;

    if (!init_pool(&pool, 2, 4, 2, 4)) {
        fprintf(stderr, "FAIL: kv_pool_init for preemption test\n");
        return 0;
    }

    scheduler_init(&sch, &pool, 2, 8);
    seq_init(&a, 10, 0, 4);
    seq_init(&b, 20, 1, 4);
    a.seq_idx = 0;
    b.seq_idx = 1;
    a.status = SEQ_RUNNING;
    b.status = SEQ_RUNNING;
    a.total_seq_len = 4;
    b.total_seq_len = 1;

    block_table_init(&a.bt, &pool, a.seq_idx);
    block_table_init(&b.bt, &pool, b.seq_idx);

    block_a = kv_pool_alloc_block(&pool);
    block_b = kv_pool_alloc_block(&pool);
    if (!expect_true(block_a >= 0 && block_b >= 0, "manual block reservation succeeds")) {
        scheduler_free(&sch);
        seq_free(&a);
        seq_free(&b);
        kv_pool_free(&pool);
        return 0;
    }

    a.bt.h_table[0] = block_a;
    a.bt.num_blocks = 1;
    b.bt.h_table[0] = block_b;
    b.bt.num_blocks = 1;
    block_table_upload(&a.bt);
    block_table_upload(&b.bt);

    sch.running[0] = &a;
    sch.running[1] = &b;
    sch.running_len = 2;

    res = scheduler_schedule(&sch);
    ok &= expect_true(res != NULL, "preemption decode returns a result");
    ok &= expect_true(res->type == STEP_DECODE, "manual setup goes to decode");
    ok &= expect_true(res->num_seqs == 1, "decode preempts the last running sequence");
    ok &= expect_true(res->seqs[0] == &a, "current sequence remains running after preemption");
    ok &= expect_true(sch.running_len == 1, "running queue shrinks after preemption");
    ok &= expect_true(sch.waiting_len == 1 && sch.waiting[0] == &b, "preempted sequence moves to waiting head");
    ok &= expect_true(a.bt.num_blocks == 2, "current sequence receives a newly appended block");
    ok &= expect_true(b.status == SEQ_WAITING, "preempted sequence status becomes waiting");

    scheduler_free(&sch);
    block_table_free(&a.bt, &pool);
    seq_free(&a);
    seq_free(&b);
    kv_pool_free(&pool);
    return ok;
}

static int test_decode_self_preemption_when_no_victim(void) {
    KVPool pool;
    Scheduler sch;
    Sequence a;
    ScheduleResult *res;
    int block_a;
    int ok = 1;

    if (!init_pool(&pool, 1, 4, 1, 4)) {
        fprintf(stderr, "FAIL: kv_pool_init for self-preemption test\n");
        return 0;
    }

    scheduler_init(&sch, &pool, 1, 8);
    seq_init(&a, 30, 0, 4);
    a.seq_idx = 0;
    a.status = SEQ_RUNNING;
    a.total_seq_len = 4;

    block_table_init(&a.bt, &pool, a.seq_idx);
    block_a = kv_pool_alloc_block(&pool);
    if (!expect_true(block_a >= 0, "manual block reservation succeeds for self-preemption")) {
        scheduler_free(&sch);
        seq_free(&a);
        kv_pool_free(&pool);
        return 0;
    }

    a.bt.h_table[0] = block_a;
    a.bt.num_blocks = 1;
    block_table_upload(&a.bt);

    sch.running[0] = &a;
    sch.running_len = 1;

    res = scheduler_schedule(&sch);
    ok &= expect_true(res != NULL, "self-preemption schedule returns a result");
    ok &= expect_true(res->type == STEP_DECODE, "self-preemption stays in decode phase");
    ok &= expect_true(res->num_seqs == 0, "self-preempted sequence is not scheduled");
    ok &= expect_true(sch.running_len == 0, "running queue is empty after self-preemption");
    ok &= expect_true(sch.waiting_len == 1 && sch.waiting[0] == &a, "self-preempted sequence moves to waiting");
    ok &= expect_true(a.status == SEQ_WAITING, "self-preempted sequence status becomes waiting");
    ok &= expect_true(a.bt.num_blocks == 0, "self-preempted sequence releases all KV blocks");
    ok &= expect_true(pool.free_top == 1, "self-preemption frees the block");

    scheduler_free(&sch);
    seq_free(&a);
    kv_pool_free(&pool);
    return ok;
}

int main(void) {
    if (!test_sequence_prompt_copy() ||
        !test_prefill_and_incremental_decode() ||
        !test_decode_preemption() ||
        !test_decode_self_preemption_when_no_victim()) {
        return 1;
    }

    printf("scheduler tests passed\n");
    return 0;
}
