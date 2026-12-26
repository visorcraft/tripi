/*
 * Host-native ASan+UBSan+LSan + TSan unit test suite for Wave 7 Track 3:
 *   - V3 (csrc/tripi_embed_batch.{h,c}):
 *       * 16-, 32-, and 64-input micro-batch splitting over small slot caps (cap=4, cap=8)
 *       * Per-input attention mask, seq_len, pool_pos, and orig_index preservation
 *       * Hidden-buffer 0x7FC0BEEF sentinel enforcement & per-slot failure isolation
 *       * Multi-tenant & single-input fairness (zero starvation behind 32-input array)
 *       * Sequence-length compatibility delta + skipped-tenant anti-starvation
 *       * Mid-batch cooperative cancellation
 *       * Single-owner serial vs true kernel-batched vector parity & separate telemetry
 *       * `--embed-model` co-residency check against live TriPiModelManager & TriPiDeviceLeaseRegistry
 *   - V4 (csrc/tripi_rerank.{h,c}):
 *       * Deterministic pair text/token formatting (BERT, RoBERTa, causal) & query-preserving truncation
 *       * Reference double-precision CLS_SIGMOID, CLS_SOFTMAX2, and LABEL_YESNO (2-logit & full-vocab)
 *       * Native bidirectional BERT cross-encoder + linear head hook (tripi_bert_enc.h)
 *       * Native causal yes/no label-logit hook
 *       * top_n, exact tie stability (score desc, original_index asc), return_documents
 *       * Strict Cohere/Jina JSON validation: empty/oversized docs, max_chunks_per_doc bounds,
 *         invalid/duplicate JSON, unknown fields, mid-request cancellation
 *       * Explicit refusal to use embedding-only roles as rerankers (never substituting cosine)
 *   - V5 (csrc/tripi_recall_migrate.{h,c}):
 *       * Complete 7-field + schema_version identity serialization, tamper detection & mismatch bits
 *       * Legacy hash & legacy static-table store detection & fail-closed rebuild gate
 *       * Atomic side-by-side migration across repo + 2 private tenants + 2 conversations
 *       * Interrupted rebuild safety (mid-build cancel, encoder error, NaN/bad norm, failed sanity,
 *         pre-swap abort) leaving live index 100% intact
 *       * Instant atomic rollback to prior generation
 *       * Concurrent reader safety (pinned old reader + 4 active reader threads during live swaps)
 *       * 2-tenant & 2-conversation private scope isolation preserved through rebuild & rollback
 */
#define _GNU_SOURCE

#include "tripi_bert_enc.h"
#include "tripi_device_lease.h"
#include "tripi_embed.h"
#include "tripi_embed_batch.h"
#include "tripi_embed_static.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_gguf.h"
#include "tripi_model_manager.h"
#include "tripi_recall_migrate.h"
#include "tripi_rerank.h"

#define TRIPI_SERVER_RERANK_HEAD_HELPERS_ONLY 1
#include "tripi_server_routes_embed_rerank.c"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static atomic_int g_pass = 0;
static atomic_int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { atomic_fetch_add(&g_pass, 1); } \
    else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
    } \
} while (0)

static void test_rm_rf(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (!S_ISDIR(st.st_mode)) { (void)unlink(path); return; }
    DIR *d = opendir(path);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char child[1024];
        snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
        test_rm_rf(child);
    }
    closedir(d);
    (void)rmdir(path);
}

static void make_temp_dir(char out[256], const char *tag) {
    static atomic_uint_fast64_t seq = 1u;
    uint64_t n = atomic_fetch_add(&seq, 1u);
    snprintf(out, 256u, "/tmp/tripi_test_%s_%ld_%llu", tag, (long)getpid(), (unsigned long long)n);
    test_rm_rf(out);
    (void)mkdir(out, 0755);
}

static void write_dummy_file(const char *path, const char *content) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        if (content && content[0]) {
            ssize_t wn = write(fd, content, strlen(content));
            (void)wn;
        }
        close(fd);
    }
}

/* ============================================================================
 * PART 1: V3 Embedding Micro-Batching & Co-Residency Tests
 * ============================================================================ */
typedef struct {
    int32_t     hidden_dim;
    size_t      expected_slot_cap;
    atomic_int  batch_calls;
    atomic_int  serial_calls;
    atomic_int  max_seen_slots;
    atomic_bool cap_violated;
    atomic_bool mask_mismatch;
    atomic_bool pool_pos_mismatch;

    /* Optional synchronization gate to deterministically inject concurrent jobs / cancel */
    pthread_mutex_t gate_mu;
    pthread_cond_t  gate_cv;
    bool            use_gate;
    int             gate_after_pass;
    bool            gate_reached;
    bool            gate_released;

    /* Optional fault injection */
    bool            skip_write_sentinel;
    int32_t         nan_trigger_token;

    /* Optional deterministic pass-index tracker for a sentinel token (zero wakeup race) */
    int32_t         watch_token;
    atomic_int      watch_token_pass;
} MockBatchBackend;

static void mock_compute_row(int32_t tok, int32_t pos, int32_t H, float *dst) {
    for (int32_t h = 0; h < H; h++) {
        double angle = 0.13 * (double)(tok + 1) * (double)(h + 1) + 0.07 * (double)(pos + 1);
        dst[h] = (float)(sin(angle) + 0.25 * cos(angle * 0.5) + 0.1);
    }
}

static void mock_fill_slot(
    MockBatchBackend *mb,
    const int32_t *token_ids,
    const uint8_t *mask,
    int32_t seq_len,
    int32_t expected_pool_pos,
    bool want_all_hidden,
    float *out_hidden
) {
    if (mb->skip_write_sentinel) return;
    int32_t H = mb->hidden_dim;

    /* Check mask/pool_pos integrity */
    int32_t last_active = -1;
    for (int32_t t = 0; t < seq_len; t++) {
        if (!mask || mask[t] != 0u) last_active = t;
    }
    if (!want_all_hidden && expected_pool_pos >= 0 && expected_pool_pos != last_active) {
        atomic_store(&mb->pool_pos_mismatch, true);
    }

    if (!want_all_hidden) {
        int32_t pos = (last_active >= 0) ? last_active : (seq_len - 1);
        mock_compute_row(token_ids[pos], pos, H, out_hidden);
        if (mb->nan_trigger_token >= 0 && token_ids[pos] == mb->nan_trigger_token) {
            out_hidden[0] = NAN;
        }
    } else {
        for (int32_t t = 0; t < seq_len; t++) {
            if (mask && mask[t] == 0u) continue;
            float *row = out_hidden + (size_t)t * (size_t)H;
            mock_compute_row(token_ids[t], t, H, row);
            if (mb->nan_trigger_token >= 0 && token_ids[t] == mb->nan_trigger_token) {
                row[0] = NAN;
            }
        }
    }
}

static int mock_forward_batch(
    void *ctx,
    const TriPiEmbedBatchSlotInput *slots,
    size_t n_slots,
    bool want_all_hidden,
    float *const *out_slot_hidden,
    char *err_buf,
    size_t err_cap
) {
    (void)err_buf; (void)err_cap;
    MockBatchBackend *mb = (MockBatchBackend *)ctx;
    int call_no = atomic_fetch_add(&mb->batch_calls, 1) + 1;

    int prev_max = atomic_load(&mb->max_seen_slots);
    while ((int)n_slots > prev_max &&
           !atomic_compare_exchange_weak(&mb->max_seen_slots, &prev_max, (int)n_slots)) {}

    if (mb->expected_slot_cap > 0u && n_slots > mb->expected_slot_cap) {
        atomic_store(&mb->cap_violated, true);
    }

    for (size_t s = 0; s < n_slots; s++) {
        /* Validate active_len equals sum of mask */
        int32_t act = 0;
        for (int32_t t = 0; t < slots[s].seq_len; t++) {
            if (slots[s].attention_mask[t]) act++;
        }
        if (act != slots[s].active_len) {
            atomic_store(&mb->mask_mismatch, true);
        }
        if (mb->watch_token > 0 && slots[s].seq_len > 0 &&
            slots[s].token_ids[0] == mb->watch_token) {
            int expected = 0;
            atomic_compare_exchange_strong(&mb->watch_token_pass, &expected, call_no);
        }
        mock_fill_slot(mb, slots[s].token_ids, slots[s].attention_mask,
                       slots[s].seq_len, slots[s].pool_pos, want_all_hidden,
                       out_slot_hidden[s]);
    }

    if (mb->use_gate && call_no == mb->gate_after_pass) {
        pthread_mutex_lock(&mb->gate_mu);
        mb->gate_reached = true;
        pthread_cond_broadcast(&mb->gate_cv);
        while (!mb->gate_released) {
            pthread_cond_wait(&mb->gate_cv, &mb->gate_mu);
        }
        pthread_mutex_unlock(&mb->gate_mu);
    }
    return 0;
}

static int mock_forward_single(
    void *ctx,
    const int32_t *token_ids,
    const uint8_t *attention_mask_opt,
    int32_t n_tokens,
    bool want_all_hidden,
    float *out_hidden,
    char *err_buf,
    size_t err_cap
) {
    (void)err_buf; (void)err_cap;
    MockBatchBackend *mb = (MockBatchBackend *)ctx;
    atomic_fetch_add(&mb->serial_calls, 1);
    mock_fill_slot(mb, token_ids, attention_mask_opt, n_tokens, -1, want_all_hidden, out_hidden);
    return 0;
}

static void init_mock_batch_cfg(TriPiEmbedBatchConfig *cfg, int32_t H,
                                TriPiEmbedPooling pool, TriPiEmbedBatchExecMode mode,
                                size_t slot_cap) {
    tripi_embed_batch_config_init(cfg);
    cfg->meta.arch_kind       = TRIPI_EMBED_ARCH_BERT;
    cfg->meta.pooling         = pool;
    cfg->meta.hidden_dim      = H;
    cfg->meta.vocab_size      = 512;
    cfg->meta.context_length  = 128;
    cfg->meta.pad_id          = 0;
    cfg->meta.mrl_supported   = true;
    cfg->meta.mrl_min_dim     = 4;
    cfg->exec_mode            = mode;
    cfg->max_batch_slots      = slot_cap;
    cfg->max_tokens_per_input = 64;
}

static void test_v3_batch_splitting_and_parity(void) {
    printf("[V3] Testing 16/32/64-input micro-batch splitting, mask/pool preservation & serial parity...\n");
    const int32_t H = 16;

    /* Test both MEAN (all-hidden with pads) and LAST (single-row last active) */
    TriPiEmbedPooling pools[2] = { TRIPI_EMBED_POOL_MEAN, TRIPI_EMBED_POOL_LAST };
    size_t counts[3] = { 16u, 32u, 64u };
    size_t caps[2]   = { 4u, 8u };

    for (int pi = 0; pi < 2; pi++) {
        for (int ci = 0; ci < 3; ci++) {
            size_t N = counts[ci];
            size_t cap = caps[pi]; /* 4 for MEAN, 8 for LAST */

            MockBatchBackend mb_batch, mb_serial;
            memset(&mb_batch, 0, sizeof(mb_batch));
            memset(&mb_serial, 0, sizeof(mb_serial));
            mb_batch.hidden_dim        = H;
            mb_batch.expected_slot_cap = cap;
            mb_batch.nan_trigger_token = -1;
            mb_serial.hidden_dim       = H;
            mb_serial.nan_trigger_token = -1;

            TriPiEmbedBatchBackendOps ops = {
                .forward_batch_hidden  = mock_forward_batch,
                .forward_single_hidden = mock_forward_single,
                .reset                 = NULL,
                .destroy               = NULL,
            };

            TriPiEmbedBatchConfig cfg_b, cfg_s;
            init_mock_batch_cfg(&cfg_b, H, pools[pi], TRIPI_EMBED_BATCH_EXEC_KERNEL_BATCH, cap);
            init_mock_batch_cfg(&cfg_s, H, pools[pi], TRIPI_EMBED_BATCH_EXEC_SERIAL, cap);

            char err[256] = {0};
            TriPiEmbedBatchScheduler *sb = tripi_embed_batch_scheduler_create(
                "embed-ctx-v3", NULL, &ops, &mb_batch, &cfg_b, err, sizeof(err));
            TriPiEmbedBatchScheduler *ss = tripi_embed_batch_scheduler_create(
                "embed-ctx-v3", NULL, &ops, &mb_serial, &cfg_s, err, sizeof(err));
            CHECK(sb != NULL && ss != NULL, "scheduler create failed: %s", err);

            /* Build N heterogeneous token sequences with varying lengths and pad_id=0 */
            int32_t tok_storage[64][12];
            TriPiEmbedInput inputs[64];
            for (size_t i = 0; i < N; i++) {
                size_t len = 3u + (i % 7u); /* lengths 3..9 */
                for (size_t t = 0; t < len; t++) {
                    /* Inject trailing pad tokens on even indices to exercise mask & pool_pos */
                    if ((i % 2u == 0u) && t + 1u == len) {
                        tok_storage[i][t] = 0; /* pad_id */
                    } else {
                        tok_storage[i][t] = (int32_t)(10 + ((i * 13u + t * 5u) % 200u));
                    }
                }
                inputs[i].kind      = TRIPI_EMBED_INPUT_TOKENS;
                inputs[i].token_ids = tok_storage[i];
                inputs[i].n_tokens  = len;
                inputs[i].text      = NULL;
                inputs[i].text_len  = 0u;
            }

            TriPiEmbedRequest req;
            tripi_embed_request_init(&req);
            req.model      = "embed-ctx-v3";
            req.inputs     = inputs;
            req.n_inputs   = N;
            req.normalize  = true;

            TriPiEmbedResponse rb, rs;
            TriPiEmbedCtxDetail db = TRIPI_EMBED_CTX_OK, ds = TRIPI_EMBED_CTX_OK;
            TriPiEmbedStatus stb = tripi_embed_batch_encode_sync(
                sb, "tenant-a", &req, 5000u, &rb, &db, err, sizeof(err));
            TriPiEmbedStatus sts = tripi_embed_batch_encode_sync(
                ss, "tenant-a", &req, 5000u, &rs, &ds, err, sizeof(err));

            CHECK(stb == TRIPI_EMBED_OK && sts == TRIPI_EMBED_OK,
                  "encode failed (N=%zu pool=%d stb=%d sts=%d err=%s)", N, pi, stb, sts, err);
            CHECK(!atomic_load(&mb_batch.cap_violated), "slot cap violated for cap=%zu", cap);
            CHECK(!atomic_load(&mb_batch.mask_mismatch), "attention mask mismatch");
            CHECK(!atomic_load(&mb_batch.pool_pos_mismatch), "pool_pos mismatch");
            CHECK((size_t)atomic_load(&mb_batch.max_seen_slots) == cap,
                  "expected max_seen_slots=%zu got %d", cap, atomic_load(&mb_batch.max_seen_slots));

            /* Exact vector parity across all N inputs (order preserved!) */
            double max_diff = 0.0;
            for (size_t i = 0; i < N * (size_t)H; i++) {
                double d = fabs((double)rb.vectors[i] - (double)rs.vectors[i]);
                if (d > max_diff) max_diff = d;
            }
            CHECK(max_diff < 1e-6, "serial vs kernel-batch max_diff=%.3e (N=%zu pool=%d)", max_diff, N, pi);

            /* Verify strictly separate telemetry between serial and kernel-batched paths */
            TriPiEmbedBatchTelemetry tb, ts;
            tripi_embed_batch_telemetry_snapshot(sb, &tb);
            tripi_embed_batch_telemetry_snapshot(ss, &ts);
            CHECK(tb.kernel_batch_stats.passes == N / cap && tb.serial_stats.passes == 0u,
                  "batch telemetry mismatch: kb=%llu ser=%llu",
                  (unsigned long long)tb.kernel_batch_stats.passes,
                  (unsigned long long)tb.serial_stats.passes);
            CHECK(tb.kernel_batch_stats.multi_slot_passes == N / cap,
                  "multi_slot_passes mismatch");
            CHECK(tb.kernel_batch_stats.inputs_encoded == N, "batch inputs_encoded mismatch");
            CHECK(ts.serial_stats.passes == N && ts.kernel_batch_stats.passes == 0u,
                  "serial telemetry mismatch: ser=%llu kb=%llu",
                  (unsigned long long)ts.serial_stats.passes,
                  (unsigned long long)ts.kernel_batch_stats.passes);
            CHECK(ts.serial_stats.inputs_encoded == N, "serial inputs_encoded mismatch");

            tripi_embed_response_free(&rb);
            tripi_embed_response_free(&rs);
            tripi_embed_batch_scheduler_destroy(sb);
            tripi_embed_batch_scheduler_destroy(ss);
        }
    }
}

static void test_v3_fairness_and_cancellation(void) {
    printf("[V3] Testing multi-tenant fairness (no starvation), mid-batch cancel & sentinel isolation...\n");
    const int32_t H = 8;
    MockBatchBackend mb;
    memset(&mb, 0, sizeof(mb));
    mb.hidden_dim        = H;
    mb.expected_slot_cap = 4u;
    mb.use_gate          = true;
    mb.gate_after_pass   = 1;
    mb.nan_trigger_token = -1;
    mb.watch_token       = 101;
    atomic_init(&mb.watch_token_pass, 0);
    pthread_mutex_init(&mb.gate_mu, NULL);
    pthread_cond_init(&mb.gate_cv, NULL);

    TriPiEmbedBatchBackendOps ops = {
        .forward_batch_hidden  = mock_forward_batch,
        .forward_single_hidden = mock_forward_single,
    };
    TriPiEmbedBatchConfig cfg;
    init_mock_batch_cfg(&cfg, H, TRIPI_EMBED_POOL_MEAN, TRIPI_EMBED_BATCH_EXEC_KERNEL_BATCH, 4u);

    char err[256] = {0};
    TriPiEmbedBatchScheduler *sched = tripi_embed_batch_scheduler_create(
        "embed-fair", NULL, &ops, &mb, &cfg, err, sizeof(err));
    CHECK(sched != NULL, "create fair scheduler failed: %s", err);

    /* Tenant A submits a large 32-input request */
    int32_t big_toks[32][4];
    TriPiEmbedInput big_in[32];
    for (int i = 0; i < 32; i++) {
        for (int t = 0; t < 4; t++) big_toks[i][t] = 20 + i + t;
        big_in[i].kind      = TRIPI_EMBED_INPUT_TOKENS;
        big_in[i].token_ids = big_toks[i];
        big_in[i].n_tokens  = 4u;
        big_in[i].text      = NULL;
        big_in[i].text_len  = 0u;
    }
    TriPiEmbedRequest req_big;
    tripi_embed_request_init(&req_big);
    req_big.inputs    = big_in;
    req_big.n_inputs  = 32u;
    req_big.normalize = true;

    TriPiEmbedBatchJob *job_big = NULL;
    CHECK(tripi_embed_batch_submit(sched, "tenant-heavy", &req_big, &job_big, err, sizeof(err))
          == TRIPI_EMBED_CTX_OK, "submit heavy job failed");

    /* Wait until Pass 1 of tenant-heavy reaches gate */
    pthread_mutex_lock(&mb.gate_mu);
    while (!mb.gate_reached) pthread_cond_wait(&mb.gate_cv, &mb.gate_mu);
    pthread_mutex_unlock(&mb.gate_mu);

    /* Now Tenant B submits a single-input interactive request while Tenant A still has 28 items! */
    int32_t small_toks[4] = { 101, 102, 103, 104 };
    TriPiEmbedInput small_in = {
        .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = small_toks, .n_tokens = 4u
    };
    TriPiEmbedRequest req_small;
    tripi_embed_request_init(&req_small);
    req_small.inputs    = &small_in;
    req_small.n_inputs  = 1u;
    req_small.normalize = true;

    TriPiEmbedBatchJob *job_small = NULL;
    CHECK(tripi_embed_batch_submit(sched, "tenant-interactive", &req_small, &job_small, err, sizeof(err))
          == TRIPI_EMBED_CTX_OK, "submit interactive job failed");

    /* Release gate and verify interactive job finishes BEFORE tenant-heavy's 8 passes complete! */
    pthread_mutex_lock(&mb.gate_mu);
    mb.gate_released = true;
    pthread_cond_broadcast(&mb.gate_cv);
    pthread_mutex_unlock(&mb.gate_mu);

    TriPiEmbedResponse r_small;
    TriPiEmbedCtxDetail d_small = TRIPI_EMBED_CTX_OK;
    CHECK(tripi_embed_batch_wait(job_small, 5000u, &r_small, &d_small, err, sizeof(err))
          == TRIPI_EMBED_OK, "interactive job failed: %s", err);
    int small_pass = atomic_load(&mb.watch_token_pass);
    CHECK(small_pass >= 2 && small_pass < 8,
          "single-input tenant starved! small_pass=%d (expected in [2, 7])",
          small_pass);

    TriPiEmbedResponse r_big;
    TriPiEmbedCtxDetail d_big = TRIPI_EMBED_CTX_OK;
    CHECK(tripi_embed_batch_wait(job_big, 5000u, &r_big, &d_big, err, sizeof(err))
          == TRIPI_EMBED_OK, "heavy job failed: %s", err);
    CHECK(r_big.n_inputs == 32u && r_small.n_inputs == 1u, "unexpected output counts");

    TriPiEmbedBatchTelemetry tel;
    tripi_embed_batch_telemetry_snapshot(sched, &tel);
    CHECK(tel.fairness_interleaves >= 1u, "expected >=1 fair interleaved pass, got %llu",
          (unsigned long long)tel.fairness_interleaves);

    tripi_embed_response_free(&r_small);
    tripi_embed_response_free(&r_big);
    tripi_embed_batch_job_release(job_small);
    tripi_embed_batch_job_release(job_big);

    /* Mid-batch cancellation test: cancel 32-input job right after Pass 1! */
    pthread_mutex_lock(&mb.gate_mu);
    mb.gate_reached    = false;
    mb.gate_released   = false;
    mb.gate_after_pass = atomic_load(&mb.batch_calls) + 1;
    pthread_mutex_unlock(&mb.gate_mu);

    TriPiEmbedBatchJob *job_cancel = NULL;
    CHECK(tripi_embed_batch_submit(sched, "tenant-cancel", &req_big, &job_cancel, err, sizeof(err))
          == TRIPI_EMBED_CTX_OK, "submit cancel job failed");

    pthread_mutex_lock(&mb.gate_mu);
    while (!mb.gate_reached) pthread_cond_wait(&mb.gate_cv, &mb.gate_mu);
    int calls_at_cancel = atomic_load(&mb.batch_calls);
    tripi_embed_batch_cancel(sched, job_cancel);
    mb.gate_released = true;
    pthread_cond_broadcast(&mb.gate_cv);
    pthread_mutex_unlock(&mb.gate_mu);

    TriPiEmbedResponse r_cancel;
    TriPiEmbedCtxDetail d_cancel = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus st_cancel = tripi_embed_batch_wait(
        job_cancel, 5000u, &r_cancel, &d_cancel, err, sizeof(err));
    CHECK(st_cancel != TRIPI_EMBED_OK && d_cancel == TRIPI_EMBED_CTX_ERR_CANCELLED,
          "expected CANCELLED, got st=%d detail=%d", st_cancel, d_cancel);
    CHECK(atomic_load(&mb.batch_calls) == calls_at_cancel,
          "cancelled job ran extra passes (%d vs %d)",
          atomic_load(&mb.batch_calls), calls_at_cancel);
    tripi_embed_response_free(&r_cancel);
    tripi_embed_batch_job_release(job_cancel);

    /* Timeout cancellation via encode_sync with out_detail_opt == NULL must still cancel! */
    pthread_mutex_lock(&mb.gate_mu);
    mb.gate_reached    = false;
    mb.gate_released   = false;
    mb.gate_after_pass = atomic_load(&mb.batch_calls) + 1;
    pthread_mutex_unlock(&mb.gate_mu);

    TriPiEmbedResponse r_to;
    TriPiEmbedStatus st_to = tripi_embed_batch_encode_sync(
        sched, "tenant-timeout-null-det", &req_big, 40u, &r_to, NULL, err, sizeof(err));
    CHECK(st_to != TRIPI_EMBED_OK && strstr(err, "timed out") != NULL,
          "expected timeout with NULL out_detail_opt, got st=%d err=%s", st_to, err);
    tripi_embed_response_free(&r_to);

    int calls_before_release = atomic_load(&mb.batch_calls);
    pthread_mutex_lock(&mb.gate_mu);
    mb.gate_released = true;
    pthread_cond_broadcast(&mb.gate_cv);
    pthread_mutex_unlock(&mb.gate_mu);

    /* Submit a tiny probe job to flush the worker and verify cancelled timeout job ran no extra passes */
    TriPiEmbedResponse r_probe;
    CHECK(tripi_embed_batch_encode_sync(sched, "tenant-flush", &req_small, 5000u,
                                        &r_probe, NULL, err, sizeof(err)) == TRIPI_EMBED_OK,
          "flush probe after timeout cancel failed: %s", err);
    tripi_embed_response_free(&r_probe);
    CHECK(atomic_load(&mb.batch_calls) == calls_before_release + 1,
          "timed-out job with out_detail_opt==NULL was NOT cancelled (calls=%d vs expected %d)",
          atomic_load(&mb.batch_calls), calls_before_release + 1);

    /* Per-slot fault isolation: bad NaN token in Job X must not poison Job Y in same pass */
    mb.use_gate          = false;
    mb.nan_trigger_token = 444;
    int32_t bad_toks[3]  = { 10, 444, 12 };
    int32_t good_toks[3] = { 10, 11, 12 };
    TriPiEmbedInput bad_in  = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = bad_toks,  .n_tokens = 3u };
    TriPiEmbedInput good_in = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = good_toks, .n_tokens = 3u };
    TriPiEmbedRequest rq_bad, rq_good;
    tripi_embed_request_init(&rq_bad);  rq_bad.inputs  = &bad_in;  rq_bad.n_inputs  = 1u; rq_bad.normalize  = true;
    tripi_embed_request_init(&rq_good); rq_good.inputs = &good_in; rq_good.n_inputs = 1u; rq_good.normalize = true;

    TriPiEmbedBatchJob *jb_bad = NULL, *jb_good = NULL;
    CHECK(tripi_embed_batch_submit(sched, "t-bad", &rq_bad, &jb_bad, err, sizeof(err)) == TRIPI_EMBED_CTX_OK,
          "submit bad job");
    CHECK(tripi_embed_batch_submit(sched, "t-good", &rq_good, &jb_good, err, sizeof(err)) == TRIPI_EMBED_CTX_OK,
          "submit good job");

    TriPiEmbedResponse r_bad, r_good;
    TriPiEmbedCtxDetail d_bad = TRIPI_EMBED_CTX_OK, d_good = TRIPI_EMBED_CTX_OK;
    CHECK(tripi_embed_batch_wait(jb_bad, 5000u, &r_bad, &d_bad, err, sizeof(err)) == TRIPI_EMBED_ERR_DEGENERATE_NORM
          && d_bad == TRIPI_EMBED_CTX_ERR_NONFINITE, "bad job should fail NONFINITE");
    CHECK(tripi_embed_batch_wait(jb_good, 5000u, &r_good, &d_good, err, sizeof(err)) == TRIPI_EMBED_OK,
          "healthy job poisoned by bad slot");
    tripi_embed_response_free(&r_bad);
    tripi_embed_response_free(&r_good);
    tripi_embed_batch_job_release(jb_bad);
    tripi_embed_batch_job_release(jb_good);

    /* Unwritten 0x7FC0BEEF sentinel failure test */
    mb.nan_trigger_token   = -1;
    mb.skip_write_sentinel = true;
    TriPiEmbedResponse r_sent;
    TriPiEmbedCtxDetail d_sent = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus st_sent = tripi_embed_batch_encode_sync(
        sched, "t-sent", &rq_good, 5000u, &r_sent, &d_sent, err, sizeof(err));
    CHECK(st_sent != TRIPI_EMBED_OK && d_sent == TRIPI_EMBED_CTX_ERR_SENTINEL,
          "expected SENTINEL failure, got st=%d detail=%d", st_sent, d_sent);
    tripi_embed_response_free(&r_sent);

    tripi_embed_batch_scheduler_destroy(sched);
    pthread_cond_destroy(&mb.gate_cv);
    pthread_mutex_destroy(&mb.gate_mu);
}

typedef struct {
    TriPiEmbedBatchScheduler *sched;
    int                       tid;
    atomic_int               *errors;
} ConcurrentEmbedArg;

static void *concurrent_embed_thread(void *arg) {
    ConcurrentEmbedArg *ca = (ConcurrentEmbedArg *)arg;
    char tenant[32];
    snprintf(tenant, sizeof(tenant), "tenant-%d", ca->tid % 3);

    for (int iter = 0; iter < 6; iter++) {
        size_t n_in = (ca->tid % 2 == 0) ? 1u : 8u;
        int32_t toks[8][5];
        TriPiEmbedInput ins[8];
        for (size_t i = 0; i < n_in; i++) {
            for (int t = 0; t < 5; t++) toks[i][t] = 10 + ca->tid * 17 + iter * 7 + (int)i + t;
            ins[i].kind      = TRIPI_EMBED_INPUT_TOKENS;
            ins[i].token_ids = toks[i];
            ins[i].n_tokens  = 5u;
            ins[i].text      = NULL;
            ins[i].text_len  = 0u;
        }
        TriPiEmbedRequest req;
        tripi_embed_request_init(&req);
        req.inputs    = ins;
        req.n_inputs  = n_in;
        req.normalize = true;

        TriPiEmbedResponse resp;
        TriPiEmbedCtxDetail det = TRIPI_EMBED_CTX_OK;
        char err[128] = {0};
        TriPiEmbedStatus st = tripi_embed_batch_encode_sync(
            ca->sched, tenant, &req, 5000u, &resp, &det, err, sizeof(err));
        if (st != TRIPI_EMBED_OK || resp.n_inputs != n_in) {
            atomic_fetch_add(ca->errors, 1);
        }
        tripi_embed_response_free(&resp);
    }
    return NULL;
}

static void test_v3_concurrent_stress_and_seq_delta(void) {
    printf("[V3] Testing 6-thread concurrent TSan stress & max_seq_len_delta anti-starvation...\n");
    const int32_t H = 8;
    MockBatchBackend mb;
    memset(&mb, 0, sizeof(mb));
    mb.hidden_dim        = H;
    mb.expected_slot_cap = 4u;
    mb.nan_trigger_token = -1;

    TriPiEmbedBatchBackendOps ops = {
        .forward_batch_hidden  = mock_forward_batch,
        .forward_single_hidden = mock_forward_single,
    };
    TriPiEmbedBatchConfig cfg;
    init_mock_batch_cfg(&cfg, H, TRIPI_EMBED_POOL_MEAN, TRIPI_EMBED_BATCH_EXEC_KERNEL_BATCH, 4u);
    cfg.max_seq_len_delta = 2u;

    char err[256] = {0};
    TriPiEmbedBatchScheduler *sched = tripi_embed_batch_scheduler_create(
        "embed-tsan", NULL, &ops, &mb, &cfg, err, sizeof(err));
    CHECK(sched != NULL, "create tsan scheduler failed");

    pthread_t th[6];
    ConcurrentEmbedArg args[6];
    atomic_int errs = 0;
    for (int i = 0; i < 6; i++) {
        args[i].sched  = sched;
        args[i].tid    = i;
        args[i].errors = &errs;
        pthread_create(&th[i], NULL, concurrent_embed_thread, &args[i]);
    }
    for (int i = 0; i < 6; i++) pthread_join(th[i], NULL);
    CHECK(atomic_load(&errs) == 0, "concurrent embed threads had %d errors", atomic_load(&errs));
    CHECK(!atomic_load(&mb.cap_violated), "slot cap violated under concurrency");

    tripi_embed_batch_scheduler_shutdown(sched, true);
    tripi_embed_batch_scheduler_destroy(sched);
}

static void *dummy_mm_load(const TriPiCatalogModelSpec *spec, void *user,
                           uint64_t *out_actual_bytes, char *err_buf, size_t err_cap) {
    (void)user; (void)err_buf; (void)err_cap;
    if (out_actual_bytes) *out_actual_bytes = spec->resident_bytes;
    int *p = (int *)malloc(sizeof(int));
    if (p) *p = 42;
    return p;
}
static void dummy_mm_destroy(const TriPiCatalogModelSpec *spec, void *runtime, void *user) {
    (void)spec; (void)user;
    free(runtime);
}

static void test_v3_coresidency_admission(void) {
    printf("[V3] Testing --embed-model co-residency admit/refuse with TriPiModelManager & TriPiDeviceLease...\n");

    /* Build a live TriPiModelManager with 16 GiB RAM budget, 2 GiB headroom, and a 10 GiB chat model */
    TriPiLegacyModelOpts lopts;
    tripi_legacy_model_opts_default(&lopts);
    lopts.model_path       = "/models/qwen-chat.gguf";
    lopts.alias            = "chat-main";
    lopts.role             = TRIPI_MODEL_ROLE_CHAT;
    lopts.resident_bytes   = 10ULL * 1024ULL * 1024ULL * 1024ULL;
    lopts.ram_budget_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    CHECK(tripi_model_catalog_synth_legacy(&lopts, &cat, err, sizeof(err)) == 0,
          "synth legacy catalog failed: %s", err);

    TriPiModelRuntimeOps mops;
    memset(&mops, 0, sizeof(mops));
    mops.load    = dummy_mm_load;
    mops.destroy = dummy_mm_destroy;

    TriPiModelManagerConfig mcfg;
    tripi_model_manager_config_default(&mcfg);
    mcfg.server_headroom_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    mcfg.disable_reaper_thread = true;

    TriPiModelManager *mgr = tripi_model_manager_create(&cat, &mops, &mcfg, err, sizeof(err));
    CHECK(mgr != NULL, "model manager create failed: %s", err);
    CHECK(tripi_model_manager_preload_all(mgr, err, sizeof(err)) == TRIPI_MM_OK,
          "preload chat-main failed: %s", err);

    TriPiDeviceLeaseRegistry reg;
    CHECK(tripi_dev_lease_registry_init(&reg) == 0, "device lease registry init failed");
    TriPiDeviceLease chat_lease;
    memset(&chat_lease, 0, sizeof(chat_lease));
    CHECK(tripi_dev_lease_acquire_in(&reg, TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU,
                                     "chat-main", &chat_lease, err, sizeof(err)) == TRIPI_DEV_LEASE_OK,
          "acquire NPU lease for chat-main failed: %s", err);

    TriPiEmbedCoresidencyRequest creq;
    TriPiEmbedCoresidencyDecision dec;

    /* 1. Disabled opt-in -> defaults to DEDICATED */
    tripi_embed_coresidency_request_init(&creq);
    creq.embed_mem.model_resident_bytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_DEDICATED
          && dec.reason == TRIPI_EMBED_CORES_DENIED_DISABLED,
          "disabled must default to DEDICATED (reason=%s)",
          tripi_embed_coresidency_reason_name(dec.reason));

    /* 2. Valid CPU-only co-residency (10 GiB + 1.5 GiB peak <= 16 GiB, rem 4.5 GiB >= 2 GiB headroom) -> ADMITTED */
    creq.enable_coresidency           = true;
    creq.embed_role                   = TRIPI_MODEL_ROLE_EMBED;
    creq.embed_device_policy          = TRIPI_DEV_POLICY_CPU;
    creq.embed_mem.model_resident_bytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;
    creq.embed_mem.loading_peak_bytes   = 512ULL * 1024ULL * 1024ULL;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_CORESIDENT
          && dec.reason == TRIPI_EMBED_CORES_ADMITTED,
          "CPU co-residency within budget should admit (diag=%s)", dec.diagnostic);

    /* 3. Exceeds RAM headroom (10 + 5 = 15 <= 16, rem 1 GiB < 2 GiB headroom) -> DEDICATED */
    creq.embed_mem.model_resident_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    creq.embed_mem.loading_peak_bytes   = 1ULL * 1024ULL * 1024ULL * 1024ULL;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_DEDICATED
          && dec.reason == TRIPI_EMBED_CORES_DENIED_HEADROOM,
          "headroom violation must refuse (got %s)", tripi_embed_coresidency_reason_name(dec.reason));

    /* 4. Exceeds total RAM budget (10 + 7 = 17 > 16 GiB) -> DEDICATED */
    creq.embed_mem.model_resident_bytes = 7ULL * 1024ULL * 1024ULL * 1024ULL;
    creq.embed_mem.loading_peak_bytes   = 0u;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_DEDICATED
          && dec.reason == TRIPI_EMBED_CORES_DENIED_RAM_BUDGET,
          "RAM overrun must refuse (got %s)", tripi_embed_coresidency_reason_name(dec.reason));

    /* 5. Exclusive accelerator lease conflict (embed asks NPU while chat holds NPU) -> DEDICATED */
    creq.embed_mem.model_resident_bytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;
    creq.embed_mem.loading_peak_bytes   = 0u;
    creq.embed_device_policy            = TRIPI_DEV_POLICY_NPU;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_DEDICATED
          && dec.reason == TRIPI_EMBED_CORES_DENIED_ACCEL_CONFLICT,
          "NPU conflict must refuse (got %s)", tripi_embed_coresidency_reason_name(dec.reason));

    /* 6. Wrong role (CHAT) -> DEDICATED */
    creq.embed_device_policy = TRIPI_DEV_POLICY_CPU;
    creq.embed_role          = TRIPI_MODEL_ROLE_CHAT;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_DEDICATED
          && dec.reason == TRIPI_EMBED_CORES_DENIED_WRONG_ROLE,
          "non-embed role must refuse");

    /* 7. Release chat NPU lease, then quarantine GPU -> GPU denied as QUARANTINED, NPU now ADMITTED */
    CHECK(tripi_dev_lease_release_in(&chat_lease) == TRIPI_DEV_LEASE_OK, "release chat lease");
    tripi_dev_lease_quarantine_in(&reg, TRIPI_LEASE_DEV_GPU_CHAIN,
                                  TRIPI_DEV_FAULT_GPU_CHAIN_TIMEOUT, "simulated timeout");
    creq.embed_role          = TRIPI_MODEL_ROLE_EMBED;
    creq.embed_device_policy = TRIPI_DEV_POLICY_GPU;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_DEDICATED
          && dec.reason == TRIPI_EMBED_CORES_DENIED_DEV_QUARANTINED,
          "quarantined GPU must refuse (got %s)", tripi_embed_coresidency_reason_name(dec.reason));

    creq.embed_device_policy = TRIPI_DEV_POLICY_NPU;
    CHECK(tripi_embed_coresidency_check(mgr, &reg, &creq, &dec) == TRIPI_EMBED_RESIDENCY_CORESIDENT
          && dec.reason == TRIPI_EMBED_CORES_ADMITTED,
          "uncontested NPU within budget should admit");

    tripi_dev_lease_registry_destroy(&reg);
    tripi_model_manager_destroy(mgr);
    tripi_model_catalog_free(&cat);
}

/* ============================================================================
 * PART 2: V4 Cross-Encoder Reranking Tests
 * ============================================================================ */
typedef struct {
    const double *logits_a;
    const double *logits_b;
    int           n_logits;
    int           n_entries;
    atomic_int    calls;
    int           cancel_after;
    atomic_bool  *cancel_flag;
} TableScorerCtx;

static int table_scorer_fn(
    void *ctx,
    const TriPiRerankPairInput *pair,
    TriPiRerankRawOutput *out_raw,
    char *err_buf,
    size_t err_cap
) {
    (void)err_buf; (void)err_cap;
    TableScorerCtx *tc = (TableScorerCtx *)ctx;
    int c = atomic_fetch_add(&tc->calls, 1) + 1;
    if (tc->cancel_after > 0 && tc->cancel_flag && c >= tc->cancel_after) {
        atomic_store(tc->cancel_flag, true);
    }
    size_t idx = pair->doc_index % (size_t)tc->n_entries;
    out_raw->logits[0]     = tc->logits_a[idx];
    out_raw->logits[1]     = tc->logits_b ? tc->logits_b[idx] : 0.0;
    out_raw->n_logits      = tc->n_logits;
    out_raw->prompt_tokens = (int32_t)(pair->query_len + pair->document_len + 2u);
    out_raw->truncated     = false;
    return 0;
}

static bool rr_atomic_cancel_cb(void *ctx) {
    return atomic_load((atomic_bool *)ctx);
}

static void test_v4_pair_formatting_and_reference_math(void) {
    printf("[V4] Testing pair formatting, query-preserving truncation & reference scoring math...\n");
    char err[256] = {0};

    /* 1. Text pair formatting preserving query budget & UTF-8 boundary */
    char buf[64];
    bool q_trunc = false, d_trunc = false;
    const char *q = "capital of france";
    const char *d = "Paris is the capital city of France in Western Europe.";
    int n = tripi_rerank_format_pair_text("Q:", q, strlen(q), "|D:", d, strlen(d), "!",
                                          34u, 20u, buf, sizeof(buf), &q_trunc, &d_trunc);
    CHECK(n > 0 && !q_trunc && d_trunc, "query must be preserved while doc truncates (n=%d qt=%d dt=%d)",
          n, (int)q_trunc, (int)d_trunc);
    CHECK(strncmp(buf, "Q:capital of france|D:", 22u) == 0, "unexpected pair prefix: %s", buf);
    CHECK(buf[n - 1] == '!', "missing pair suffix");

    /* 2. Token pair preparation: BERT, RoBERTa, Causal with query budget preservation */
    int32_t qids[5] = { 10, 11, 12, 13, 14 };
    int32_t dids[8] = { 20, 21, 22, 23, 24, 25, 26, 27 };
    TriPiRerankPreparedPair pp;

    /* BERT max_seq_len=10 -> overhead=3, content=7 -> keep all 5 query tokens, truncate doc to 2! */
    CHECK(tripi_rerank_prepare_pair_tokens(
              TRIPI_RERANK_PAIR_BERT, qids, 5, dids, 8, 101, 102,
              NULL, 0, NULL, 0, NULL, 0, 10, 5, &pp, err, sizeof(err)) == TRIPI_RERANK_OK,
          "BERT pair prep failed: %s", err);
    CHECK(pp.seq_len == 10 && pp.query_tokens_kept == 5 && pp.doc_tokens_kept == 2 &&
          !pp.query_truncated && pp.doc_truncated,
          "BERT query-preserving truncation failed");
    CHECK(pp.token_ids[0] == 101 && pp.token_ids[6] == 102 && pp.token_ids[9] == 102 &&
          pp.token_type_ids[5] == 0 && pp.token_type_ids[7] == 1 && pp.token_type_ids[9] == 1,
          "BERT special tokens / segment IDs mismatch");
    tripi_rerank_prepared_pair_free(&pp);

    /* RoBERTa max_seq_len=11 -> overhead=4 (<s> q </s> </s> d </s>), content=7 -> 5 q + 2 d */
    CHECK(tripi_rerank_prepare_pair_tokens(
              TRIPI_RERANK_PAIR_ROBERTA, qids, 5, dids, 8, 0, 2,
              NULL, 0, NULL, 0, NULL, 0, 11, 0, &pp, err, sizeof(err)) == TRIPI_RERANK_OK,
          "RoBERTa pair prep failed: %s", err);
    CHECK(pp.seq_len == 11 && pp.token_ids[0] == 0 && pp.token_ids[6] == 2 &&
          pp.token_ids[7] == 2 && pp.token_ids[10] == 2 && pp.token_type_ids[8] == 0,
          "RoBERTa framing mismatch");
    tripi_rerank_prepared_pair_free(&pp);

    /* 3. Reference double-precision CLS_SIGMOID, CLS_SOFTMAX2 & LABEL_YESNO math */
    double sc = 0.0;
    CHECK(tripi_rerank_score_cls_sigmoid(2.5, 1.0, TRIPI_RERANK_NORM_PROBABILITY, &sc, err, sizeof(err))
          == TRIPI_RERANK_OK, "cls_sigmoid failed");
    double ref_sig = 1.0 / (1.0 + exp(-2.5));
    CHECK(fabs(sc - ref_sig) < 1e-12, "cls_sigmoid mismatch: %.15f vs %.15f", sc, ref_sig);

    CHECK(tripi_rerank_score_cls_sigmoid(-600.0, 1.0, TRIPI_RERANK_NORM_PROBABILITY, &sc, err, sizeof(err))
          == TRIPI_RERANK_OK && sc >= 0.0 && sc < 1e-200 && isfinite(sc),
          "extreme negative sigmoid must not overflow/NaN");
    CHECK(tripi_rerank_score_cls_sigmoid(NAN, 1.0, TRIPI_RERANK_NORM_PROBABILITY, &sc, err, sizeof(err))
          == TRIPI_RERANK_ERR_NONFINITE, "NaN logit must fail closed");

    CHECK(tripi_rerank_score_cls_softmax2(1000.0, 1002.0, 1.0, TRIPI_RERANK_NORM_PROBABILITY, &sc, err, sizeof(err))
          == TRIPI_RERANK_OK, "cls_softmax2 failed");
    double ref_sm2 = 1.0 / (1.0 + exp(-2.0));
    CHECK(fabs(sc - ref_sm2) < 1e-12, "cls_softmax2 shifted logits mismatch");

    /* Full-vocabulary yes/no label-logit rule: verify exact log P(yes) - log P(no) -> sigmoid */
    float vocab_logits[64];
    for (int i = 0; i < 64; i++) vocab_logits[i] = -3.0f + 0.05f * (float)i;
    vocab_logits[17] = 4.25f;  /* no_token_id */
    vocab_logits[42] = 6.75f;  /* yes_token_id */

    double log_py = 0.0, log_pn = 0.0;
    CHECK(tripi_rerank_score_label_yesno_vocab(vocab_logits, 64, 42, 17, 1.0,
                                               TRIPI_RERANK_NORM_PROBABILITY,
                                               &sc, &log_py, &log_pn, err, sizeof(err))
          == TRIPI_RERANK_OK, "label_yesno_vocab failed: %s", err);
    double ref_yesno = 1.0 / (1.0 + exp(-(6.75 - 4.25)));
    CHECK(fabs((log_py - log_pn) - 2.5) < 1e-6, "log_p_yes - log_p_no mismatch: %.9f", log_py - log_pn);
    CHECK(fabs(sc - ref_yesno) < 1e-6, "label_yesno_vocab score mismatch: %.9f vs %.9f", sc, ref_yesno);
}

static void test_v4_native_bert_cross_encoder_hook(void) {
    printf("[V4] Testing genuine bidirectional BERT encoder + linear classification head hook...\n");
    const int32_t H = 8, FF = 16, V = 16, MAXP = 32;
    TriPiBertConfig bcfg;
    tripi_bert_config_init(&bcfg, TRIPI_BERT_ARCH_BERT);
    bcfg.n_layers                = 1;
    bcfg.hidden_dim              = H;
    bcfg.n_heads                 = 2;
    bcfg.ffn_dim                 = FF;
    bcfg.vocab_size              = V;
    bcfg.max_position_embeddings = MAXP;
    bcfg.type_vocab_size         = 2;
    bcfg.cls_id                  = 1;
    bcfg.sep_id                  = 2;
    bcfg.pad_id                  = 0;
    bcfg.unk_id                  = 3;

    const char *vocab_toks[16] = {
        "[PAD]", "[CLS]", "[SEP]", "[UNK]",
        "capital", "france", "paris", "berlin",
        "germany", "river", "seine", "is",
        "the", "of", "city", "europe"
    };
    char err[256] = {0};
    TriPiBertVocab *voc = tripi_bert_vocab_create(
        TRIPI_BERT_TOK_WORDPIECE, vocab_toks, NULL, V, 3, true, err, sizeof(err));
    CHECK(voc != NULL, "BERT vocab create failed: %s", err);

    /* Deterministic non-trivial FP32 weights */
    float tok_w[16 * 8], pos_w[32 * 8], type_w[2 * 8], norm_w[8], norm_b[8];
    float wq[8 * 8], wk[8 * 8], wv[8 * 8], wo[8 * 8];
    float w_up[16 * 8], w_dn[8 * 16];
    for (int i = 0; i < 16 * 8; i++) tok_w[i]  = 0.15f * sinf((float)(i + 1) * 0.37f);
    for (int i = 0; i < 32 * 8; i++) pos_w[i]  = 0.05f * cosf((float)(i + 1) * 0.19f);
    for (int i = 0; i < 2 * 8;  i++) type_w[i] = (i < 8) ? 0.02f : -0.02f;
    for (int i = 0; i < 8; i++)      { norm_w[i] = 1.0f; norm_b[i] = 0.0f; }
    for (int i = 0; i < 64; i++) {
        wq[i] = 0.1f * sinf((float)(i + 3) * 0.21f);
        wk[i] = 0.1f * cosf((float)(i + 5) * 0.23f);
        wv[i] = 0.1f * sinf((float)(i + 7) * 0.29f);
        wo[i] = 0.1f * cosf((float)(i + 11) * 0.31f);
    }
    for (int i = 0; i < 128; i++) {
        w_up[i] = 0.08f * sinf((float)(i + 13) * 0.17f);
        w_dn[i] = 0.08f * cosf((float)(i + 17) * 0.13f);
    }

    TriPiBertLayerWeights lw;
    memset(&lw, 0, sizeof(lw));
    lw.wq         = (TriPiBertMatrix){ wq,   sizeof(wq),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.wk         = (TriPiBertMatrix){ wk,   sizeof(wk),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.wv         = (TriPiBertMatrix){ wv,   sizeof(wv),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.wo         = (TriPiBertMatrix){ wo,   sizeof(wo),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.attn_norm_w = norm_w; lw.attn_norm_b = norm_b;
    lw.w_up       = (TriPiBertMatrix){ w_up, sizeof(w_up), FF, H,  TRIPI_BERT_DTYPE_F32 };
    lw.w_down     = (TriPiBertMatrix){ w_dn, sizeof(w_dn), H,  FF, TRIPI_BERT_DTYPE_F32 };
    lw.ffn_norm_w = norm_w; lw.ffn_norm_b = norm_b;

    TriPiBertWeights bw;
    memset(&bw, 0, sizeof(bw));
    bw.token_embd  = (TriPiBertMatrix){ tok_w,  sizeof(tok_w),  V,    H, TRIPI_BERT_DTYPE_F32 };
    bw.pos_embd    = (TriPiBertMatrix){ pos_w,  sizeof(pos_w),  MAXP, H, TRIPI_BERT_DTYPE_F32 };
    bw.type_embd   = (TriPiBertMatrix){ type_w, sizeof(type_w), 2,    H, TRIPI_BERT_DTYPE_F32 };
    bw.embd_norm_w = norm_w; bw.embd_norm_b = norm_b;
    bw.layers      = &lw;

    TriPiBertEncoder *enc = tripi_bert_enc_create(&bcfg, &bw, err, sizeof(err));
    CHECK(enc != NULL, "BERT encoder create failed: %s", err);

    float head_w[2 * 8] = {
        -0.4f, 0.2f, -0.3f, 0.1f, -0.5f, 0.3f, -0.2f, 0.4f,
         0.6f, -0.1f, 0.5f, -0.2f, 0.7f, -0.3f, 0.4f, -0.1f
    };
    float head_b[2] = { -0.1f, 0.25f };

    TriPiRerankBertCtx bctx = {
        .encoder          = enc,
        .vocab_opt        = voc,
        .pooling          = TRIPI_BERT_POOL_CLS,
        .head_weight      = head_w,
        .head_bias_opt    = head_b,
        .hidden_dim       = H,
        .num_classes      = 2,
        .max_seq_len      = 16,
        .max_query_tokens = 8,
    };

    TriPiRerankConfig rcfg;
    tripi_rerank_config_init(&rcfg);
    rcfg.role       = TRIPI_RERANK_ROLE_CROSS_ENCODER;
    rcfg.score_mode = TRIPI_RERANK_SCORE_CLS_SOFTMAX2;

    TriPiReranker *rr = tripi_reranker_create("bge-reranker-tiny",
                                              tripi_rerank_bert_score_fn, &bctx,
                                              &rcfg, err, sizeof(err));
    CHECK(rr != NULL, "BERT reranker create failed: %s", err);

    TriPiRerankDocView docs[3] = {
        { "paris is the capital of france", 30u },
        { "berlin is the capital of germany", 32u },
        { "", 0u }, /* empty document must be handled cleanly without crash */
    };
    TriPiRerankRequest req;
    tripi_rerank_request_init(&req);
    req.model            = "bge-reranker-tiny";
    req.query            = "capital of france";
    req.query_len        = 17u;
    req.documents        = docs;
    req.n_documents      = 3u;
    req.return_documents = true;

    TriPiRerankResponse resp;
    CHECK(tripi_reranker_score(rr, &req, NULL, NULL, &resp, err, sizeof(err)) == TRIPI_RERANK_OK,
          "BERT cross-encoder score failed: %s", err);
    CHECK(resp.n_results == 3u && resp.documents_scored == 3u && resp.total_tokens > 0,
          "unexpected BERT rerank response stats");

    /* Verify exact numerical agreement for doc 0 against independent direct tripi_bert_enc_forward */
    TriPiBertPreparedSeq ref_seq;
    CHECK(tripi_bert_tokenize_and_prepare(&bcfg, voc, req.query, req.query_len,
                                          docs[0].text, docs[0].len, 16, 0, &ref_seq,
                                          err, sizeof(err)) == TRIPI_BERT_OK,
          "ref prepare failed");
    float ref_pooled[8];
    CHECK(tripi_bert_enc_forward(enc, &ref_seq, TRIPI_BERT_POOL_CLS, false,
                                 NULL, NULL, ref_pooled, err, sizeof(err)) == TRIPI_BERT_OK,
          "ref forward failed");
    tripi_bert_prepared_free(&ref_seq);
    double z0 = head_b[0], z1 = head_b[1];
    for (int h = 0; h < H; h++) {
        z0 += (double)head_w[h] * (double)ref_pooled[h];
        z1 += (double)head_w[H + h] * (double)ref_pooled[h];
    }
    double ref_prob = 1.0 / (1.0 + exp(-(z1 - z0)));
    bool found_doc0 = false;
    for (size_t i = 0; i < resp.n_results; i++) {
        if (resp.results[i].index == 0u) {
            CHECK(fabs(resp.results[i].relevance_score - ref_prob) < 1e-12,
                  "BERT hook score %.12f != reference %.12f",
                  resp.results[i].relevance_score, ref_prob);
            found_doc0 = true;
        }
    }
    CHECK(found_doc0, "doc 0 missing from BERT rerank results");

    tripi_rerank_response_free(&resp);
    tripi_reranker_destroy(rr);
    tripi_bert_enc_destroy(enc);
    tripi_bert_vocab_destroy(voc);
}

typedef struct { uint8_t *buf; size_t len, cap; } RrGgufBuf;
static void rrgb_add(RrGgufBuf *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2u : 4096u;
        while (nc < b->len + n) nc *= 2u;
        uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
        if (!nb) return;
        b->buf = nb; b->cap = nc;
    }
    if (n > 0u) memcpy(b->buf + b->len, p, n);
    b->len += n;
}
static void rrgb_u32(RrGgufBuf *b, uint32_t v) { rrgb_add(b, &v, 4u); }
static void rrgb_u64(RrGgufBuf *b, uint64_t v) { rrgb_add(b, &v, 8u); }
static void rrgb_pad32(RrGgufBuf *b) { uint8_t z = 0; while ((b->len % 32u) != 0u) rrgb_add(b, &z, 1u); }
static void rrgb_str(RrGgufBuf *b, const char *s) { uint64_t l = strlen(s); rrgb_u64(b, l); rrgb_add(b, s, (size_t)l); }
static void rrgb_kv_str(RrGgufBuf *b, const char *k, const char *v) { rrgb_str(b, k); rrgb_u32(b, TRIPI_GGUF_TYPE_STRING); rrgb_str(b, v); }
static void rrgb_ten2d_f32(RrGgufBuf *ti, RrGgufBuf *td, uint64_t *nt, const char *nm, int32_t rows, int32_t cols, const float *data) {
    rrgb_str(ti, nm); rrgb_u32(ti, 2u); rrgb_u64(ti, (uint64_t)cols); rrgb_u64(ti, (uint64_t)rows);
    rrgb_u32(ti, 0u); rrgb_u64(ti, (uint64_t)td->len);
    rrgb_add(td, data, (size_t)rows * (size_t)cols * sizeof(float)); rrgb_pad32(td); (*nt)++;
}
static void rrgb_ten1d_f32(RrGgufBuf *ti, RrGgufBuf *td, uint64_t *nt, const char *nm, int32_t n, const float *data) {
    rrgb_str(ti, nm); rrgb_u32(ti, 1u); rrgb_u64(ti, (uint64_t)n);
    rrgb_u32(ti, 0u); rrgb_u64(ti, (uint64_t)td->len);
    rrgb_add(td, data, (size_t)n * sizeof(float)); rrgb_pad32(td); (*nt)++;
}

typedef struct {
    const char  *name;
    int32_t      rows; /* 0 -> 1D tensor of length cols */
    int32_t      cols;
    const float *data;
} RrTensorSpec;

static TriPiGguf *open_synth_head_gguf(const char *path, const char *arch,
                                       const RrTensorSpec *specs, size_t n_specs) {
    RrGgufBuf kv = {0}, ti = {0}, td = {0}, out = {0};
    uint64_t nkv = 0, nt = 0;
    rrgb_kv_str(&kv, "general.architecture", arch); nkv++;
    for (size_t i = 0u; i < n_specs; i++) {
        if (specs[i].rows > 0) {
            rrgb_ten2d_f32(&ti, &td, &nt, specs[i].name, specs[i].rows, specs[i].cols, specs[i].data);
        } else {
            rrgb_ten1d_f32(&ti, &td, &nt, specs[i].name, specs[i].cols, specs[i].data);
        }
    }
    rrgb_add(&out, "GGUF", 4u); rrgb_u32(&out, 3u); rrgb_u64(&out, nt); rrgb_u64(&out, nkv);
    rrgb_add(&out, kv.buf, kv.len); rrgb_add(&out, ti.buf, ti.len); rrgb_pad32(&out); rrgb_add(&out, td.buf, td.len);
    FILE *fp = fopen(path, "wb");
    if (fp) {
        size_t wn = fwrite(out.buf, 1u, out.len, fp);
        (void)wn;
        fclose(fp);
    }
    free(kv.buf); free(ti.buf); free(td.buf); free(out.buf);
    return tripi_gguf_open(path);
}

static void test_v4_rerank_head_family_pooler_selection(void) {
    printf("[V4] Testing head-family-matched rerank pooler selection (S3-F3)...\n");
    const int32_t H = 8;
    float backbone_pw[64], backbone_pb[8];
    float cls_dense_pw[64], cls_dense_pb[8];
    float head_w[8], head_b[1] = { -0.10f };
    for (int i = 0; i < 64; i++) {
        backbone_pw[i]  = -0.90f * cosf((float)(i + 1) * 0.27f);
        cls_dense_pw[i] =  0.65f * sinf((float)(i + 3) * 0.39f);
    }
    for (int i = 0; i < 8; i++) {
        backbone_pb[i]  = -0.75f;
        cls_dense_pb[i] =  0.40f * cosf((float)(i + 1) * 0.31f);
        head_w[i]       =  0.70f * sinf((float)(i + 2) * 0.51f);
    }

    char path[160];
    snprintf(path, sizeof(path), "/tmp/tripi_s3f3_rerank_%ld.gguf", (long)getpid());

    /* Case 1: RoBERTa/XLM-R with BOTH backbone pooler.dense.* AND classifier.dense.* + classifier.out_proj.*
     *         MUST select classifier.dense.{weight,bias} (NOT pooler.dense.*)! */
    {
        const RrTensorSpec specs[] = {
            { "pooler.dense.weight",        H, H, backbone_pw  },
            { "pooler.dense.bias",          0, H, backbone_pb  },
            { "classifier.dense.weight",    H, H, cls_dense_pw },
            { "classifier.dense.bias",      0, H, cls_dense_pb },
            { "classifier.out_proj.weight", 1, H, head_w       },
            { "classifier.out_proj.bias",   0, 1, head_b       },
        };
        TriPiGguf *g = open_synth_head_gguf(path, "xlm-roberta", specs, sizeof(specs) / sizeof(specs[0]));
        CHECK(g != NULL, "open S3-F3 case 1 GGUF");
        if (g) {
            float *hw = NULL, *hb = NULL, *pw = NULL, *pb = NULL;
            size_t b_elems = 0u;
            int32_t nc = 0;
            const char *hname = NULL, *pname = NULL;
            CHECK(p4_select_rerank_bert_head_and_pooler(
                      g, H, &hw, &hb, &b_elems, &nc, &hname, &pw, &pb, &pname) == 0,
                  "S3-F3 case 1 head/pooler select failed");
            CHECK(nc == 1 && b_elems == 1u &&
                  hname && strcmp(hname, "classifier.out_proj.weight") == 0,
                  "S3-F3 case 1 expected classifier.out_proj.weight (got %s)", hname ? hname : "NULL");
            CHECK(pname && strcmp(pname, "classifier.dense.weight") == 0 &&
                  pw != NULL && pb != NULL &&
                  fabsf(pw[0] - cls_dense_pw[0]) < 1e-6f &&
                  fabsf(pb[0] - cls_dense_pb[0]) < 1e-6f,
                  "S3-F3 case 1 must pair classifier.out_proj with classifier.dense (got %s)",
                  pname ? pname : "NULL");
            free(hw); free(hb); free(pw); free(pb);
            tripi_gguf_close(g);
        }
        unlink(path);
    }

    /* Case 2: RoBERTa/XLM-R with backbone pooler.dense.* + classifier.out_proj.* (NO classifier.dense.*)
     *         MUST NOT fall back to backbone pooler.dense.*! */
    {
        const RrTensorSpec specs[] = {
            { "pooler.dense.weight",        H, H, backbone_pw },
            { "pooler.dense.bias",          0, H, backbone_pb },
            { "classifier.out_proj.weight", 1, H, head_w      },
            { "classifier.out_proj.bias",   0, 1, head_b      },
        };
        TriPiGguf *g = open_synth_head_gguf(path, "xlm-roberta", specs, sizeof(specs) / sizeof(specs[0]));
        CHECK(g != NULL, "open S3-F3 case 2 GGUF");
        if (g) {
            float *hw = NULL, *hb = NULL, *pw = NULL, *pb = NULL;
            size_t b_elems = 0u;
            int32_t nc = 0;
            const char *hname = NULL, *pname = NULL;
            CHECK(p4_select_rerank_bert_head_and_pooler(
                      g, H, &hw, &hb, &b_elems, &nc, &hname, &pw, &pb, &pname) == 0,
                  "S3-F3 case 2 head/pooler select failed");
            CHECK(hname && strcmp(hname, "classifier.out_proj.weight") == 0 &&
                  pw == NULL && pb == NULL && pname == NULL,
                  "S3-F3 case 2 must NOT pair classifier.out_proj with backbone pooler.dense (got %s)",
                  pname ? pname : "NULL");
            free(hw); free(hb); free(pw); free(pb);
            tripi_gguf_close(g);
        }
        unlink(path);
    }

    /* Case 3: BERT classifier.weight with pooler.dense.* (even if classifier.dense.* exists)
     *         MUST pair with pooler.dense.* */
    {
        const RrTensorSpec specs[] = {
            { "pooler.dense.weight",     H, H, backbone_pw  },
            { "pooler.dense.bias",       0, H, backbone_pb  },
            { "classifier.dense.weight", H, H, cls_dense_pw },
            { "classifier.dense.bias",   0, H, cls_dense_pb },
            { "classifier.weight",       1, H, head_w       },
            { "classifier.bias",         0, 1, head_b       },
        };
        TriPiGguf *g = open_synth_head_gguf(path, "bert", specs, sizeof(specs) / sizeof(specs[0]));
        CHECK(g != NULL, "open S3-F3 case 3 GGUF");
        if (g) {
            float *hw = NULL, *hb = NULL, *pw = NULL, *pb = NULL;
            size_t b_elems = 0u;
            int32_t nc = 0;
            const char *hname = NULL, *pname = NULL;
            CHECK(p4_select_rerank_bert_head_and_pooler(
                      g, H, &hw, &hb, &b_elems, &nc, &hname, &pw, &pb, &pname) == 0,
                  "S3-F3 case 3 head/pooler select failed");
            CHECK(hname && strcmp(hname, "classifier.weight") == 0 &&
                  pname && strcmp(pname, "pooler.dense.weight") == 0 &&
                  pw != NULL && fabsf(pw[0] - backbone_pw[0]) < 1e-6f,
                  "S3-F3 case 3 BERT classifier.weight must pair with pooler.dense (got %s)",
                  pname ? pname : "NULL");
            free(hw); free(hb); free(pw); free(pb);
            tripi_gguf_close(g);
        }
        unlink(path);
    }

    /* Case 4: BERT cls.weight paired with bert.pooler.dense.* */
    {
        const RrTensorSpec specs[] = {
            { "bert.pooler.dense.weight", H, H, backbone_pw },
            { "bert.pooler.dense.bias",   0, H, backbone_pb },
            { "cls.weight",               1, H, head_w      },
            { "cls.bias",                 0, 1, head_b      },
        };
        TriPiGguf *g = open_synth_head_gguf(path, "bert", specs, sizeof(specs) / sizeof(specs[0]));
        CHECK(g != NULL, "open S3-F3 case 4 GGUF");
        if (g) {
            float *hw = NULL, *hb = NULL, *pw = NULL, *pb = NULL;
            size_t b_elems = 0u;
            int32_t nc = 0;
            const char *hname = NULL, *pname = NULL;
            CHECK(p4_select_rerank_bert_head_and_pooler(
                      g, H, &hw, &hb, &b_elems, &nc, &hname, &pw, &pb, &pname) == 0,
                  "S3-F3 case 4 head/pooler select failed");
            CHECK(hname && strcmp(hname, "cls.weight") == 0 &&
                  pname && strcmp(pname, "bert.pooler.dense.weight") == 0,
                  "S3-F3 case 4 BERT cls.weight must pair with bert.pooler.dense (got %s)",
                  pname ? pname : "NULL");
            free(hw); free(hb); free(pw); free(pb);
            tripi_gguf_close(g);
        }
        unlink(path);
    }

    /* Case 5: llama.cpp cls.output.weight with cls.weight [H,H] + pooler.dense.* prefers cls.weight */
    {
        const RrTensorSpec specs[] = {
            { "pooler.dense.weight", H, H, backbone_pw  },
            { "pooler.dense.bias",   0, H, backbone_pb  },
            { "cls.weight",          H, H, cls_dense_pw },
            { "cls.bias",            0, H, cls_dense_pb },
            { "cls.output.weight",   1, H, head_w       },
            { "cls.output.bias",     0, 1, head_b       },
        };
        TriPiGguf *g = open_synth_head_gguf(path, "xlm-roberta", specs, sizeof(specs) / sizeof(specs[0]));
        CHECK(g != NULL, "open S3-F3 case 5 GGUF");
        if (g) {
            float *hw = NULL, *hb = NULL, *pw = NULL, *pb = NULL;
            size_t b_elems = 0u;
            int32_t nc = 0;
            const char *hname = NULL, *pname = NULL;
            CHECK(p4_select_rerank_bert_head_and_pooler(
                      g, H, &hw, &hb, &b_elems, &nc, &hname, &pw, &pb, &pname) == 0,
                  "S3-F3 case 5 head/pooler select failed");
            CHECK(hname && strcmp(hname, "cls.output.weight") == 0 &&
                  pname && strcmp(pname, "cls.weight") == 0 &&
                  pw != NULL && fabsf(pw[0] - cls_dense_pw[0]) < 1e-6f,
                  "S3-F3 case 5 cls.output.weight must prefer cls.weight [H,H] (got %s)",
                  pname ? pname : "NULL");
            free(hw); free(hb); free(pw); free(pb);
            tripi_gguf_close(g);
        }
        unlink(path);
    }
}

static void test_v4_bert_cross_encoder_pooler_dense_tanh(void) {
    printf("[V4] Testing BERT cross-encoder pooler.dense + tanh() before classification head...\n");
    const int32_t H = 8, FF = 16, V = 16, MAXP = 32;
    TriPiBertConfig bcfg;
    tripi_bert_config_init(&bcfg, TRIPI_BERT_ARCH_BERT);
    bcfg.n_layers                = 1;
    bcfg.hidden_dim              = H;
    bcfg.n_heads                 = 2;
    bcfg.ffn_dim                 = FF;
    bcfg.vocab_size              = V;
    bcfg.max_position_embeddings = MAXP;
    bcfg.type_vocab_size         = 2;
    bcfg.cls_id                  = 1;
    bcfg.sep_id                  = 2;
    bcfg.pad_id                  = 0;
    bcfg.unk_id                  = 3;

    const char *vocab_toks[16] = {
        "[PAD]", "[CLS]", "[SEP]", "[UNK]",
        "capital", "france", "paris", "berlin",
        "germany", "river", "seine", "is",
        "the", "of", "city", "europe"
    };
    char err[256] = {0};
    TriPiBertVocab *voc = tripi_bert_vocab_create(
        TRIPI_BERT_TOK_WORDPIECE, vocab_toks, NULL, V, 3, true, err, sizeof(err));
    CHECK(voc != NULL, "pooler BERT vocab create failed: %s", err);

    float tok_w[16 * 8], pos_w[32 * 8], type_w[2 * 8], norm_w[8], norm_b[8];
    float wq[8 * 8], wk[8 * 8], wv[8 * 8], wo[8 * 8];
    float w_up[16 * 8], w_dn[8 * 16];
    for (int i = 0; i < 16 * 8; i++) tok_w[i]  = 0.15f * sinf((float)(i + 1) * 0.37f);
    for (int i = 0; i < 32 * 8; i++) pos_w[i]  = 0.05f * cosf((float)(i + 1) * 0.19f);
    for (int i = 0; i < 2 * 8;  i++) type_w[i] = (i < 8) ? 0.02f : -0.02f;
    for (int i = 0; i < 8; i++)      { norm_w[i] = 1.0f; norm_b[i] = 0.0f; }
    for (int i = 0; i < 64; i++) {
        wq[i] = 0.1f * sinf((float)(i + 3) * 0.21f);
        wk[i] = 0.1f * cosf((float)(i + 5) * 0.23f);
        wv[i] = 0.1f * sinf((float)(i + 7) * 0.29f);
        wo[i] = 0.1f * cosf((float)(i + 11) * 0.31f);
    }
    for (int i = 0; i < 128; i++) {
        w_up[i] = 0.08f * sinf((float)(i + 13) * 0.17f);
        w_dn[i] = 0.08f * cosf((float)(i + 17) * 0.13f);
    }

    TriPiBertLayerWeights lw;
    memset(&lw, 0, sizeof(lw));
    lw.wq          = (TriPiBertMatrix){ wq,   sizeof(wq),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.wk          = (TriPiBertMatrix){ wk,   sizeof(wk),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.wv          = (TriPiBertMatrix){ wv,   sizeof(wv),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.wo          = (TriPiBertMatrix){ wo,   sizeof(wo),   H,  H,  TRIPI_BERT_DTYPE_F32 };
    lw.attn_norm_w = norm_w; lw.attn_norm_b = norm_b;
    lw.w_up        = (TriPiBertMatrix){ w_up, sizeof(w_up), FF, H,  TRIPI_BERT_DTYPE_F32 };
    lw.w_down      = (TriPiBertMatrix){ w_dn, sizeof(w_dn), H,  FF, TRIPI_BERT_DTYPE_F32 };
    lw.ffn_norm_w  = norm_w; lw.ffn_norm_b = norm_b;

    TriPiBertWeights bw;
    memset(&bw, 0, sizeof(bw));
    bw.token_embd  = (TriPiBertMatrix){ tok_w,  sizeof(tok_w),  V,    H, TRIPI_BERT_DTYPE_F32 };
    bw.pos_embd    = (TriPiBertMatrix){ pos_w,  sizeof(pos_w),  MAXP, H, TRIPI_BERT_DTYPE_F32 };
    bw.type_embd   = (TriPiBertMatrix){ type_w, sizeof(type_w), 2,    H, TRIPI_BERT_DTYPE_F32 };
    bw.embd_norm_w = norm_w; bw.embd_norm_b = norm_b;
    bw.layers      = &lw;

    TriPiBertEncoder *enc = tripi_bert_enc_create(&bcfg, &bw, err, sizeof(err));
    CHECK(enc != NULL, "pooler BERT encoder create failed: %s", err);

    float pooler_w[8 * 8];
    float pooler_b[8];
    for (int i = 0; i < 64; i++) pooler_w[i] = 0.45f * sinf((float)(i + 2) * 0.41f);
    for (int i = 0; i < 8;  i++) pooler_b[i] = 0.30f * cosf((float)(i + 1) * 0.53f);

    float head1_w[8] = { 0.8f, -0.5f, 0.7f, -0.4f, 0.9f, -0.6f, 0.5f, -0.3f };
    float head1_b[1] = { -0.15f };

    TriPiRerankDocView docs[2] = {
        { "paris is the capital of france", 30u },
        { "berlin is the capital of germany", 32u },
    };
    TriPiRerankRequest req;
    tripi_rerank_request_init(&req);
    req.model       = "minilm-pooler-test";
    req.query       = "capital of france";
    req.query_len   = 17u;
    req.documents   = docs;
    req.n_documents = 2u;

    /* 1. 1-class CLS_SIGMOID with pooler_weight + pooler_bias_opt (like ms-marco-MiniLM-L-6-v2) */
    TriPiRerankBertCtx bctx = {
        .encoder          = enc,
        .vocab_opt        = voc,
        .pooling          = TRIPI_BERT_POOL_CLS,
        .head_weight      = head1_w,
        .head_bias_opt    = head1_b,
        .hidden_dim       = H,
        .num_classes      = 1,
        .max_seq_len      = 16,
        .max_query_tokens = 8,
        .pooler_weight    = pooler_w,
        .pooler_bias_opt  = pooler_b,
    };
    TriPiRerankConfig rcfg;
    tripi_rerank_config_init(&rcfg);
    rcfg.role       = TRIPI_RERANK_ROLE_CROSS_ENCODER;
    rcfg.score_mode = TRIPI_RERANK_SCORE_CLS_SIGMOID;

    TriPiReranker *rr = tripi_reranker_create("minilm-pooler-test",
                                              tripi_rerank_bert_score_fn, &bctx,
                                              &rcfg, err, sizeof(err));
    CHECK(rr != NULL, "pooler BERT reranker create failed: %s", err);

    TriPiRerankResponse resp;
    CHECK(tripi_reranker_score(rr, &req, NULL, NULL, &resp, err, sizeof(err)) == TRIPI_RERANK_OK,
          "pooler BERT reranker score failed: %s", err);
    CHECK(resp.n_results == 2u, "expected 2 rerank results");

    for (size_t d = 0u; d < 2u; d++) {
        TriPiBertPreparedSeq ref_seq;
        CHECK(tripi_bert_tokenize_and_prepare(&bcfg, voc, req.query, req.query_len,
                                              docs[d].text, docs[d].len, 16, 0, &ref_seq,
                                              err, sizeof(err)) == TRIPI_BERT_OK,
              "pooler ref prepare failed for doc %zu", d);
        float h_cls[8];
        CHECK(tripi_bert_enc_forward(enc, &ref_seq, TRIPI_BERT_POOL_CLS, false,
                                     NULL, NULL, h_cls, err, sizeof(err)) == TRIPI_BERT_OK,
              "pooler ref forward failed for doc %zu", d);
        tripi_bert_prepared_free(&ref_seq);

        /* Explicit manual head(tanh(Wp * h_cls + bp)) */
        float pooled_ref[8];
        for (int i = 0; i < H; i++) {
            double acc = (double)pooler_b[i];
            for (int j = 0; j < H; j++) {
                acc += (double)pooler_w[i * H + j] * (double)h_cls[j];
            }
            pooled_ref[i] = tanhf((float)acc);
        }
        double logit_pooler = (double)head1_b[0];
        double logit_raw    = (double)head1_b[0];
        for (int i = 0; i < H; i++) {
            logit_pooler += (double)head1_w[i] * (double)pooled_ref[i];
            logit_raw    += (double)head1_w[i] * (double)h_cls[i];
        }
        double ref_prob_pooler = 1.0 / (1.0 + exp(-logit_pooler));
        double ref_prob_raw    = 1.0 / (1.0 + exp(-logit_raw));
        CHECK(fabs(ref_prob_pooler - ref_prob_raw) > 1e-3,
              "test fixture must distinguish pooler vs raw h_cls (%.6f vs %.6f)",
              ref_prob_pooler, ref_prob_raw);

        bool matched = false;
        for (size_t r = 0u; r < resp.n_results; r++) {
            if (resp.results[r].index == d) {
                CHECK(fabs(resp.results[r].relevance_score - ref_prob_pooler) < 1e-6,
                      "doc %zu pooler score %.12f != manual head(tanh(Wp*h+bp)) %.12f",
                      d, resp.results[r].relevance_score, ref_prob_pooler);
                matched = true;
            }
        }
        CHECK(matched, "doc %zu missing from pooler rerank results", d);
    }
    tripi_rerank_response_free(&resp);
    tripi_reranker_destroy(rr);

    /* 2. Pooler without bias (pooler_bias_opt == NULL) also matches manual head(tanh(Wp * h_cls)) */
    bctx.pooler_bias_opt = NULL;
    rr = tripi_reranker_create("minilm-pooler-test", tripi_rerank_bert_score_fn, &bctx,
                               &rcfg, err, sizeof(err));
    CHECK(rr != NULL, "bias-free pooler reranker create failed: %s", err);
    CHECK(tripi_reranker_score(rr, &req, NULL, NULL, &resp, err, sizeof(err)) == TRIPI_RERANK_OK,
          "bias-free pooler score failed: %s", err);
    {
        TriPiBertPreparedSeq ref_seq;
        CHECK(tripi_bert_tokenize_and_prepare(&bcfg, voc, req.query, req.query_len,
                                              docs[0].text, docs[0].len, 16, 0, &ref_seq,
                                              err, sizeof(err)) == TRIPI_BERT_OK,
              "bias-free ref prepare failed");
        float h_cls[8];
        CHECK(tripi_bert_enc_forward(enc, &ref_seq, TRIPI_BERT_POOL_CLS, false,
                                     NULL, NULL, h_cls, err, sizeof(err)) == TRIPI_BERT_OK,
              "bias-free ref forward failed");
        tripi_bert_prepared_free(&ref_seq);
        double logit = (double)head1_b[0];
        for (int i = 0; i < H; i++) {
            double acc = 0.0;
            for (int j = 0; j < H; j++) acc += (double)pooler_w[i * H + j] * (double)h_cls[j];
            logit += (double)head1_w[i] * (double)tanhf((float)acc);
        }
        double ref_prob = 1.0 / (1.0 + exp(-logit));
        bool matched = false;
        for (size_t r = 0u; r < resp.n_results; r++) {
            if (resp.results[r].index == 0u) {
                CHECK(fabs(resp.results[r].relevance_score - ref_prob) < 1e-6,
                      "bias-free pooler score %.12f != manual %.12f",
                      resp.results[r].relevance_score, ref_prob);
                matched = true;
            }
        }
        CHECK(matched, "doc 0 missing from bias-free pooler results");
    }
    tripi_rerank_response_free(&resp);
    tripi_reranker_destroy(rr);

    tripi_bert_enc_destroy(enc);
    tripi_bert_vocab_destroy(voc);
}

typedef struct {
    int32_t yes_id;
    int32_t no_id;
    int32_t last_seen_tokens;
    int32_t max_allowed_tokens;
    bool    exceeded_max_seq;
} MockCausalEngine;

static int mock_causal_eval_logits(
    void *engine_ctx,
    const int32_t *token_ids,
    int32_t n_tokens,
    float *out_logits,
    int32_t vocab_size,
    char *err_buf,
    size_t err_cap
) {
    (void)err_buf; (void)err_cap;
    MockCausalEngine *mc = (MockCausalEngine *)engine_ctx;
    mc->last_seen_tokens = n_tokens;
    if (mc->max_allowed_tokens > 0 && n_tokens > mc->max_allowed_tokens) {
        mc->exceeded_max_seq = true;
    }
    for (int32_t i = 0; i < vocab_size; i++) {
        out_logits[i] = -2.0f + 0.005f * (float)i;
    }
    /* Score higher when token sequence contains byte 'P' (Paris) */
    bool has_paris = false;
    for (int32_t t = 0; t < n_tokens; t++) {
        if (token_ids[t] == (int32_t)'P') { has_paris = true; break; }
    }
    out_logits[mc->yes_id] = has_paris ? 5.0f : 1.0f;
    out_logits[mc->no_id]  = has_paris ? 2.0f : 3.5f;
    return 0;
}

static void test_v4_native_causal_label_logit_hook(void) {
    printf("[V4] Testing native causal yes/no label-logit hook with TriPiTokenizer...\n");
    char err[256] = {0};
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("qwen3", 256);
    CHECK(tok != NULL, "byte-identity tokenizer create failed");

    MockCausalEngine mc = {
        .yes_id             = (int32_t)'Y',
        .no_id              = (int32_t)'N',
        .last_seen_tokens   = 0,
        .max_allowed_tokens = 40,
        .exceeded_max_seq   = false,
    };

    TriPiRerankCausalCtx cctx = {
        .eval_logits_fn   = mock_causal_eval_logits,
        .engine_ctx       = &mc,
        .tok              = tok,
        .vocab_size       = tripi_tok_vocab_size(tok),
        .yes_token_id     = (int32_t)'Y',
        .no_token_id      = (int32_t)'N',
        .pair_prefix_opt  = "Q:",
        .pair_sep_opt     = "|D:",
        .pair_suffix_opt  = "|A:",
        .max_seq_len      = 40,
        .max_query_tokens = 12,
        .add_bos          = false,
    };

    TriPiRerankConfig rcfg;
    tripi_rerank_config_init(&rcfg);
    rcfg.role       = TRIPI_RERANK_ROLE_LABEL_LOGIT;
    rcfg.score_mode = TRIPI_RERANK_SCORE_LABEL_YESNO;

    TriPiReranker *rr = tripi_reranker_create("qwen3-reranker-test",
                                              tripi_rerank_causal_score_fn, &cctx,
                                              &rcfg, err, sizeof(err));
    CHECK(rr != NULL, "causal reranker create failed: %s", err);

    TriPiRerankDocView docs[2] = {
        { "Berlin is in Germany and has many long trailing tokens to trigger truncation", 76u },
        { "Paris is in France", 18u },
    };
    TriPiRerankRequest req;
    tripi_rerank_request_init(&req);
    req.model       = "qwen3-reranker-test";
    req.query       = "France?";
    req.query_len   = 7u;
    req.documents   = docs;
    req.n_documents = 2u;

    TriPiRerankResponse resp;
    CHECK(tripi_reranker_score(rr, &req, NULL, NULL, &resp, err, sizeof(err)) == TRIPI_RERANK_OK,
          "causal label-logit rerank failed: %s", err);
    CHECK(!mc.exceeded_max_seq, "causal hook exceeded max_seq_len=32");
    CHECK(resp.n_results == 2u && resp.results[0].index == 1u && resp.results[1].index == 0u,
          "causal hook ranking mismatch: top=%zu", resp.results[0].index);
    CHECK(resp.documents_truncated == 1u,
          "expected 1 truncated doc, got %zu", resp.documents_truncated);
    double ref_pos = 1.0 / (1.0 + exp(-(5.0 - 2.0)));
    double ref_neg = 1.0 / (1.0 + exp(-(1.0 - 3.5)));
    CHECK(fabs(resp.results[0].relevance_score - ref_pos) < 1e-6,
          "causal positive score %.9f != ref %.9f", resp.results[0].relevance_score, ref_pos);
    CHECK(fabs(resp.results[1].relevance_score - ref_neg) < 1e-6,
          "causal negative score %.9f != ref %.9f", resp.results[1].relevance_score, ref_neg);

    tripi_rerank_response_free(&resp);
    tripi_reranker_destroy(rr);
    tripi_tok_free(tok);
}

static void test_v4_ties_topn_json_bounds_cancel_and_embed_rejection(void) {
    printf("[V4] Testing ties, top_n, Cohere/Jina JSON, bounds, cancel & embed-role rejection...\n");
    char err[256] = {0};

    /* 1. Explicit rejection of embedding-only roles as rerankers (NEVER cosine!) */
    CHECK(tripi_rerank_check_role(TRIPI_RERANK_ROLE_EMBED_ONLY, err, sizeof(err))
          == TRIPI_RERANK_ERR_EMBED_NOT_RERANKER,
          "EMBED_ONLY must fail with ERR_EMBED_NOT_RERANKER");
    CHECK(strstr(err, "cosine") != NULL, "error must explain cosine is never substituted: %s", err);

    CHECK(tripi_rerank_check_catalog_and_embed_role(
              TRIPI_MODEL_ROLE_EMBED, TRIPI_EMBED_ROLE_CONTEXTUAL, err, sizeof(err))
          == TRIPI_RERANK_ERR_EMBED_NOT_RERANKER, "MODEL_ROLE_EMBED must be rejected");
    CHECK(tripi_rerank_check_catalog_and_embed_role(
              TRIPI_MODEL_ROLE_EMBED_STATIC, TRIPI_EMBED_ROLE_STATIC, err, sizeof(err))
          == TRIPI_RERANK_ERR_EMBED_NOT_RERANKER, "MODEL_ROLE_EMBED_STATIC must be rejected");
    CHECK(tripi_rerank_check_catalog_and_embed_role(
              TRIPI_MODEL_ROLE_RERANK, TRIPI_EMBED_ROLE_NONE, err, sizeof(err))
          == TRIPI_RERANK_OK, "MODEL_ROLE_RERANK must be accepted");

    /* Attempt to create TriPiReranker with EMBED_ONLY role fails */
    double logits_a[6] = { 1.0, 2.0, 2.0, 0.5, 2.0, -1.0 };
    TableScorerCtx tc = { .logits_a = logits_a, .logits_b = NULL, .n_logits = 1, .n_entries = 6 };
    TriPiRerankConfig bad_cfg;
    tripi_rerank_config_init(&bad_cfg);
    bad_cfg.role = TRIPI_RERANK_ROLE_EMBED_ONLY;
    CHECK(tripi_reranker_create("qwen3-embed", table_scorer_fn, &tc, &bad_cfg, err, sizeof(err)) == NULL,
          "tripi_reranker_create must reject EMBED_ONLY role");

    /* 2. Exact tie stability (docs 1, 2, 4 all have logit=2.0 -> order MUST be [1, 2, 4, 0, 3, 5]) */
    TriPiRerankConfig cfg;
    tripi_rerank_config_init(&cfg);
    cfg.role            = TRIPI_RERANK_ROLE_CROSS_ENCODER;
    cfg.score_mode      = TRIPI_RERANK_SCORE_CLS_SIGMOID;
    cfg.max_documents   = 8u;
    cfg.max_doc_bytes   = 64u;
    cfg.max_query_bytes = 64u;

    TriPiReranker *rr = tripi_reranker_create("rerank-v4", table_scorer_fn, &tc, &cfg, err, sizeof(err));
    CHECK(rr != NULL, "reranker create failed: %s", err);

    const char *req_json =
        "{\"model\":\"rerank-v4\",\"query\":\"test tie stability\","
        "\"documents\":[\"d0\",\"d1\",{\"text\":\"d2\"},\"d3\",\"d4\",\"d5\"],"
        "\"top_n\":4,\"return_documents\":true,\"max_chunks_per_doc\":1}";
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    int http = 0;
    CHECK(tripi_rerank_handle_json(rr, "rerank-v4", TRIPI_RERANK_ROLE_CROSS_ENCODER, true,
                                   req_json, strlen(req_json), NULL, NULL, &http, &jb)
          == TRIPI_RERANK_OK && http == 200,
          "valid JSON rerank failed (http=%d body=%s)", http, jb.buf);

    TriPiJson *parsed = tripi_json_parse(jb.buf, jb.len);
    CHECK(parsed != NULL, "response JSON invalid");
    const TriPiJson *res = tripi_json_get(parsed, "results");
    CHECK(res && tripi_json_len(res) == 4u, "expected top_n=4 results");
    size_t expected_order[4] = { 1u, 2u, 4u, 0u };
    for (size_t i = 0; i < 4u; i++) {
        const TriPiJson *item = tripi_json_at(res, i);
        int64_t idx = tripi_json_get_i64(item, "index", -1);
        CHECK(idx == (int64_t)expected_order[i],
              "tie stability mismatch at pos %zu: got %lld expected %zu",
              i, (long long)idx, expected_order[i]);
        const TriPiJson *doc_obj = tripi_json_get(item, "document");
        CHECK(doc_obj && tripi_json_get_str(doc_obj, "text", NULL) != NULL,
              "return_documents=true must include document.text");
    }
    tripi_json_free(parsed);
    tripi_jb_free(&jb);

    /* 3. HTTP handler rejects EMBED_ONLY served_role with HTTP 400 + ERR_EMBED_NOT_RERANKER */
    tripi_jb_init(&jb, 256u);
    CHECK(tripi_rerank_handle_json(rr, "rerank-v4", TRIPI_RERANK_ROLE_EMBED_ONLY, true,
                                   req_json, strlen(req_json), NULL, NULL, &http, &jb)
          == TRIPI_RERANK_ERR_EMBED_NOT_RERANKER && http == 400,
          "JSON handler must reject EMBED_ONLY with 400 (got http=%d)", http);
    tripi_jb_free(&jb);

    /* 4. Strict error cases: empty docs, oversized doc, max_chunks_per_doc > 1, invalid/dup JSON, 404 */
    const struct {
        const char       *json;
        int               exp_http;
        TriPiRerankStatus exp_st;
    } cases[] = {
        { "{bad json", 400, TRIPI_RERANK_ERR_INVALID_JSON },
        { "{\"model\":\"rerank-v4\",\"model\":\"rerank-v4\",\"query\":\"q\",\"documents\":[\"a\"]}",
          400, TRIPI_RERANK_ERR_INVALID_JSON },
        { "{\"model\":\"rerank-v4\",\"query\":\"\",\"documents\":[\"a\"]}",
          400, TRIPI_RERANK_ERR_EMPTY_QUERY },
        { "{\"model\":\"rerank-v4\",\"query\":\"q\",\"documents\":[]}",
          400, TRIPI_RERANK_ERR_EMPTY_DOCUMENTS },
        { "{\"model\":\"rerank-v4\",\"query\":\"q\",\"documents\":[\"0123456789012345678901234567890123456789012345678901234567890123456789\"]}",
          413, TRIPI_RERANK_ERR_BUDGET_EXCEEDED },
        { "{\"model\":\"rerank-v4\",\"query\":\"q\",\"documents\":[\"a\"],\"max_chunks_per_doc\":2}",
          400, TRIPI_RERANK_ERR_UNSUPPORTED_OPTION },
        { "{\"model\":\"rerank-v4\",\"query\":\"q\",\"documents\":[\"a\"],\"top_n\":0}",
          400, TRIPI_RERANK_ERR_INVALID_ARG },
        { "{\"model\":\"wrong-model\",\"query\":\"q\",\"documents\":[\"a\"]}",
          404, TRIPI_RERANK_ERR_MODEL_NOT_FOUND },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        tripi_jb_init(&jb, 256u);
        TriPiRerankStatus st = tripi_rerank_handle_json(
            rr, "rerank-v4", TRIPI_RERANK_ROLE_CROSS_ENCODER, true,
            cases[i].json, strlen(cases[i].json), NULL, NULL, &http, &jb);
        CHECK(st == cases[i].exp_st && http == cases[i].exp_http,
              "case[%zu] expected st=%d http=%d got st=%d http=%d (%s)",
              i, cases[i].exp_st, cases[i].exp_http, st, http, jb.buf);
        tripi_jb_free(&jb);
    }

    /* 5. Mid-request cancellation stops scoring after document 2 of 6 */
    atomic_bool cancel_flag = false;
    atomic_store(&tc.calls, 0);
    tc.cancel_after = 2;
    tc.cancel_flag  = &cancel_flag;

    tripi_jb_init(&jb, 256u);
    TriPiRerankStatus cst = tripi_rerank_handle_json(
        rr, "rerank-v4", TRIPI_RERANK_ROLE_CROSS_ENCODER, true,
        req_json, strlen(req_json), rr_atomic_cancel_cb, &cancel_flag, &http, &jb);
    CHECK(cst == TRIPI_RERANK_ERR_CANCELLED && http == 499 && atomic_load(&tc.calls) == 2,
          "cancellation expected 499 after 2 calls, got st=%d http=%d calls=%d",
          cst, http, atomic_load(&tc.calls));
    tripi_jb_free(&jb);

    tripi_reranker_destroy(rr);
}

/* ============================================================================
 * PART 3: V5 Recall Vector Identity & Atomic Side-by-Side Migration Tests
 * ============================================================================ */
typedef struct {
    uint32_t    seed_salt;
    atomic_int  batch_calls;
    int         fail_on_batch;
    bool        emit_nan;
    bool        emit_unnormalized;
    int         cancel_after_batch;
    atomic_bool *cancel_flag;
} MockMigEncoder;

static int mock_mig_encode_fn(
    void *ctx,
    const char *const *texts,
    const size_t *text_lens,
    size_t n_texts,
    uint32_t expected_dim,
    float *out_vectors,
    char *err_buf,
    size_t err_cap
) {
    MockMigEncoder *me = (MockMigEncoder *)ctx;
    int bno = atomic_fetch_add(&me->batch_calls, 1) + 1;
    if (me->fail_on_batch > 0 && bno == me->fail_on_batch) {
        snprintf(err_buf, err_cap, "simulated encoder failure on batch %d", bno);
        return -1;
    }
    if (me->cancel_after_batch > 0 && me->cancel_flag && bno >= me->cancel_after_batch) {
        atomic_store(me->cancel_flag, true);
    }

    for (size_t i = 0; i < n_texts; i++) {
        float *v = out_vectors + i * (size_t)expected_dim;
        /* Deterministic char-trigram projection seeded by seed_salt -> distinct semantic space per model */
        memset(v, 0, (size_t)expected_dim * sizeof(float));
        const uint8_t *s = (const uint8_t *)(texts[i] ? texts[i] : "");
        size_t len = text_lens[i];
        for (size_t pos = 0; pos < len; pos++) {
            uint32_t h = 2166136261u ^ me->seed_salt;
            h = (h ^ s[pos]) * 16777619u;
            if (pos + 1u < len) h = (h ^ s[pos + 1u]) * 16777619u;
            if (pos + 2u < len) h = (h ^ s[pos + 2u]) * 16777619u;
            uint32_t bucket = h % expected_dim;
            float sign = ((h >> 16) & 1u) ? 1.0f : -1.0f;
            v[bucket] += sign;
        }
        v[0] += 0.25f;

        if (me->emit_nan) {
            v[0] = NAN;
            continue;
        }
        if (me->emit_unnormalized) {
            for (uint32_t d = 0; d < expected_dim; d++) v[d] *= 5.0f;
            continue;
        }
        double s2 = 0.0;
        for (uint32_t d = 0; d < expected_dim; d++) s2 += (double)v[d] * (double)v[d];
        double inv = 1.0 / sqrt(s2 > 1e-12 ? s2 : 1.0);
        for (uint32_t d = 0; d < expected_dim; d++) v[d] = (float)((double)v[d] * inv);
    }
    return 0;
}

static bool mig_atomic_cancel_cb(void *ctx) {
    return atomic_load((atomic_bool *)ctx);
}

static int abort_pre_swap_hook(void *ctx, TriPiRecallMigrateStage stage,
                               uint64_t target_gen, const char *staged_dir) {
    (void)ctx; (void)target_gen; (void)staged_dir;
    return (stage == TRIPI_RECALL_MIG_STAGE_PRE_SWAP) ? -1 : 0;
}

static void make_valid_identity(tripi_recall_vec_identity_t *id,
                                TriPiRecallVecProviderKind prov,
                                const char *weights_tag,
                                const char *tok_tag,
                                uint32_t dim,
                                TriPiRecallVecPooling pool,
                                const char *inst_prefix,
                                TriPiRecallVecNormMode norm) {
    tripi_recall_vec_identity_init(id);
    id->provider_kind      = prov;
    id->vector_dim         = dim;
    id->pooling_rule       = pool;
    id->normalization_mode = norm;
    tripi_sha256_bytes_hex(weights_tag, strlen(weights_tag), id->model_weights_sha256);
    tripi_sha256_bytes_hex(tok_tag, strlen(tok_tag), id->tokenizer_sha256);
    tripi_recall_vec_identity_set_instruction(id, inst_prefix, inst_prefix ? strlen(inst_prefix) : 0u);
    snprintf(id->model_id, sizeof(id->model_id), "%s", weights_tag);
}

static void init_scope_repo(TriPiRecallScope *s) {
    memset(s, 0, sizeof(*s));
    s->mode       = TRIPI_RECALL_SCOPE_REPO;
    s->allow_repo = true;
}

static void init_scope_tenant(TriPiRecallScope *s, const char *tenant, bool allow_repo) {
    memset(s, 0, sizeof(*s));
    s->mode       = TRIPI_RECALL_SCOPE_TENANT;
    s->allow_repo = allow_repo;
    snprintf(s->tenant_id, sizeof(s->tenant_id), "%s", tenant);
}

static void init_scope_conv(TriPiRecallScope *s, const char *tenant, const char *conv, bool allow_repo) {
    memset(s, 0, sizeof(*s));
    s->mode       = TRIPI_RECALL_SCOPE_CONVERSATION;
    s->allow_repo = allow_repo;
    snprintf(s->tenant_id, sizeof(s->tenant_id), "%s", tenant);
    snprintf(s->conv_id, sizeof(s->conv_id), "%s", conv);
}

static void test_v5_identity_fields_and_legacy_detection(void) {
    printf("[V5] Testing 7-field identity serialization, tamper detection & legacy store detection...\n");
    char root[256], err[256] = {0};
    make_temp_dir(root, "v5_id");

    tripi_recall_vec_identity_t base;
    make_valid_identity(&base, TRIPI_RECALL_VEC_PROV_CONTEXTUAL_DECODER,
                        "qwen3-embed-weights-v1", "qwen3-tok-v1", 32u,
                        TRIPI_RECALL_VEC_POOL_LAST, "Instruct: retrieval\nQuery: ",
                        TRIPI_RECALL_VEC_NORM_L2);

    char id_path[512];
    snprintf(id_path, sizeof(id_path), "%s/vec_identity.json", root);
    CHECK(tripi_recall_vec_identity_write(id_path, &base, err, sizeof(err)) == TRIPI_RECALL_MIG_OK,
          "identity write failed: %s", err);

    tripi_recall_vec_identity_t loaded;
    CHECK(tripi_recall_vec_identity_read(id_path, &loaded, err, sizeof(err)) == TRIPI_RECALL_MIG_OK,
          "identity read failed: %s", err);

    uint32_t mbits = 0xFFFFFFFFu;
    CHECK(tripi_recall_vec_identity_compare(&loaded, &base, &mbits, err, sizeof(err)) == TRIPI_RECALL_MIG_OK
          && mbits == TRIPI_RECALL_MISMATCH_NONE, "exact identity compare failed");

    /* Flip EACH of the 7 identity fields + schema_version one at a time and assert exact bit! */
    tripi_recall_vec_identity_t mut;

    mut = base; mut.provider_kind = TRIPI_RECALL_VEC_PROV_BERT_ENCODER;
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_PROVIDER_KIND,
          "mismatch bit provider_kind failed (0x%x)", mbits);

    mut = base; tripi_sha256_bytes_hex("other-weights", 13u, mut.model_weights_sha256);
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_MODEL_WEIGHTS,
          "mismatch bit model_weights failed (0x%x)", mbits);

    mut = base; tripi_sha256_bytes_hex("other-tok", 9u, mut.tokenizer_sha256);
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_TOKENIZER,
          "mismatch bit tokenizer failed (0x%x)", mbits);

    mut = base; mut.vector_dim = 64u;
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_VECTOR_DIM,
          "mismatch bit vector_dim failed (0x%x)", mbits);

    mut = base; mut.pooling_rule = TRIPI_RECALL_VEC_POOL_MEAN;
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_POOLING_RULE,
          "mismatch bit pooling_rule failed (0x%x)", mbits);

    mut = base; tripi_recall_vec_identity_set_instruction(&mut, "Different prefix", 16u);
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_INSTRUCTION_PREFIX,
          "mismatch bit instruction_prefix failed (0x%x)", mbits);

    mut = base; mut.normalization_mode = TRIPI_RECALL_VEC_NORM_NONE;
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_NORMALIZATION_MODE,
          "mismatch bit normalization_mode failed (0x%x)", mbits);

    mut = base; mut.schema_version = 2u;
    CHECK(tripi_recall_vec_identity_compare(&loaded, &mut, &mbits, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH && mbits == TRIPI_RECALL_MISMATCH_SCHEMA_VERSION,
          "mismatch bit schema_version failed (0x%x)", mbits);

    /* Tamper vec_identity.json checksum -> fail closed as CORRUPT */
    write_dummy_file(id_path, "{\"schema_version\":1,\"provider_kind\":\"bert_encoder\"}");
    CHECK(tripi_recall_vec_identity_read(id_path, &loaded, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_CORRUPT, "tampered identity must fail CORRUPT");
    test_rm_rf(root);

    /* Legacy hash store detection */
    char leg_hash[256], leg_static[256], pbuf[512];
    make_temp_dir(leg_hash, "v5_leghash");
    snprintf(pbuf, sizeof(pbuf), "%s/tripi_recall_meta.bin", leg_hash);
    write_dummy_file(pbuf, "LEGACY_META");

    TriPiRecallStoreInspect insp;
    CHECK(tripi_recall_detect_store_kind(leg_hash, &insp, err, sizeof(err)) == TRIPI_RECALL_MIG_OK
          && insp.kind == TRIPI_RECALL_STORE_LEGACY_HASH && insp.requires_explicit_rebuild,
          "expected LEGACY_HASH store (got %s)", tripi_recall_store_kind_name(insp.kind));
    CHECK(tripi_recall_vec_check_compatible(leg_hash, &base, &mbits, NULL, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_LEGACY_REBUILD_REQUIRED,
          "legacy hash store must require explicit rebuild");
    test_rm_rf(leg_hash);

    /* Legacy static-table store detection */
    make_temp_dir(leg_static, "v5_legstatic");
    snprintf(pbuf, sizeof(pbuf), "%s/tripi_recall_meta.bin", leg_static);
    write_dummy_file(pbuf, "LEGACY_META");
    snprintf(pbuf, sizeof(pbuf), "%s/embed_gguf.meta", leg_static);
    write_dummy_file(pbuf, "token_embd.weight");

    CHECK(tripi_recall_detect_store_kind(leg_static, &insp, err, sizeof(err)) == TRIPI_RECALL_MIG_OK
          && insp.kind == TRIPI_RECALL_STORE_LEGACY_STATIC && insp.requires_explicit_rebuild,
          "expected LEGACY_STATIC store (got %s)", tripi_recall_store_kind_name(insp.kind));
    TriPiRecallMigrateStatus ost = TRIPI_RECALL_MIG_OK;
    CHECK(tripi_recall_vec_reader_open(leg_static, &base, &mbits, &ost, err, sizeof(err)) == NULL
          && ost == TRIPI_RECALL_MIG_ERR_LEGACY_REBUILD_REQUIRED,
          "reader_open must reject legacy static store");
    test_rm_rf(leg_static);
}

typedef struct {
    const char                 *index_root;
    TriPiRecallScope            scope_alpha;
    TriPiRecallScope            scope_beta;
    atomic_bool                *stop_flag;
    atomic_int                 *queries_ok;
    atomic_int                 *errors;
} ConcurrentReaderArg;

static void *concurrent_reader_thread(void *arg) {
    ConcurrentReaderArg *ra = (ConcurrentReaderArg *)arg;
    char err[192] = {0};

    while (!atomic_load_explicit(ra->stop_flag, memory_order_acquire)) {
        TriPiRecallMigrateStatus ost = TRIPI_RECALL_MIG_OK;
        TriPiRecallVecReader *r = tripi_recall_vec_reader_open(
            ra->index_root, NULL, NULL, &ost, err, sizeof(err));
        if (!r) {
            atomic_fetch_add(ra->errors, 1);
            break;
        }
        const tripi_recall_vec_identity_t *id = tripi_recall_vec_reader_identity(r);
        uint32_t dim = id->vector_dim;
        MockMigEncoder enc;
        memset(&enc, 0, sizeof(enc));
        enc.seed_salt = (dim == 16u) ? 101u : 777u;

        const char *qtxt = "alpha_secret_token_991";
        size_t qlen = strlen(qtxt);
        float qvec[64];
        if (mock_mig_encode_fn(&enc, &qtxt, &qlen, 1u, dim, qvec, err, sizeof(err)) != 0) {
            atomic_fetch_add(ra->errors, 1);
            tripi_recall_vec_reader_close(r);
            break;
        }

        TriPiRecallVecHit *hits = NULL;
        size_t nh = 0u;
        TriPiRecallMigrateStatus qst = tripi_recall_vec_reader_query_scoped(
            r, &ra->scope_alpha, qvec, dim, 4u, &hits, &nh, err, sizeof(err));
        if (qst != TRIPI_RECALL_MIG_OK || nh == 0u || strstr(hits[0].text, "beta_secret") != NULL) {
            atomic_fetch_add(ra->errors, 1);
        } else {
            atomic_fetch_add(ra->queries_ok, 1);
        }
        tripi_recall_vec_hits_free(hits, nh);
        tripi_recall_vec_reader_close(r);
    }
    return NULL;
}

static void verify_two_tenant_isolation(
    const TriPiRecallVecReader *r,
    const TriPiRecallScope *sc_repo,
    const TriPiRecallScope *sc_alpha,
    const TriPiRecallScope *sc_beta,
    const TriPiRecallScope *sc_a_c1,
    const TriPiRecallScope *sc_a_c2,
    uint32_t enc_salt,
    const char *phase_label
) {
    char err[256] = {0};
    uint32_t dim = tripi_recall_vec_reader_identity(r)->vector_dim;
    MockMigEncoder enc;
    memset(&enc, 0, sizeof(enc));
    enc.seed_salt = enc_salt;

    /* Query tenant-alpha for alpha's secret -> MUST find alpha, NEVER beta */
    const char *qa = "alpha_secret_token_991 exclusive";
    size_t qalen = strlen(qa);
    float qv[64];
    CHECK(mock_mig_encode_fn(&enc, &qa, &qalen, 1u, dim, qv, err, sizeof(err)) == 0,
          "[%s] encode alpha query", phase_label);

    TriPiRecallVecHit *hits = NULL;
    size_t nh = 0u;
    CHECK(tripi_recall_vec_reader_query_scoped(r, sc_alpha, qv, dim, 5u, &hits, &nh, err, sizeof(err))
          == TRIPI_RECALL_MIG_OK && nh == 1u,
          "[%s] alpha scoped query expected 1 hit, got %zu (%s)", phase_label, nh, err);
    if (nh > 0u) {
        CHECK(strcmp(hits[0].doc_id, "secret.txt") == 0 &&
              strstr(hits[0].text, "alpha_secret_token_991") != NULL &&
              strstr(hits[0].text, "beta_secret") == NULL,
              "[%s] alpha saw wrong doc: %s", phase_label, hits[0].text);
    }
    tripi_recall_vec_hits_free(hits, nh);

    /* Query tenant-beta with alpha's query -> MUST see ONLY beta's doc, NEVER alpha's */
    CHECK(tripi_recall_vec_reader_query_scoped(r, sc_beta, qv, dim, 5u, &hits, &nh, err, sizeof(err))
          == TRIPI_RECALL_MIG_OK && nh == 1u,
          "[%s] beta scoped query expected 1 hit, got %zu", phase_label, nh);
    if (nh > 0u) {
        CHECK(strstr(hits[0].text, "beta_secret_token_882") != NULL &&
              strstr(hits[0].text, "alpha_secret") == NULL,
              "[%s] beta leaked alpha content!", phase_label);
    }
    tripi_recall_vec_hits_free(hits, nh);

    /* Conversation conv-1 vs conv-2 isolation within tenant-alpha */
    size_t c1_cnt = 0u, c2_cnt = 0u, repo_cnt = 0u;
    CHECK(tripi_recall_vec_reader_scope_count(r, sc_a_c1, &c1_cnt, err, sizeof(err)) == TRIPI_RECALL_MIG_OK
          && c1_cnt == 1u, "[%s] conv-1 count expected 1 got %zu", phase_label, c1_cnt);
    CHECK(tripi_recall_vec_reader_scope_count(r, sc_a_c2, &c2_cnt, err, sizeof(err)) == TRIPI_RECALL_MIG_OK
          && c2_cnt == 1u, "[%s] conv-2 count expected 1 got %zu", phase_label, c2_cnt);
    CHECK(tripi_recall_vec_reader_scope_count(r, sc_repo, &repo_cnt, err, sizeof(err)) == TRIPI_RECALL_MIG_OK
          && repo_cnt == 2u, "[%s] repo count expected 2 got %zu", phase_label, repo_cnt);

    CHECK(tripi_recall_vec_reader_query_scoped(r, sc_a_c1, qv, dim, 5u, &hits, &nh, err, sizeof(err))
          == TRIPI_RECALL_MIG_OK && nh == 1u && strstr(hits[0].text, "conv2_private") == NULL,
          "[%s] conv-1 leaked conv-2!", phase_label);
    tripi_recall_vec_hits_free(hits, nh);

    /* REPO scope NEVER sees ANY private tenant or conversation records */
    CHECK(tripi_recall_vec_reader_query_scoped(r, sc_repo, qv, dim, 10u, &hits, &nh, err, sizeof(err))
          == TRIPI_RECALL_MIG_OK && nh == 2u,
          "[%s] repo query expected 2 hits got %zu", phase_label, nh);
    for (size_t i = 0; i < nh; i++) {
        CHECK(!hits[i].is_private && strstr(hits[i].text, "secret") == NULL,
              "[%s] repo query leaked private record!", phase_label);
    }
    tripi_recall_vec_hits_free(hits, nh);
}

static void test_v5_atomic_migration_rollback_interrupt_and_concurrency(void) {
    printf("[V5] Testing atomic side-by-side rebuild, interrupted builds, rollback, concurrent readers & 2-tenant isolation...\n");
    char root[256], err[256] = {0};
    make_temp_dir(root, "v5_mig");

    TriPiRecallScope sc_repo, sc_alpha, sc_beta, sc_a_c1, sc_a_c2;
    init_scope_repo(&sc_repo);
    init_scope_tenant(&sc_alpha, "tenant-alpha", false);
    init_scope_tenant(&sc_beta,  "tenant-beta",  false);
    init_scope_conv(&sc_a_c1, "tenant-alpha", "conv-1", false);
    init_scope_conv(&sc_a_c2, "tenant-alpha", "conv-2", false);

    /* Overlapping doc_id "secret.txt" across tenant-alpha and tenant-beta + 2 convs + 2 repo docs */
    TriPiRecallMigrateDoc docs[6] = {
        { sc_repo,  "docs/arch.md", 1, "CIX P1 heterogeneous CPU GPU NPU architecture overview", 54u, false },
        { sc_repo,  "docs/kv.md",   2, "KV cache quantization F16 and Q8_0 memory layout guide", 54u, false },
        { sc_alpha, "secret.txt",   3, "alpha_secret_token_991 exclusive private payload alpha", 54u, false },
        { sc_beta,  "secret.txt",   4, "beta_secret_token_882 exclusive private payload beta",   52u, false },
        { sc_a_c1,  "ep::turn1",    5, "conv1_private episodic memory turn one zebra",           44u, true  },
        { sc_a_c2,  "conv2.txt",    6, "conv2_private isolated conversation two quartz",         46u, false },
    };

    /* 0. Forged ep:: in non-episodic doc is rejected */
    TriPiRecallMigrateDoc forged_doc = { sc_repo, "ep::forged", 99, "forged payload", 14u, false };
    MockMigEncoder enc1;
    memset(&enc1, 0, sizeof(enc1));
    enc1.seed_salt = 101u;

    tripi_recall_vec_identity_t id1, id2;
    make_valid_identity(&id1, TRIPI_RECALL_VEC_PROV_STATIC_TABLE,
                        "static-embed-v1", "tok-v1", 16u,
                        TRIPI_RECALL_VEC_POOL_MEAN, "", TRIPI_RECALL_VEC_NORM_L2);
    make_valid_identity(&id2, TRIPI_RECALL_VEC_PROV_CONTEXTUAL_DECODER,
                        "qwen3-embed-0.6b-q8", "qwen3-tok-v2", 32u,
                        TRIPI_RECALL_VEC_POOL_LAST, "Instruct: search\nQuery: ",
                        TRIPI_RECALL_VEC_NORM_L2);

    TriPiRecallMigrateRequest mreq;
    tripi_recall_migrate_request_init(&mreq);
    mreq.index_root      = root;
    mreq.target_identity = id1;
    mreq.docs            = &forged_doc;
    mreq.n_docs          = 1u;
    mreq.encoder_fn      = mock_mig_encode_fn;
    mreq.encoder_ctx     = &enc1;
    CHECK(tripi_recall_migrate_run(&mreq, NULL, err, sizeof(err))
          == TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION, "forged ep:: must fail SCOPE_VIOLATION");

    /* 1. Build Gen 1 (STATIC_TABLE, dim=16) across all 5 scopes */
    mreq.docs              = docs;
    mreq.n_docs            = 6u;
    mreq.encode_batch_size = 2u;
    TriPiRecallMigrateReport rep1;
    CHECK(tripi_recall_migrate_run(&mreq, &rep1, err, sizeof(err)) == TRIPI_RECALL_MIG_OK,
          "Gen 1 build failed: %s", err);
    CHECK(rep1.new_generation == 1u && !rep1.had_previous_generation &&
          rep1.total_docs_migrated == 6u && rep1.total_scopes_migrated == 5u &&
          rep1.repo_docs_migrated == 2u && rep1.private_docs_migrated == 4u &&
          rep1.swapped_atomically, "Gen 1 report mismatch");

    /* Pin an old Gen 1 reader BEFORE any Gen 2 migration! */
    TriPiRecallMigrateStatus ost = TRIPI_RECALL_MIG_OK;
    TriPiRecallVecReader *old_gen1_reader = tripi_recall_vec_reader_open(
        root, &id1, NULL, &ost, err, sizeof(err));
    CHECK(old_gen1_reader != NULL && tripi_recall_vec_reader_generation(old_gen1_reader) == 1u,
          "open Gen 1 reader failed: %s", err);
    verify_two_tenant_isolation(old_gen1_reader, &sc_repo, &sc_alpha, &sc_beta,
                                &sc_a_c1, &sc_a_c2, 101u, "Gen1-before-migrate");

    /* Opening Gen 1 with Gen 2 expected identity MUST fail closed with mismatch bits! */
    uint32_t mbits = 0u;
    CHECK(tripi_recall_vec_reader_open(root, &id2, &mbits, &ost, err, sizeof(err)) == NULL
          && ost == TRIPI_RECALL_MIG_ERR_IDENTITY_MISMATCH
          && (mbits & TRIPI_RECALL_MISMATCH_VECTOR_DIM) != 0u
          && (mbits & TRIPI_RECALL_MISMATCH_PROVIDER_KIND) != 0u,
          "opening Gen 1 with Gen 2 identity must fail closed");

    /* 2. Interrupted rebuild tests: ALL must leave Gen 1 live and 100% intact! */
    MockMigEncoder enc_bad;

    /* 2a. Mid-build encoder error */
    memset(&enc_bad, 0, sizeof(enc_bad));
    enc_bad.seed_salt     = 777u;
    enc_bad.fail_on_batch = 2;
    TriPiRecallMigrateRequest bad_req;
    tripi_recall_migrate_request_init(&bad_req);
    bad_req.index_root           = root;
    bad_req.target_identity      = id2;
    bad_req.read_from_active_gen = true;
    bad_req.encoder_fn           = mock_mig_encode_fn;
    bad_req.encoder_ctx          = &enc_bad;
    bad_req.encode_batch_size    = 1u;
    CHECK(tripi_recall_migrate_run(&bad_req, NULL, err, sizeof(err)) == TRIPI_RECALL_MIG_ERR_ENCODER,
          "mid-build encoder failure expected");

    /* 2b. NaN vector emitted by encoder */
    memset(&enc_bad, 0, sizeof(enc_bad));
    enc_bad.emit_nan = true;
    CHECK(tripi_recall_migrate_run(&bad_req, NULL, err, sizeof(err)) == TRIPI_RECALL_MIG_ERR_NONFINITE,
          "NaN vector must fail NONFINITE");

    /* 2c. Bad L2 norm emitted by encoder */
    memset(&enc_bad, 0, sizeof(enc_bad));
    enc_bad.emit_unnormalized = true;
    CHECK(tripi_recall_migrate_run(&bad_req, NULL, err, sizeof(err)) == TRIPI_RECALL_MIG_ERR_BAD_NORM,
          "unnormalized vector must fail BAD_NORM");

    /* 2d. Mid-build cancellation */
    atomic_bool mig_cancel = false;
    memset(&enc_bad, 0, sizeof(enc_bad));
    enc_bad.seed_salt          = 777u;
    enc_bad.cancel_after_batch = 2;
    enc_bad.cancel_flag        = &mig_cancel;
    bad_req.cancel_fn          = mig_atomic_cancel_cb;
    bad_req.cancel_ctx         = &mig_cancel;
    CHECK(tripi_recall_migrate_run(&bad_req, NULL, err, sizeof(err)) == TRIPI_RECALL_MIG_ERR_CANCELLED,
          "mid-build cancel expected");
    bad_req.cancel_fn = NULL;

    /* 2e. Interrupted right BEFORE atomic swap (STAGE_PRE_SWAP) */
    memset(&enc_bad, 0, sizeof(enc_bad));
    enc_bad.seed_salt     = 777u;
    bad_req.stage_hook_fn = abort_pre_swap_hook;
    CHECK(tripi_recall_migrate_run(&bad_req, NULL, err, sizeof(err)) == TRIPI_RECALL_MIG_ERR_CANCELLED,
          "pre-swap abort expected");
    bad_req.stage_hook_fn = NULL;

    /* 2f. Failed retrieval sanity probe aborts before swap */
    TriPiRecallSanityProbe bad_probe = {
        .scope           = sc_repo,
        .query_text      = "CIX P1 heterogeneous CPU GPU NPU architecture overview",
        .query_len       = 54u,
        .expected_doc_id = "nonexistent.md",
        .max_rank        = 1,
        .min_score       = 0.5,
    };
    bad_req.sanity_probes   = &bad_probe;
    bad_req.n_sanity_probes = 1u;
    CHECK(tripi_recall_migrate_run(&bad_req, NULL, err, sizeof(err)) == TRIPI_RECALL_MIG_ERR_SANITY_FAILED,
          "bad sanity probe must abort before swap");

    /* Confirm Gen 1 is STILL active and completely undamaged after all 6 failed/interrupted builds! */
    TriPiRecallStoreInspect insp;
    CHECK(tripi_recall_detect_store_kind(root, &insp, err, sizeof(err)) == TRIPI_RECALL_MIG_OK
          && insp.kind == TRIPI_RECALL_STORE_VERSIONED && insp.active_generation == 1u
          && insp.active_identity.vector_dim == 16u,
          "Gen 1 must remain active after interrupted rebuilds (got gen=%llu)",
          (unsigned long long)insp.active_generation);

    /* 3. Concurrent reader stress DURING live atomic migration (Gen 1 -> Gen 2) AND rollback! */
    atomic_bool stop_readers = false;
    atomic_int  queries_ok   = 0;
    atomic_int  reader_errs  = 0;
    ConcurrentReaderArg rarg = {
        .index_root  = root,
        .scope_alpha = sc_alpha,
        .scope_beta  = sc_beta,
        .stop_flag   = &stop_readers,
        .queries_ok  = &queries_ok,
        .errors      = &reader_errs,
    };
    pthread_t rthreads[4];
    for (int i = 0; i < 4; i++) {
        pthread_create(&rthreads[i], NULL, concurrent_reader_thread, &rarg);
    }

    /* Atomic side-by-side migration from active Gen 1 -> Gen 2 (dim=32, CONTEXTUAL_DECODER) */
    MockMigEncoder enc2;
    memset(&enc2, 0, sizeof(enc2));
    enc2.seed_salt = 777u;

    TriPiRecallSanityProbe good_probes[2] = {
        { sc_repo,  "CIX P1 heterogeneous CPU GPU NPU architecture overview", 54u, "docs/arch.md", 1, 0.9 },
        { sc_alpha, "alpha_secret_token_991 exclusive private payload alpha", 54u, "secret.txt",   1, 0.9 },
    };
    TriPiRecallMigrateRequest mig2;
    tripi_recall_migrate_request_init(&mig2);
    mig2.index_root           = root;
    mig2.target_identity      = id2;
    mig2.read_from_active_gen = true;
    mig2.encoder_fn           = mock_mig_encode_fn;
    mig2.encoder_ctx          = &enc2;
    mig2.sanity_probes        = good_probes;
    mig2.n_sanity_probes      = 2u;

    TriPiRecallMigrateReport rep2;
    CHECK(tripi_recall_migrate_run(&mig2, &rep2, err, sizeof(err)) == TRIPI_RECALL_MIG_OK,
          "Gen 1 -> Gen 2 migration failed: %s", err);
    CHECK(rep2.new_generation == 2u && rep2.had_previous_generation &&
          rep2.previous_generation == 1u && rep2.total_docs_migrated == 6u &&
          rep2.total_scopes_migrated == 5u && rep2.sanity_probes_passed == 2u,
          "Gen 2 report mismatch");

    /* Verify NEW reader sees Gen 2 (dim=32) with full 2-tenant + 2-conv isolation */
    TriPiRecallVecReader *gen2_reader = tripi_recall_vec_reader_open(
        root, &id2, NULL, &ost, err, sizeof(err));
    CHECK(gen2_reader != NULL && tripi_recall_vec_reader_generation(gen2_reader) == 2u,
          "open Gen 2 reader failed: %s", err);
    verify_two_tenant_isolation(gen2_reader, &sc_repo, &sc_alpha, &sc_beta,
                                &sc_a_c1, &sc_a_c2, 777u, "Gen2-after-migrate");

    /* Verify OLD pinned Gen 1 reader is STILL 100% functional after swap! */
    verify_two_tenant_isolation(old_gen1_reader, &sc_repo, &sc_alpha, &sc_beta,
                                &sc_a_c1, &sc_a_c2, 101u, "Old-Gen1-reader-across-swap");

    /* 4. Instant atomic rollback Gen 2 -> Gen 1 while readers are active! */
    uint64_t restored_gen = 0u;
    tripi_recall_vec_identity_t restored_id;
    CHECK(tripi_recall_migrate_rollback(root, &restored_gen, &restored_id, err, sizeof(err))
          == TRIPI_RECALL_MIG_OK && restored_gen == 1u && restored_id.vector_dim == 16u,
          "rollback Gen 2 -> Gen 1 failed: %s", err);

    /* Roll forward back to Gen 2 once to exercise bidirectional swap under concurrent readers */
    CHECK(tripi_recall_migrate_rollback(root, &restored_gen, &restored_id, err, sizeof(err))
          == TRIPI_RECALL_MIG_OK && restored_gen == 2u && restored_id.vector_dim == 32u,
          "roll forward Gen 1 -> Gen 2 failed: %s", err);

    /* Roll back to Gen 1 and verify final state */
    CHECK(tripi_recall_migrate_rollback(root, &restored_gen, &restored_id, err, sizeof(err))
          == TRIPI_RECALL_MIG_OK && restored_gen == 1u, "final rollback to Gen 1 failed");

    atomic_store_explicit(&stop_readers, true, memory_order_release);
    for (int i = 0; i < 4; i++) pthread_join(rthreads[i], NULL);

    CHECK(atomic_load(&reader_errs) == 0 && atomic_load(&queries_ok) > 0,
          "concurrent readers failed across live swap/rollback (ok=%d errs=%d)",
          atomic_load(&queries_ok), atomic_load(&reader_errs));

    /* Verify both pinned readers AND fresh post-rollback reader work cleanly */
    TriPiRecallVecReader *rb_reader = tripi_recall_vec_reader_open(
        root, &id1, NULL, &ost, err, sizeof(err));
    CHECK(rb_reader != NULL && tripi_recall_vec_reader_generation(rb_reader) == 1u,
          "fresh post-rollback reader failed: %s", err);
    verify_two_tenant_isolation(rb_reader, &sc_repo, &sc_alpha, &sc_beta,
                                &sc_a_c1, &sc_a_c2, 101u, "Gen1-after-rollback");
    verify_two_tenant_isolation(gen2_reader, &sc_repo, &sc_alpha, &sc_beta,
                                &sc_a_c1, &sc_a_c2, 777u, "Pinned-Gen2-after-rollback");

    tripi_recall_vec_reader_close(rb_reader);
    tripi_recall_vec_reader_close(gen2_reader);
    tripi_recall_vec_reader_close(old_gen1_reader);
    test_rm_rf(root);
}

int main(void) {
    printf("=== TriPi V3 (Embed Batching) + V4 (Cross-Encoder Rerank) + V5 (Recall Migration) Unit Suite ===\n");

    test_v3_batch_splitting_and_parity();
    test_v3_fairness_and_cancellation();
    test_v3_concurrent_stress_and_seq_delta();
    test_v3_coresidency_admission();

    test_v4_pair_formatting_and_reference_math();
    test_v4_native_bert_cross_encoder_hook();
    test_v4_bert_cross_encoder_pooler_dense_tanh();
    test_v4_rerank_head_family_pooler_selection();
    test_v4_native_causal_label_logit_hook();
    test_v4_ties_topn_json_bounds_cancel_and_embed_rejection();

    test_v5_identity_fields_and_legacy_detection();
    test_v5_atomic_migration_rollback_interrupt_and_concurrency();

    int p = atomic_load(&g_pass);
    int f = atomic_load(&g_fail);
    printf("=== SUMMARY: %d passed, %d failed ===\n", p, f);
    return (f == 0) ? 0 : 1;
}
