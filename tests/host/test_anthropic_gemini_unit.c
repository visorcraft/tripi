/*
 * test_anthropic_gemini_unit.c - Host-native ASan+UBSan+LSan AND TSan verification
 *                                suite for P7 (Anthropic Messages + count_tokens)
 *                                and P8 (Gemini v1beta REST adapter).
 *
 * Covers:
 *   - Pre-dispatch header/version/beta/credential conflict & URL-key leak rejection
 *   - Constant-time H2 TriPiAuth integration (x-api-key, x-goog-api-key, Bearer)
 *   - Exact count-only vs actual generation token parity with zero generation/mutation
 *   - Multi-tool round trips (tool_use/tool_result & functionCall/functionResponse)
 *   - Fragmented JSON arguments (input_json_delta), escaped text, multiple calls/turn
 *   - Strictly ordered SSE events, cached-token non-double-counting
 *   - Explicit unsupported feature rejections (document, remote URL, signed thinking,
 *     beta flags, safetySettings blocking, fileData, cachedContent, audio/video)
 *   - Post-header mid-stream error handling & client-disconnect cancellation
 *   - Pinned recorded-trace replay (Claude Code, OpenCode Anthropic, Gemini client)
 *   - Shared TriPiHttpRouter registration & 8-thread concurrent TSan socket stress
 */
#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include "tripi_anthropic.h"
#include "tripi_auth.h"
#include "tripi_gemini.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_prompt.h"
#include "tripi_server_http.h"
#include "tripi_tokenizer.h"
#include "tripi_tools.h"
#include "tripi_v4_families.h"

/* Portable host stubs for tripi_v4 helpers referenced by tripi_mm.c / tripi_recall_plan.c */
void tripi_v4_fwht_rows_f32(TriPiRuntime *rt, float *x, int n_rows, int K, int block_size, const float *signs_opt) {
    (void)rt; (void)x; (void)n_rows; (void)K; (void)block_size; (void)signs_opt;
}
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt; (void)src; (void)type; (void)row_ids; (void)n_rows; (void)K;
    if (out_f32 && n_rows > 0 && K > 0) {
        memset(out_f32, 0, (size_t)n_rows * (size_t)K * sizeof(float));
    }
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

#define CHECKF(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* Minimal valid 1x1 RGB PNG encoded as base64 for inline image translation tests */
static const char VALID_1X1_PNG_B64[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

/* ============================================================================
 * Synthetic BPE Tokenizer (Self-Contained, Immediate temp GGUF unlink)
 * ============================================================================ */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} GgufBuf;

static void gb_reserve(GgufBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + extra) nc *= 2u;
    uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
    CHECK(nb != NULL, "oom GgufBuf");
    b->buf = nb;
    b->cap = nc;
}
static void gb_bytes(GgufBuf *b, const void *p, size_t n) {
    gb_reserve(b, n);
    memcpy(b->buf + b->len, p, n);
    b->len += n;
}
static void gb_u32(GgufBuf *b, uint32_t v) { gb_bytes(b, &v, 4u); }
static void gb_u64(GgufBuf *b, uint64_t v) { gb_bytes(b, &v, 8u); }
static void gb_str(GgufBuf *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    gb_u64(b, n);
    gb_bytes(b, s, (size_t)n);
}
static void gb_kv_str(GgufBuf *b, const char *k, const char *v) {
    gb_str(b, k); gb_u32(b, 8u); gb_str(b, v);
}
static void gb_kv_u32(GgufBuf *b, const char *k, uint32_t v) {
    gb_str(b, k); gb_u32(b, 4u); gb_u32(b, v);
}
static void gb_kv_str_arr(GgufBuf *b, const char *k, const char *const *vals, size_t n) {
    gb_str(b, k); gb_u32(b, 9u); gb_u32(b, 8u); gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_str(b, vals[i]);
}
static void gb_kv_i32_arr(GgufBuf *b, const char *k, const int32_t *vals, size_t n) {
    gb_str(b, k); gb_u32(b, 9u); gb_u32(b, 5u); gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_bytes(b, &vals[i], 4u);
}

static TriPiTokenizer *build_test_tok(const char *arch) {
    char b2u[256][5];
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; i++) {
        uint32_t cp = direct[i] ? (uint32_t)i : next_cp++;
        if (cp < 0x80u) {
            b2u[i][0] = (char)cp; b2u[i][1] = '\0';
        } else {
            b2u[i][0] = (char)(0xC0u | (cp >> 6));
            b2u[i][1] = (char)(0x80u | (cp & 0x3Fu));
            b2u[i][2] = '\0';
        }
    }
    const char *extra_toks[] = {
        "th", "the", "re", "read", "sy", "sys", "system", "us", "user", "as", "ass", "assistant",
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|begin_of_text|>", "<|end_of_text|>",
        "<|eot|>", "<|start|>", "<|message|>", "<|eom|>", "<|turn>", "<turn|>", "<eos>",
    };
    const size_t n_extra = sizeof(extra_toks) / sizeof(extra_toks[0]);
    const size_t n_vocab = 256u + n_extra;
    const char *vocab[300];
    int32_t ttypes[300];
    for (size_t i = 0; i < 256u; i++) { vocab[i] = b2u[i]; ttypes[i] = 1; }
    for (size_t i = 0; i < n_extra; i++) {
        vocab[256u + i] = extra_toks[i];
        ttypes[256u + i] = (i >= 12u) ? 3 : 1;
    }
    const char *merges[] = {
        "t h", "th e", "r e", "re a", "s y", "sy s", "u s", "us e", "a s", "as s",
    };
    GgufBuf gb = { NULL, 0, 0 };
    gb_bytes(&gb, "GGUF", 4u);
    gb_u32(&gb, 3u);
    gb_u64(&gb, 0ULL);
    gb_u64(&gb, 9ULL);
    gb_kv_str(&gb, "general.architecture", arch);
    gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    gb_kv_str(&gb, "tokenizer.ggml.pre", "qwen2");
    gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", 271u);
    gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", 270u);
    gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", 269u);
    gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, n_vocab);
    gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, n_vocab);
    gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));

    char path[128];
    snprintf(path, sizeof(path), "/tmp/tripi_ag_unit_tok_%d_%s.gguf", (int)getpid(), arch);
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen temp gguf");
    CHECK(fwrite(gb.buf, 1u, gb.len, f) == gb.len, "fwrite temp gguf");
    fclose(f);
    free(gb.buf);

    TriPiGguf *g = tripi_gguf_open(path);
    CHECK(g != NULL, "tripi_gguf_open");
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    tripi_gguf_close(g);
    unlink(path);
    CHECK(tok != NULL, "tripi_tok_from_gguf");
    return tok;
}

/* ============================================================================
 * Thread-Safe Async P1 Execution Harness (Supports Fragmentation, Errors, Cancel)
 * ============================================================================ */

typedef struct {
    pthread_mutex_t mu;
    const TriPiTokenizer *tok;
    char            model_id[128];
    char            arch[64];
    TriPiModelFamily model_family;
    int32_t         tmax;
    int32_t         default_max_new;

    /* Scripted response knobs (read under mu at submit time) */
    char            scripted_output[8192];
    size_t          stream_chunk_size;   /* e.g. 3 bytes for aggressive fragmentation */
    int             chunk_delay_us;      /* optional pacing for cancel/disconnect test */
    int32_t         cached_tokens;
    int32_t         completion_tokens;
    char            finish_reason[32];
    char            matched_stop[128];
    bool            fail_next_submit;
    bool            fail_after_first_chunk;
    bool            hold_until_cancelled;

    /* Observed accounting (guarded by mu) */
    int             submit_count;
    int             count_only_calls;
    int             cancel_count;
    bool            last_count_has_media;
    int             last_count_media_placeholders;
    int             last_prompt_tokens;
    int             last_max_new;
    float           last_temperature;
    float           last_top_p;
    int32_t         last_top_k;
    uint64_t        last_seed;
    char            last_rendered_prompt[8192];
    char            last_tenant[64];
    bool            last_had_forced_tool;
    char            last_forced_tool[256];
} MockEngine;

typedef struct {
    MockEngine     *eng;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    pthread_t       thr;
    bool            thr_started;
    int             efd;

    char            output[8192];
    size_t          output_len;
    size_t          chunk_size;
    int             chunk_delay_us;
    bool            fail_after_first;
    bool            hold_until_cancel;

    /* Ring queue of produced chunks */
    char           *chunks[4096];
    size_t          chunk_lens[4096];
    int             q_head;
    int             q_tail;

    bool            done;
    bool            cancelled;
    bool            failed;
    int32_t         prompt_tokens;
    int32_t         cached_tokens;
    int32_t         completion_tokens;
    char            finish_reason[32];
    char            matched_stop[128];
} MockJob;

static void mock_job_wake(MockJob *job) {
    if (job->efd >= 0) {
        uint64_t one = 1ULL;
        ssize_t r = write(job->efd, &one, sizeof(one));
        (void)r;
    }
}

static void *mock_worker_fn(void *arg) {
    MockJob *job = (MockJob *)arg;
    size_t off = 0u;
    size_t csz = (job->chunk_size > 0u) ? job->chunk_size : 16u;
    int emitted = 0;

    while (off < job->output_len) {
        pthread_mutex_lock(&job->mu);
        bool canc = job->cancelled;
        pthread_mutex_unlock(&job->mu);
        if (canc) break;

        size_t take = (job->output_len - off > csz) ? csz : (job->output_len - off);
        char *cp = (char *)malloc(take + 1u);
        CHECK(cp != NULL, "oom mock chunk");
        memcpy(cp, job->output + off, take);
        cp[take] = '\0';

        pthread_mutex_lock(&job->mu);
        if (job->q_tail < 4096) {
            job->chunks[job->q_tail]     = cp;
            job->chunk_lens[job->q_tail] = take;
            job->q_tail++;
        } else {
            free(cp);
        }
        pthread_mutex_unlock(&job->mu);
        mock_job_wake(job);
        off += take;
        emitted++;

        if (job->fail_after_first && emitted >= 1) {
            usleep(5000);
            pthread_mutex_lock(&job->mu);
            job->failed = true;
            pthread_mutex_unlock(&job->mu);
            break;
        }
        if (job->hold_until_cancel && emitted >= 1) {
            /* Keep emitting periodic keep-alive chunks until cancelled so write() hits EPIPE
             * or poll() catches POLLHUP/POLLRDHUP quickly! */
            int ticks = 0;
            while (ticks < 400) {
                pthread_mutex_lock(&job->mu);
                bool c = job->cancelled;
                pthread_mutex_unlock(&job->mu);
                if (c) break;
                usleep(5000);
                ticks++;
            }
            break;
        }
        if (job->chunk_delay_us > 0) usleep((useconds_t)job->chunk_delay_us);
    }

    pthread_mutex_lock(&job->mu);
    job->done = true;
    pthread_cond_broadcast(&job->cv);
    pthread_mutex_unlock(&job->mu);
    mock_job_wake(job);
    return NULL;
}

static int mock_exec_submit(void *user, const TriPiPromptExecSubmitParams *params,
                            void **out_handle, char *err, size_t err_cap) {
    MockEngine *eng = (MockEngine *)user;
    pthread_mutex_lock(&eng->mu);
    if (eng->fail_next_submit) {
        eng->fail_next_submit = false;
        pthread_mutex_unlock(&eng->mu);
        if (err && err_cap > 0u) snprintf(err, err_cap, "queue saturated");
        return -1;
    }
    MockJob *job = (MockJob *)calloc(1u, sizeof(MockJob));
    if (!job) {
        pthread_mutex_unlock(&eng->mu);
        return -1;
    }
    job->eng = eng;
    pthread_mutex_init(&job->mu, NULL);
    pthread_cond_init(&job->cv, NULL);
    job->efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);

    eng->submit_count++;
    eng->last_prompt_tokens = params->prep->n_prompt;
    eng->last_max_new       = params->gp ? params->gp->max_new : 0;
    eng->last_temperature   = params->gp ? params->gp->temperature : 0.0f;
    eng->last_top_p         = params->gp ? params->gp->top_p : 0.0f;
    eng->last_top_k         = params->gp ? params->gp->top_k : 0;
    eng->last_seed          = params->gp ? params->gp->seed : 0ULL;
    snprintf(eng->last_rendered_prompt, sizeof(eng->last_rendered_prompt), "%s",
             params->prep->rendered_prompt ? params->prep->rendered_prompt : "");
    snprintf(eng->last_tenant, sizeof(eng->last_tenant), "%s",
             (params->opts && params->opts->tenant_id) ? params->opts->tenant_id : "");
    eng->last_had_forced_tool = (params->prep->forced_tool_name[0] != '\0');
    snprintf(eng->last_forced_tool, sizeof(eng->last_forced_tool), "%s",
             params->prep->forced_tool_name);

    snprintf(job->output, sizeof(job->output), "%s", eng->scripted_output);
    job->output_len        = strlen(job->output);
    job->chunk_size        = eng->stream_chunk_size;
    job->chunk_delay_us    = eng->chunk_delay_us;
    job->fail_after_first  = eng->fail_after_first_chunk;
    job->hold_until_cancel = eng->hold_until_cancelled;
    job->prompt_tokens     = params->prep->n_prompt;
    job->cached_tokens     = eng->cached_tokens;
    job->completion_tokens = eng->completion_tokens > 0 ? eng->completion_tokens : 12;
    snprintf(job->finish_reason, sizeof(job->finish_reason), "%s",
             eng->finish_reason[0] ? eng->finish_reason : "stop");
    snprintf(job->matched_stop, sizeof(job->matched_stop), "%s", eng->matched_stop);
    pthread_mutex_unlock(&eng->mu);

    if (params->stream) {
        CHECK(pthread_create(&job->thr, NULL, mock_worker_fn, job) == 0, "pthread_create mock");
        job->thr_started = true;
    } else {
        job->done = true;
    }

    *out_handle = job;
    return 0;
}

static int mock_exec_wake_fd(void *user, void *handle) {
    (void)user;
    MockJob *job = (MockJob *)handle;
    return job ? job->efd : -1;
}

static int mock_exec_drain_raw(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    MockJob *job = (MockJob *)handle;
    if (!job) return -1;

    int drained = 0;
    for (;;) {
        char *piece = NULL;
        size_t plen = 0u;
        bool done = false;
        pthread_mutex_lock(&job->mu);
        if (job->q_head < job->q_tail) {
            piece = job->chunks[job->q_head];
            plen  = job->chunk_lens[job->q_head];
            job->chunks[job->q_head] = NULL;
            job->q_head++;
        } else {
            done = job->done;
        }
        pthread_mutex_unlock(&job->mu);

        if (piece) {
            if (cb) cb(1, piece, plen, cb_user);
            free(piece);
            drained++;
            continue;
        }
        if (drained > 0) return drained;
        return done ? -1 : 0;
    }
}

static bool mock_exec_is_done(void *user, void *handle) {
    (void)user;
    MockJob *job = (MockJob *)handle;
    if (!job) return true;
    pthread_mutex_lock(&job->mu);
    bool d = job->done;
    pthread_mutex_unlock(&job->mu);
    return d;
}

static bool mock_exec_was_cancelled(void *user, void *handle) {
    (void)user;
    MockJob *job = (MockJob *)handle;
    if (!job) return false;
    pthread_mutex_lock(&job->mu);
    bool c = job->cancelled;
    pthread_mutex_unlock(&job->mu);
    return c;
}

static void mock_exec_cancel(void *user, void *handle, const char *reason) {
    (void)reason;
    MockEngine *eng = (MockEngine *)user;
    MockJob *job = (MockJob *)handle;
    if (!job) return;
    bool first = false;
    pthread_mutex_lock(&job->mu);
    if (!job->cancelled) {
        job->cancelled = true;
        first = true;
    }
    pthread_cond_broadcast(&job->cv);
    pthread_mutex_unlock(&job->mu);
    if (first && eng) {
        pthread_mutex_lock(&eng->mu);
        eng->cancel_count++;
        pthread_mutex_unlock(&eng->mu);
    }
    mock_job_wake(job);
}

static int mock_exec_wait_done(void *user, void *handle, TriPiPromptExecWaitOut *out) {
    (void)user;
    MockJob *job = (MockJob *)handle;
    if (!job) return -1;

    if (job->thr_started) {
        pthread_join(job->thr, NULL);
        job->thr_started = false;
    }
    pthread_mutex_lock(&job->mu);
    bool failed    = job->failed;
    bool cancelled = job->cancelled;
    pthread_mutex_unlock(&job->mu);

    if (out) {
        memset(out, 0, sizeof(*out));
        out->prompt_tokens     = job->prompt_tokens;
        out->cached_tokens     = job->cached_tokens;
        out->completion_tokens = job->completion_tokens;
        out->prefix_hit        = (job->cached_tokens > 0);
        out->cancelled         = cancelled;
        snprintf(out->finish_reason, sizeof(out->finish_reason), "%s", job->finish_reason);
        snprintf(out->matched_stop, sizeof(out->matched_stop), "%s", job->matched_stop);
        if (!failed && !cancelled) {
            out->raw_text = (char *)malloc(job->output_len + 1u);
            CHECK(out->raw_text != NULL, "oom raw_text");
            memcpy(out->raw_text, job->output, job->output_len + 1u);
            out->raw_text_len = job->output_len;
        }
    }
    return failed ? -1 : 0;
}

static void mock_exec_release(void *user, void *handle) {
    (void)user;
    MockJob *job = (MockJob *)handle;
    if (!job) return;
    if (job->thr_started) {
        mock_exec_cancel(user, handle, "release");
        pthread_join(job->thr, NULL);
        job->thr_started = false;
    }
    for (int i = job->q_head; i < job->q_tail; i++) {
        free(job->chunks[i]);
    }
    if (job->efd >= 0) close(job->efd);
    pthread_cond_destroy(&job->cv);
    pthread_mutex_destroy(&job->mu);
    free(job);
}

static const TriPiPromptExecOps k_mock_exec_ops = {
    .submit        = mock_exec_submit,
    .wake_fd       = mock_exec_wake_fd,
    .drain_raw     = mock_exec_drain_raw,
    .is_done       = mock_exec_is_done,
    .was_cancelled = mock_exec_was_cancelled,
    .cancel        = mock_exec_cancel,
    .wait_done     = mock_exec_wait_done,
    .release       = mock_exec_release,
};

static int mock_anth_resolve_model(void *user, const char *requested_model,
                                   TriPiPromptModelCtx *out_model,
                                   TriPiGenParams *out_default_gp,
                                   TriPiAnthropicError *out_err) {
    MockEngine *eng = (MockEngine *)user;
    pthread_mutex_lock(&eng->mu);
    if (strcmp(requested_model, eng->model_id) != 0 &&
        strcmp(requested_model, "claude-sonnet-4-20250514") != 0) {
        pthread_mutex_unlock(&eng->mu);
        tripi_anthropic_set_error(out_err, 404, TRIPI_ANTHROPIC_ERR_NOT_FOUND,
                                  "model '%s' not found", requested_model);
        return -1;
    }
    tripi_prompt_model_ctx_init(out_model);
    out_model->tok            = eng->tok;
    out_model->family         = eng->model_family;
    out_model->tmax           = eng->tmax;
    out_model->supports_tools = true;
    out_model->has_vision     = true;
    snprintf(out_model->model_id, sizeof(out_model->model_id), "%s", requested_model);
    snprintf(out_model->arch, sizeof(out_model->arch), "%s", eng->arch);
    snprintf(out_model->default_template, sizeof(out_model->default_template), "qwen35");
    if (out_default_gp) {
        memset(out_default_gp, 0, sizeof(*out_default_gp));
        out_default_gp->max_new        = (eng->default_max_new > 0) ? eng->default_max_new : 256;
        out_default_gp->temperature    = 0.7f;
        out_default_gp->top_k          = 40;
        out_default_gp->top_p          = 0.9f;
        out_default_gp->repeat_penalty = 1.0f;
    }
    pthread_mutex_unlock(&eng->mu);
    return 0;
}

static void mock_anth_on_count_only(void *user, const TriPiPromptCountResult *res) {
    MockEngine *eng = (MockEngine *)user;
    CHECK(!res->generated && !res->archived && !res->history_mutated && res->generation_tokens == 0,
          "count_only invariants violated");
    pthread_mutex_lock(&eng->mu);
    eng->count_only_calls++;
    eng->last_count_has_media          = res->has_media;
    eng->last_count_media_placeholders = res->media_placeholder_count;
    pthread_mutex_unlock(&eng->mu);
}

static int mock_gem_resolve_model(void *user, const char *requested_model,
                                  TriPiPromptModelCtx *out_model,
                                  TriPiGenParams *out_default_gp,
                                  TriPiGeminiError *out_err) {
    MockEngine *eng = (MockEngine *)user;
    pthread_mutex_lock(&eng->mu);
    if (strcmp(requested_model, eng->model_id) != 0 &&
        strcmp(requested_model, "gemma-4-e2b") != 0 &&
        strcmp(requested_model, "gemini-2.5-flash") != 0) {
        pthread_mutex_unlock(&eng->mu);
        tripi_gemini_set_error(out_err, 404, TRIPI_GEMINI_STATUS_NOT_FOUND,
                               "model '%s' not found", requested_model);
        return -1;
    }
    tripi_prompt_model_ctx_init(out_model);
    out_model->tok            = eng->tok;
    out_model->family         = eng->model_family;
    out_model->tmax           = eng->tmax;
    out_model->supports_tools = true;
    out_model->has_vision     = true;
    snprintf(out_model->model_id, sizeof(out_model->model_id), "%s", requested_model);
    snprintf(out_model->arch, sizeof(out_model->arch), "%s", eng->arch);
    snprintf(out_model->default_template, sizeof(out_model->default_template), "qwen35");
    if (out_default_gp) {
        memset(out_default_gp, 0, sizeof(*out_default_gp));
        out_default_gp->max_new        = (eng->default_max_new > 0) ? eng->default_max_new : 256;
        out_default_gp->temperature    = 0.6f;
        out_default_gp->top_k          = 32;
        out_default_gp->top_p          = 0.95f;
        out_default_gp->repeat_penalty = 1.0f;
    }
    pthread_mutex_unlock(&eng->mu);
    return 0;
}

static void mock_gem_on_count_only(void *user, const TriPiPromptCountResult *res) {
    MockEngine *eng = (MockEngine *)user;
    CHECK(!res->generated && !res->archived && !res->history_mutated && res->generation_tokens == 0,
          "gemini count_only invariants violated");
    pthread_mutex_lock(&eng->mu);
    eng->count_only_calls++;
    eng->last_count_has_media          = res->has_media;
    eng->last_count_media_placeholders = res->media_placeholder_count;
    pthread_mutex_unlock(&eng->mu);
}

static void mock_engine_init(MockEngine *eng, const TriPiTokenizer *tok) {
    memset(eng, 0, sizeof(*eng));
    pthread_mutex_init(&eng->mu, NULL);
    eng->tok = tok;
    snprintf(eng->model_id, sizeof(eng->model_id), "qwen35-9b");
    snprintf(eng->arch, sizeof(eng->arch), "qwen35moe");
    eng->model_family      = TRIPI_FAMILY_DENSE;
    eng->tmax              = 4096;
    eng->default_max_new   = 256;
    eng->stream_chunk_size = 5u;
    snprintf(eng->scripted_output, sizeof(eng->scripted_output), "Hello from TriPi.");
}

static void mock_engine_destroy(MockEngine *eng) {
    pthread_mutex_destroy(&eng->mu);
}

/* ============================================================================
 * Real Loopback Socketpair HTTP Client/Server Helpers
 * ============================================================================ */

typedef struct {
    int   status;
    char *raw;
    size_t raw_len;
    char *headers;
    size_t headers_len;
    char *body;
    size_t body_len;
} HttpTestResp;

static void http_test_resp_free(HttpTestResp *r) {
    if (!r) return;
    free(r->raw);
    memset(r, 0, sizeof(*r));
}

static void write_all_fd(int fd, const char *buf, size_t len) {
    size_t off = 0u;
    while (off < len) {
        ssize_t n = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (n > 0) off += (size_t)n;
        else if (n < 0 && errno == EINTR) continue;
        else CHECK(false, "send failed on socketpair");
    }
}

static void read_all_http_resp(int fd, HttpTestResp *out) {
    memset(out, 0, sizeof(*out));
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 4096u);
    char tmp[2048];
    for (;;) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n > 0) {
            tripi_jb_raw(&jb, tmp, (size_t)n);
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    out->raw     = jb.buf;
    out->raw_len = jb.len;
    CHECK(out->raw != NULL && out->raw_len > 12u, "empty HTTP response");
    CHECK(sscanf(out->raw, "HTTP/1.1 %d ", &out->status) == 1, "parse HTTP status");
    char *sep = strstr(out->raw, "\r\n\r\n");
    CHECK(sep != NULL, "missing CRLFCRLF in HTTP response");
    out->headers     = out->raw;
    out->headers_len = (size_t)(sep - out->raw);
    out->body        = sep + 4;
    out->body_len    = out->raw_len - (size_t)(out->body - out->raw);
}

typedef struct {
    TriPiAnthropicContext *anth_ctx;
    TriPiGeminiContext    *gem_ctx;
    int                    server_fd;
    int                    rc;
} DispatchArg;

static void *dispatch_thread_fn(void *v) {
    DispatchArg *a = (DispatchArg *)v;
    if (a->anth_ctx) a->rc = tripi_anthropic_dispatch_fd(a->anth_ctx, a->server_fd);
    else             a->rc = tripi_gemini_dispatch_fd(a->gem_ctx, a->server_fd);
    close(a->server_fd);
    return NULL;
}

static void send_anth_http(TriPiAnthropicContext *ctx, const char *raw_http, HttpTestResp *out) {
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair");
    DispatchArg arg = { .anth_ctx = ctx, .gem_ctx = NULL, .server_fd = fds[1], .rc = 0 };
    pthread_t thr;
    CHECK(pthread_create(&thr, NULL, dispatch_thread_fn, &arg) == 0, "pthread_create");

    write_all_fd(fds[0], raw_http, strlen(raw_http));
    read_all_http_resp(fds[0], out);
    close(fds[0]);
    pthread_join(thr, NULL);
}

static void send_gem_http(TriPiGeminiContext *ctx, const char *raw_http, HttpTestResp *out) {
    int fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair");
    DispatchArg arg = { .anth_ctx = NULL, .gem_ctx = ctx, .server_fd = fds[1], .rc = 0 };
    pthread_t thr;
    CHECK(pthread_create(&thr, NULL, dispatch_thread_fn, &arg) == 0, "pthread_create");

    write_all_fd(fds[0], raw_http, strlen(raw_http));
    read_all_http_resp(fds[0], out);
    close(fds[0]);
    pthread_join(thr, NULL);
}

static char *build_http_post(const char *target, const char *extra_headers, const char *body) {
    size_t blen = body ? strlen(body) : 0u;
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, blen + 512u);
    tripi_jb_printf(&jb,
                    "POST %s HTTP/1.1\r\n"
                    "Host: localhost\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: %zu\r\n"
                    "%s"
                    "\r\n",
                    target, blen, extra_headers ? extra_headers : "");
    if (blen > 0u) tripi_jb_raw(&jb, body, blen);
    return jb.buf;
}

/* ============================================================================
 * SSE Parser Helper (Verifies Ordered Frames + Valid JSON Payloads)
 * ============================================================================ */

typedef struct {
    char      event[64];
    char     *data;
    TriPiJson *json;
} SseFrame;

typedef struct {
    SseFrame frames[256];
    int      n;
} SseCapture;

static void sse_capture_free(SseCapture *cap) {
    for (int i = 0; i < cap->n; i++) {
        free(cap->frames[i].data);
        tripi_json_free(cap->frames[i].json);
    }
    memset(cap, 0, sizeof(*cap));
}

static void parse_sse_body(const char *body, size_t len, SseCapture *cap) {
    memset(cap, 0, sizeof(*cap));
    size_t pos = 0u;
    char cur_event[64] = {0};
    TriPiJsonBuf cur_data;
    tripi_jb_init(&cur_data, 256u);

    while (pos < len) {
        size_t ls = pos;
        while (pos < len && body[pos] != '\n') pos++;
        size_t ll = pos - ls;
        if (pos < len && body[pos] == '\n') pos++;
        if (ll > 0u && body[ls + ll - 1u] == '\r') ll--;

        if (ll == 0u) {
            if (cur_data.len > 0u) {
                CHECK(cap->n < 256, "too many SSE frames");
                SseFrame *f = &cap->frames[cap->n++];
                snprintf(f->event, sizeof(f->event), "%s", cur_event);
                f->data = strdup(cur_data.buf);
                CHECK(f->data != NULL, "strdup sse data");
                f->json = tripi_json_parse(f->data, strlen(f->data));
                CHECKF(f->json != NULL, "invalid JSON in SSE data: %s", f->data);
                cur_event[0] = '\0';
                cur_data.len = 0u;
            }
            continue;
        }
        const char *line = body + ls;
        if (ll >= 6u && memcmp(line, "event:", 6u) == 0) {
            const char *v = line + 6u;
            size_t vl = ll - 6u;
            while (vl > 0u && (*v == ' ' || *v == '\t')) { v++; vl--; }
            snprintf(cur_event, sizeof(cur_event), "%.*s", (int)vl, v);
        } else if (ll >= 5u && memcmp(line, "data:", 5u) == 0) {
            const char *v = line + 5u;
            size_t vl = ll - 5u;
            while (vl > 0u && (*v == ' ' || *v == '\t')) { v++; vl--; }
            if (cur_data.len > 0u) tripi_jb_putc(&cur_data, '\n');
            tripi_jb_raw(&cur_data, v, vl);
        }
    }
    tripi_jb_free(&cur_data);
}

/* ============================================================================
 * Scoped TriPiAuth Builder Helper
 * ============================================================================ */

static void build_scoped_auth(TriPiAuth *auth, const char *secret_a, const char *secret_b) {
    char hex_a[TRIPI_SHA256_HEX], hex_b[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(secret_a, strlen(secret_a), hex_a);
    tripi_sha256_bytes_hex(secret_b, strlen(secret_b), hex_b);

    char cfg[1024];
    snprintf(cfg, sizeof(cfg),
             "{\"version\":1,\"keys\":["
             "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-alpha\",\"key_id\":\"k-alpha\","
             "\"scopes\":[\"inference\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000},"
             "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-beta\",\"key_id\":\"k-beta\","
             "\"scopes\":[\"inference\"],\"rpm\":1000,\"max_concurrent\":32,\"tpm\":1000000}"
             "]}",
             hex_a, hex_b);
    char err[256] = {0};
    CHECKF(tripi_auth_init_from_json(auth, cfg, strlen(cfg), err, sizeof(err)) == 0,
           "tripi_auth_init_from_json failed: %s", err);
}

/* ============================================================================
 * P7 Tests: Anthropic Messages & Counting
 * ============================================================================ */

static void test_anth_headers_and_auth(const TriPiTokenizer *tok) {
    printf("[P7] test_anth_headers_and_auth...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);

    TriPiAuth auth;
    const char *KEY_A = "sk-ant-tripi-alpha-secret-token-9901";
    const char *KEY_B = "sk-ant-tripi-beta-secret-token-9902";
    build_scoped_auth(&auth, KEY_A, KEY_B);

    TriPiAnthropicBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_anth_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;
    be.auth          = &auth;
    be.on_count_only = mock_anth_on_count_only;

    TriPiAnthropicContext ctx;
    tripi_anthropic_ctx_init(&ctx, NULL, NULL, &be, &eng);

    const char *ok_body =
        "{\"model\":\"qwen35-9b\",\"max_tokens\":32,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}";

    /* 1. Missing anthropic-version -> 400 invalid_request_error */
    {
        char hdr[256];
        snprintf(hdr, sizeof(hdr), "x-api-key: %s\r\n", KEY_A);
        char *req = build_http_post("/v1/messages", hdr, ok_body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 400, "missing anthropic-version -> 400");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j && strcmp(tripi_json_get_str(j, "type", ""), "error") == 0, "Anthropic error wrapper");
        const TriPiJson *je = tripi_json_get(j, "error");
        CHECK(je && strcmp(tripi_json_get_str(je, "type", ""), "invalid_request_error") == 0,
              "invalid_request_error type");
        CHECK(strstr(tripi_json_get_str(je, "message", ""), "anthropic-version") != NULL,
              "mentions anthropic-version");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }

    /* 2. Unsupported anthropic-version -> 400 invalid_request_error */
    {
        char hdr[256];
        snprintf(hdr, sizeof(hdr), "anthropic-version: 2022-01-01\r\nx-api-key: %s\r\n", KEY_A);
        char *req = build_http_post("/v1/messages", hdr, ok_body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 400, "unsupported anthropic-version -> 400");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j && strcmp(tripi_json_get_str(tripi_json_get(j, "error"), "type", ""), "invalid_request_error") == 0,
              "unsupported version shape");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }

    /* 3. Unsupported anthropic-beta header -> 400 invalid_request_error naming flag */
    {
        char hdr[320];
        snprintf(hdr, sizeof(hdr),
                 "anthropic-version: 2023-06-01\r\n"
                 "anthropic-beta: pdfs-2024-09-25,interleaved-thinking-2025-05-14\r\n"
                 "x-api-key: %s\r\n", KEY_A);
        char *req = build_http_post("/v1/messages", hdr, ok_body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 400, "unsupported anthropic-beta -> 400");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        const char *msg = tripi_json_get_str(tripi_json_get(j, "error"), "message", "");
        CHECK(strstr(msg, "pdfs-2024-09-25") != NULL, "beta error names flag");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }

    /* 4. Conflicting credentials (x-api-key + Authorization: Bearer different) -> 400 */
    {
        TriPiAnthropicRawHeader rh[3] = {
            { "anthropic-version", 17u, "2023-06-01", 10u },
            { "x-api-key", 9u, KEY_A, strlen(KEY_A) },
            { "Authorization", 13u, "Bearer sk-ant-wrong-conflict", 28u },
        };
        TriPiAnthropicHeaders parsed;
        TriPiAnthropicError aerr;
        CHECK(tripi_anthropic_parse_raw_headers(rh, 3u, &parsed, &aerr) != 0,
              "conflicting credentials rejected in parse_raw_headers");
        CHECK(aerr.http_status == 400 && aerr.type == TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
              "conflict error 400 invalid_request_error");

        char hdr[320];
        snprintf(hdr, sizeof(hdr),
                 "anthropic-version: 2023-06-01\r\nx-api-key: %s\r\nAuthorization: Bearer %s\r\n",
                 KEY_A, KEY_B);
        char *req = build_http_post("/v1/messages", hdr, ok_body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 400, "conflicting creds over socket -> 400");
        http_test_resp_free(&r);
        free(req);
    }

    /* 5. Missing credentials -> 401 authentication_error */
    {
        char *req = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", ok_body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 401, "missing creds -> 401");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(j && strcmp(tripi_json_get_str(tripi_json_get(j, "error"), "type", ""), "authentication_error") == 0,
              "401 -> authentication_error");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }

    /* 6. Valid x-api-key AND valid Authorization: Bearer both authenticate cleanly */
    {
        char hdr1[256], hdr2[256];
        snprintf(hdr1, sizeof(hdr1), "anthropic-version: 2023-06-01\r\nx-api-key: %s\r\n", KEY_A);
        snprintf(hdr2, sizeof(hdr2), "anthropic-version: 2023-06-01\r\nAuthorization: Bearer %s\r\n", KEY_B);
        char *req1 = build_http_post("/v1/messages", hdr1, ok_body);
        char *req2 = build_http_post("/v1/messages", hdr2, ok_body);
        HttpTestResp r1, r2;
        send_anth_http(&ctx, req1, &r1);
        CHECK(r1.status == 200, "x-api-key -> 200");
        CHECK(strcmp(eng.last_tenant, "tenant-alpha") == 0, "tenant-alpha resolved via x-api-key");
        send_anth_http(&ctx, req2, &r2);
        CHECK(r2.status == 200, "Bearer -> 200");
        CHECK(strcmp(eng.last_tenant, "tenant-beta") == 0, "tenant-beta resolved via Bearer");
        http_test_resp_free(&r1);
        http_test_resp_free(&r2);
        free(req1);
        free(req2);
    }

    tripi_anthropic_ctx_destroy(&ctx);
    tripi_auth_destroy(&auth);
    mock_engine_destroy(&eng);
}

static void test_anth_pre_dispatch_rejections(void) {
    printf("[P7] test_anth_pre_dispatch_rejections...\n");
    TriPiAnthropicRequest areq;
    TriPiAnthropicError aerr;

    const char *bad_cases[] = {
        /* missing max_tokens */
        "{\"model\":\"qwen35-9b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* zero max_tokens */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":0,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* negative max_tokens */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":-4,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* fractional max_tokens */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":12.5,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* temperature > 1.0 */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"temperature\":1.5,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* top_p > 1.0 */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"top_p\":1.2,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* top_k < 0 */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"top_k\":-1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* document block (until D7) */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"document\",\"source\":{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"JVBERi0x\"}}]}]}",
        /* remote URL image (until D6) */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"url\",\"url\":\"https://example.com/a.png\"}}]}]}",
        /* signed thinking block in messages */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":\"step\",\"signature\":\"EqQBCgIYAhIM...\"},{\"type\":\"text\",\"text\":\"ok\"}]},{\"role\":\"user\",\"content\":\"next\"}]}",
        /* redacted_thinking block */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":[{\"type\":\"redacted_thinking\",\"data\":\"AAAA\"}]},{\"role\":\"user\",\"content\":\"next\"}]}",
        /* top-level extended thinking enabled */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":1024},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* hosted computer-use tool */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"tools\":[{\"type\":\"computer_20241022\",\"name\":\"computer\"}],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* beta mcp_servers field */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"mcp_servers\":[],\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* undeclared forced tool */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"tools\":[{\"name\":\"read\",\"input_schema\":{\"type\":\"object\"}}],\"tool_choice\":{\"type\":\"tool\",\"name\":\"write\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        /* unsupported image MIME type */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/webp\",\"data\":\"UklGRg==\"}}]}]}",
        /* document inside tool_result */
        "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":[{\"type\":\"document\",\"source\":{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"JVBERi0=\"}}]}]}]}",
    };

    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        int rc = tripi_anthropic_translate_request(bad_cases[i], strlen(bad_cases[i]),
                                                   false, NULL, &areq, &aerr);
        CHECKF(rc != 0 && aerr.http_status == 400 &&
               aerr.type == TRIPI_ANTHROPIC_ERR_INVALID_REQUEST,
               "bad_cases[%zu] must fail 400 invalid_request_error (got rc=%d status=%d msg=%s)",
               i, rc, aerr.http_status, aerr.message);
    }

    /* Valid inline base64 PNG image + thinking:disabled must succeed */
    char img_req[1024];
    snprintf(img_req, sizeof(img_req),
             "{\"model\":\"qwen35-9b\",\"max_tokens\":64,\"thinking\":{\"type\":\"disabled\"},"
             "\"messages\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"text\",\"text\":\"Describe this pixel\"},"
             "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"%s\"}}"
             "]}]}", VALID_1X1_PNG_B64);
    CHECKF(tripi_anthropic_translate_request(img_req, strlen(img_req), false, NULL, &areq, &aerr) == 0,
           "valid base64 image should pass: %s", aerr.message);
    CHECK(areq.has_images, "has_images flag set");
    tripi_anthropic_request_free(&areq);
}

static void test_anth_count_tokens_exact_parity(const TriPiTokenizer *tok) {
    printf("[P7] test_anth_count_tokens_exact_parity...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.cached_tokens     = 14;
    eng.completion_tokens = 11;
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Answer ready.");

    TriPiAnthropicBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_anth_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;
    be.on_count_only = mock_anth_on_count_only;

    TriPiAnthropicContext ctx;
    tripi_anthropic_ctx_init(&ctx, NULL, NULL, &be, &eng);

    const char *count_body =
        "{"
        "\"model\":\"qwen35-9b\","
        "\"system\":[{\"type\":\"text\",\"text\":\"You are a precise C11 systems engineer.\",\"cache_control\":{\"type\":\"ephemeral\"}}],"
        "\"tools\":[{\"name\":\"read_file\",\"description\":\"Read a file\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}],"
        "\"tool_choice\":{\"type\":\"auto\"},"
        "\"messages\":["
        "{\"role\":\"user\",\"content\":\"Inspect tripi_prompt.h\"},"
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_0001\",\"name\":\"read_file\",\"input\":{\"path\":\"csrc/tripi_prompt.h\"}}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_0001\",\"content\":\"int tripi_prompt_count_only(...);\"},{\"type\":\"text\",\"text\":\"Summarize it.\"}]}"
        "]"
        "}";

    const char *gen_body =
        "{"
        "\"model\":\"qwen35-9b\","
        "\"max_tokens\":64,"
        "\"system\":[{\"type\":\"text\",\"text\":\"You are a precise C11 systems engineer.\",\"cache_control\":{\"type\":\"ephemeral\"}}],"
        "\"tools\":[{\"name\":\"read_file\",\"description\":\"Read a file\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}],"
        "\"tool_choice\":{\"type\":\"auto\"},"
        "\"messages\":["
        "{\"role\":\"user\",\"content\":\"Inspect tripi_prompt.h\"},"
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_0001\",\"name\":\"read_file\",\"input\":{\"path\":\"csrc/tripi_prompt.h\"}}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_0001\",\"content\":\"int tripi_prompt_count_only(...);\"},{\"type\":\"text\",\"text\":\"Summarize it.\"}]}"
        "]"
        "}";

    /* 1. Count tokens FIRST: verify zero generation/submission! */
    char *req_c = build_http_post("/v1/messages/count_tokens", "anthropic-version: 2023-06-01\r\n", count_body);
    HttpTestResp rc_resp;
    send_anth_http(&ctx, req_c, &rc_resp);
    CHECK(rc_resp.status == 200, "count_tokens -> 200");
    CHECK(eng.submit_count == 0, "count_tokens MUST NOT invoke generation!");
    CHECK(eng.count_only_calls == 1, "on_count_only fired once");
    TriPiJson *jc = tripi_json_parse(rc_resp.body, rc_resp.body_len);
    CHECK(jc != NULL, "parse count_tokens JSON");
    int64_t counted_in = 0;
    CHECK(tripi_json_as_i64_exact(tripi_json_get(jc, "input_tokens"), &counted_in) && counted_in > 20,
          "exact positive input_tokens");
    tripi_json_free(jc);
    http_test_resp_free(&rc_resp);
    free(req_c);

    /* 2. Actual /v1/messages generation: verify EXACT token parity & non-double-counting! */
    char *req_g = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", gen_body);
    HttpTestResp rg_resp;
    send_anth_http(&ctx, req_g, &rg_resp);
    CHECK(rg_resp.status == 200, "/v1/messages -> 200");
    CHECK(eng.submit_count == 1, "generation invoked once");
    CHECK(eng.last_prompt_tokens == (int)counted_in, "exact prompt_tokens == count_tokens!");

    TriPiJson *jg = tripi_json_parse(rg_resp.body, rg_resp.body_len);
    CHECK(jg != NULL, "parse message response JSON");
    CHECK(strncmp(tripi_json_get_str(jg, "id", ""), "msg_", 4u) == 0, "id starts with msg_");
    CHECK(strcmp(tripi_json_get_str(jg, "type", ""), "message") == 0, "type==message");
    CHECK(strcmp(tripi_json_get_str(jg, "role", ""), "assistant") == 0, "role==assistant");
    CHECK(strcmp(tripi_json_get_str(jg, "stop_reason", ""), "end_turn") == 0, "stop_reason==end_turn");

    const TriPiJson *ju = tripi_json_get(jg, "usage");
    int64_t u_in = 0, u_cache = 0, u_out = 0;
    CHECK(tripi_json_as_i64_exact(tripi_json_get(ju, "input_tokens"), &u_in), "usage.input_tokens");
    CHECK(tripi_json_as_i64_exact(tripi_json_get(ju, "cache_read_input_tokens"), &u_cache), "usage.cache_read_input_tokens");
    CHECK(tripi_json_as_i64_exact(tripi_json_get(ju, "output_tokens"), &u_out), "usage.output_tokens");
    CHECK(u_cache == 14, "cache_read_input_tokens == 14");
    CHECK(u_in == counted_in - 14, "input_tokens == total - cached (NEVER double-counted!)");
    CHECK(u_in + u_cache == counted_in, "input + cache_read == count_tokens");
    CHECK(u_out == 11, "output_tokens == 11");

    tripi_json_free(jg);
    http_test_resp_free(&rg_resp);
    free(req_g);

    /* 3. Inline base64 PNG image counts cleanly via P1 media placeholders without generating */
    char img_cnt_body[1024];
    snprintf(img_cnt_body, sizeof(img_cnt_body),
             "{\"model\":\"qwen35-9b\",\"messages\":[{\"role\":\"user\",\"content\":["
             "{\"type\":\"text\",\"text\":\"Count this image\"},"
             "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"%s\"}}"
             "]}]}", VALID_1X1_PNG_B64);
    char *req_img_c = build_http_post("/v1/messages/count_tokens", "anthropic-version: 2023-06-01\r\n", img_cnt_body);
    HttpTestResp r_img_c;
    send_anth_http(&ctx, req_img_c, &r_img_c);
    CHECK(r_img_c.status == 200 && eng.submit_count == 1, "base64 image count_tokens 200 without gen");
    TriPiJson *jic = tripi_json_parse(r_img_c.body, r_img_c.body_len);
    CHECK(jic && tripi_json_get_i64(jic, "input_tokens", 0) > 0, "positive image placeholder token count");
    tripi_json_free(jic);
    http_test_resp_free(&r_img_c);
    free(req_img_c);

    tripi_anthropic_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

static void test_anth_stop_reasons(const TriPiTokenizer *tok) {
    printf("[P7] test_anth_stop_reasons...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);

    TriPiAnthropicBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_anth_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;

    TriPiAnthropicContext ctx;
    tripi_anthropic_ctx_init(&ctx, NULL, NULL, &be, &eng);

    const char *body =
        "{\"model\":\"qwen35-9b\",\"max_tokens\":32,\"stop_sequences\":[\"###DONE###\"],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"say hi\"}]}";

    /* 1. User stop_sequence matched -> stop_reason="stop_sequence", stop_sequence="###DONE###" */
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Part A###DONE###trailing");
    snprintf(eng.finish_reason, sizeof(eng.finish_reason), "stop");
    eng.matched_stop[0] = '\0';
    {
        char *req = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 200, "stop_sequence -> 200");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(strcmp(tripi_json_get_str(j, "stop_reason", ""), "stop_sequence") == 0, "stop_reason==stop_sequence");
        CHECK(strcmp(tripi_json_get_str(j, "stop_sequence", ""), "###DONE###") == 0, "stop_sequence matched");
        const TriPiJson *blk0 = tripi_json_at(tripi_json_get(j, "content"), 0u);
        CHECK(strcmp(tripi_json_get_str(blk0, "text", ""), "Part A") == 0, "trimmed before stop sequence");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }

    /* 2. Template default stop (<|im_end|>) -> stop_reason="end_turn", stop_sequence=null */
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Clean finish<|im_end|>");
    snprintf(eng.finish_reason, sizeof(eng.finish_reason), "stop");
    {
        char *req = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 200, "template stop -> 200");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(strcmp(tripi_json_get_str(j, "stop_reason", ""), "end_turn") == 0, "template stop -> end_turn");
        CHECK(tripi_json_get(j, "stop_sequence")->type == TRIPI_JSON_NULL, "stop_sequence null");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }

    /* 3. max_tokens reached -> stop_reason="max_tokens" */
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Truncated reply");
    snprintf(eng.finish_reason, sizeof(eng.finish_reason), "length");
    {
        char *req = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 200, "length -> 200");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        CHECK(strcmp(tripi_json_get_str(j, "stop_reason", ""), "max_tokens") == 0, "length -> max_tokens");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }

    tripi_anthropic_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

static void test_anth_streaming_multi_tool_fragmented_sse(const TriPiTokenizer *tok) {
    printf("[P7] test_anth_streaming_multi_tool_fragmented_sse...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.stream_chunk_size = 3u; /* Aggressive 3-byte chunking across tags & JSON */
    eng.cached_tokens     = 10;
    eng.completion_tokens = 27;
    snprintf(eng.scripted_output, sizeof(eng.scripted_output),
             "Inspecting \"main\"\nline 2.\n"
             "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"csrc/tripi_anthropic.c\",\"line\":42}}</tool_call>\n"
             "<tool_call>{\"name\":\"grep_code\",\"arguments\":{\"pattern\":\"toolu_\",\"max_hits\":5}}</tool_call>");

    TriPiAnthropicBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model                = mock_anth_resolve_model;
    be.exec_ops                     = &k_mock_exec_ops;
    be.exec_ops_user                = &eng;
    be.stream_tool_json_chunk_bytes = 9u; /* Forces multi-fragment input_json_delta events! */

    TriPiAnthropicContext ctx;
    tripi_anthropic_ctx_init(&ctx, NULL, NULL, &be, &eng);

    const char *body =
        "{"
        "\"model\":\"qwen35-9b\","
        "\"max_tokens\":128,"
        "\"stream\":true,"
        "\"tools\":["
        "{\"name\":\"read_file\",\"description\":\"Read file\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"line\":{\"type\":\"integer\"}}}},"
        "{\"name\":\"grep_code\",\"description\":\"Search\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"},\"max_hits\":{\"type\":\"integer\"}}}}"
        "],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Find toolu_ in tripi_anthropic.c\"}]"
        "}";

    char *req = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", body);
    HttpTestResp r;
    send_anth_http(&ctx, req, &r);
    CHECK(r.status == 200, "SSE -> 200");
    CHECK(strstr(r.headers, "text/event-stream") != NULL, "Content-Type text/event-stream");

    SseCapture cap;
    parse_sse_body(r.body, r.body_len, &cap);
    CHECKF(cap.n >= 12, "expected >=12 SSE events for text + 2 fragmented tools, got %d", cap.n);

    /* Strict ordered SSE state-machine validation */
    CHECK(strcmp(cap.frames[0].event, "message_start") == 0, "first event MUST be message_start");
    CHECK(strcmp(cap.frames[cap.n - 2].event, "message_delta") == 0, "penultimate event MUST be message_delta");
    CHECK(strcmp(cap.frames[cap.n - 1].event, "message_stop") == 0, "final event MUST be message_stop");

    TriPiJsonBuf text_acc, tool1_json, tool2_json;
    tripi_jb_init(&text_acc, 128u);
    tripi_jb_init(&tool1_json, 128u);
    tripi_jb_init(&tool2_json, 128u);
    char tool1_id[64] = {0}, tool2_id[64] = {0};
    int tool1_deltas = 0, tool2_deltas = 0;
    int expected_next_idx = 0;
    int open_idx = -1;

    for (int i = 1; i < cap.n - 2; i++) {
        const char *ev = cap.frames[i].event;
        const TriPiJson *j = cap.frames[i].json;
        CHECK(strcmp(ev, tripi_json_get_str(j, "type", "")) == 0, "SSE event matches JSON type");

        if (strcmp(ev, "content_block_start") == 0) {
            CHECK(open_idx == -1, "previous block must close before next content_block_start");
            int idx = (int)tripi_json_get_i64(j, "index", -1);
            CHECK(idx == expected_next_idx, "strictly monotonic block index");
            expected_next_idx++;
            open_idx = idx;
            const TriPiJson *cb = tripi_json_get(j, "content_block");
            const char *cbt = tripi_json_get_str(cb, "type", "");
            if (idx == 0) {
                CHECK(strcmp(cbt, "text") == 0, "block 0 is text");
            } else if (idx == 1) {
                CHECK(strcmp(cbt, "tool_use") == 0, "block 1 is tool_use");
                CHECK(strcmp(tripi_json_get_str(cb, "name", ""), "read_file") == 0, "tool 1 name");
                snprintf(tool1_id, sizeof(tool1_id), "%s", tripi_json_get_str(cb, "id", ""));
                CHECK(strncmp(tool1_id, "toolu_", 6u) == 0, "tool 1 id prefix toolu_");
                const TriPiJson *inp = tripi_json_get(cb, "input");
                CHECK(inp && inp->type == TRIPI_JSON_OBJECT && inp->v.obj.len == 0u, "start input is {}");
            } else if (idx == 2) {
                CHECK(strcmp(cbt, "tool_use") == 0, "block 2 is tool_use");
                CHECK(strcmp(tripi_json_get_str(cb, "name", ""), "grep_code") == 0, "tool 2 name");
                snprintf(tool2_id, sizeof(tool2_id), "%s", tripi_json_get_str(cb, "id", ""));
                CHECK(strncmp(tool2_id, "toolu_", 6u) == 0, "tool 2 id prefix toolu_");
                CHECK(strcmp(tool1_id, tool2_id) != 0, "distinct toolu_ IDs for multiple calls");
            }
        } else if (strcmp(ev, "content_block_delta") == 0) {
            int idx = (int)tripi_json_get_i64(j, "index", -1);
            CHECK(idx == open_idx, "delta index matches open block");
            const TriPiJson *dl = tripi_json_get(j, "delta");
            const char *dt = tripi_json_get_str(dl, "type", "");
            if (idx == 0) {
                CHECK(strcmp(dt, "text_delta") == 0, "block 0 delta is text_delta");
                const char *tx = tripi_json_get_str(dl, "text", "");
                tripi_jb_puts(&text_acc, tx);
            } else if (idx == 1) {
                CHECK(strcmp(dt, "input_json_delta") == 0, "block 1 delta is input_json_delta");
                const char *pj = tripi_json_get_str(dl, "partial_json", "");
                tripi_jb_puts(&tool1_json, pj);
                tool1_deltas++;
            } else if (idx == 2) {
                CHECK(strcmp(dt, "input_json_delta") == 0, "block 2 delta is input_json_delta");
                const char *pj = tripi_json_get_str(dl, "partial_json", "");
                tripi_jb_puts(&tool2_json, pj);
                tool2_deltas++;
            }
        } else if (strcmp(ev, "content_block_stop") == 0) {
            int idx = (int)tripi_json_get_i64(j, "index", -1);
            CHECK(idx == open_idx, "content_block_stop matches open block");
            open_idx = -1;
        } else {
            CHECKF(false, "unexpected SSE event '%s'", ev);
        }
    }

    CHECK(open_idx == -1, "all blocks closed before message_delta");
    CHECK(expected_next_idx == 3, "exactly 3 blocks (text + 2 tool_use)");
    CHECK(tool1_deltas >= 3 && tool2_deltas >= 3, "fragmented input_json_delta across multiple events");
    CHECK(strstr(text_acc.buf, "Inspecting \"main\"\nline 2.") != NULL, "escaped text preserved");

    /* Concatenated fragmented partial_json MUST parse into exact tool argument objects */
    TriPiJson *p1 = tripi_json_parse(tool1_json.buf, tool1_json.len);
    TriPiJson *p2 = tripi_json_parse(tool2_json.buf, tool2_json.len);
    CHECK(p1 && p1->type == TRIPI_JSON_OBJECT, "tool 1 fragmented JSON valid");
    CHECK(strcmp(tripi_json_get_str(p1, "path", ""), "csrc/tripi_anthropic.c") == 0, "tool 1 path");
    CHECK(tripi_json_get_i64(p1, "line", 0) == 42, "tool 1 line");
    CHECK(p2 && p2->type == TRIPI_JSON_OBJECT, "tool 2 fragmented JSON valid");
    CHECK(strcmp(tripi_json_get_str(p2, "pattern", ""), "toolu_") == 0, "tool 2 pattern");
    CHECK(tripi_json_get_i64(p2, "max_hits", 0) == 5, "tool 2 max_hits");

    /* Final message_delta stop_reason + non-double-counted usage */
    const TriPiJson *md = cap.frames[cap.n - 2].json;
    CHECK(strcmp(tripi_json_get_str(tripi_json_get(md, "delta"), "stop_reason", ""), "tool_use") == 0,
          "message_delta stop_reason == tool_use");
    const TriPiJson *mu = tripi_json_get(md, "usage");
    int64_t u_in = tripi_json_get_i64(mu, "input_tokens", -1);
    int64_t u_cr = tripi_json_get_i64(mu, "cache_read_input_tokens", -1);
    int64_t u_out = tripi_json_get_i64(mu, "output_tokens", -1);
    CHECK(u_cr == 10 && u_in + u_cr == eng.last_prompt_tokens && u_out == 27,
          "SSE message_delta usage exact & non-double-counted");

    tripi_json_free(p1);
    tripi_json_free(p2);
    tripi_jb_free(&text_acc);
    tripi_jb_free(&tool1_json);
    tripi_jb_free(&tool2_json);
    sse_capture_free(&cap);
    http_test_resp_free(&r);
    free(req);
    tripi_anthropic_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

static void test_anth_stream_error_and_cancellation(const TriPiTokenizer *tok) {
    printf("[P7] test_anth_stream_error_and_cancellation...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.stream_chunk_size      = 6u;
    eng.fail_after_first_chunk = true;
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "First chunk before boom");

    TriPiAnthropicBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_anth_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;

    TriPiAnthropicContext ctx;
    tripi_anthropic_ctx_init(&ctx, NULL, NULL, &be, &eng);

    const char *body =
        "{\"model\":\"qwen35-9b\",\"max_tokens\":64,\"stream\":true,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"stream please\"}]}";

    /* 1. Post-header mid-stream error -> single HTTP 200 header + SSE event: error */
    {
        char *req = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", body);
        HttpTestResp r;
        send_anth_http(&ctx, req, &r);
        CHECK(r.status == 200, "post-header error still has initial 200 status");
        CHECK(strstr(r.body, "HTTP/1.1") == NULL, "NEVER send second HTTP response after headers");
        SseCapture cap;
        parse_sse_body(r.body, r.body_len, &cap);
        CHECK(cap.n >= 2, "at least message_start + error");
        CHECK(strcmp(cap.frames[0].event, "message_start") == 0, "started cleanly");
        CHECK(strcmp(cap.frames[cap.n - 1].event, "error") == 0, "terminal SSE error event");
        const TriPiJson *ej = cap.frames[cap.n - 1].json;
        CHECK(strcmp(tripi_json_get_str(ej, "type", ""), "error") == 0, "error type");
        CHECK(strcmp(tripi_json_get_str(tripi_json_get(ej, "error"), "type", ""), "api_error") == 0,
              "api_error on backend failure");
        sse_capture_free(&cap);
        http_test_resp_free(&r);
        free(req);
    }

    /* 2. Client disconnect mid-stream -> backend cancel() invoked cleanly */
    {
        eng.fail_after_first_chunk = false;
        eng.hold_until_cancelled   = true;
        eng.cancel_count           = 0;

        int fds[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair");
        DispatchArg arg = { .anth_ctx = &ctx, .gem_ctx = NULL, .server_fd = fds[1], .rc = 0 };
        pthread_t thr;
        CHECK(pthread_create(&thr, NULL, dispatch_thread_fn, &arg) == 0, "pthread_create");

        char *req = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", body);
        write_all_fd(fds[0], req, strlen(req));
        free(req);

        /* Wait until initial headers + message_start arrive, then hard-close client socket */
        char buf[1024];
        ssize_t n = recv(fds[0], buf, sizeof(buf) - 1u, 0);
        CHECK(n > 0, "received initial SSE bytes before disconnect");
        buf[n] = '\0';
        CHECK(strstr(buf, "HTTP/1.1 200 OK") != NULL, "200 OK header committed");
        close(fds[0]); /* disconnect client mid-stream! */

        pthread_join(thr, NULL);
        CHECK(eng.cancel_count == 1, "disconnect triggered backend cancellation exactly once");
    }

    tripi_anthropic_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

static void test_anth_recorded_traces_claude_code_and_opencode(const TriPiTokenizer *tok) {
    printf("[P7] test_anth_recorded_traces_claude_code_and_opencode...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);

    TriPiAnthropicBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model                = mock_anth_resolve_model;
    be.exec_ops                     = &k_mock_exec_ops;
    be.exec_ops_user                = &eng;
    be.stream_tool_json_chunk_bytes = 12u;

    TriPiAnthropicContext ctx;
    tripi_anthropic_ctx_init(&ctx, NULL, NULL, &be, &eng);

    /* ---- Fixture A: Recorded Claude Code 2-turn Read -> Answer session ---- */
    const char *cc_turn1 =
        "{"
        "\"model\":\"claude-sonnet-4-20250514\","
        "\"max_tokens\":256,"
        "\"stream\":true,"
        "\"system\":[{\"type\":\"text\",\"text\":\"You are Claude Code, an interactive CLI coding agent.\",\"cache_control\":{\"type\":\"ephemeral\"}}],"
        "\"tools\":["
        "{\"name\":\"Read\",\"description\":\"Read file from disk\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"file_path\":{\"type\":\"string\"}},\"required\":[\"file_path\"]},\"cache_control\":{\"type\":\"ephemeral\"}},"
        "{\"name\":\"Bash\",\"description\":\"Run shell command\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}"
        "],"
        "\"metadata\":{\"user_id\":\"claude_code_session_01\"},"
        "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Check VERSION file\"}]}]"
        "}";

    snprintf(eng.scripted_output, sizeof(eng.scripted_output),
             "I will read VERSION first.\n"
             "<tool_call>{\"name\":\"Read\",\"arguments\":{\"file_path\":\"VERSION\"}}</tool_call>");
    eng.completion_tokens = 18;
    eng.cached_tokens     = 0;

    char *req1 = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", cc_turn1);
    HttpTestResp r1;
    send_anth_http(&ctx, req1, &r1);
    CHECK(r1.status == 200, "Claude Code turn 1 -> 200");
    SseCapture cap1;
    parse_sse_body(r1.body, r1.body_len, &cap1);
    char cc_tool_id[64] = {0};
    for (int i = 0; i < cap1.n; i++) {
        if (strcmp(cap1.frames[i].event, "content_block_start") == 0) {
            const TriPiJson *cb = tripi_json_get(cap1.frames[i].json, "content_block");
            if (strcmp(tripi_json_get_str(cb, "type", ""), "tool_use") == 0) {
                snprintf(cc_tool_id, sizeof(cc_tool_id), "%s", tripi_json_get_str(cb, "id", ""));
            }
        }
    }
    CHECK(strncmp(cc_tool_id, "toolu_", 6u) == 0, "Claude Code turn 1 emitted toolu_ id");
    sse_capture_free(&cap1);
    http_test_resp_free(&r1);
    free(req1);

    /* Turn 2: Claude Code feeds back tool_result using the exact emitted tool_use_id */
    char cc_turn2[2048];
    snprintf(cc_turn2, sizeof(cc_turn2),
             "{"
             "\"model\":\"claude-sonnet-4-20250514\","
             "\"max_tokens\":256,"
             "\"system\":[{\"type\":\"text\",\"text\":\"You are Claude Code, an interactive CLI coding agent.\",\"cache_control\":{\"type\":\"ephemeral\"}}],"
             "\"tools\":["
             "{\"name\":\"Read\",\"description\":\"Read file from disk\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"file_path\":{\"type\":\"string\"}},\"required\":[\"file_path\"]}},"
             "{\"name\":\"Bash\",\"description\":\"Run shell command\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}}"
             "],"
             "\"messages\":["
             "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Check VERSION file\"}]},"
             "{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"I will read VERSION first.\"},{\"type\":\"tool_use\",\"id\":\"%s\",\"name\":\"Read\",\"input\":{\"file_path\":\"VERSION\"}}]},"
             "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"%s\",\"content\":\"1.15.2\\n\",\"is_error\":false}]}"
             "]"
             "}", cc_tool_id, cc_tool_id);

    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "The repository VERSION is 1.15.2.");
    eng.cached_tokens     = 32;
    eng.completion_tokens = 9;

    char *req2 = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", cc_turn2);
    HttpTestResp r2;
    send_anth_http(&ctx, req2, &r2);
    CHECK(r2.status == 200, "Claude Code turn 2 -> 200");
    TriPiJson *j2 = tripi_json_parse(r2.body, r2.body_len);
    CHECK(strcmp(tripi_json_get_str(j2, "stop_reason", ""), "end_turn") == 0, "turn 2 end_turn");
    const TriPiJson *tb = tripi_json_at(tripi_json_get(j2, "content"), 0u);
    CHECK(strcmp(tripi_json_get_str(tb, "text", ""), "The repository VERSION is 1.15.2.") == 0,
          "turn 2 text matches");
    CHECK(strstr(eng.last_rendered_prompt, "1.15.2") != NULL, "tool_result content rendered into prompt");
    tripi_json_free(j2);
    http_test_resp_free(&r2);
    free(req2);

    /* ---- Fixture B: Recorded OpenCode Anthropic provider with forced tool + disable_parallel_tool_use ---- */
    const char *oc_req =
        "{"
        "\"model\":\"qwen35-9b\","
        "\"max_tokens\":128,"
        "\"temperature\":0.0,"
        "\"tools\":["
        "{\"name\":\"apply_patch\",\"description\":\"Patch code\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"diff\":{\"type\":\"string\"}},\"required\":[\"diff\"]}},"
        "{\"name\":\"read_file\",\"description\":\"Read\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}"
        "],"
        "\"tool_choice\":{\"type\":\"tool\",\"name\":\"apply_patch\",\"disable_parallel_tool_use\":true},"
        "\"messages\":["
        "{\"role\":\"user\",\"content\":\"Fix typo\"},"
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_prev\",\"name\":\"read_file\",\"input\":{\"path\":\"a.c\"}}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_prev\",\"is_error\":true,\"content\":[{\"type\":\"text\",\"text\":\"ENOENT\"}]}]}"
        "]"
        "}";

    /* Model attempts a disallowed tool + two calls; forced tool_choice + max_tool_calls=1 must filter! */
    snprintf(eng.scripted_output, sizeof(eng.scripted_output),
             "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.c\"}}</tool_call>\n"
             "<tool_call>{\"name\":\"apply_patch\",\"arguments\":{\"diff\":\"+fix\"}}</tool_call>\n"
             "<tool_call>{\"name\":\"apply_patch\",\"arguments\":{\"diff\":\"+second\"}}</tool_call>");
    eng.cached_tokens     = 0;
    eng.completion_tokens = 15;

    char *req_oc = build_http_post("/v1/messages", "anthropic-version: 2023-06-01\r\n", oc_req);
    HttpTestResp r_oc;
    send_anth_http(&ctx, req_oc, &r_oc);
    CHECK(r_oc.status == 200, "OpenCode forced tool -> 200");
    CHECK(eng.last_had_forced_tool && strcmp(eng.last_forced_tool, "apply_patch") == 0,
          "forced tool propagated to P1");
    CHECK(strstr(eng.last_rendered_prompt, "[Error] ENOENT") != NULL,
          "is_error tool_result preserved");
    TriPiJson *joc = tripi_json_parse(r_oc.body, r_oc.body_len);
    const TriPiJson *oc_content = tripi_json_get(joc, "content");
    CHECK(oc_content && oc_content->type == TRIPI_JSON_ARRAY && oc_content->v.arr.len == 1u,
          "disable_parallel_tool_use + forced tool kept exactly 1 matching call");
    const TriPiJson *tc0 = tripi_json_at(oc_content, 0u);
    CHECK(strcmp(tripi_json_get_str(tc0, "type", ""), "tool_use") == 0, "tool_use block");
    CHECK(strcmp(tripi_json_get_str(tc0, "name", ""), "apply_patch") == 0, "forced apply_patch kept");
    CHECK(strcmp(tripi_json_get_str(tripi_json_get(tc0, "input"), "diff", ""), "+fix") == 0, "parsed input object");
    CHECK(strcmp(tripi_json_get_str(joc, "stop_reason", ""), "tool_use") == 0, "stop_reason == tool_use");
    tripi_json_free(joc);
    http_test_resp_free(&r_oc);
    free(req_oc);

    tripi_anthropic_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

/* ============================================================================
 * P8 Tests: Gemini v1beta REST Adapter
 * ============================================================================ */

static void test_gem_path_query_and_credential_security(const TriPiTokenizer *tok) {
    printf("[P8] test_gem_path_query_and_credential_security...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);

    TriPiAuth auth;
    const char *KEY_A = "AIzaTriPiAlphaSecretKey987654321";
    const char *KEY_B = "AIzaTriPiBetaSecretKey123456789";
    build_scoped_auth(&auth, KEY_A, KEY_B);

    TriPiGeminiBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_gem_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;
    be.auth          = &auth;
    be.on_count_only = mock_gem_on_count_only;

    TriPiGeminiContext ctx;
    tripi_gemini_ctx_init(&ctx, NULL, NULL, &be, &eng);

    /* 1. URL redaction & structured-log sanitization NEVER leak secrets */
    {
        char redacted[256];
        tripi_gemini_redact_url(
            "/v1beta/models/gemma-4-e2b:streamGenerateContent?alt=sse&key=AIzaSuperSecret99&token=tok42",
            redacted, sizeof(redacted));
        CHECK(strstr(redacted, "AIzaSuperSecret99") == NULL, "key redacted");
        CHECK(strstr(redacted, "tok42") == NULL, "token redacted");
        CHECK(strstr(redacted, "key=[REDACTED]") != NULL, "key=[REDACTED] marker");
        CHECK(strstr(redacted, "alt=sse") != NULL, "non-secret alt=sse preserved");

        char log_route[128];
        tripi_gemini_sanitize_log_route(
            "/v1beta/models/gemma-4-e2b:generateContent?key=AIzaSuperSecret99",
            log_route, sizeof(log_route));
        CHECK(strstr(log_route, "AIzaSuperSecret99") == NULL && strchr(log_route, '?') == NULL,
              "log route strips query string completely");
    }

    /* 2. Path parsing checks (including model tag with colon and traversal rejection) */
    {
        TriPiGeminiRoute rt;
        TriPiGeminiError ge;
        CHECK(tripi_gemini_parse_path("/v1beta/models/gemma-4-e2b:generateContent", &rt, &ge) == 0 &&
              rt.action == TRIPI_GEMINI_ACTION_GENERATE && strcmp(rt.model, "gemma-4-e2b") == 0,
              "parse generateContent");
        CHECK(tripi_gemini_parse_path("/v1beta/models/qwen3:8b:streamGenerateContent", &rt, &ge) == 0 &&
              rt.action == TRIPI_GEMINI_ACTION_STREAM_GENERATE && strcmp(rt.model, "qwen3:8b") == 0,
              "parse model with tag colon");
        CHECK(tripi_gemini_parse_path("/v1beta/models/gemma-4-e2b:countTokens", &rt, &ge) == 0 &&
              rt.action == TRIPI_GEMINI_ACTION_COUNT_TOKENS, "parse countTokens");
        CHECK(tripi_gemini_parse_path("/v1beta/models/gemma-4-e2b:embedContent", &rt, &ge) != 0 &&
              ge.http_status == 404 && ge.status == TRIPI_GEMINI_STATUS_NOT_FOUND, "unknown action -> 404");
        CHECK(tripi_gemini_parse_path("/v1beta/models/..bad:generateContent", &rt, &ge) != 0 &&
              ge.http_status == 400 && ge.status == TRIPI_GEMINI_STATUS_INVALID_ARGUMENT, "traversal -> 400");
    }

    const char *ok_body =
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"ping\"}]}]}";

    /* 3. API keys in URL query strings STRICTLY REJECTED pre-dispatch without echoing secret! */
    const char *leak_targets[] = {
        "/v1beta/models/gemma-4-e2b:generateContent?key=AIzaLEAKEDSECRETVALUE",
        "/v1beta/models/gemma-4-e2b:streamGenerateContent?alt=sse&key=AIzaLEAKEDSECRETVALUE",
        "/v1beta/models/gemma-4-e2b:countTokens?api_key=AIzaLEAKEDSECRETVALUE",
        "/v1beta/models/gemma-4-e2b:generateContent?access_token=AIzaLEAKEDSECRETVALUE",
    };
    for (size_t i = 0; i < sizeof(leak_targets) / sizeof(leak_targets[0]); i++) {
        char hdr[256];
        snprintf(hdr, sizeof(hdr), "x-goog-api-key: %s\r\n", KEY_A);
        char *req = build_http_post(leak_targets[i], hdr, ok_body);
        HttpTestResp r;
        send_gem_http(&ctx, req, &r);
        CHECKF(r.status == 400, "URL key leak target[%zu] -> 400", i);
        CHECK(strstr(r.body, "AIzaLEAKEDSECRETVALUE") == NULL, "secret NEVER echoed in response!");
        TriPiJson *j = tripi_json_parse(r.body, r.body_len);
        const TriPiJson *je = tripi_json_get(j, "error");
        CHECK(je && tripi_json_get_i64(je, "code", 0) == 400 &&
              strcmp(tripi_json_get_str(je, "status", ""), "INVALID_ARGUMENT") == 0,
              "Gemini 400 INVALID_ARGUMENT shape");
        tripi_json_free(j);
        http_test_resp_free(&r);
        free(req);
    }
    CHECK(eng.submit_count == 0, "URL key leak rejected before execution");

    /* 4. Credential normalization (x-goog-api-key vs Bearer) and conflict detection */
    {
        /* Missing creds -> 401 UNAUTHENTICATED */
        char *req0 = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", "", ok_body);
        HttpTestResp r0;
        send_gem_http(&ctx, req0, &r0);
        CHECK(r0.status == 401, "missing creds -> 401");
        TriPiJson *j0 = tripi_json_parse(r0.body, r0.body_len);
        CHECK(strcmp(tripi_json_get_str(tripi_json_get(j0, "error"), "status", ""), "UNAUTHENTICATED") == 0,
              "401 -> UNAUTHENTICATED");
        tripi_json_free(j0);
        http_test_resp_free(&r0);
        free(req0);

        /* Conflicting x-goog-api-key + Authorization: Bearer -> 400 INVALID_ARGUMENT */
        char chdr[320];
        snprintf(chdr, sizeof(chdr), "x-goog-api-key: %s\r\nAuthorization: Bearer %s\r\n", KEY_A, KEY_B);
        char *reqc = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", chdr, ok_body);
        HttpTestResp rc;
        send_gem_http(&ctx, reqc, &rc);
        CHECK(rc.status == 400, "conflicting x-goog-api-key + Bearer -> 400");
        TriPiJson *jc = tripi_json_parse(rc.body, rc.body_len);
        CHECK(strcmp(tripi_json_get_str(tripi_json_get(jc, "error"), "status", ""), "INVALID_ARGUMENT") == 0,
              "conflict -> INVALID_ARGUMENT");
        tripi_json_free(jc);
        http_test_resp_free(&rc);
        free(reqc);

        /* Duplicate x-goog-api-key -> 400 INVALID_ARGUMENT */
        char dhdr[320];
        snprintf(dhdr, sizeof(dhdr), "x-goog-api-key: %s\r\nx-goog-api-key: %s\r\n", KEY_A, KEY_A);
        char *reqd = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", dhdr, ok_body);
        HttpTestResp rd;
        send_gem_http(&ctx, reqd, &rd);
        CHECK(rd.status == 400, "duplicate x-goog-api-key -> 400");
        http_test_resp_free(&rd);
        free(reqd);

        /* Valid x-goog-api-key -> 200 (tenant-alpha) */
        char h1[256], h2[256], h3[320];
        snprintf(h1, sizeof(h1), "x-goog-api-key: %s\r\n", KEY_A);
        snprintf(h2, sizeof(h2), "Authorization: Bearer %s\r\n", KEY_B);
        snprintf(h3, sizeof(h3), "x-goog-api-key: %s\r\nAuthorization: Bearer %s\r\n", KEY_A, KEY_A);
        char *req1 = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", h1, ok_body);
        char *req2 = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", h2, ok_body);
        char *req3 = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", h3, ok_body);
        HttpTestResp r1, r2, r3;
        send_gem_http(&ctx, req1, &r1);
        CHECK(r1.status == 200 && strcmp(eng.last_tenant, "tenant-alpha") == 0, "x-goog-api-key auth");
        send_gem_http(&ctx, req2, &r2);
        CHECK(r2.status == 200 && strcmp(eng.last_tenant, "tenant-beta") == 0, "Bearer auth");
        send_gem_http(&ctx, req3, &r3);
        CHECK(r3.status == 200 && strcmp(eng.last_tenant, "tenant-alpha") == 0, "matching dual creds auth");
        http_test_resp_free(&r1);
        http_test_resp_free(&r2);
        http_test_resp_free(&r3);
        free(req1); free(req2); free(req3);
    }

    tripi_gemini_ctx_destroy(&ctx);
    tripi_auth_destroy(&auth);
    mock_engine_destroy(&eng);
}

static void test_gem_pre_dispatch_rejections(void) {
    printf("[P8] test_gem_pre_dispatch_rejections...\n");
    TriPiGeminiRequest greq;
    TriPiGeminiError gerr;

    const char *bad_cases[] = {
        /* non-default safetySettings blocking rule */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"safetySettings\":[{\"category\":\"HARM_CATEGORY_DANGEROUS_CONTENT\",\"threshold\":\"BLOCK_MEDIUM_AND_ABOVE\"}]}",
        /* fileData remote URI */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"fileData\":{\"mimeType\":\"image/png\",\"fileUri\":\"gs://bucket/img.png\"}}]}]}",
        /* cachedContent handle */
        "{\"cachedContent\":\"cachedContents/123\",\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}",
        /* audio inlineData */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mp3\",\"data\":\"SUQzBAAA\"}}]}]}",
        /* video inlineData */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"inlineData\":{\"mimeType\":\"video/mp4\",\"data\":\"AAAAIGZ0eXA=\"}}]}]}",
        /* hosted googleSearch tool */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"news\"}]}],\"tools\":[{\"googleSearch\":{}}]}",
        /* hosted codeExecution tool */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"run\"}]}],\"tools\":[{\"codeExecution\":{}}]}",
        /* responseSchema without application/json */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"responseSchema\":{\"type\":\"OBJECT\"}}}",
        /* candidateCount > 1 */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"candidateCount\":2}}",
        /* audio responseModality */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"responseModalities\":[\"AUDIO\"]}}",
        /* invalid role */
        "{\"contents\":[{\"role\":\"system\",\"parts\":[{\"text\":\"hi\"}]}]}",
        /* invalid maxOutputTokens */
        "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}],\"generationConfig\":{\"maxOutputTokens\":0}}",
    };

    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        int rc = tripi_gemini_translate_request("gemma-4-e2b", TRIPI_GEMINI_ACTION_GENERATE,
                                                bad_cases[i], strlen(bad_cases[i]),
                                                NULL, &greq, &gerr);
        CHECKF(rc != 0 && gerr.http_status == 400 &&
               gerr.status == TRIPI_GEMINI_STATUS_INVALID_ARGUMENT,
               "gemini bad_cases[%zu] must fail 400 INVALID_ARGUMENT (got rc=%d status=%d msg=%s)",
               i, rc, gerr.http_status, gerr.message);
    }

    /* BLOCK_NONE safetySettings + valid PNG inlineData must succeed */
    char ok_img[1024];
    snprintf(ok_img, sizeof(ok_img),
             "{\"safetySettings\":[{\"category\":\"HARM_CATEGORY_HATE_SPEECH\",\"threshold\":\"BLOCK_NONE\"}],"
             "\"contents\":[{\"role\":\"user\",\"parts\":["
             "{\"text\":\"What color?\"},"
             "{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"%s\"}}"
             "]}]}", VALID_1X1_PNG_B64);
    CHECKF(tripi_gemini_translate_request("gemma-4-e2b", TRIPI_GEMINI_ACTION_GENERATE,
                                          ok_img, strlen(ok_img), NULL, &greq, &gerr) == 0,
           "BLOCK_NONE + inline PNG should pass: %s", gerr.message);
    CHECK(greq.has_images, "has_images set");
    tripi_gemini_request_free(&greq);
}

static void test_gem_count_tokens_exact_parity(const TriPiTokenizer *tok) {
    printf("[P8] test_gem_count_tokens_exact_parity...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.cached_tokens     = 20;
    eng.completion_tokens = 14;
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "{\"city\":\"Tokyo\",\"ok\":true}");

    TriPiGeminiBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_gem_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;
    be.on_count_only = mock_gem_on_count_only;

    TriPiGeminiContext ctx;
    tripi_gemini_ctx_init(&ctx, NULL, NULL, &be, &eng);

    const char *inner_payload =
        "\"systemInstruction\":{\"parts\":[{\"text\":\"Return strict JSON only.\"}]},"
        "\"tools\":[{\"functionDeclarations\":[{\"name\":\"lookup_city\",\"description\":\"Find city\","
        "\"parameters\":{\"type\":\"OBJECT\",\"properties\":{\"name\":{\"type\":\"STRING\"}},\"required\":[\"name\"]}}]}],"
        "\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"AUTO\"}},"
        "\"generationConfig\":{\"maxOutputTokens\":128,\"temperature\":0.2,\"topP\":0.85,\"topK\":16,\"seed\":1337,"
        "\"stopSequences\":[\"END\"],\"responseMimeType\":\"application/json\","
        "\"responseSchema\":{\"type\":\"OBJECT\",\"properties\":{\"city\":{\"type\":\"STRING\"},\"ok\":{\"type\":\"BOOLEAN\"}},\"required\":[\"city\",\"ok\"]}},"
        "\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"Describe Tokyo\"}]}]";

    char direct_body[2048];
    char wrapped_body[2048];
    snprintf(direct_body, sizeof(direct_body), "{%s}", inner_payload);
    snprintf(wrapped_body, sizeof(wrapped_body),
             "{\"generateContentRequest\":{\"model\":\"models/gemma-4-e2b\",%s}}", inner_payload);

    /* 1. Direct :countTokens */
    char *req_c1 = build_http_post("/v1beta/models/gemma-4-e2b:countTokens", "", direct_body);
    HttpTestResp r_c1;
    send_gem_http(&ctx, req_c1, &r_c1);
    CHECK(r_c1.status == 200, "direct :countTokens -> 200");
    CHECK(eng.submit_count == 0, "countTokens MUST NOT invoke generation");
    TriPiJson *jc1 = tripi_json_parse(r_c1.body, r_c1.body_len);
    int64_t tok_c1 = 0;
    CHECK(tripi_json_as_i64_exact(tripi_json_get(jc1, "totalTokens"), &tok_c1) && tok_c1 > 20,
          "direct totalTokens positive");
    tripi_json_free(jc1);
    http_test_resp_free(&r_c1);
    free(req_c1);

    /* 2. Wrapped generateContentRequest :countTokens */
    char *req_c2 = build_http_post("/v1beta/models/gemma-4-e2b:countTokens", "", wrapped_body);
    HttpTestResp r_c2;
    send_gem_http(&ctx, req_c2, &r_c2);
    CHECK(r_c2.status == 200, "wrapped :countTokens -> 200");
    CHECK(eng.submit_count == 0 && eng.count_only_calls == 2, "still zero generation");
    TriPiJson *jc2 = tripi_json_parse(r_c2.body, r_c2.body_len);
    int64_t tok_c2 = 0;
    CHECK(tripi_json_as_i64_exact(tripi_json_get(jc2, "totalTokens"), &tok_c2) && tok_c2 == tok_c1,
          "wrapped == direct totalTokens");
    tripi_json_free(jc2);
    http_test_resp_free(&r_c2);
    free(req_c2);

    /* 3. Actual :generateContent -> exact promptTokenCount == totalTokens, non-double-counted totalTokenCount! */
    char *req_g = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", "", direct_body);
    HttpTestResp r_g;
    send_gem_http(&ctx, req_g, &r_g);
    CHECK(r_g.status == 200, ":generateContent -> 200");
    CHECK(eng.submit_count == 1, "generation invoked once");
    CHECK(eng.last_seed == 1337ULL && eng.last_top_k == 16 && fabsf(eng.last_temperature - 0.2f) < 1e-4f,
          "generationConfig sampling + seed propagated");

    TriPiJson *jg = tripi_json_parse(r_g.body, r_g.body_len);
    const TriPiJson *um = tripi_json_get(jg, "usageMetadata");
    int64_t pt = tripi_json_get_i64(um, "promptTokenCount", -1);
    int64_t ct = tripi_json_get_i64(um, "cachedContentTokenCount", -1);
    int64_t ot = tripi_json_get_i64(um, "candidatesTokenCount", -1);
    int64_t tt = tripi_json_get_i64(um, "totalTokenCount", -1);
    CHECK(pt == tok_c1, "promptTokenCount == :countTokens totalTokens");
    CHECK(ct == 20 && ot == 14, "cached & candidates token counts exact");
    CHECK(tt == pt + ot, "totalTokenCount == prompt + candidates (NEVER double-counting cached!)");

    const TriPiJson *cand0 = tripi_json_at(tripi_json_get(jg, "candidates"), 0u);
    CHECK(strcmp(tripi_json_get_str(cand0, "finishReason", ""), "STOP") == 0, "valid schema -> STOP");
    tripi_json_free(jg);
    http_test_resp_free(&r_g);
    free(req_g);

    /* 4. Inline base64 PNG image counts cleanly via :countTokens without generating */
    char img_cnt_body[1024];
    snprintf(img_cnt_body, sizeof(img_cnt_body),
             "{\"contents\":[{\"role\":\"user\",\"parts\":["
             "{\"text\":\"Count this inline image\"},"
             "{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"%s\"}}"
             "]}]}", VALID_1X1_PNG_B64);
    char *req_img_c = build_http_post("/v1beta/models/gemma-4-e2b:countTokens", "", img_cnt_body);
    HttpTestResp r_img_c;
    send_gem_http(&ctx, req_img_c, &r_img_c);
    CHECK(r_img_c.status == 200 && eng.submit_count == 1, "Gemini inline image :countTokens 200 without gen");
    TriPiJson *jic = tripi_json_parse(r_img_c.body, r_img_c.body_len);
    CHECK(jic && tripi_json_get_i64(jic, "totalTokens", 0) > 0, "positive Gemini image placeholder token count");
    tripi_json_free(jic);
    http_test_resp_free(&r_img_c);
    free(req_img_c);

    tripi_gemini_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

static void test_gem_multi_tool_roundtrip_and_streaming(const TriPiTokenizer *tok) {
    printf("[P8] test_gem_multi_tool_roundtrip_and_streaming...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.stream_chunk_size = 4u; /* Aggressive 4-byte fragmentation */
    eng.cached_tokens     = 12;
    eng.completion_tokens = 22;

    TriPiGeminiBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_gem_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;

    TriPiGeminiContext ctx;
    tripi_gemini_ctx_init(&ctx, NULL, NULL, &be, &eng);

    /* Turn 1 (Streaming SSE ?alt=sse): text + TWO functionCalls in one turn */
    snprintf(eng.scripted_output, sizeof(eng.scripted_output),
             "Checking weather & \"time\"...\n"
             "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Berlin\",\"unit\":\"C\"}}</tool_call>\n"
             "<tool_call>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"CET\"}}</tool_call>");

    const char *turn1 =
        "{"
        "\"systemInstruction\":{\"parts\":[{\"text\":\"Use tools when asked.\"}]},"
        "\"tools\":[{\"functionDeclarations\":["
        "{\"name\":\"get_weather\",\"description\":\"Weather\",\"parameters\":{\"type\":\"OBJECT\",\"properties\":{\"city\":{\"type\":\"STRING\"},\"unit\":{\"type\":\"STRING\"}},\"required\":[\"city\"]}},"
        "{\"name\":\"get_time\",\"description\":\"Time\",\"parameters\":{\"type\":\"OBJECT\",\"properties\":{\"tz\":{\"type\":\"STRING\"}},\"required\":[\"tz\"]}}"
        "]}],"
        "\"toolConfig\":{\"functionCallingConfig\":{\"mode\":\"ANY\"}},"
        "\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"Weather and time in Berlin?\"}]}]"
        "}";

    char *req1 = build_http_post("/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse", "", turn1);
    HttpTestResp r1;
    send_gem_http(&ctx, req1, &r1);
    CHECK(r1.status == 200, "Gemini SSE -> 200");
    CHECK(strstr(r1.headers, "text/event-stream") != NULL, "SSE content type");

    SseCapture cap;
    parse_sse_body(r1.body, r1.body_len, &cap);
    CHECKF(cap.n >= 4, "expected >=4 Gemini SSE chunks, got %d", cap.n);

    TriPiJsonBuf text_acc;
    tripi_jb_init(&text_acc, 128u);
    int fc_seen = 0;
    bool got_finish = false;
    for (int i = 0; i < cap.n; i++) {
        const TriPiJson *j = cap.frames[i].json;
        const TriPiJson *c0 = tripi_json_at(tripi_json_get(j, "candidates"), 0u);
        CHECK(c0 != NULL, "candidate[0] present");
        const TriPiJson *parts = tripi_json_get(tripi_json_get(c0, "content"), "parts");
        for (size_t k = 0; k < tripi_json_len(parts); k++) {
            const TriPiJson *p = tripi_json_at(parts, k);
            const TriPiJson *jt = tripi_json_get(p, "text");
            const TriPiJson *jf = tripi_json_get(p, "functionCall");
            if (jt && jt->type == TRIPI_JSON_STRING) tripi_jb_raw(&text_acc, jt->v.str.s, jt->v.str.len);
            if (jf && jf->type == TRIPI_JSON_OBJECT) {
                fc_seen++;
                if (fc_seen == 1) {
                    CHECK(strcmp(tripi_json_get_str(jf, "name", ""), "get_weather") == 0, "fc 1 name");
                    CHECK(strcmp(tripi_json_get_str(tripi_json_get(jf, "args"), "city", ""), "Berlin") == 0, "fc 1 args");
                } else if (fc_seen == 2) {
                    CHECK(strcmp(tripi_json_get_str(jf, "name", ""), "get_time") == 0, "fc 2 name");
                    CHECK(strcmp(tripi_json_get_str(tripi_json_get(jf, "args"), "tz", ""), "CET") == 0, "fc 2 args");
                }
            }
        }
        const TriPiJson *fr = tripi_json_get(c0, "finishReason");
        if (fr && fr->type == TRIPI_JSON_STRING) {
            CHECK(i == cap.n - 1, "finishReason appears on final SSE chunk");
            CHECK(strcmp(fr->v.str.s, "STOP") == 0, "final finishReason == STOP");
            const TriPiJson *um = tripi_json_get(j, "usageMetadata");
            int64_t pt = tripi_json_get_i64(um, "promptTokenCount", -1);
            int64_t ct = tripi_json_get_i64(um, "cachedContentTokenCount", -1);
            int64_t ot = tripi_json_get_i64(um, "candidatesTokenCount", -1);
            int64_t tt = tripi_json_get_i64(um, "totalTokenCount", -1);
            CHECK(pt == eng.last_prompt_tokens && ct == 12 && ot == 22 && tt == pt + ot,
                  "SSE final usageMetadata exact & non-double-counted");
            got_finish = true;
        }
    }
    CHECK(fc_seen == 2 && got_finish, "2 functionCalls + final finishReason chunk");
    CHECK(strstr(text_acc.buf, "Checking weather & \"time\"...") != NULL, "escaped text preserved");
    tripi_jb_free(&text_acc);
    sse_capture_free(&cap);
    http_test_resp_free(&r1);
    free(req1);

    /* Turn 2 (Non-streaming): functionCall + functionResponse continuation */
    const char *turn2 =
        "{"
        "\"systemInstruction\":{\"parts\":[{\"text\":\"Use tools when asked.\"}]},"
        "\"tools\":[{\"functionDeclarations\":["
        "{\"name\":\"get_weather\",\"parameters\":{\"type\":\"OBJECT\",\"properties\":{\"city\":{\"type\":\"STRING\"}}}},"
        "{\"name\":\"get_time\",\"parameters\":{\"type\":\"OBJECT\",\"properties\":{\"tz\":{\"type\":\"STRING\"}}}}"
        "]}],"
        "\"contents\":["
        "{\"role\":\"user\",\"parts\":[{\"text\":\"Weather and time in Berlin?\"}]},"
        "{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"get_weather\",\"args\":{\"city\":\"Berlin\",\"unit\":\"C\"}}},{\"functionCall\":{\"name\":\"get_time\",\"args\":{\"tz\":\"CET\"}}}]},"
        "{\"role\":\"user\",\"parts\":[{\"functionResponse\":{\"name\":\"get_weather\",\"response\":{\"temp_c\":18}}},{\"functionResponse\":{\"name\":\"get_time\",\"response\":{\"time\":\"14:30\"}}}]}"
        "]"
        "}";

    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Berlin is 18C at 14:30 CET.");
    eng.finish_reason[0] = '\0';
    char *req2 = build_http_post("/v1beta/models/gemini-2.5-flash:generateContent", "", turn2);
    HttpTestResp r2;
    send_gem_http(&ctx, req2, &r2);
    CHECK(r2.status == 200, "Gemini turn 2 -> 200");
    CHECK(strstr(eng.last_rendered_prompt, "\"temp_c\":18") != NULL &&
          strstr(eng.last_rendered_prompt, "\"time\":\"14:30\"") != NULL,
          "both functionResponse payloads rendered cleanly");
    TriPiJson *j2 = tripi_json_parse(r2.body, r2.body_len);
    const TriPiJson *p0 = tripi_json_at(tripi_json_get(tripi_json_get(
        tripi_json_at(tripi_json_get(j2, "candidates"), 0u), "content"), "parts"), 0u);
    CHECK(strcmp(tripi_json_get_str(p0, "text", ""), "Berlin is 18C at 14:30 CET.") == 0,
          "turn 2 final answer exact");
    tripi_json_free(j2);
    http_test_resp_free(&r2);
    free(req2);

    /* Verify MAX_TOKENS & SAFETY finishReasons */
    snprintf(eng.finish_reason, sizeof(eng.finish_reason), "length");
    char *req_len = build_http_post("/v1beta/models/gemini-2.5-flash:generateContent", "", turn2);
    HttpTestResp r_len;
    send_gem_http(&ctx, req_len, &r_len);
    TriPiJson *jl = tripi_json_parse(r_len.body, r_len.body_len);
    CHECK(strcmp(tripi_json_get_str(tripi_json_at(tripi_json_get(jl, "candidates"), 0u),
                                    "finishReason", ""), "MAX_TOKENS") == 0,
          "length -> MAX_TOKENS");
    tripi_json_free(jl);
    http_test_resp_free(&r_len);
    free(req_len);

    snprintf(eng.finish_reason, sizeof(eng.finish_reason), "content_filter");
    char *req_sf = build_http_post("/v1beta/models/gemini-2.5-flash:generateContent", "", turn2);
    HttpTestResp r_sf;
    send_gem_http(&ctx, req_sf, &r_sf);
    TriPiJson *js = tripi_json_parse(r_sf.body, r_sf.body_len);
    CHECK(strcmp(tripi_json_get_str(tripi_json_at(tripi_json_get(js, "candidates"), 0u),
                                    "finishReason", ""), "SAFETY") == 0,
          "content_filter -> SAFETY");
    tripi_json_free(js);
    http_test_resp_free(&r_sf);
    free(req_sf);

    tripi_gemini_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

static void test_gem_stream_error_and_cancellation(const TriPiTokenizer *tok) {
    printf("[P8] test_gem_stream_error_and_cancellation...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.stream_chunk_size      = 5u;
    eng.fail_after_first_chunk = true;
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Hello before mid-stream error");

    TriPiGeminiBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_gem_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;

    TriPiGeminiContext ctx;
    tripi_gemini_ctx_init(&ctx, NULL, NULL, &be, &eng);

    const char *body = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"go\"}]}]}";

    /* 1. Mid-stream error after headers */
    {
        char *req = build_http_post("/v1beta/models/gemma-4-e2b:streamGenerateContent?alt=sse", "", body);
        HttpTestResp r;
        send_gem_http(&ctx, req, &r);
        CHECK(r.status == 200, "initial 200 OK committed");
        CHECK(strstr(r.body, "HTTP/1.1") == NULL, "no second HTTP response after headers");
        SseCapture cap;
        parse_sse_body(r.body, r.body_len, &cap);
        CHECK(cap.n >= 1, "at least error frame");
        const TriPiJson *last = cap.frames[cap.n - 1].json;
        const TriPiJson *je = tripi_json_get(last, "error");
        CHECK(je && tripi_json_get_i64(je, "code", 0) == 500 &&
              strcmp(tripi_json_get_str(je, "status", ""), "INTERNAL") == 0,
              "post-header Gemini SSE error frame");
        sse_capture_free(&cap);
        http_test_resp_free(&r);
        free(req);
    }

    /* 2. Client disconnect mid-stream -> backend cancel */
    {
        eng.fail_after_first_chunk = false;
        eng.hold_until_cancelled   = true;
        eng.cancel_count           = 0;

        int fds[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair");
        DispatchArg arg = { .anth_ctx = NULL, .gem_ctx = &ctx, .server_fd = fds[1], .rc = 0 };
        pthread_t thr;
        CHECK(pthread_create(&thr, NULL, dispatch_thread_fn, &arg) == 0, "pthread_create");

        char *req = build_http_post("/v1beta/models/gemma-4-e2b:streamGenerateContent?alt=sse", "", body);
        write_all_fd(fds[0], req, strlen(req));
        free(req);

        char buf[1024];
        ssize_t n = recv(fds[0], buf, sizeof(buf) - 1u, 0);
        CHECK(n > 0, "initial Gemini SSE bytes received");
        close(fds[0]); /* disconnect mid-stream */

        pthread_join(thr, NULL);
        CHECK(eng.cancel_count == 1, "Gemini disconnect triggered backend cancel once");
    }

    tripi_gemini_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

/* ============================================================================
 * Shared TriPiHttpRouter Registration & 8-Thread TSan Concurrency Stress
 * ============================================================================ */

static int router_anth_hdr_hook(const TriPiHttpReq *req, TriPiAnthropicHeaders *out_hdrs, void *user) {
    (void)user;
    TriPiAnthropicError err;
    return tripi_anthropic_headers_from_http_req(req, TRIPI_ANTHROPIC_VERSION_PINNED, NULL, out_hdrs, &err);
}

static void test_shared_router_registration(const TriPiTokenizer *tok) {
    printf("[P7+P8] test_shared_router_registration...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Routed OK");

    TriPiAnthropicBackend abe;
    memset(&abe, 0, sizeof(abe));
    abe.resolve_model = mock_anth_resolve_model;
    abe.exec_ops      = &k_mock_exec_ops;
    abe.exec_ops_user = &eng;
    abe.header_hook   = router_anth_hdr_hook;

    TriPiGeminiBackend gbe;
    memset(&gbe, 0, sizeof(gbe));
    gbe.resolve_model = mock_gem_resolve_model;
    gbe.exec_ops      = &k_mock_exec_ops;
    gbe.exec_ops_user = &eng;

    TriPiHttpTransport tp = { .shutdown_flag = NULL, .stop_efd = -1, .max_body_bytes = 1024u * 1024u, .api_key = NULL };
    TriPiAnthropicContext actx;
    TriPiGeminiContext    gctx;
    tripi_anthropic_ctx_init(&actx, &tp, NULL, &abe, &eng);
    tripi_gemini_ctx_init(&gctx, &tp, NULL, &gbe, &eng);

    TriPiHttpRouter router;
    tripi_http_router_init(&router, &tp);
    CHECK(tripi_anthropic_register_routes(&router, &actx) == 0, "register Anthropic routes");
    CHECK(tripi_gemini_register_routes(&router, &gctx) == 0, "register Gemini routes");
    /* Duplicate registration must fail cleanly */
    CHECK(tripi_anthropic_register_routes(&router, &actx) != 0, "duplicate Anthropic rejected");
    CHECK(tripi_gemini_register_routes(&router, &gctx) != 0, "duplicate Gemini rejected");

    /* Dispatch both Anthropic and Gemini through the SAME TriPiHttpRouter over socketpairs */
    {
        int fds[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair");
        const char *ab = "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        char *req = build_http_post("/v1/messages", "", ab);
        write_all_fd(fds[0], req, strlen(req));
        free(req);
        CHECK(tripi_http_dispatch_fd(&router, fds[1]) == 0, "router dispatch /v1/messages");
        close(fds[1]);
        HttpTestResp r;
        read_all_http_resp(fds[0], &r);
        close(fds[0]);
        CHECK(r.status == 200 && strstr(r.body, "Routed OK") != NULL, "router Anthropic 200");
        http_test_resp_free(&r);
    }
    {
        int fds[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair");
        const char *gb = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}";
        char *req = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", "", gb);
        write_all_fd(fds[0], req, strlen(req));
        free(req);
        CHECK(tripi_http_dispatch_fd(&router, fds[1]) == 0, "router dispatch gemini");
        close(fds[1]);
        HttpTestResp r;
        read_all_http_resp(fds[0], &r);
        close(fds[0]);
        CHECK(r.status == 200 && strstr(r.body, "Routed OK") != NULL, "router Gemini 200");
        http_test_resp_free(&r);
    }

    tripi_anthropic_ctx_destroy(&actx);
    tripi_gemini_ctx_destroy(&gctx);
    mock_engine_destroy(&eng);
}

typedef struct {
    int                    tid;
    TriPiAnthropicContext *actx;
    TriPiGeminiContext    *gctx;
    const char            *key_a;
    const char            *key_b;
} StressArg;

static void *stress_worker_fn(void *v) {
    StressArg *sa = (StressArg *)v;
    const char *key = (sa->tid % 2 == 0) ? sa->key_a : sa->key_b;

    for (int iter = 0; iter < 8; iter++) {
        if (sa->tid < 4) {
            bool stream = (iter % 2 == 1);
            char hdr[256];
            snprintf(hdr, sizeof(hdr), "anthropic-version: 2023-06-01\r\nx-api-key: %s\r\n", key);
            if (iter % 3 == 0) {
                const char *cb = "{\"model\":\"qwen35-9b\",\"messages\":[{\"role\":\"user\",\"content\":\"count me\"}]}";
                char *req = build_http_post("/v1/messages/count_tokens", hdr, cb);
                HttpTestResp r;
                send_anth_http(sa->actx, req, &r);
                CHECK(r.status == 200, "stress anth count_tokens 200");
                http_test_resp_free(&r);
                free(req);
            } else {
                char gb[256];
                snprintf(gb, sizeof(gb),
                         "{\"model\":\"qwen35-9b\",\"max_tokens\":32,\"stream\":%s,"
                         "\"messages\":[{\"role\":\"user\",\"content\":\"stress %d %d\"}]}",
                         stream ? "true" : "false", sa->tid, iter);
                char *req = build_http_post("/v1/messages", hdr, gb);
                HttpTestResp r;
                send_anth_http(sa->actx, req, &r);
                CHECK(r.status == 200, "stress anth messages 200");
                http_test_resp_free(&r);
                free(req);
            }
        } else {
            char hdr[256];
            snprintf(hdr, sizeof(hdr), "x-goog-api-key: %s\r\n", key);
            char body[256];
            snprintf(body, sizeof(body),
                     "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"gem stress %d %d\"}]}]}",
                     sa->tid, iter);
            const char *target = (iter % 3 == 0) ? "/v1beta/models/gemma-4-e2b:countTokens"
                               : (iter % 2 == 1) ? "/v1beta/models/gemma-4-e2b:streamGenerateContent?alt=sse"
                                                 : "/v1beta/models/gemma-4-e2b:generateContent";
            char *req = build_http_post(target, hdr, body);
            HttpTestResp r;
            send_gem_http(sa->gctx, req, &r);
            CHECK(r.status == 200, "stress gemini 200");
            http_test_resp_free(&r);
            free(req);
        }
    }
    return NULL;
}

static void test_concurrent_tsan_stress(const TriPiTokenizer *tok) {
    printf("[P7+P8] test_concurrent_tsan_stress (8 threads x 8 iterations)...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.stream_chunk_size = 7u;
    snprintf(eng.scripted_output, sizeof(eng.scripted_output),
             "Concurrent ok. <tool_call>{\"name\":\"ping\",\"arguments\":{\"n\":1}}</tool_call>");

    TriPiAuth auth;
    const char *KEY_A = "tripi-stress-key-alpha-11223344";
    const char *KEY_B = "tripi-stress-key-beta-55667788";
    build_scoped_auth(&auth, KEY_A, KEY_B);

    TriPiPromptPrefixCache pcache;
    tripi_prompt_prefix_cache_init(&pcache);

    TriPiAnthropicBackend abe;
    memset(&abe, 0, sizeof(abe));
    abe.resolve_model = mock_anth_resolve_model;
    abe.exec_ops      = &k_mock_exec_ops;
    abe.exec_ops_user = &eng;
    abe.auth          = &auth;
    abe.prefix_cache  = &pcache;

    TriPiGeminiBackend gbe;
    memset(&gbe, 0, sizeof(gbe));
    gbe.resolve_model = mock_gem_resolve_model;
    gbe.exec_ops      = &k_mock_exec_ops;
    gbe.exec_ops_user = &eng;
    gbe.auth          = &auth;
    gbe.prefix_cache  = &pcache;

    TriPiAnthropicContext actx;
    TriPiGeminiContext    gctx;
    tripi_anthropic_ctx_init(&actx, NULL, NULL, &abe, &eng);
    tripi_gemini_ctx_init(&gctx, NULL, NULL, &gbe, &eng);

    pthread_t thrs[8];
    StressArg args[8];
    for (int i = 0; i < 8; i++) {
        args[i].tid   = i;
        args[i].actx  = &actx;
        args[i].gctx  = &gctx;
        args[i].key_a = KEY_A;
        args[i].key_b = KEY_B;
        CHECK(pthread_create(&thrs[i], NULL, stress_worker_fn, &args[i]) == 0, "create stress thread");
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(thrs[i], NULL);
    }

    tripi_anthropic_ctx_destroy(&actx);
    tripi_gemini_ctx_destroy(&gctx);
    tripi_prompt_prefix_cache_destroy(&pcache);
    tripi_auth_destroy(&auth);
    mock_engine_destroy(&eng);
}

/* ============================================================================
 * Regression Suites: Multimodal tool_result, H2 Quotas, and Default max_new Sync
 * ============================================================================ */

static void test_anth_tool_result_multimodal_image(const TriPiTokenizer *tok) {
    printf("[P7] test_anth_tool_result_multimodal_image...\n");

    /* 1. Translation preserves base64 PNG image as multimodal content array on role:"tool" */
    char req_ok[2048];
    snprintf(req_ok, sizeof(req_ok),
             "{"
             "\"model\":\"qwen35-9b\",\"max_tokens\":64,"
             "\"tools\":[{\"name\":\"capture_screen\",\"description\":\"Screenshot\",\"input_schema\":{\"type\":\"object\"}}],"
             "\"messages\":["
             "{\"role\":\"user\",\"content\":\"Capture screenshot\"},"
             "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_img1\",\"name\":\"capture_screen\",\"input\":{}}]},"
             "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_img1\",\"content\":["
             "{\"type\":\"text\",\"text\":\"Captured 1x1 pixel:\"},"
             "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"%s\"}}"
             "]}]}"
             "]}", VALID_1X1_PNG_B64);

    TriPiAnthropicRequest areq;
    TriPiAnthropicError aerr;
    CHECKF(tripi_anthropic_translate_request(req_ok, strlen(req_ok), false, NULL, &areq, &aerr) == 0,
           "multimodal tool_result translate failed: %s", aerr.message);
    CHECK(areq.has_images, "has_images true for tool_result image");

    const TriPiJson *jmsgs = areq.prompt_req.jmsgs;
    CHECK(jmsgs && jmsgs->type == TRIPI_JSON_ARRAY && jmsgs->v.arr.len == 3u, "3 canonical messages");
    const TriPiJson *tool_msg = tripi_json_at(jmsgs, 2u);
    CHECK(strcmp(tripi_json_get_str(tool_msg, "role", ""), "tool") == 0, "msg[2] role == tool");
    const TriPiJson *tcontent = tripi_json_get(tool_msg, "content");
    CHECK(tcontent && tcontent->type == TRIPI_JSON_ARRAY && tcontent->v.arr.len == 2u,
          "tool_result with image produces multimodal content array (NOT flattened [image] string)");
    const TriPiJson *p0 = tripi_json_at(tcontent, 0u);
    const TriPiJson *p1 = tripi_json_at(tcontent, 1u);
    CHECK(strcmp(tripi_json_get_str(p0, "type", ""), "text") == 0 &&
          strcmp(tripi_json_get_str(p0, "text", ""), "Captured 1x1 pixel:") == 0,
          "part[0] text preserved");
    CHECK(strcmp(tripi_json_get_str(p1, "type", ""), "image_url") == 0, "part[1] is image_url");
    const char *url1 = tripi_json_get_str(tripi_json_get(p1, "image_url"), "url", "");
    CHECK(strncmp(url1, "data:image/png;base64,", 22u) == 0 &&
          strstr(url1, VALID_1X1_PNG_B64) != NULL,
          "part[1] carries full data:image/png;base64 URI");
    tripi_anthropic_request_free(&areq);

    /* 2. is_error:true with image FIRST still preserves [Error] prefix + real image_url part */
    char req_err_img_first[2048];
    snprintf(req_err_img_first, sizeof(req_err_img_first),
             "{"
             "\"model\":\"qwen35-9b\",\"max_tokens\":64,"
             "\"messages\":["
             "{\"role\":\"user\",\"content\":\"Capture\"},"
             "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_img2\",\"name\":\"capture\",\"input\":{}}]},"
             "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_img2\",\"is_error\":true,\"content\":["
             "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"%s\"}},"
             "{\"type\":\"text\",\"text\":\"UI render crash\"}"
             "]}]}"
             "]}", VALID_1X1_PNG_B64);

    CHECKF(tripi_anthropic_translate_request(req_err_img_first, strlen(req_err_img_first),
                                             false, NULL, &areq, &aerr) == 0,
           "is_error multimodal tool_result translate failed: %s", aerr.message);
    CHECK(areq.has_images, "has_images true for error tool_result image");
    const TriPiJson *econtent = tripi_json_get(tripi_json_at(areq.prompt_req.jmsgs, 2u), "content");
    CHECK(econtent && econtent->type == TRIPI_JSON_ARRAY && econtent->v.arr.len == 3u,
          "is_error with image-first emits [Error] text + image_url + text");
    CHECK(strcmp(tripi_json_get_str(tripi_json_at(econtent, 0u), "text", ""), "[Error] ") == 0,
          "leading [Error] text block preserved");
    CHECK(strcmp(tripi_json_get_str(tripi_json_at(econtent, 1u), "type", ""), "image_url") == 0,
          "image_url preserved at index 1");
    CHECK(strcmp(tripi_json_get_str(tripi_json_at(econtent, 2u), "text", ""), "UI render crash") == 0,
          "subsequent text preserved at index 2");
    tripi_anthropic_request_free(&areq);

    /* 3. End-to-end socketpair /v1/messages/count_tokens verifies P1 media pipeline sees the image! */
    MockEngine eng;
    mock_engine_init(&eng, tok);
    TriPiAnthropicBackend be;
    memset(&be, 0, sizeof(be));
    be.resolve_model = mock_anth_resolve_model;
    be.exec_ops      = &k_mock_exec_ops;
    be.exec_ops_user = &eng;
    be.on_count_only = mock_anth_on_count_only;

    TriPiAnthropicContext ctx;
    tripi_anthropic_ctx_init(&ctx, NULL, NULL, &be, &eng);

    char *http_img = build_http_post("/v1/messages/count_tokens", "anthropic-version: 2023-06-01\r\n", req_ok);
    HttpTestResp r_img;
    send_anth_http(&ctx, http_img, &r_img);
    CHECK(r_img.status == 200 && eng.submit_count == 0, "multimodal tool_result count_tokens 200");
    CHECK(eng.last_count_has_media && eng.last_count_media_placeholders == 1,
          "P1 count_only detected real media placeholder inside tool_result");
    TriPiJson *j_img = tripi_json_parse(r_img.body, r_img.body_len);
    int64_t img_toks = tripi_json_get_i64(j_img, "input_tokens", 0);
    tripi_json_free(j_img);
    http_test_resp_free(&r_img);
    free(http_img);

    /* Compare against plain text "[image]" tool_result -> must NOT set has_media */
    const char *req_txt =
        "{"
        "\"model\":\"qwen35-9b\","
        "\"tools\":[{\"name\":\"capture_screen\",\"description\":\"Screenshot\",\"input_schema\":{\"type\":\"object\"}}],"
        "\"messages\":["
        "{\"role\":\"user\",\"content\":\"Capture screenshot\"},"
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_img1\",\"name\":\"capture_screen\",\"input\":{}}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_img1\",\"content\":["
        "{\"type\":\"text\",\"text\":\"Captured 1x1 pixel:\"},"
        "{\"type\":\"text\",\"text\":\"[image]\"}"
        "]}]}"
        "]}";
    char *http_txt = build_http_post("/v1/messages/count_tokens", "anthropic-version: 2023-06-01\r\n", req_txt);
    HttpTestResp r_txt;
    send_anth_http(&ctx, http_txt, &r_txt);
    CHECK(r_txt.status == 200 && !eng.last_count_has_media && eng.last_count_media_placeholders == 0,
          "plain text [image] has zero media placeholders");
    TriPiJson *j_txt = tripi_json_parse(r_txt.body, r_txt.body_len);
    int64_t txt_toks = tripi_json_get_i64(j_txt, "input_tokens", 0);
    CHECK(img_toks != txt_toks, "multimodal tool_result token count reflects real media placeholder");
    tripi_json_free(j_txt);
    http_test_resp_free(&r_txt);
    free(http_txt);

    tripi_anthropic_ctx_destroy(&ctx);
    mock_engine_destroy(&eng);
}

static void test_h2_quotas_anthropic_and_gemini(const TriPiTokenizer *tok) {
    printf("[P7+P8] test_h2_quotas_anthropic_and_gemini...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Quota ok.");

    const char *KEY_TPM  = "sk-tripi-quota-tpm-key-0001";
    const char *KEY_CONC = "sk-tripi-quota-conc-key-0002";
    const char *KEY_RPM  = "sk-tripi-quota-rpm-key-0003";
    char h_tpm[TRIPI_SHA256_HEX], h_conc[TRIPI_SHA256_HEX], h_rpm[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(KEY_TPM,  strlen(KEY_TPM),  h_tpm);
    tripi_sha256_bytes_hex(KEY_CONC, strlen(KEY_CONC), h_conc);
    tripi_sha256_bytes_hex(KEY_RPM,  strlen(KEY_RPM),  h_rpm);

    char cfg[1536];
    snprintf(cfg, sizeof(cfg),
             "{\"version\":1,\"keys\":["
             "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-tpm\",\"key_id\":\"k-tpm\","
             "\"scopes\":[\"inference\"],\"rpm\":20,\"max_concurrent\":2,\"tpm\":300},"
             "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-conc\",\"key_id\":\"k-conc\","
             "\"scopes\":[\"inference\"],\"rpm\":20,\"max_concurrent\":1,\"tpm\":10000},"
             "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-rpm\",\"key_id\":\"k-rpm\","
             "\"scopes\":[\"inference\"],\"rpm\":1,\"max_concurrent\":2,\"tpm\":10000}"
             "]}", h_tpm, h_conc, h_rpm);

    TriPiAuth auth;
    char aerr[256] = {0};
    CHECKF(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), aerr, sizeof(aerr)) == 0,
           "init quota auth: %s", aerr);

    TriPiAnthropicBackend abe;
    memset(&abe, 0, sizeof(abe));
    abe.resolve_model = mock_anth_resolve_model;
    abe.exec_ops      = &k_mock_exec_ops;
    abe.exec_ops_user = &eng;
    abe.auth          = &auth;
    abe.on_count_only = mock_anth_on_count_only;

    TriPiGeminiBackend gbe;
    memset(&gbe, 0, sizeof(gbe));
    gbe.resolve_model = mock_gem_resolve_model;
    gbe.exec_ops      = &k_mock_exec_ops;
    gbe.exec_ops_user = &eng;
    gbe.auth          = &auth;
    gbe.on_count_only = mock_gem_on_count_only;

    TriPiAnthropicContext actx;
    TriPiGeminiContext    gctx;
    tripi_anthropic_ctx_init(&actx, NULL, NULL, &abe, &eng);
    tripi_gemini_ctx_init(&gctx, NULL, NULL, &gbe, &eng);

    char ahdr_tpm[256], ghdr_tpm[256];
    snprintf(ahdr_tpm, sizeof(ahdr_tpm), "anthropic-version: 2023-06-01\r\nx-api-key: %s\r\n", KEY_TPM);
    snprintf(ghdr_tpm, sizeof(ghdr_tpm), "x-goog-api-key: %s\r\n", KEY_TPM);

    /* 1. count_tokens / :countTokens enforce H2 RPM & concurrency quotas while consuming 0 TPM */
    {
        const char *ab = "{\"model\":\"qwen35-9b\",\"messages\":[{\"role\":\"user\",\"content\":\"count only\"}]}";
        const char *gb = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"count only\"}]}]}";
        char *ra = build_http_post("/v1/messages/count_tokens", ahdr_tpm, ab);
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:countTokens", ghdr_tpm, gb);
        HttpTestResp r1, r2;
        send_anth_http(&actx, ra, &r1);
        send_gem_http(&gctx, rg, &r2);
        CHECK(r1.status == 200 && r2.status == 200, "count endpoints succeed");
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-tpm", &snap) == 0, "snapshot tenant-tpm");
        CHECK(snap.in_flight == 0u && snap.requests_in_window == 2u && snap.tokens_in_window == 0u,
              "count_tokens & :countTokens enforce RPM/concurrency with 0 TPM");
        http_test_resp_free(&r1); http_test_resp_free(&r2);
        free(ra); free(rg);
    }

    /* 2. Anthropic /v1/messages acquires, reconciles actual tokens (refunding unused max_tokens), and releases */
    uint64_t expected_toks = 0u;
    {
        eng.completion_tokens = 10;
        const char *ab = "{\"model\":\"qwen35-9b\",\"max_tokens\":150,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        char *ra = build_http_post("/v1/messages", ahdr_tpm, ab);
        HttpTestResp r;
        send_anth_http(&actx, ra, &r);
        CHECK(r.status == 200, "Anthropic within TPM -> 200");
        expected_toks += (uint64_t)eng.last_prompt_tokens + 10ULL;
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-tpm", &snap) == 0, "snapshot");
        CHECK(snap.in_flight == 0u && snap.requests_in_window == 3u &&
              snap.total_reconciles == 1u && snap.tokens_in_window == expected_toks,
              "Anthropic reconciled exact actual tokens & released lease");
        http_test_resp_free(&r);
        free(ra);
    }

    /* 3. Gemini :generateContent shares the SAME tenant quota bucket & reconciles accurately */
    {
        eng.completion_tokens = 8;
        const char *gb =
            "{\"generationConfig\":{\"maxOutputTokens\":120},"
            "\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}";
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", ghdr_tpm, gb);
        HttpTestResp r;
        send_gem_http(&gctx, rg, &r);
        CHECK(r.status == 200, "Gemini within shared TPM -> 200");
        expected_toks += (uint64_t)eng.last_prompt_tokens + 8ULL;
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-tpm", &snap) == 0, "snapshot");
        CHECK(snap.in_flight == 0u && snap.requests_in_window == 4u &&
              snap.total_reconciles == 2u && snap.tokens_in_window == expected_toks,
              "Gemini reconciled onto shared tenant bucket & released lease");
        http_test_resp_free(&r);
        free(rg);
    }

    /* 4. TPM 429 on BOTH Anthropic (rate_limit_error) and Gemini (RESOURCE_EXHAUSTED) + Retry-After */
    {
        int submits_before = eng.submit_count;
        const char *ab = "{\"model\":\"qwen35-9b\",\"max_tokens\":500,\"messages\":[{\"role\":\"user\",\"content\":\"big\"}]}";
        char *ra = build_http_post("/v1/messages", ahdr_tpm, ab);
        HttpTestResp r1;
        send_anth_http(&actx, ra, &r1);
        CHECK(r1.status == 429, "Anthropic TPM exceeded -> 429");
        CHECK(strstr(r1.headers, "Retry-After:") != NULL, "Anthropic 429 includes Retry-After");
        TriPiJson *j1 = tripi_json_parse(r1.body, r1.body_len);
        CHECK(j1 && strcmp(tripi_json_get_str(tripi_json_get(j1, "error"), "type", ""), "rate_limit_error") == 0,
              "Anthropic 429 -> rate_limit_error");
        tripi_json_free(j1);
        http_test_resp_free(&r1);
        free(ra);

        const char *gb =
            "{\"generationConfig\":{\"maxOutputTokens\":500},"
            "\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"big\"}]}]}";
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", ghdr_tpm, gb);
        HttpTestResp r2;
        send_gem_http(&gctx, rg, &r2);
        CHECK(r2.status == 429, "Gemini TPM exceeded -> 429");
        CHECK(strstr(r2.headers, "Retry-After:") != NULL, "Gemini 429 includes Retry-After");
        TriPiJson *j2 = tripi_json_parse(r2.body, r2.body_len);
        const TriPiJson *je2 = tripi_json_get(j2, "error");
        CHECK(je2 && tripi_json_get_i64(je2, "code", 0) == 429 &&
              strcmp(tripi_json_get_str(je2, "status", ""), "RESOURCE_EXHAUSTED") == 0,
              "Gemini 429 -> RESOURCE_EXHAUSTED");
        tripi_json_free(j2);
        http_test_resp_free(&r2);
        free(rg);

        CHECK(eng.submit_count == submits_before, "429 denied BEFORE execution submit");
        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-tpm", &snap) == 0, "snapshot");
        CHECK(snap.in_flight == 0u && snap.denied_tpm == 2u, "denied_tpm == 2 and zero leaked slots");
    }

    /* 5. Submit failure refunds full reserved tokens via (0,0) reconcile and releases slot */
    {
        TriPiAuthQuotaSnapshot before, after;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-tpm", &before) == 0, "before snapshot");

        eng.fail_next_submit = true;
        const char *ab = "{\"model\":\"qwen35-9b\",\"max_tokens\":40,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        char *ra = build_http_post("/v1/messages", ahdr_tpm, ab);
        HttpTestResp r1;
        send_anth_http(&actx, ra, &r1);
        CHECK(r1.status == 503, "Anthropic submit failure -> 503");
        http_test_resp_free(&r1);
        free(ra);

        eng.fail_next_submit = true;
        const char *gb =
            "{\"generationConfig\":{\"maxOutputTokens\":40},"
            "\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}";
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", ghdr_tpm, gb);
        HttpTestResp r2;
        send_gem_http(&gctx, rg, &r2);
        CHECK(r2.status == 503, "Gemini submit failure -> 503");
        http_test_resp_free(&r2);
        free(rg);

        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-tpm", &after) == 0, "after snapshot");
        CHECK(after.in_flight == 0u && after.tokens_in_window == before.tokens_in_window,
              "submit failure refunded reserved tokens cleanly and released in_flight");
    }

    /* 6. Concurrency saturation (max_concurrent=1) across Anthropic + Gemini, plus cancel release */
    {
        eng.hold_until_cancelled = true;
        eng.cancel_count         = 0;

        char ahdr_c[256], ghdr_c[256];
        snprintf(ahdr_c, sizeof(ahdr_c), "anthropic-version: 2023-06-01\r\nx-api-key: %s\r\n", KEY_CONC);
        snprintf(ghdr_c, sizeof(ghdr_c), "x-goog-api-key: %s\r\n", KEY_CONC);

        int fds[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair conc");
        DispatchArg darg = { .anth_ctx = &actx, .gem_ctx = NULL, .server_fd = fds[1], .rc = 0 };
        pthread_t thr;
        CHECK(pthread_create(&thr, NULL, dispatch_thread_fn, &darg) == 0, "pthread_create conc");

        const char *sbody =
            "{\"model\":\"qwen35-9b\",\"max_tokens\":64,\"stream\":true,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hold slot\"}]}";
        char *sreq = build_http_post("/v1/messages", ahdr_c, sbody);
        write_all_fd(fds[0], sreq, strlen(sreq));
        free(sreq);

        /* Wait until thread 1 holds the concurrency lease */
        TriPiAuthQuotaSnapshot snap;
        bool held = false;
        for (int tries = 0; tries < 200; tries++) {
            if (tripi_auth_tenant_quota_snapshot(&auth, "tenant-conc", &snap) == 0 && snap.in_flight == 1u) {
                held = true;
                break;
            }
            usleep(5000);
        }
        CHECK(held, "streaming Anthropic request acquired in_flight==1");

        /* Concurrent Gemini AND Anthropic requests on same tenant MUST get 429 + Retry-After */
        const char *gb = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"blocked\"}]}]}";
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", ghdr_c, gb);
        HttpTestResp r_gem_429;
        send_gem_http(&gctx, rg, &r_gem_429);
        CHECK(r_gem_429.status == 429 && strstr(r_gem_429.headers, "Retry-After:") != NULL,
              "concurrent Gemini denied 429 while Anthropic holds slot");
        http_test_resp_free(&r_gem_429);
        free(rg);

        const char *ab2 = "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"blocked\"}]}";
        char *ra2 = build_http_post("/v1/messages", ahdr_c, ab2);
        HttpTestResp r_anth_429;
        send_anth_http(&actx, ra2, &r_anth_429);
        CHECK(r_anth_429.status == 429 && strstr(r_anth_429.headers, "Retry-After:") != NULL,
              "concurrent Anthropic denied 429 while slot held");
        http_test_resp_free(&r_anth_429);
        free(ra2);

        /* Disconnect streaming client -> cancels execution and releases quota lease! */
        close(fds[0]);
        pthread_join(thr, NULL);
        eng.hold_until_cancelled = false;

        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-conc", &snap) == 0, "post-cancel snapshot");
        CHECK(snap.in_flight == 0u && snap.denied_concurrent == 2u,
              "disconnect released concurrency slot cleanly");

        /* Follow-up request now succeeds with 200 */
        char *rg_ok = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", ghdr_c, gb);
        HttpTestResp r_ok;
        send_gem_http(&gctx, rg_ok, &r_ok);
        CHECK(r_ok.status == 200, "follow-up request succeeds after cancel released slot");
        http_test_resp_free(&r_ok);
        free(rg_ok);
    }

    /* 7. RPM saturation (rpm=1) shared across Anthropic and Gemini */
    {
        char ahdr_r[256], ghdr_r[256];
        snprintf(ahdr_r, sizeof(ahdr_r), "anthropic-version: 2023-06-01\r\nx-api-key: %s\r\n", KEY_RPM);
        snprintf(ghdr_r, sizeof(ghdr_r), "x-goog-api-key: %s\r\n", KEY_RPM);

        const char *ab = "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"first\"}]}";
        char *ra = build_http_post("/v1/messages", ahdr_r, ab);
        HttpTestResp r1;
        send_anth_http(&actx, ra, &r1);
        CHECK(r1.status == 200, "first RPM request -> 200");
        http_test_resp_free(&r1);
        free(ra);

        const char *gb = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"second\"}]}]}";
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", ghdr_r, gb);
        HttpTestResp r2;
        send_gem_http(&gctx, rg, &r2);
        CHECK(r2.status == 429 && strstr(r2.headers, "Retry-After:") != NULL,
              "second RPM request across adapters -> 429 + Retry-After");
        http_test_resp_free(&r2);
        free(rg);

        TriPiAuthQuotaSnapshot snap;
        CHECK(tripi_auth_tenant_quota_snapshot(&auth, "tenant-rpm", &snap) == 0, "rpm snapshot");
        CHECK(snap.in_flight == 0u && snap.denied_rpm == 1u, "denied_rpm == 1");

        /* S3: count_tokens & :countTokens also hit 429 when RPM is saturated */
        const char *acb = "{\"model\":\"qwen35-9b\",\"messages\":[{\"role\":\"user\",\"content\":\"cnt\"}]}";
        char *rac = build_http_post("/v1/messages/count_tokens", ahdr_r, acb);
        HttpTestResp r3;
        send_anth_http(&actx, rac, &r3);
        CHECK(r3.status == 429 && strstr(r3.headers, "Retry-After:") != NULL &&
              strstr(r3.body, "\"rate_limit_error\"") != NULL,
              "count_tokens RPM saturated -> 429 Anthropic rate_limit_error");
        http_test_resp_free(&r3);
        free(rac);

        char *rgc = build_http_post("/v1beta/models/gemma-4-e2b:countTokens", ghdr_r, gb);
        HttpTestResp r4;
        send_gem_http(&gctx, rgc, &r4);
        CHECK(r4.status == 429 && strstr(r4.headers, "Retry-After:") != NULL &&
              strstr(r4.body, "\"RESOURCE_EXHAUSTED\"") != NULL,
              ":countTokens RPM saturated -> 429 Gemini RESOURCE_EXHAUSTED");
        http_test_resp_free(&r4);
        free(rgc);
    }

    tripi_anthropic_ctx_destroy(&actx);
    tripi_gemini_ctx_destroy(&gctx);
    tripi_auth_destroy(&auth);
    mock_engine_destroy(&eng);
}

static void test_s2_s5_live_headers_and_unified_tenant(const TriPiTokenizer *tok) {
    printf("[P7+P8] test_s2_s5_live_headers_and_unified_tenant...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);

    /* S2: headers_from_http_req reads actual parsed TriPiHttpReq fields when overrides are NULL */
    {
        TriPiHttpReq req;
        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/v1/messages");
        req.has_anthropic_version_hdr = true;
        snprintf(req.anthropic_version_hdr, sizeof(req.anthropic_version_hdr), "2023-06-01");
        req.has_anthropic_beta_hdr = true;
        snprintf(req.anthropic_beta_hdr, sizeof(req.anthropic_beta_hdr), "unknown-beta-1");
        TriPiAnthropicHeaders ah;
        TriPiAnthropicError ae;
        CHECK(tripi_anthropic_headers_from_http_req(&req, NULL, NULL, &ah, &ae) == 0,
              "S2 anthropic headers_from_http_req reads req fields");
        CHECK(ah.has_version && strcmp(ah.version, "2023-06-01") == 0 &&
              ah.has_beta && strcmp(ah.beta, "unknown-beta-1") == 0,
              "S2 anthropic version & beta propagated");
        CHECK(tripi_anthropic_validate_headers(&ah, &ae) != 0 && ae.http_status == 400,
              "S2 unsupported beta from TriPiHttpReq rejected 400");

        memset(&req, 0, sizeof(req));
        snprintf(req.method, sizeof(req.method), "POST");
        snprintf(req.path, sizeof(req.path), "/v1beta/models/gemma-4-e2b:generateContent");
        req.has_goog_api_key_hdr = true;
        snprintf(req.goog_api_key_hdr, sizeof(req.goog_api_key_hdr), "legacy-unified-key");
        TriPiGeminiHeaders gh;
        TriPiGeminiError ge;
        CHECK(tripi_gemini_headers_from_http_req(&req, NULL, &gh, &ge) == 0 &&
              gh.has_goog_api_key && gh.auth_ext.cred_status == TRIPI_AUTH_CRED_OK,
              "S2 gemini headers_from_http_req reads x-goog-api-key from TriPiHttpReq");
    }

    /* S5: LEGACY_KEY + X-Tenant-Id resolves identically across tripi_auth_resolve_tenant, Anthropic, Gemini */
    {
        TriPiAuth auth;
        char aerr[256] = {0};
        CHECKF(tripi_auth_init_legacy_key(&auth, "legacy-unified-key", aerr, sizeof(aerr)) == 0,
               "init legacy key: %s", aerr);

        TriPiHttpReq r_oai;
        memset(&r_oai, 0, sizeof(r_oai));
        snprintf(r_oai.method, sizeof(r_oai.method), "POST");
        snprintf(r_oai.path, sizeof(r_oai.path), "/v1/chat/completions");
        r_oai.has_auth_hdr = true;
        snprintf(r_oai.auth, sizeof(r_oai.auth), "Bearer legacy-unified-key");
        r_oai.has_tenant_hdr = true;
        snprintf(r_oai.tenant_hdr, sizeof(r_oai.tenant_hdr), "team-alpha");
        TriPiAuthPrincipal po;
        TriPiHttpAuthzDecision dec;
        CHECK(tripi_auth_authorize_http(&auth, &r_oai, NULL, &po, &dec) == 0, "legacy auth ok");
        char expected_ten[64] = {0};
        int tst = 200;
        CHECK(tripi_auth_resolve_tenant(&auth, &po, &r_oai, NULL, 0u,
                                        expected_ten, sizeof(expected_ten), &tst, aerr, sizeof(aerr)) == 0,
              "resolve expected legacy tenant");
        CHECKF(strncmp(expected_ten, "auth_", 5u) == 0 && strlen(expected_ten) > 22u,
               "expected legacy tenant includes key+tenant hash: %s", expected_ten);

        TriPiAnthropicBackend abe;
        memset(&abe, 0, sizeof(abe));
        abe.resolve_model = mock_anth_resolve_model;
        abe.exec_ops      = &k_mock_exec_ops;
        abe.exec_ops_user = &eng;
        abe.auth          = &auth;

        TriPiGeminiBackend gbe;
        memset(&gbe, 0, sizeof(gbe));
        gbe.resolve_model = mock_gem_resolve_model;
        gbe.exec_ops      = &k_mock_exec_ops;
        gbe.exec_ops_user = &eng;
        gbe.auth          = &auth;

        TriPiAnthropicContext actx;
        TriPiGeminiContext    gctx;
        tripi_anthropic_ctx_init(&actx, NULL, NULL, &abe, &eng);
        tripi_gemini_ctx_init(&gctx, NULL, NULL, &gbe, &eng);

        const char *ab = "{\"model\":\"qwen35-9b\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        char *ra = build_http_post("/v1/messages",
                                   "anthropic-version: 2023-06-01\r\nx-api-key: legacy-unified-key\r\nX-Tenant-Id: team-alpha\r\n",
                                   ab);
        HttpTestResp r1;
        eng.last_tenant[0] = '\0';
        send_anth_http(&actx, ra, &r1);
        CHECKF(r1.status == 200 && strcmp(eng.last_tenant, expected_ten) == 0,
               "S5 Anthropic LEGACY_KEY+X-Tenant-Id matches OpenAI ('%s' vs '%s')",
               eng.last_tenant, expected_ten);
        http_test_resp_free(&r1);
        free(ra);

        const char *gb = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}";
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:generateContent",
                                   "x-goog-api-key: legacy-unified-key\r\nX-Tenant-Id: team-alpha\r\n",
                                   gb);
        HttpTestResp r2;
        eng.last_tenant[0] = '\0';
        send_gem_http(&gctx, rg, &r2);
        CHECKF(r2.status == 200 && strcmp(eng.last_tenant, expected_ten) == 0,
               "S5 Gemini LEGACY_KEY+X-Tenant-Id matches OpenAI ('%s' vs '%s')",
               eng.last_tenant, expected_ten);
        http_test_resp_free(&r2);
        free(rg);

        tripi_anthropic_ctx_destroy(&actx);
        tripi_gemini_ctx_destroy(&gctx);
        tripi_auth_destroy(&auth);
    }

    mock_engine_destroy(&eng);
}

static void test_default_max_new_sync(const TriPiTokenizer *tok) {
    printf("[P7+P8] test_default_max_new_sync...\n");
    MockEngine eng;
    mock_engine_init(&eng, tok);
    eng.model_family    = TRIPI_FAMILY_PIXELLM;
    eng.tmax            = 80;
    eng.default_max_new = 256;
    eng.completion_tokens = 6;
    snprintf(eng.scripted_output, sizeof(eng.scripted_output), "Clamped ok");

    /* Also wire a tight TPM=80 quota so we prove clamped_max_new prevents over-reservation! */
    const char *KEY_CLAMP = "sk-tripi-clamp-test-key-0001";
    char hex_c[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(KEY_CLAMP, strlen(KEY_CLAMP), hex_c);
    char cfg[512];
    snprintf(cfg, sizeof(cfg),
             "{\"version\":1,\"keys\":["
             "{\"key_sha256\":\"%s\",\"tenant_id\":\"tenant-clamp\",\"key_id\":\"k-clamp\","
             "\"scopes\":[\"inference\"],\"rpm\":20,\"max_concurrent\":2,\"tpm\":200}"
             "]}", hex_c);
    TriPiAuth auth;
    char aerr[256] = {0};
    CHECKF(tripi_auth_init_from_json(&auth, cfg, strlen(cfg), aerr, sizeof(aerr)) == 0,
           "init clamp auth: %s", aerr);

    TriPiAnthropicBackend abe;
    memset(&abe, 0, sizeof(abe));
    abe.resolve_model = mock_anth_resolve_model;
    abe.exec_ops      = &k_mock_exec_ops;
    abe.exec_ops_user = &eng;
    abe.auth          = &auth;

    TriPiGeminiBackend gbe;
    memset(&gbe, 0, sizeof(gbe));
    gbe.resolve_model = mock_gem_resolve_model;
    gbe.exec_ops      = &k_mock_exec_ops;
    gbe.exec_ops_user = &eng;
    gbe.auth          = &auth;

    TriPiAnthropicContext actx;
    TriPiGeminiContext    gctx;
    tripi_anthropic_ctx_init(&actx, NULL, NULL, &abe, &eng);
    tripi_gemini_ctx_init(&gctx, NULL, NULL, &gbe, &eng);

    char ahdr[256], ghdr[256];
    snprintf(ahdr, sizeof(ahdr), "anthropic-version: 2023-06-01\r\nx-api-key: %s\r\n", KEY_CLAMP);
    snprintf(ghdr, sizeof(ghdr), "x-goog-api-key: %s\r\n", KEY_CLAMP);

    /* 1. Gemini WITHOUT maxOutputTokens -> default_gp.max_new (256) synced into prompt_req.max_new
     *    BEFORE tripi_prompt_prepare() -> P1 clamps to (tmax - n_prompt) AND quota reserves <= 80 (< 200)! */
    {
        const char *gb = "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"hi\"}]}]}";
        char *rg = build_http_post("/v1beta/models/gemma-4-e2b:generateContent", ghdr, gb);
        HttpTestResp r;
        send_gem_http(&gctx, rg, &r);
        CHECKF(r.status == 200, "Gemini omitted maxOutputTokens clamped cleanly -> 200 (got %d)", r.status);
        CHECK(eng.last_prompt_tokens > 0 && eng.last_prompt_tokens < 80, "prompt fits within tmax=80");
        CHECKF(eng.last_max_new == 80 - eng.last_prompt_tokens,
               "default max_new synced & clamped by P1: expected %d, got %d",
               80 - eng.last_prompt_tokens, eng.last_max_new);
        http_test_resp_free(&r);
        free(rg);
    }

    /* 2. Anthropic WITH max_tokens=256 on same tight tmax=80 model -> clamped to (80 - n_prompt) */
    {
        const char *ab = "{\"model\":\"qwen35-9b\",\"max_tokens\":256,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        char *ra = build_http_post("/v1/messages", ahdr, ab);
        HttpTestResp r;
        send_anth_http(&actx, ra, &r);
        CHECKF(r.status == 200, "Anthropic clamped max_tokens -> 200 (got %d)", r.status);
        CHECKF(eng.last_max_new == 80 - eng.last_prompt_tokens,
               "Anthropic max_new clamped by P1: expected %d, got %d",
               80 - eng.last_prompt_tokens, eng.last_max_new);
        http_test_resp_free(&r);
        free(ra);
    }

    tripi_anthropic_ctx_destroy(&actx);
    tripi_gemini_ctx_destroy(&gctx);
    tripi_auth_destroy(&auth);
    mock_engine_destroy(&eng);
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);

    TriPiTokenizer *tok = build_test_tok("qwen35moe");

    /* P7 Anthropic Messages & Counting */
    test_anth_headers_and_auth(tok);
    test_anth_pre_dispatch_rejections();
    test_anth_count_tokens_exact_parity(tok);
    test_anth_stop_reasons(tok);
    test_anth_streaming_multi_tool_fragmented_sse(tok);
    test_anth_stream_error_and_cancellation(tok);
    test_anth_recorded_traces_claude_code_and_opencode(tok);
    test_anth_tool_result_multimodal_image(tok);

    /* P8 Gemini v1beta REST Adapter */
    test_gem_path_query_and_credential_security(tok);
    test_gem_pre_dispatch_rejections();
    test_gem_count_tokens_exact_parity(tok);
    test_gem_multi_tool_roundtrip_and_streaming(tok);
    test_gem_stream_error_and_cancellation(tok);

    /* Shared Router, H2 Quotas, Default max_new Sync + Concurrent TSan Stress */
    test_shared_router_registration(tok);
    test_h2_quotas_anthropic_and_gemini(tok);
    test_s2_s5_live_headers_and_unified_tenant(tok);
    test_default_max_new_sync(tok);
    test_concurrent_tsan_stress(tok);

    tripi_tok_free(tok);
    printf("PASS: test_anthropic_gemini_unit (all 18 P7+P8 host, socketpair, quota, multimodal, trace, and TSan suites passed)\n");
    return 0;
}
