/*
 * test_responses_unit.c - Host-native ASan+UBSan+LSan AND TSan verification suite
 *                         for Wave 6 tasks P5 (Stateless OpenAI Responses API) and
 *                         P6 (Durable Tenant-Owned Continuation Store).
 *
 * Covers:
 *   - P5 request parsing, explicit 400 rejection of unsupported options/tools/media,
 *     and P2 text.format schema constraint + top_logprobs hooks
 *   - P5 stateless text, reasoning/thinking split, incomplete length/content_filter,
 *     single & parallel function_call + function_call_output round trips
 *   - P5 strictly ordered SSE event sequence (with 1-byte fragmentation),
 *     error-after-headers (response.failed without 2nd HTTP response),
 *     mid-stream disconnect & cancellation (uncommitted turn NOT persisted)
 *   - P6 continuation parity with explicit full history across cold cache, warm cache,
 *     and process restart (fresh store reopened from disk), verifying exact P1
 *     rendered prompt, prompt_ids, prefix_len, and prefix_id
 *   - P6 store:false opt-out, TTL expiry, branching continuations (A->B and A->C),
 *     DELETE /v1/responses/{id} breaking continuation, model/config mismatch,
 *     cross-tenant 404 isolation, depth/cycle/token-budget/corruption guards
 *   - P6 no duplicate tool results (idempotent dedup + conflicting 400 reject),
 *     no hidden reasoning or injected recall leaked as user text
 *   - P6 per-tenant & global FIFO byte quota eviction (preserved across restart)
 *   - P6 concurrent 8-thread TSan stress test
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_prompt.h"
#include "tripi_req_opts.h"
#include "tripi_response_store.h"
#include "tripi_responses.h"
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

static void rm_rf_tmp_dir(const char *dir) {
    if (!dir || strncmp(dir, "/tmp/", 5u) != 0) return;
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de = NULL;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        char path[1200];
        int n = snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
        if (n > 0 && (size_t)n < sizeof(path)) (void)unlink(path);
    }
    closedir(dp);
    (void)rmdir(dir);
}

static bool has_hex_prefix(const char *s, const char *pfx, size_t min_hex) {
    if (!s || !pfx) return false;
    size_t plen = strlen(pfx);
    if (strncmp(s, pfx, plen) != 0) return false;
    const char *h = s + plen;
    size_t hlen = strlen(h);
    if (hlen < min_hex) return false;
    for (size_t i = 0; i < hlen; i++) {
        char c = h[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

/* ============================================================================
 * Deterministic Synthetic BPE Tokenizer (Self-Contained, Zero External Files)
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

static TriPiTokenizer *build_synthetic_bpe_tok(void) {
    char b2u[256][5];
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; i++) {
        uint32_t cp = direct[i] ? (uint32_t)i : next_cp++;
        if (cp < 0x80u) {
            b2u[i][0] = (char)cp;
            b2u[i][1] = '\0';
        } else {
            b2u[i][0] = (char)(0xC0u | (cp >> 6));
            b2u[i][1] = (char)(0x80u | (cp & 0x3Fu));
            b2u[i][2] = '\0';
        }
    }

    const char *extra_toks[] = {
        "th", "the", "re", "read", "sy", "sys", "system", "us", "user", "as", "ass", "assistant",
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|begin_of_text|>", "<|end_of_text|>",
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
    gb_kv_str(&gb, "general.architecture", "qwen35");
    gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    gb_kv_str(&gb, "tokenizer.ggml.pre", "qwen2");
    gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", 271u);
    gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", 270u);
    gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", 269u);
    gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, n_vocab);
    gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, n_vocab);
    gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));

    char path[128];
    snprintf(path, sizeof(path), "/tmp/tripi_resp_unit_tok_%d.gguf", (int)getpid());
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen temp gguf");
    CHECK(fwrite(gb.buf, 1u, gb.len, f) == gb.len, "fwrite temp gguf");
    fclose(f);
    free(gb.buf);

    TriPiGguf *g = tripi_gguf_open(path);
    CHECK(g != NULL, "tripi_gguf_open");
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    tripi_gguf_close(g);
    (void)unlink(path);
    CHECK(tok != NULL, "tripi_tok_from_gguf");
    return tok;
}

static void make_model_ctx(TriPiPromptModelCtx *mctx, const TriPiTokenizer *tok,
                           const char *model_id, const char *model_fp, int32_t tmax) {
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_DENSE;
    snprintf(info.arch, sizeof(info.arch), "qwen35");
    snprintf(info.default_template, sizeof(info.default_template), "qwen35");
    info.tmax  = tmax;
    info.vocab = tripi_tok_vocab_size(tok);
    info.H     = 128;
    snprintf(info.model_fp, sizeof(info.model_fp), "%s", model_fp ? model_fp : "1122334455667788");
    snprintf(info.tok_fp, sizeof(info.tok_fp), "aabbccddeeff0011");
    tripi_prompt_model_ctx_from_info(&info, tok, NULL, NULL, model_id, NULL,
                                     TRIPI_TOOL_PARSER_AUTO, mctx);
    mctx->default_add_bos = 0;
}

/* ============================================================================
 * Mock P1 Execution Backend + HTTP Socketpair Harness
 * ============================================================================ */

typedef struct {
    pthread_mutex_t mu;
    const TriPiTokenizer *tok;
    char                  served_model[128];
    char                  model_fp[65];
    char                  extra_cfg_digest[64];
    int32_t               tmax;
    TriPiPromptPrefixCache *prefix_cache;

    /* Scripted output for next request */
    char   next_output[4096];
    char   next_finish_reason[32];
    int32_t next_cached_tokens;
    int32_t next_comp_tokens;
    size_t  stream_chunk_size;   /* 0 -> whole, 1 -> 1-byte fragmentation! */
    bool    fail_after_first_chunk;
    bool    cancel_after_first_chunk;
    bool    block_after_first_chunk; /* waits until cancel() for disconnect test */
    const char *inject_recall_text;

    /* Optional scripted submit error (V3(a): 429 + Retry-After propagation) */
    int  fail_submit_http_status;
    int  fail_submit_retry_after_s;
    char fail_submit_type[64];
    char fail_submit_code[64];
    char fail_submit_msg[128];

    /* Captured last prepared prompt (for exact P6 parity assertions!) */
    char                  *last_rendered_prompt;
    size_t                 last_rendered_len;
    int32_t               *last_prompt_ids;
    int32_t                last_n_prompt;
    int32_t                last_prefix_len;
    TriPiPrefixIdentity    last_prefix_id;
    TriPiConstraintKind    last_constraint_kind;
    char                   last_constraint_spec[512];
    bool                   last_constraint_strict;
    int32_t                last_top_logprobs;
    int                    cancel_count;
    int                    submit_count;
} MockRespBackend;

typedef struct {
    MockRespBackend *b;
    char   *text;
    size_t  text_len;
    size_t  cursor;
    size_t  chunk_size;
    char    finish_reason[32];
    int32_t prompt_tokens;
    int32_t cached_tokens;
    int32_t comp_tokens;
    bool    fail_after_first;
    bool    cancel_after_first;
    bool    block_after_first;
    bool    emitted_first;
    bool    done;
    bool    cancelled;
    bool    failed;
    int     wake_efd;
    pthread_mutex_t mu;
} MockExecHandle;

static void mock_backend_init(MockRespBackend *b, const TriPiTokenizer *tok,
                              const char *model_id, TriPiPromptPrefixCache *pcache) {
    memset(b, 0, sizeof(*b));
    pthread_mutex_init(&b->mu, NULL);
    b->tok          = tok;
    b->tmax         = 4096;
    b->prefix_cache = pcache;
    snprintf(b->served_model, sizeof(b->served_model), "%s", model_id ? model_id : "smolswarm-9b");
    snprintf(b->model_fp, sizeof(b->model_fp), "1122334455667788");
    snprintf(b->next_output, sizeof(b->next_output), "Hello from TriPi!");
    snprintf(b->next_finish_reason, sizeof(b->next_finish_reason), "stop");
    b->next_comp_tokens = 12;
}

static void mock_backend_destroy(MockRespBackend *b) {
    free(b->last_rendered_prompt);
    free(b->last_prompt_ids);
    pthread_mutex_destroy(&b->mu);
    memset(b, 0, sizeof(*b));
}

static int mock_resolve_model(void *user,
                              const char *requested_model,
                              const char *tenant_id,
                              TriPiPromptModelCtx *out_model,
                              char out_config_digest[TRIPI_SHA256_HEX],
                              TriPiGenParams *out_default_gp,
                              TriPiPromptPrefixCache **out_prefix_cache,
                              void **out_lease,
                              int *out_http_status,
                              char *err, size_t err_cap) {
    (void)tenant_id;
    MockRespBackend *b = (MockRespBackend *)user;
    pthread_mutex_lock(&b->mu);
    if (!requested_model ||
        (strcmp(requested_model, b->served_model) != 0 &&
         strcmp(requested_model, "alt-model") != 0)) {
        pthread_mutex_unlock(&b->mu);
        *out_http_status = 404;
        snprintf(err, err_cap, "unknown model '%s'", requested_model ? requested_model : "");
        return -1;
    }
    make_model_ctx(out_model, b->tok, requested_model, b->model_fp, b->tmax);
    tripi_responses_compute_config_digest(out_model, b->extra_cfg_digest, out_config_digest);
    memset(out_default_gp, 0, sizeof(*out_default_gp));
    out_default_gp->max_new        = 256;
    out_default_gp->temperature    = 0.7f;
    out_default_gp->top_k          = 40;
    out_default_gp->top_p          = 0.95f;
    out_default_gp->repeat_penalty = 1.0f;
    if (out_prefix_cache) *out_prefix_cache = b->prefix_cache;
    if (out_lease) *out_lease = (void *)0x1234;
    pthread_mutex_unlock(&b->mu);
    return 0;
}

static void mock_release_model(void *user, void *lease) {
    (void)user;
    CHECK(lease == (void *)0x1234, "unexpected model lease pointer");
}

static void mock_attach_recall(void *user, const char *tenant_id, TriPiPromptRequest *preq) {
    (void)tenant_id;
    MockRespBackend *b = (MockRespBackend *)user;
    pthread_mutex_lock(&b->mu);
    if (b->inject_recall_text && b->inject_recall_text[0]) {
        preq->recall_evidence.text = b->inject_recall_text;
        preq->recall_evidence.len  = strlen(b->inject_recall_text);
        preq->recall_evidence.sources_csv = "private_doc.md";
        preq->recall_evidence.top_score = 4.2;
    }
    pthread_mutex_unlock(&b->mu);
}

static int mock_exec_submit(void *user, const TriPiPromptExecSubmitParams *params,
                            void **out_handle, char *err, size_t err_cap) {
    MockRespBackend *b = (MockRespBackend *)user;

    pthread_mutex_lock(&b->mu);
    if (b->fail_submit_http_status >= 400) {
        if (params && params->err_detail) {
            params->err_detail->http_status   = b->fail_submit_http_status;
            params->err_detail->retry_after_s = b->fail_submit_retry_after_s;
            snprintf(params->err_detail->type, sizeof(params->err_detail->type), "%s", b->fail_submit_type);
            snprintf(params->err_detail->code, sizeof(params->err_detail->code), "%s", b->fail_submit_code);
        }
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "%s",
                     b->fail_submit_msg[0] ? b->fail_submit_msg : "scripted submit error");
        }
        pthread_mutex_unlock(&b->mu);
        return -1;
    }
    pthread_mutex_unlock(&b->mu);

    MockExecHandle *h = (MockExecHandle *)calloc(1u, sizeof(MockExecHandle));
    if (!h) return -1;
    pthread_mutex_init(&h->mu, NULL);

    pthread_mutex_lock(&b->mu);
    b->submit_count++;

    free(b->last_rendered_prompt);
    b->last_rendered_prompt = strdup(params->prep->rendered_prompt ? params->prep->rendered_prompt : "");
    b->last_rendered_len    = params->prep->rendered_len;
    free(b->last_prompt_ids);
    b->last_n_prompt        = params->prep->n_prompt;
    b->last_prompt_ids      = (int32_t *)malloc((size_t)(params->prep->n_prompt > 0 ? params->prep->n_prompt : 1) * sizeof(int32_t));
    if (b->last_prompt_ids && params->prep->n_prompt > 0) {
        memcpy(b->last_prompt_ids, params->prep->prompt_ids, (size_t)params->prep->n_prompt * sizeof(int32_t));
    }
    b->last_prefix_len = params->prep->prefix_len;
    b->last_prefix_id  = params->prep->prefix_id;

    if (params->opts) {
        b->last_constraint_kind   = params->opts->constraint_kind;
        b->last_constraint_strict = params->opts->constraint_strict;
        b->last_top_logprobs      = params->opts->top_logprobs;
        snprintf(b->last_constraint_spec, sizeof(b->last_constraint_spec), "%s",
                 params->opts->constraint_spec ? params->opts->constraint_spec : "");
    }

    h->b                  = b;
    h->text               = strdup(b->next_output);
    h->text_len           = strlen(b->next_output);
    h->chunk_size         = b->stream_chunk_size;
    snprintf(h->finish_reason, sizeof(h->finish_reason), "%s", b->next_finish_reason);
    h->prompt_tokens      = params->prep->n_prompt;
    h->cached_tokens      = b->next_cached_tokens;
    h->comp_tokens        = b->next_comp_tokens;
    h->fail_after_first   = b->fail_after_first_chunk;
    h->cancel_after_first = b->cancel_after_first_chunk;
    h->block_after_first  = b->block_after_first_chunk;
    h->wake_efd           = eventfd(1u, EFD_NONBLOCK | EFD_CLOEXEC);
    pthread_mutex_unlock(&b->mu);

    *out_handle = h;
    return 0;
}

static int mock_exec_wake_fd(void *user, void *handle) {
    (void)user;
    MockExecHandle *h = (MockExecHandle *)handle;
    return h ? h->wake_efd : -1;
}

static int mock_exec_drain_raw(void *user, void *handle, TriPiSseChunkCb cb, void *cb_user) {
    (void)user;
    MockExecHandle *h = (MockExecHandle *)handle;
    pthread_mutex_lock(&h->mu);
    if (h->cancelled || h->failed) {
        h->done = true;
        pthread_mutex_unlock(&h->mu);
        return -1;
    }
    if (h->emitted_first) {
        if (h->fail_after_first) {
            h->failed = true;
            h->done   = true;
            pthread_mutex_unlock(&h->mu);
            return -1;
        }
        if (h->cancel_after_first) {
            h->cancelled = true;
            h->done      = true;
            pthread_mutex_unlock(&h->mu);
            return -1;
        }
        if (h->block_after_first) {
            /* Stay pending until client disconnect triggers cancel() */
            pthread_mutex_unlock(&h->mu);
            return 0;
        }
    }
    if (h->cursor >= h->text_len) {
        h->done = true;
        pthread_mutex_unlock(&h->mu);
        return -1;
    }
    size_t step = (h->chunk_size > 0u) ? h->chunk_size : h->text_len;
    if (h->cursor + step > h->text_len) step = h->text_len - h->cursor;
    const char *p = h->text + h->cursor;
    h->cursor += step;
    h->emitted_first = true;
    bool more = (h->cursor < h->text_len) || h->fail_after_first || h->cancel_after_first;
    if (more && h->wake_efd >= 0 && !h->block_after_first) {
        uint64_t one = 1u;
        ssize_t w = write(h->wake_efd, &one, sizeof(one));
        (void)w;
    }
    pthread_mutex_unlock(&h->mu);

    cb(1, p, step, cb_user);
    return 1;
}

static bool mock_exec_is_done(void *user, void *handle) {
    (void)user;
    MockExecHandle *h = (MockExecHandle *)handle;
    pthread_mutex_lock(&h->mu);
    bool d = h->done;
    pthread_mutex_unlock(&h->mu);
    return d;
}

static bool mock_exec_was_cancelled(void *user, void *handle) {
    (void)user;
    MockExecHandle *h = (MockExecHandle *)handle;
    pthread_mutex_lock(&h->mu);
    bool c = h->cancelled;
    pthread_mutex_unlock(&h->mu);
    return c;
}

static void mock_exec_cancel(void *user, void *handle, const char *reason) {
    (void)reason;
    MockRespBackend *b = (MockRespBackend *)user;
    MockExecHandle *h = (MockExecHandle *)handle;
    pthread_mutex_lock(&h->mu);
    h->cancelled = true;
    h->done      = true;
    if (h->wake_efd >= 0) {
        uint64_t one = 1u;
        ssize_t w = write(h->wake_efd, &one, sizeof(one));
        (void)w;
    }
    pthread_mutex_unlock(&h->mu);
    pthread_mutex_lock(&b->mu);
    b->cancel_count++;
    pthread_mutex_unlock(&b->mu);
}

static int mock_exec_wait_done(void *user, void *handle, TriPiPromptExecWaitOut *out) {
    (void)user;
    MockExecHandle *h = (MockExecHandle *)handle;
    pthread_mutex_lock(&h->mu);
    if (h->failed) {
        pthread_mutex_unlock(&h->mu);
        return -1;
    }
    out->prompt_tokens     = h->prompt_tokens;
    out->cached_tokens     = h->cached_tokens;
    out->completion_tokens = h->comp_tokens;
    out->cancelled         = h->cancelled;
    snprintf(out->finish_reason, sizeof(out->finish_reason), "%s", h->finish_reason);
    if (h->cursor == 0u) {
        out->raw_text     = strdup(h->text ? h->text : "");
        out->raw_text_len = h->text_len;
    }
    h->done = true;
    pthread_mutex_unlock(&h->mu);
    return 0;
}

static void mock_exec_release(void *user, void *handle) {
    (void)user;
    MockExecHandle *h = (MockExecHandle *)handle;
    if (!h) return;
    if (h->wake_efd >= 0) close(h->wake_efd);
    free(h->text);
    pthread_mutex_destroy(&h->mu);
    free(h);
}

static void setup_responses_router(TriPiHttpRouter *router,
                                   TriPiHttpTransport *tp,
                                   TriPiResponsesContext *rctx,
                                   MockRespBackend *mb,
                                   TriPiResponseStore *store_opt,
                                   int64_t (*clock_fn)(void *)) {
    memset(tp, 0, sizeof(*tp));
    tp->stop_efd       = -1;
    tp->max_body_bytes = 4u * 1024u * 1024u;
    tripi_http_router_init(router, tp);

    TriPiResponsesBackend rb;
    memset(&rb, 0, sizeof(rb));
    rb.resolve_model          = mock_resolve_model;
    rb.release_model          = mock_release_model;
    rb.attach_recall          = mock_attach_recall;
    rb.now_sec                = clock_fn;
    rb.exec_ops.submit        = mock_exec_submit;
    rb.exec_ops.wake_fd       = mock_exec_wake_fd;
    rb.exec_ops.drain_raw     = mock_exec_drain_raw;
    rb.exec_ops.is_done       = mock_exec_is_done;
    rb.exec_ops.was_cancelled = mock_exec_was_cancelled;
    rb.exec_ops.cancel        = mock_exec_cancel;
    rb.exec_ops.wait_done     = mock_exec_wait_done;
    rb.exec_ops.release       = mock_exec_release;
    rb.exec_ops_user          = mb;

    tripi_responses_ctx_init(rctx, tp, &rb, mb, store_opt);
    CHECK(tripi_responses_register_routes(router, rctx) == 0, "register responses routes");
}

typedef struct {
    const TriPiHttpRouter *router;
    int                    server_fd;
} DispatchArg;

static void *dispatch_thread_fn(void *arg) {
    DispatchArg *da = (DispatchArg *)arg;
    (void)tripi_http_dispatch_fd(da->router, da->server_fd);
    close(da->server_fd);
    return NULL;
}

typedef struct {
    int   status;
    char *raw;
    size_t raw_len;
    char *body;
    size_t body_len;
} HttpTestResp;

static void http_test_resp_free(HttpTestResp *r) {
    free(r->raw);
    memset(r, 0, sizeof(*r));
}

static HttpTestResp http_roundtrip(const TriPiHttpRouter *router,
                                   const char *method,
                                   const char *path,
                                   const char *tenant_hdr_opt,
                                   const char *body_opt) {
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");

    DispatchArg da = { router, sv[1] };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, dispatch_thread_fn, &da) == 0, "pthread_create");

    size_t blen = body_opt ? strlen(body_opt) : 0u;
    TriPiJsonBuf req;
    tripi_jb_init(&req, blen + 256u);
    tripi_jb_printf(&req, "%s %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n",
                    method, path);
    if (tenant_hdr_opt && tenant_hdr_opt[0]) {
        tripi_jb_printf(&req, "X-Tenant-Id: %s\r\n", tenant_hdr_opt);
    }
    if (body_opt) {
        tripi_jb_printf(&req, "Content-Type: application/json\r\nContent-Length: %zu\r\n", blen);
    }
    tripi_jb_puts(&req, "\r\n");
    if (blen > 0u) tripi_jb_raw(&req, body_opt, blen);

    size_t sent = 0u;
    while (sent < req.len) {
        ssize_t w = send(sv[0], req.buf + sent, req.len - sent, MSG_NOSIGNAL);
        CHECK(w > 0, "client send");
        sent += (size_t)w;
    }
    tripi_jb_free(&req);

    TriPiJsonBuf resp;
    tripi_jb_init(&resp, 1024u);
    char buf[2048];
    for (;;) {
        ssize_t r = recv(sv[0], buf, sizeof(buf), 0);
        if (r > 0) tripi_jb_raw(&resp, buf, (size_t)r);
        else break;
    }
    close(sv[0]);
    pthread_join(th, NULL);

    HttpTestResp out;
    memset(&out, 0, sizeof(out));
    out.raw     = resp.buf;
    out.raw_len = resp.len;
    if (out.raw && out.raw_len > 12u) {
        (void)sscanf(out.raw, "HTTP/1.1 %d", &out.status);
        char *sep = strstr(out.raw, "\r\n\r\n");
        if (sep) {
            out.body     = sep + 4;
            out.body_len = out.raw_len - (size_t)(out.body - out.raw);
        }
    }
    return out;
}

/* ============================================================================
 * Deterministic Test Clock
 * ============================================================================ */

static int64_t g_test_clock_sec = 1750000000LL;
static int64_t test_clock_fn(void *ctx) {
    (void)ctx;
    return __atomic_load_n(&g_test_clock_sec, __ATOMIC_SEQ_CST);
}

/* ============================================================================
 * Test 1: P5 Request Parsing, Unsupported 400 Rejections & P2 Schema Hook
 * ============================================================================ */

static void test_p5_parse_and_unsupported_400(void) {
    TriPiResponsesParsedReq req;
    TriPiResponsesError err;

    /* Malformed JSON & trailing garbage */
    CHECK(tripi_responses_parse_request("{bad", 4u, false, &req, &err) != 0, "malformed json");
    CHECK(err.http_status == 400 && strcmp(err.code, "invalid_json") == 0, "invalid_json code");

    const char *trailing = "{\"model\":\"m\",\"input\":\"hi\"} extra";
    CHECK(tripi_responses_parse_request(trailing, strlen(trailing), false, &req, &err) != 0, "trailing");
    CHECK(err.http_status == 400, "trailing 400");

    const char *dupkey = "{\"model\":\"m\",\"model\":\"m2\",\"input\":\"hi\"}";
    CHECK(tripi_responses_parse_request(dupkey, strlen(dupkey), false, &req, &err) != 0, "dup key");
    CHECK(err.http_status == 400 && strcmp(err.param, "model") == 0, "dup key param");

    const char *nulstr = "{\"model\":\"m\",\"input\":\"hi\\u0000x\"}";
    CHECK(tripi_responses_parse_request(nulstr, strlen(nulstr), false, &req, &err) != 0, "nul str");
    CHECK(err.http_status == 400, "nul str 400");

    /* Unsupported options explicitly rejected with OpenAI 400 */
    const struct {
        const char *json;
        const char *expect_param;
        const char *expect_code;
    } bad_cases[] = {
        { "{\"model\":\"m\",\"input\":\"hi\",\"background\":true}", "background", "unsupported_parameter" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"truncation\":\"auto\"}", "truncation", "unsupported_value" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"conversation\":\"conv_1\"}", "conversation", "unsupported_parameter" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"prompt\":{\"id\":\"pmpt_1\"}}", "prompt", "unsupported_parameter" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"audio\":{\"format\":\"wav\"}}", "audio", "unsupported_parameter" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"tools\":[{\"type\":\"file_search\"}]}", "tools", "unsupported_tool_type" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"tools\":[{\"type\":\"web_search\"}]}", "tools", "unsupported_tool_type" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"tools\":[{\"type\":\"web_search_preview\"}]}", "tools", "unsupported_tool_type" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"tools\":[{\"type\":\"code_interpreter\"}]}", "tools", "unsupported_tool_type" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"tools\":[{\"type\":\"mcp\",\"server_label\":\"x\"}]}", "tools", "unsupported_tool_type" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"tool_choice\":{\"type\":\"file_search\"}}", "tool_choice", "unsupported_tool_type" },
        { "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"https://example.com/a.png\"}]}]}", "input", "unsupported_media_source" },
        { "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"file_id\":\"file_123\"}]}]}", "input", "unsupported_media_source" },
        { "{\"model\":\"m\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_file\",\"filename\":\"a.pdf\"}]}]}", "input", "unsupported_content_type" },
        { "{\"model\":\"m\",\"input\":[{\"type\":\"reasoning\",\"id\":\"rs_1\",\"encrypted_content\":\"gAAAA...\"}]}", "input", "unsupported_parameter" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"include\":[\"reasoning.encrypted_content\"]}", "include", "unsupported_value" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"store\":true}", "store", "unsupported_parameter" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"previous_response_id\":\"resp_0123456789abcdef\"}", "previous_response_id", "unsupported_parameter" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"max_output_tokens\":0}", "max_output_tokens", "invalid_value" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"temperature\":3.5}", "temperature", "invalid_value" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"top_p\":0.0}", "top_p", "invalid_value" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"reasoning\":{\"effort\":\"turbo\"}}", "reasoning.effort", "invalid_value" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"xml\"}}}", "text.format.type", "unsupported_value" },
        { "{\"model\":\"m\",\"input\":\"hi\",\"metadata\":{\"k\":123}}", "metadata", "invalid_value" },
    };

    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        int rc = tripi_responses_parse_request(bad_cases[i].json, strlen(bad_cases[i].json),
                                               false, &req, &err);
        CHECKF(rc != 0, "case %zu should fail: %s", i, bad_cases[i].json);
        CHECKF(err.http_status == 400, "case %zu expected 400 got %d", i, err.http_status);
        CHECKF(strcmp(err.param, bad_cases[i].expect_param) == 0,
               "case %zu param got '%s' want '%s'", i, err.param, bad_cases[i].expect_param);
        CHECKF(strcmp(err.code, bad_cases[i].expect_code) == 0,
               "case %zu code got '%s' want '%s'", i, err.code, bad_cases[i].expect_code);
        /* Verify OpenAI error JSON envelope parses cleanly */
        TriPiJsonBuf eb;
        tripi_jb_init(&eb, 256u);
        tripi_responses_format_error(&eb, &err);
        TriPiJson *ej = tripi_json_parse(eb.buf, eb.len);
        CHECK(ej != NULL && tripi_json_get(ej, "error") != NULL, "valid openai error envelope");
        tripi_json_free(ej);
        tripi_jb_free(&eb);
    }

    /* Valid request with inline base64 image + P2 text.format json_schema + metadata + reasoning */
    const char *good =
        "{"
        "\"model\":\"smolswarm-9b\","
        "\"instructions\":\"Be concise.\","
        "\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":["
          "{\"type\":\"input_text\",\"text\":\"Describe:\"},"
          "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,iVBORw0KGgo=\"}"
        "]}],"
        "\"reasoning\":{\"effort\":\"medium\",\"summary\":\"concise\"},"
        "\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"answer_obj\",\"strict\":true,"
          "\"schema\":{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}}},"
        "\"max_output_tokens\":128,\"temperature\":0.2,\"top_p\":0.9,\"top_logprobs\":5,"
        "\"store\":false,\"truncation\":\"disabled\",\"metadata\":{\"trace\":\"t1\"}"
        "}";
    CHECK(tripi_responses_parse_request(good, strlen(good), false, &req, &err) == 0, "valid req");
    CHECK(req.has_inline_media, "inline data: image accepted");
    CHECK(req.text_format_kind == TRIPI_RESP_TEXT_FMT_JSON_SCHEMA, "json_schema kind");
    CHECK(req.text_format_strict, "strict flag");
    CHECK(!req.effective_store, "store false in stateless mode");

    TriPiPromptRequest preq;
    TriPiGenParams gp;
    TriPiReqOptions opts;
    TriPiJson *jmsgs = NULL;
    CHECK(tripi_responses_build_prompt_req(&req, NULL, "tenantA", NULL,
                                           &preq, &gp, &opts, &jmsgs, NULL, &err) == 0,
          "build_prompt_req");
    CHECK(opts.constraint_kind == TRIPI_CONSTRAINT_JSON_SCHEMA, "P2 constraint hook kind");
    CHECK(opts.constraint_strict == true, "P2 constraint strict");
    CHECK(opts.constraint_spec && strstr(opts.constraint_spec, "\"ok\"") != NULL, "P2 schema json");
    CHECK(opts.logprobs && opts.top_logprobs == 5, "P2 top_logprobs hook");
    CHECK(preq.enable_thinking && strcmp(preq.reasoning_obj_effort, "medium") == 0, "reasoning hook");
    CHECK(gp.max_new == 128 && fabsf(gp.temperature - 0.2f) < 1e-5f, "gen params mapped");

    tripi_prompt_req_free_owned(&preq);
    tripi_req_opts_destroy(&opts);
    tripi_json_free(jmsgs);
    tripi_responses_parsed_req_free(&req);
    printf("  [PASS] test_p5_parse_and_unsupported_400\n");
}

/* ============================================================================
 * Test 2: P5 Stateless Non-Streaming (Text, Reasoning Split, Incomplete, Schema)
 * ============================================================================ */

static void test_p5_stateless_nonstream(const TriPiTokenizer *tok) {
    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, NULL, test_clock_fn);

    /* 2a. Reasoning + text split */
    snprintf(mb.next_output, sizeof(mb.next_output),
             "<think>Let me compute 6*7=42.</think>\nThe answer is 42.");
    mb.next_cached_tokens = 8;
    mb.next_comp_tokens   = 20;

    const char *body1 =
        "{\"model\":\"smolswarm-9b\",\"instructions\":\"Solve math.\","
        "\"input\":\"What is 6*7?\",\"reasoning\":{\"effort\":\"high\",\"summary\":\"auto\"},"
        "\"metadata\":{\"case\":\"math\"}}";
    HttpTestResp r1 = http_roundtrip(&router, "POST", "/v1/responses", NULL, body1);
    CHECKF(r1.status == 200, "expected 200 got %d: %s", r1.status, r1.body ? r1.body : "");
    TriPiJson *j1 = tripi_json_parse(r1.body, r1.body_len);
    CHECK(j1 != NULL, "parse response json");
    CHECK(has_hex_prefix(tripi_json_get_str(j1, "id", ""), "resp_", 32u), "opaque resp_<hex>");
    CHECK(strcmp(tripi_json_get_str(j1, "object", ""), "response") == 0, "object=response");
    CHECK(strcmp(tripi_json_get_str(j1, "status", ""), "completed") == 0, "status=completed");
    CHECK(tripi_json_get(j1, "incomplete_details")->type == TRIPI_JSON_NULL, "incomplete_details null");
    CHECK(tripi_json_get_bool(j1, "store", true) == false, "stateless store=false");

    const TriPiJson *out1 = tripi_json_get(j1, "output");
    CHECK(out1 && out1->type == TRIPI_JSON_ARRAY && out1->v.arr.len == 2u, "2 output items");
    const TriPiJson *rs = out1->v.arr.items[0];
    const TriPiJson *ms = out1->v.arr.items[1];
    CHECK(has_hex_prefix(tripi_json_get_str(rs, "id", ""), "rs_", 24u), "opaque rs_<hex>");
    CHECK(strcmp(tripi_json_get_str(rs, "type", ""), "reasoning") == 0, "item[0]=reasoning");
    const TriPiJson *sum0 = tripi_json_at(tripi_json_get(rs, "summary"), 0u);
    CHECK(strcmp(tripi_json_get_str(sum0, "text", ""), "Let me compute 6*7=42.") == 0, "reasoning text");

    CHECK(has_hex_prefix(tripi_json_get_str(ms, "id", ""), "msg_", 24u), "opaque msg_<hex>");
    CHECK(strcmp(tripi_json_get_str(ms, "type", ""), "message") == 0, "item[1]=message");
    CHECK(strcmp(tripi_json_get_str(ms, "role", ""), "assistant") == 0, "role=assistant");
    const TriPiJson *cnt0 = tripi_json_at(tripi_json_get(ms, "content"), 0u);
    CHECK(strcmp(tripi_json_get_str(cnt0, "type", ""), "output_text") == 0, "output_text");
    CHECK(strcmp(tripi_json_get_str(cnt0, "text", ""), "The answer is 42.") == 0, "message text");

    const TriPiJson *usage = tripi_json_get(j1, "usage");
    CHECK(tripi_json_get_i64(usage, "input_tokens", 0) > 0, "input_tokens > 0");
    CHECK(tripi_json_get_i64(tripi_json_get(usage, "input_tokens_details"), "cached_tokens", -1) == 8,
          "cached_tokens=8");
    CHECK(tripi_json_get_i64(usage, "output_tokens", 0) == 20, "output_tokens=20");
    CHECK(tripi_json_get_i64(tripi_json_get(usage, "output_tokens_details"), "reasoning_tokens", 0) > 0,
          "reasoning_tokens > 0");
    CHECK(tripi_json_get_i64(usage, "total_tokens", 0) ==
          tripi_json_get_i64(usage, "input_tokens", 0) + 20, "total_tokens exact");
    tripi_json_free(j1);
    http_test_resp_free(&r1);

    /* 2b. Incomplete due to max_output_tokens */
    snprintf(mb.next_output, sizeof(mb.next_output), "Partial truncated answer");
    snprintf(mb.next_finish_reason, sizeof(mb.next_finish_reason), "length");
    HttpTestResp r2 = http_roundtrip(&router, "POST", "/v1/responses", NULL,
                                     "{\"model\":\"smolswarm-9b\",\"input\":\"Hi\",\"max_output_tokens\":8}");
    CHECK(r2.status == 200, "incomplete returns 200");
    TriPiJson *j2 = tripi_json_parse(r2.body, r2.body_len);
    CHECK(strcmp(tripi_json_get_str(j2, "status", ""), "incomplete") == 0, "status=incomplete");
    CHECK(strcmp(tripi_json_get_str(tripi_json_get(j2, "incomplete_details"), "reason", ""),
                 "max_output_tokens") == 0, "reason=max_output_tokens");
    tripi_json_free(j2);
    http_test_resp_free(&r2);

    /* 2c. GET/DELETE when store disabled -> clean 400 response_store_disabled */
    HttpTestResp rg = http_roundtrip(&router, "GET", "/v1/responses/resp_0123456789abcdef0123456789abcdef", NULL, NULL);
    CHECK(rg.status == 400, "GET disabled -> 400");
    http_test_resp_free(&rg);

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    printf("  [PASS] test_p5_stateless_nonstream\n");
}

/* ============================================================================
 * Test 3: P5 Stateless Single & Multi Tool Call Round Trip (Codex CLI Trace)
 * ============================================================================ */

static void test_p5_stateless_tools_roundtrip(const TriPiTokenizer *tok) {
    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, NULL, test_clock_fn);

    snprintf(mb.next_output, sizeof(mb.next_output),
             "<think>Need weather for both cities.</think>\n"
             "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>\n"
             "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>");

    const char *req1 =
        "{\"model\":\"smolswarm-9b\",\"instructions\":\"Use weather tool.\","
        "\"input\":\"Weather in Paris and Tokyo?\","
        "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\","
          "\"description\":\"Get city weather\","
          "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}],"
        "\"parallel_tool_calls\":true}";
    HttpTestResp r1 = http_roundtrip(&router, "POST", "/v1/responses", NULL, req1);
    CHECK(r1.status == 200, "multi tool call 200");
    TriPiJson *j1 = tripi_json_parse(r1.body, r1.body_len);
    CHECK(j1 != NULL && strcmp(tripi_json_get_str(j1, "status", ""), "completed") == 0, "completed");

    const TriPiJson *out1 = tripi_json_get(j1, "output");
    CHECK(out1 && out1->v.arr.len == 3u, "reasoning + 2 function_calls");
    const TriPiJson *fc0 = out1->v.arr.items[1];
    const TriPiJson *fc1 = out1->v.arr.items[2];
    CHECK(strcmp(tripi_json_get_str(fc0, "type", ""), "function_call") == 0, "fc0 type");
    CHECK(strcmp(tripi_json_get_str(fc1, "type", ""), "function_call") == 0, "fc1 type");
    CHECK(has_hex_prefix(tripi_json_get_str(fc0, "id", ""), "fc_", 24u), "fc0 id");
    CHECK(has_hex_prefix(tripi_json_get_str(fc0, "call_id", ""), "call_", 24u), "fc0 call_id");
    CHECK(has_hex_prefix(tripi_json_get_str(fc1, "id", ""), "fc_", 24u), "fc1 id");
    CHECK(has_hex_prefix(tripi_json_get_str(fc1, "call_id", ""), "call_", 24u), "fc1 call_id");
    CHECK(strcmp(tripi_json_get_str(fc0, "call_id", ""), tripi_json_get_str(fc1, "call_id", "")) != 0,
          "unique call_ids");
    CHECK(strcmp(tripi_json_get_str(fc0, "name", ""), "get_weather") == 0, "fc0 name");
    CHECK(strstr(tripi_json_get_str(fc0, "arguments", ""), "Paris") != NULL, "fc0 args");
    CHECK(strstr(tripi_json_get_str(fc1, "arguments", ""), "Tokyo") != NULL, "fc1 args");

    /* Round-trip turn 2: echo reasoning + both function_calls + both function_call_outputs */
    TriPiJsonBuf req2;
    tripi_jb_init(&req2, 1024u);
    tripi_jb_puts(&req2,
        "{\"model\":\"smolswarm-9b\",\"instructions\":\"Use weather tool.\","
        "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\","
          "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}],"
        "\"input\":["
          "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Weather in Paris and Tokyo?\"},"
          "{\"type\":\"reasoning\",\"id\":\"rs_deadbeef0000000000000000\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"SHOULD_NOT_BE_USER_TEXT\"}]},");
    tripi_jb_json(&req2, fc0);
    tripi_jb_putc(&req2, ',');
    tripi_jb_json(&req2, fc1);
    tripi_jb_puts(&req2, ",{\"type\":\"function_call_output\",\"call_id\":");
    tripi_jb_cstr(&req2, tripi_json_get_str(fc0, "call_id", ""));
    tripi_jb_puts(&req2, ",\"output\":\"22C sunny\"},{\"type\":\"function_call_output\",\"call_id\":");
    tripi_jb_cstr(&req2, tripi_json_get_str(fc1, "call_id", ""));
    tripi_jb_puts(&req2, ",\"output\":\"18C cloudy\"}]}");

    snprintf(mb.next_output, sizeof(mb.next_output), "Paris is 22C sunny and Tokyo is 18C cloudy.");
    HttpTestResp r2 = http_roundtrip(&router, "POST", "/v1/responses", NULL, req2.buf);
    CHECK(r2.status == 200, "tool roundtrip turn 2 -> 200");
    CHECK(mb.last_rendered_prompt && strstr(mb.last_rendered_prompt, "22C sunny") != NULL,
          "tool output 1 rendered");
    CHECK(mb.last_rendered_prompt && strstr(mb.last_rendered_prompt, "18C cloudy") != NULL,
          "tool output 2 rendered");
    CHECK(mb.last_rendered_prompt && strstr(mb.last_rendered_prompt, "SHOULD_NOT_BE_USER_TEXT") == NULL,
          "reasoning item NOT injected as user text");
    tripi_jb_free(&req2);
    tripi_json_free(j1);
    http_test_resp_free(&r1);
    http_test_resp_free(&r2);

    /* Single-call cap when parallel_tool_calls: false */
    snprintf(mb.next_output, sizeof(mb.next_output),
             "<tool_call>\n<function=get_weather>\n<parameter=city>Rome</parameter>\n</function>\n</tool_call>\n"
             "<tool_call>\n<function=get_weather>\n<parameter=city>Oslo</parameter>\n</function>\n</tool_call>");
    const char *req3 =
        "{\"model\":\"smolswarm-9b\",\"input\":\"Check Rome and Oslo\","
        "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\","
          "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}],"
        "\"tool_choice\":{\"type\":\"function\",\"name\":\"get_weather\"},"
        "\"parallel_tool_calls\":false}";
    HttpTestResp r3 = http_roundtrip(&router, "POST", "/v1/responses", NULL, req3);
    CHECK(r3.status == 200, "single tool cap 200");
    TriPiJson *j3 = tripi_json_parse(r3.body, r3.body_len);
    const TriPiJson *out3 = tripi_json_get(j3, "output");
    CHECK(out3 && out3->v.arr.len == 1u, "parallel_tool_calls=false caps to 1 call");
    tripi_json_free(j3);
    http_test_resp_free(&r3);

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    printf("  [PASS] test_p5_stateless_tools_roundtrip\n");
}

/* ============================================================================
 * Test 4: P5 Strictly Ordered SSE Events, 1-Byte Fragmentation & Error After Headers
 * ============================================================================ */

typedef struct {
    char  event[64];
    TriPiJson *data;
} ParsedSseEvent;

static size_t parse_sse_frames(const char *sse, size_t len, ParsedSseEvent *out, size_t cap) {
    size_t count = 0u;
    size_t pos = 0u;
    while (pos < len) {
        while (pos < len && (sse[pos] == '\n' || sse[pos] == '\r')) pos++;
        if (pos >= len) break;
        const char *end = strstr(sse + pos, "\n\n");
        size_t flen = end ? (size_t)(end - (sse + pos)) : (len - pos);
        if (flen == 0u) break;

        CHECK(count < cap, "sse event cap exceeded");
        memset(&out[count], 0, sizeof(out[count]));
        const char *ev_line = strstr(sse + pos, "event: ");
        const char *da_line = strstr(sse + pos, "data: ");
        CHECK(ev_line && ev_line < sse + pos + flen, "missing event: line");
        CHECK(da_line && da_line < sse + pos + flen, "missing data: line");

        const char *ev_s = ev_line + 7;
        const char *ev_e = strchr(ev_s, '\n');
        CHECK(ev_e && ev_e <= sse + pos + flen, "event newline");
        size_t ev_len = (size_t)(ev_e - ev_s);
        CHECK(ev_len < sizeof(out[count].event), "event name fits");
        memcpy(out[count].event, ev_s, ev_len);
        out[count].event[ev_len] = '\0';

        const char *da_s = da_line + 6;
        size_t da_len = (size_t)((sse + pos + flen) - da_s);
        out[count].data = tripi_json_parse(da_s, da_len);
        CHECKF(out[count].data != NULL, "invalid SSE JSON for %s", out[count].event);
        CHECKF(strcmp(tripi_json_get_str(out[count].data, "type", ""), out[count].event) == 0,
               "event: '%s' != data.type '%s'", out[count].event,
               tripi_json_get_str(out[count].data, "type", ""));
        CHECKF((uint64_t)tripi_json_get_i64(out[count].data, "sequence_number", -1) == count,
               "sequence_number mismatch at %zu", count);

        count++;
        pos = end ? (size_t)((end + 2) - sse) : len;
    }
    return count;
}

static void free_sse_events(ParsedSseEvent *evs, size_t n) {
    for (size_t i = 0; i < n; i++) tripi_json_free(evs[i].data);
}

static void test_p5_streaming_ordered_sse(const TriPiTokenizer *tok) {
    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, NULL, test_clock_fn);

    /* 4a. 1-byte fragmented stream across reasoning + text + 2 tool calls */
    snprintf(mb.next_output, sizeof(mb.next_output),
             "<think>Thinking step</think>\nCalling tools:\n"
             "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>\n"
             "<tool_call>\n<function=get_weather>\n<parameter=city>Berlin</parameter>\n</function>\n</tool_call>");
    mb.stream_chunk_size  = 1u; /* extreme 1-byte fragmentation! */
    mb.next_cached_tokens = 4;
    mb.next_comp_tokens   = 35;

    const char *sreq =
        "{\"model\":\"smolswarm-9b\",\"stream\":true,\"input\":\"Check Paris and Berlin\","
        "\"tools\":[{\"type\":\"function\",\"name\":\"get_weather\","
          "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]}";
    HttpTestResp r = http_roundtrip(&router, "POST", "/v1/responses", NULL, sreq);
    CHECK(r.status == 200, "SSE stream 200");
    CHECK(strstr(r.raw, "Content-Type: text/event-stream") != NULL, "SSE content-type");

    ParsedSseEvent evs[512];
    size_t nev = parse_sse_frames(r.body, r.body_len, evs, 512u);
    CHECK(nev >= 18u, "expected full ordered SSE event sequence");
    CHECK(strcmp(evs[0].event, "response.created") == 0, "event[0] response.created");
    CHECK(strcmp(evs[1].event, "response.in_progress") == 0, "event[1] response.in_progress");
    CHECK(strcmp(evs[nev - 1u].event, "response.completed") == 0, "last event response.completed");

    /* Verify strict transition milestones and delta reassembly */
    TriPiJsonBuf r_reasm, t_reasm;
    tripi_jb_init(&r_reasm, 64u);
    tripi_jb_init(&t_reasm, 64u);
    int seen_rs_added = 0, seen_rs_done = 0;
    int seen_msg_added = 0, seen_part_added = 0, seen_text_done = 0, seen_part_done = 0;
    int seen_fc_added = 0, seen_fc_delta = 0, seen_fc_done = 0, seen_item_done = 0;

    for (size_t i = 0; i < nev; i++) {
        const char *e = evs[i].event;
        if (strcmp(e, "response.reasoning_summary_part.added") == 0) seen_rs_added++;
        else if (strcmp(e, "response.reasoning_summary_text.delta") == 0) {
            const char *d = tripi_json_get_str(evs[i].data, "delta", "");
            tripi_jb_puts(&r_reasm, d);
        } else if (strcmp(e, "response.reasoning_summary_part.done") == 0) seen_rs_done++;
        else if (strcmp(e, "response.content_part.added") == 0) seen_part_added++;
        else if (strcmp(e, "response.output_text.delta") == 0) {
            const char *d = tripi_json_get_str(evs[i].data, "delta", "");
            tripi_jb_puts(&t_reasm, d);
        } else if (strcmp(e, "response.output_text.done") == 0) seen_text_done++;
        else if (strcmp(e, "response.content_part.done") == 0) seen_part_done++;
        else if (strcmp(e, "response.function_call_arguments.delta") == 0) seen_fc_delta++;
        else if (strcmp(e, "response.function_call_arguments.done") == 0) seen_fc_done++;
        else if (strcmp(e, "response.output_item.added") == 0) {
            const char *it = tripi_json_get_str(tripi_json_get(evs[i].data, "item"), "type", "");
            if (strcmp(it, "message") == 0) seen_msg_added++;
            if (strcmp(it, "function_call") == 0) seen_fc_added++;
        } else if (strcmp(e, "response.output_item.done") == 0) seen_item_done++;
    }

    CHECK(seen_rs_added == 1 && seen_rs_done == 1, "reasoning lifecycle");
    CHECK(seen_msg_added == 1 && seen_part_added == 1 && seen_text_done == 1 && seen_part_done == 1,
          "message lifecycle");
    CHECK(seen_fc_added == 2 && seen_fc_delta >= 2 && seen_fc_done == 2, "2 function calls lifecycle");
    CHECK(seen_item_done == 4, "4 output_item.done events");
    CHECK(strcmp(r_reasm.buf, "Thinking step") == 0, "reassembled reasoning exact");
    CHECK(strcmp(t_reasm.buf, "Calling tools:\n") == 0, "reassembled text exact");

    const TriPiJson *final_resp = tripi_json_get(evs[nev - 1u].data, "response");
    const TriPiJson *final_out  = tripi_json_get(final_resp, "output");
    CHECK(final_out && final_out->v.arr.len == 4u, "final response.output has 4 items");
    CHECK(tripi_json_get_i64(tripi_json_get(final_resp, "usage"), "output_tokens", 0) == 35,
          "final usage output_tokens");
    tripi_jb_free(&r_reasm);
    tripi_jb_free(&t_reasm);
    free_sse_events(evs, nev);
    http_test_resp_free(&r);

    /* 4b. Error AFTER headers committed -> emits response.failed, NEVER a 2nd HTTP status! */
    snprintf(mb.next_output, sizeof(mb.next_output), "Partial before error");
    mb.stream_chunk_size      = 7u;
    mb.fail_after_first_chunk = true;
    HttpTestResp rf = http_roundtrip(&router, "POST", "/v1/responses", NULL,
                                     "{\"model\":\"smolswarm-9b\",\"stream\":true,\"input\":\"Fail mid stream\"}");
    CHECK(rf.status == 200, "headers already sent 200");
    /* Ensure there is ONLY ONE HTTP/1.1 status line */
    const char *first_http = strstr(rf.raw, "HTTP/1.1 ");
    CHECK(first_http != NULL && strstr(first_http + 9, "HTTP/1.1 ") == NULL,
          "must NEVER send a second HTTP response after stream headers");
    ParsedSseEvent fevs[64];
    size_t nfev = parse_sse_frames(rf.body, rf.body_len, fevs, 64u);
    CHECK(nfev >= 4u && strcmp(fevs[nfev - 1u].event, "response.failed") == 0,
          "terminal event is response.failed");
    const TriPiJson *fresp = tripi_json_get(fevs[nfev - 1u].data, "response");
    CHECK(strcmp(tripi_json_get_str(fresp, "status", ""), "failed") == 0, "status=failed");
    CHECK(tripi_json_get(fresp, "error")->type == TRIPI_JSON_OBJECT, "error object populated");
    free_sse_events(fevs, nfev);
    http_test_resp_free(&rf);
    mb.fail_after_first_chunk = false;

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    printf("  [PASS] test_p5_streaming_ordered_sse\n");
}

/* ============================================================================
 * Test 5: Mid-Stream Disconnect & Cancellation (Uncommitted Turn NOT Persisted!)
 * ============================================================================ */

static void test_p5_p6_disconnect_and_cancel(const TriPiTokenizer *tok) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_cancel_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled  = true;
    scfg.clock_fn = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open store");

    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    /* 5a. Client disconnects mid-stream -> backend cancelled & nothing persisted! */
    snprintf(mb.next_output, sizeof(mb.next_output), "Chunk1Chunk2Chunk3");
    mb.stream_chunk_size       = 6u;
    mb.block_after_first_chunk = true;

    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    DispatchArg da = { &router, sv[1] };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, dispatch_thread_fn, &da) == 0, "pthread_create");

    const char *body = "{\"model\":\"smolswarm-9b\",\"stream\":true,\"store\":true,\"input\":\"Disconnect me\"}";
    char req_hdr[512];
    int rn = snprintf(req_hdr, sizeof(req_hdr),
                      "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                      "X-Tenant-Id: tenantA\r\nContent-Type: application/json\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
                      strlen(body), body);
    CHECK(send(sv[0], req_hdr, (size_t)rn, MSG_NOSIGNAL) == rn, "send disconnect req");

    /* Read initial headers + first event then abruptly close socket */
    char rbuf[2048];
    ssize_t got = recv(sv[0], rbuf, sizeof(rbuf), 0);
    CHECK(got > 0, "received initial SSE bytes");
    close(sv[0]);
    pthread_join(th, NULL);

    CHECK(mb.cancel_count >= 1, "disconnect triggered backend cancel()");
    TriPiResponseStoreStats st;
    tripi_response_store_get_stats(store, &st);
    CHECK(st.live_entries == 0u && st.total_puts == 0u,
          "disconnected uncommitted stream MUST NOT be persisted!");
    mb.block_after_first_chunk = false;

    /* 5b. Programmatic backend cancellation -> emits response.cancelled & NOT persisted! */
    mb.cancel_after_first_chunk = true;
    HttpTestResp rc = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", body);
    CHECK(rc.status == 200, "cancelled stream 200");
    ParsedSseEvent cevs[64];
    size_t ncev = parse_sse_frames(rc.body, rc.body_len, cevs, 64u);
    CHECK(ncev >= 4u && strcmp(cevs[ncev - 1u].event, "response.cancelled") == 0,
          "terminal event response.cancelled");
    free_sse_events(cevs, ncev);
    http_test_resp_free(&rc);

    tripi_response_store_get_stats(store, &st);
    CHECK(st.live_entries == 0u && st.total_puts == 0u,
          "cancelled response MUST NOT be persisted!");

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p5_p6_disconnect_and_cancel\n");
}

/* ============================================================================
 * Test 6: P6 Continuation Parity Across Cold Cache, Warm Cache & Process Restart
 * ============================================================================ */

static void test_p6_continuation_parity_cold_warm_restart(const TriPiTokenizer *tok) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_parity_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled  = true;
    scfg.clock_fn = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open parity store");

    TriPiPromptPrefixCache pcache;
    tripi_prompt_prefix_cache_init(&pcache);

    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", &pcache);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    const char *tools_json =
        "[{\"type\":\"function\",\"name\":\"lookup_doc\","
        "\"description\":\"Lookup a repository file by name\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}]";

    /* Turn 1: User asks question -> Assistant calls lookup_doc (with hidden <think>) */
    snprintf(mb.next_output, sizeof(mb.next_output),
             "<think>Hidden reasoning on turn 1.</think>\n"
             "<tool_call>\n<function=lookup_doc>\n<parameter=path>AGENTS.md</parameter>\n</function>\n</tool_call>");
    TriPiJsonBuf t1;
    tripi_jb_init(&t1, 512u);
    tripi_jb_printf(&t1,
        "{\"model\":\"smolswarm-9b\",\"instructions\":\"You are a precise TriPi engineering assistant.\","
        "\"tools\":%s,\"input\":\"Please inspect AGENTS.md for build commands.\"}", tools_json);
    HttpTestResp r1 = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", t1.buf);
    tripi_jb_free(&t1);
    CHECK(r1.status == 200, "Turn 1 200");
    TriPiJson *j1 = tripi_json_parse(r1.body, r1.body_len);
    const char *resp1_id = tripi_json_get_str(j1, "id", "");
    const TriPiJson *fc1 = tripi_json_at(tripi_json_get(j1, "output"), 1u);
    const char *call1_id = tripi_json_get_str(fc1, "call_id", "");
    const char *call1_args = tripi_json_get_str(fc1, "arguments", "");
    CHECK(tripi_response_store_id_valid(resp1_id) && call1_id[0], "resp1 & call1 valid");

    /* Turn 2: Continuation with function_call_output -> Assistant summarizes */
    snprintf(mb.next_output, sizeof(mb.next_output),
             "AGENTS.md specifies make ci-host and make ci-crosscheck.");
    TriPiJsonBuf t2;
    tripi_jb_init(&t2, 512u);
    tripi_jb_printf(&t2,
        "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\","
        "\"tools\":%s,"
        "\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"%s\","
          "\"output\":\"Run make ci-host and make ci-crosscheck.\"}]}",
        resp1_id, tools_json, call1_id);
    HttpTestResp r2 = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", t2.buf);
    tripi_jb_free(&t2);
    CHECKF(r2.status == 200, "Turn 2 200 got %d: %s", r2.status, r2.body ? r2.body : "");
    TriPiJson *j2 = tripi_json_parse(r2.body, r2.body_len);
    const char *resp2_id = tripi_json_get_str(j2, "id", "");
    CHECK(tripi_response_store_id_valid(resp2_id), "resp2 valid");

    /* Baseline: Explicit full-history Turn 3 (no previous_response_id, store:false) */
    snprintf(mb.next_output, sizeof(mb.next_output), "Use zig cc for AArch64.");
    TriPiJsonBuf exp3;
    tripi_jb_init(&exp3, 1024u);
    tripi_jb_puts(&exp3,
        "{\"model\":\"smolswarm-9b\",\"store\":false,"
        "\"instructions\":\"You are a precise TriPi engineering assistant.\",\"tools\":");
    tripi_jb_puts(&exp3, tools_json);
    tripi_jb_puts(&exp3,
        ",\"input\":["
          "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Please inspect AGENTS.md for build commands.\"},"
          "{\"type\":\"function_call\",\"call_id\":");
    tripi_jb_cstr(&exp3, call1_id);
    tripi_jb_puts(&exp3, ",\"name\":\"lookup_doc\",\"arguments\":");
    tripi_jb_cstr(&exp3, call1_args);
    tripi_jb_puts(&exp3, "},{\"type\":\"function_call_output\",\"call_id\":");
    tripi_jb_cstr(&exp3, call1_id);
    tripi_jb_puts(&exp3,
        ",\"output\":\"Run make ci-host and make ci-crosscheck.\"},"
        "{\"type\":\"message\",\"role\":\"assistant\",\"content\":\"AGENTS.md specifies make ci-host and make ci-crosscheck.\"},"
        "{\"type\":\"message\",\"role\":\"user\",\"content\":\"How do I cross-compile for AArch64?\"}]}");

    HttpTestResp rexp = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", exp3.buf);
    tripi_jb_free(&exp3);
    CHECK(rexp.status == 200, "Explicit Turn 3 200");
    char *exp_prompt = strdup(mb.last_rendered_prompt);
    int32_t exp_n_ids = mb.last_n_prompt;
    int32_t *exp_ids = (int32_t *)malloc((size_t)exp_n_ids * sizeof(int32_t));
    memcpy(exp_ids, mb.last_prompt_ids, (size_t)exp_n_ids * sizeof(int32_t));
    int32_t exp_prefix_len = mb.last_prefix_len;
    TriPiPrefixIdentity exp_prefix_id = mb.last_prefix_id;
    CHECK(exp_prefix_len >= TRIPI_PROMPT_MIN_PREFIX_TOKENS, "explicit split-prefix active (>=16)");
    http_test_resp_free(&rexp);

    TriPiJsonBuf cont3;
    tripi_jb_init(&cont3, 512u);
    tripi_jb_printf(&cont3,
        "{\"model\":\"smolswarm-9b\",\"store\":false,\"previous_response_id\":\"%s\","
        "\"tools\":%s,\"input\":\"How do I cross-compile for AArch64?\"}",
        resp2_id, tools_json);

    /* (A) Cold prefix cache continuation */
    tripi_prompt_prefix_cache_destroy(&pcache);
    tripi_prompt_prefix_cache_init(&pcache);
    uint64_t hits0 = 0u, misses0 = 0u;
    tripi_prompt_prefix_cache_stats(&pcache, &hits0, &misses0);
    CHECK(hits0 == 0u && misses0 == 0u, "cold cache starts empty");

    HttpTestResp rcold = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", cont3.buf);
    CHECK(rcold.status == 200, "Cold continuation 200");
    CHECK(strcmp(mb.last_rendered_prompt, exp_prompt) == 0, "COLD rendered_prompt byte-identical!");
    CHECK(mb.last_n_prompt == exp_n_ids &&
          memcmp(mb.last_prompt_ids, exp_ids, (size_t)exp_n_ids * sizeof(int32_t)) == 0,
          "COLD prompt_ids token-identical!");
    CHECK(mb.last_prefix_len == exp_prefix_len, "COLD prefix_len exact match!");
    CHECK(memcmp(&mb.last_prefix_id, &exp_prefix_id, sizeof(exp_prefix_id)) == 0,
          "COLD prefix_id exact match!");
    uint64_t hits1 = 0u, misses1 = 0u;
    tripi_prompt_prefix_cache_stats(&pcache, &hits1, &misses1);
    CHECK(misses1 == 1u, "cold cache recorded 1 miss");
    http_test_resp_free(&rcold);

    /* (B) Warm prefix cache continuation */
    HttpTestResp rwarm = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", cont3.buf);
    CHECK(rwarm.status == 200, "Warm continuation 200");
    CHECK(strcmp(mb.last_rendered_prompt, exp_prompt) == 0, "WARM rendered_prompt byte-identical!");
    CHECK(mb.last_n_prompt == exp_n_ids &&
          memcmp(mb.last_prompt_ids, exp_ids, (size_t)exp_n_ids * sizeof(int32_t)) == 0,
          "WARM prompt_ids token-identical!");
    CHECK(mb.last_prefix_len == exp_prefix_len, "WARM prefix_len exact match!");
    uint64_t hits2 = 0u, misses2 = 0u;
    tripi_prompt_prefix_cache_stats(&pcache, &hits2, &misses2);
    CHECK(hits2 == 1u, "warm cache recorded prefix hit!");
    http_test_resp_free(&rwarm);

    /* (C) Process restart: close store, reopen fresh store from disk! */
    tripi_responses_ctx_destroy(&rctx);
    tripi_response_store_close(store);
    store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "reopen store after restart");
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    /* Verify GET /v1/responses/{resp2_id} survived restart identically */
    char get_path[128];
    snprintf(get_path, sizeof(get_path), "/v1/responses/%s", resp2_id);
    HttpTestResp rget = http_roundtrip(&router, "GET", get_path, "tenantA", NULL);
    CHECK(rget.status == 200, "GET after restart -> 200");
    TriPiJson *jg = tripi_json_parse(rget.body, rget.body_len);
    CHECK(strcmp(tripi_json_get_str(jg, "id", ""), resp2_id) == 0, "GET id exact after restart");
    tripi_json_free(jg);
    http_test_resp_free(&rget);

    /* Continuation after restart matches explicit full history identically! */
    HttpTestResp rrest = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", cont3.buf);
    CHECK(rrest.status == 200, "Restart continuation 200");
    CHECK(strcmp(mb.last_rendered_prompt, exp_prompt) == 0, "RESTART rendered_prompt byte-identical!");
    CHECK(mb.last_n_prompt == exp_n_ids &&
          memcmp(mb.last_prompt_ids, exp_ids, (size_t)exp_n_ids * sizeof(int32_t)) == 0,
          "RESTART prompt_ids token-identical!");
    CHECK(mb.last_prefix_len == exp_prefix_len, "RESTART prefix_len exact match!");
    http_test_resp_free(&rrest);

    tripi_jb_free(&cont3);
    free(exp_prompt);
    free(exp_ids);
    tripi_json_free(j1);
    tripi_json_free(j2);
    http_test_resp_free(&r1);
    http_test_resp_free(&r2);
    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    tripi_prompt_prefix_cache_destroy(&pcache);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p6_continuation_parity_cold_warm_restart\n");
}

/* ============================================================================
 * Test 7: P6 Opt-Out, TTL Expiry, Branching (A->B & A->C) & Deletion
 * ============================================================================ */

static void test_p6_optout_ttl_branching_delete(const TriPiTokenizer *tok) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_branch_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    __atomic_store_n(&g_test_clock_sec, 1750000000LL, __ATOMIC_SEQ_CST);
    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled  = true;
    scfg.ttl_sec  = 60; /* 60s TTL */
    scfg.clock_fn = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open branch store");

    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    /* 7a. store:false opt-out even when store enabled */
    HttpTestResp ropt = http_roundtrip(&router, "POST", "/v1/responses", "tenantA",
                                       "{\"model\":\"smolswarm-9b\",\"store\":false,\"input\":\"Ephemeral\"}");
    CHECK(ropt.status == 200, "opt-out 200");
    TriPiJson *jopt = tripi_json_parse(ropt.body, ropt.body_len);
    const char *opt_id = tripi_json_get_str(jopt, "id", "");
    CHECK(tripi_json_get_bool(jopt, "store", true) == false, "response echoes store:false");
    char path[128];
    snprintf(path, sizeof(path), "/v1/responses/%s", opt_id);
    HttpTestResp rget0 = http_roundtrip(&router, "GET", path, "tenantA", NULL);
    CHECK(rget0.status == 404, "opt-out response NOT persisted (GET 404)");
    http_test_resp_free(&rget0);
    tripi_json_free(jopt);
    http_test_resp_free(&ropt);

    /* 7b. Branching continuations: A -> B and A -> C from the SAME parent A! */
    snprintf(mb.next_output, sizeof(mb.next_output), "Root reply A");
    HttpTestResp rA = http_roundtrip(&router, "POST", "/v1/responses", "tenantA",
                                     "{\"model\":\"smolswarm-9b\",\"input\":\"Root prompt A\"}");
    CHECK(rA.status == 200, "Turn A 200");
    TriPiJson *jA = tripi_json_parse(rA.body, rA.body_len);
    char idA[80];
    snprintf(idA, sizeof(idA), "%s", tripi_json_get_str(jA, "id", ""));
    tripi_json_free(jA);
    http_test_resp_free(&rA);

    char b_body[256], c_body[256];
    snprintf(b_body, sizeof(b_body),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Branch B question\"}", idA);
    snprintf(c_body, sizeof(c_body),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Branch C question\"}", idA);

    snprintf(mb.next_output, sizeof(mb.next_output), "Reply B");
    HttpTestResp rB = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", b_body);
    CHECK(rB.status == 200, "Branch B 200");
    CHECK(strstr(mb.last_rendered_prompt, "Root prompt A") != NULL &&
          strstr(mb.last_rendered_prompt, "Branch B question") != NULL, "Branch B has A+B");
    TriPiJson *jB = tripi_json_parse(rB.body, rB.body_len);
    char idB[80];
    snprintf(idB, sizeof(idB), "%s", tripi_json_get_str(jB, "id", ""));
    tripi_json_free(jB);
    http_test_resp_free(&rB);

    snprintf(mb.next_output, sizeof(mb.next_output), "Reply C");
    HttpTestResp rC = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", c_body);
    CHECK(rC.status == 200, "Branch C 200");
    CHECK(strstr(mb.last_rendered_prompt, "Root prompt A") != NULL &&
          strstr(mb.last_rendered_prompt, "Branch C question") != NULL &&
          strstr(mb.last_rendered_prompt, "Branch B question") == NULL,
          "Branch C has A+C and NEVER leaks B!");
    TriPiJson *jC = tripi_json_parse(rC.body, rC.body_len);
    char idC[80];
    snprintf(idC, sizeof(idC), "%s", tripi_json_get_str(jC, "id", ""));
    tripi_json_free(jC);
    http_test_resp_free(&rC);

    /* 7c. DELETE B -> prevents continuing from B */
    snprintf(path, sizeof(path), "/v1/responses/%s", idB);
    HttpTestResp rdelB = http_roundtrip(&router, "DELETE", path, "tenantA", NULL);
    CHECK(rdelB.status == 200, "DELETE B -> 200");
    TriPiJson *jdelB = tripi_json_parse(rdelB.body, rdelB.body_len);
    CHECK(tripi_json_get_bool(jdelB, "deleted", false) == true, "deleted:true");
    tripi_json_free(jdelB);
    http_test_resp_free(&rdelB);

    char contB[256];
    snprintf(contB, sizeof(contB),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"After del B\"}", idB);
    HttpTestResp rAfterB = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", contB);
    CHECK(rAfterB.status == 404, "Deleted B returns 404");
    http_test_resp_free(&rAfterB);

    /* 7d. DELETE ancestor A -> continuing from child C detects BROKEN_CHAIN (400)! */
    snprintf(path, sizeof(path), "/v1/responses/%s", idA);
    HttpTestResp rdelA = http_roundtrip(&router, "DELETE", path, "tenantA", NULL);
    CHECK(rdelA.status == 200, "DELETE A -> 200");
    http_test_resp_free(&rdelA);

    char contC[256];
    snprintf(contC, sizeof(contC),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"After del A\"}", idC);
    HttpTestResp rAfterA = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", contC);
    CHECKF(rAfterA.status == 400, "broken ancestor chain returns 400 got %d", rAfterA.status);
    CHECK(strstr(rAfterA.body, "broken_continuation_chain") != NULL, "broken_continuation_chain code");
    http_test_resp_free(&rAfterA);

    /* 7e. TTL expiry: advance clock past 60s -> GET and continuation fail! */
    HttpTestResp rD = http_roundtrip(&router, "POST", "/v1/responses", "tenantA",
                                     "{\"model\":\"smolswarm-9b\",\"input\":\"TTL item\"}");
    CHECK(rD.status == 200, "Turn D 200");
    TriPiJson *jD = tripi_json_parse(rD.body, rD.body_len);
    char idD[80];
    snprintf(idD, sizeof(idD), "%s", tripi_json_get_str(jD, "id", ""));
    tripi_json_free(jD);
    http_test_resp_free(&rD);

    __atomic_store_n(&g_test_clock_sec, 1750000100LL, __ATOMIC_SEQ_CST); /* +100s > 60s TTL */
    snprintf(path, sizeof(path), "/v1/responses/%s", idD);
    HttpTestResp rgetD = http_roundtrip(&router, "GET", path, "tenantA", NULL);
    CHECK(rgetD.status == 404, "expired GET returns 404");
    http_test_resp_free(&rgetD);

    char contD[256];
    snprintf(contD, sizeof(contD),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Late follow up\"}", idD);
    HttpTestResp rContD = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", contD);
    CHECK(rContD.status == 404, "expired continuation returns 404");
    http_test_resp_free(&rContD);

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p6_optout_ttl_branching_delete\n");
}

/* ============================================================================
 * Test 8: P6 Model/Config Mismatch, Cross-Tenant 404 Isolation & Integrity Guards
 * ============================================================================ */

static void test_p6_mismatch_cross_tenant_and_guards(const TriPiTokenizer *tok) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_iso_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    __atomic_store_n(&g_test_clock_sec, 1750000000LL, __ATOMIC_SEQ_CST);
    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled   = true;
    scfg.max_depth = 3u;
    scfg.clock_fn  = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open iso store");

    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    /* Tenant A creates respA on smolswarm-9b */
    HttpTestResp rA = http_roundtrip(&router, "POST", "/v1/responses", "tenantA",
                                     "{\"model\":\"smolswarm-9b\",\"input\":\"Secret tenant A data\"}");
    CHECK(rA.status == 200, "tenantA Turn 1 200");
    TriPiJson *jA = tripi_json_parse(rA.body, rA.body_len);
    char idA[80];
    snprintf(idA, sizeof(idA), "%s", tripi_json_get_str(jA, "id", ""));
    tripi_json_free(jA);
    http_test_resp_free(&rA);

    /* Cross-tenant isolation: Tenant B MUST get 404 on GET, DELETE, and continuation (even w/ alt-model!) */
    char pathA[128];
    snprintf(pathA, sizeof(pathA), "/v1/responses/%s", idA);
    HttpTestResp gB = http_roundtrip(&router, "GET", pathA, "tenantB", NULL);
    CHECK(gB.status == 404 && strstr(gB.body, "response_not_found") != NULL, "cross-tenant GET -> 404");
    http_test_resp_free(&gB);

    HttpTestResp dB = http_roundtrip(&router, "DELETE", pathA, "tenantB", NULL);
    CHECK(dB.status == 404 && strstr(dB.body, "response_not_found") != NULL, "cross-tenant DELETE -> 404");
    http_test_resp_free(&dB);

    char cross_cont[256];
    snprintf(cross_cont, sizeof(cross_cont),
             "{\"model\":\"alt-model\",\"previous_response_id\":\"%s\",\"input\":\"Steal history\"}", idA);
    HttpTestResp cB = http_roundtrip(&router, "POST", "/v1/responses", "tenantB", cross_cont);
    CHECK(cB.status == 404 && strstr(cB.body, "response_not_found") != NULL,
          "cross-tenant continuation -> 404 (never leaks model mismatch!)");
    http_test_resp_free(&cB);

    /* Same tenant A: model change -> 400 model_mismatch */
    HttpTestResp mMis = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", cross_cont);
    CHECK(mMis.status == 400 && strstr(mMis.body, "model_mismatch") != NULL,
          "same-tenant model mismatch -> 400");
    http_test_resp_free(&mMis);

    /* Same tenant A: config_digest change -> 400 config_mismatch */
    snprintf(mb.extra_cfg_digest, sizeof(mb.extra_cfg_digest), "lora_adapter_v2");
    char same_cont[256];
    snprintf(same_cont, sizeof(same_cont),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Next\"}", idA);
    HttpTestResp cMis = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", same_cont);
    CHECK(cMis.status == 400 && strstr(cMis.body, "config_mismatch") != NULL,
          "config_digest mismatch -> 400");
    http_test_resp_free(&cMis);
    mb.extra_cfg_digest[0] = '\0';

    /* Max depth & token budget checks via direct reconstruct_chain */
    TriPiPromptModelCtx mctx;
    make_model_ctx(&mctx, tok, "smolswarm-9b", mb.model_fp, 4096);
    char cfg_hex[TRIPI_SHA256_HEX];
    tripi_responses_compute_config_digest(&mctx, "", cfg_hex);

    /* Build chain of depth 3: A -> A2 -> A3 */
    HttpTestResp rA2 = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", same_cont);
    CHECK(rA2.status == 200, "A2 ok");
    TriPiJson *jA2 = tripi_json_parse(rA2.body, rA2.body_len);
    char idA2[80];
    snprintf(idA2, sizeof(idA2), "%s", tripi_json_get_str(jA2, "id", ""));
    tripi_json_free(jA2);
    http_test_resp_free(&rA2);

    char contA2[256];
    snprintf(contA2, sizeof(contA2),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Turn 3\"}", idA2);
    HttpTestResp rA3 = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", contA2);
    CHECK(rA3.status == 200, "A3 ok");
    TriPiJson *jA3 = tripi_json_parse(rA3.body, rA3.body_len);
    char idA3[80];
    snprintf(idA3, sizeof(idA3), "%s", tripi_json_get_str(jA3, "id", ""));
    tripi_json_free(jA3);
    http_test_resp_free(&rA3);

    TriPiResponseChain ch;
    /* Depth limit 2 on depth-3 chain -> DEPTH_EXCEEDED */
    CHECK(tripi_response_store_reconstruct_chain(store, "tenantA", "smolswarm-9b", cfg_hex,
                                                 idA3, 2u, 0, &ch, NULL, 0u) ==
          TRIPI_RESP_STORE_ERR_DEPTH_EXCEEDED, "max_depth guard");

    /* Token budget 5 on depth-3 chain -> TOKEN_BUDGET */
    CHECK(tripi_response_store_reconstruct_chain(store, "tenantA", "smolswarm-9b", cfg_hex,
                                                 idA3, 10u, 5, &ch, NULL, 0u) ==
          TRIPI_RESP_STORE_ERR_TOKEN_BUDGET, "token budget guard");

    /* Self-parent cycle rejected on put */
    TriPiJson *empty_arr = tripi_json_parse("[]", 2u);
    TriPiResponseStorePut cyc;
    memset(&cyc, 0, sizeof(cyc));
    cyc.response_id        = "resp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    cyc.tenant_id          = "tenantA";
    cyc.model_id           = "smolswarm-9b";
    cyc.config_digest      = cfg_hex;
    cyc.parent_response_id = "resp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    cyc.input_msgs         = empty_arr;
    cyc.output_msgs        = empty_arr;
    cyc.response_json      = "{}";
    cyc.response_json_len  = 2u;
    CHECK(tripi_response_store_put(store, &cyc, NULL, 0u) == TRIPI_RESP_STORE_ERR_CYCLE,
          "self-cycle rejected");
    tripi_json_free(empty_arr);

    /* Corrupt a file on disk (flip payload byte) -> checksum catches it cleanly! */
    char disk_path[512];
    snprintf(disk_path, sizeof(disk_path), "%s/%s.tresp", sdir, idA3);
    int fd = open(disk_path, O_RDWR);
    CHECK(fd >= 0, "open tresp for tamper test");
    uint8_t b = 0u;
    CHECK(pread(fd, &b, 1u, 140) == 1, "pread payload byte");
    b ^= 0xFFu;
    CHECK(pwrite(fd, &b, 1u, 140) == 1, "pwrite tampered byte");
    close(fd);

    CHECK(tripi_response_store_reconstruct_chain(store, "tenantA", "smolswarm-9b", cfg_hex,
                                                 idA3, 10u, 0, &ch, NULL, 0u) ==
          TRIPI_RESP_STORE_ERR_CORRUPT, "tampered checksum detected");

    /* Drop an orphan .tmp file and reopen -> swept cleanly, corrupt file skipped! */
    char orphan[512];
    snprintf(orphan, sizeof(orphan), "%s/.tmp.orphan.1", sdir);
    FILE *of = fopen(orphan, "wb");
    CHECK(of != NULL, "create orphan");
    fputs("partial", of);
    fclose(of);

    tripi_responses_ctx_destroy(&rctx);
    tripi_response_store_close(store);
    store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "reopen after tamper/orphan");
    TriPiResponseStoreStats st;
    tripi_response_store_get_stats(store, &st);
    CHECK(st.total_orphans_swept == 1u, "orphan swept");
    CHECK(st.total_corrupt_skipped == 1u, "corrupt skipped");
    CHECK(st.live_entries == 2u, "2 healthy records retained (A and A2)");

    mock_backend_destroy(&mb);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p6_mismatch_cross_tenant_and_guards\n");
}

/* ============================================================================
 * Test 9: No Duplicate Tool Results & No Hidden Reasoning / Recall Leak
 * ============================================================================ */

static void test_p6_no_dup_tools_no_privacy_leaks(const TriPiTokenizer *tok) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_priv_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled  = true;
    scfg.clock_fn = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open priv store");

    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    /* Inject private recall evidence via P1 recall_evidence hook! */
    mb.inject_recall_text = "PRIVATE_RECALL_EVIDENCE_DO_NOT_PERSIST";
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    /* Turn 1: User input contains provenance-tagged recall & hidden think; model outputs hidden think + tool call */
    snprintf(mb.next_output, sizeof(mb.next_output),
             "<think>SECRET_HIDDEN_REASONING_TOKEN</think>\n"
             "<tool_call>\n<function=ping>\n<parameter=host>db1</parameter>\n</function>\n</tool_call>");
    const char *req1 =
        "{\"model\":\"smolswarm-9b\","
        "\"tools\":[{\"type\":\"function\",\"name\":\"ping\",\"parameters\":{\"type\":\"object\",\"properties\":{\"host\":{\"type\":\"string\"}}}}],"
        "\"input\":\"<tripi_recall>INJECTED_TAG_BLOCK</tripi_recall>\\n"
          "<!-- tripi:recall:start -->COMMENT_RECALL<!-- tripi:recall:end -->\\n"
          "<think>USER_HIDDEN_THINK</think>Ping db1 please.\"}";
    HttpTestResp r1 = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", req1);
    CHECK(r1.status == 200, "priv Turn 1 200");
    TriPiJson *j1 = tripi_json_parse(r1.body, r1.body_len);
    char id1[80], call1[80];
    snprintf(id1, sizeof(id1), "%s", tripi_json_get_str(j1, "id", ""));
    const TriPiJson *fc1 = tripi_json_at(tripi_json_get(j1, "output"), 1u);
    snprintf(call1, sizeof(call1), "%s", tripi_json_get_str(fc1, "call_id", ""));
    tripi_json_free(j1);
    http_test_resp_free(&r1);

    /* Turn 2: Answer call1 */
    mb.inject_recall_text = NULL;
    snprintf(mb.next_output, sizeof(mb.next_output), "db1 responded in 2ms.");
    char req2[512];
    snprintf(req2, sizeof(req2),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\","
             "\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"%s\",\"output\":\"RTT=2ms\"}]}",
             id1, call1);
    HttpTestResp r2 = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", req2);
    CHECK(r2.status == 200, "priv Turn 2 200");
    /* Verify Turn 2 reconstructed prompt contains clean user text & ZERO leaked reasoning/recall! */
    CHECK(strstr(mb.last_rendered_prompt, "Ping db1 please.") != NULL, "clean user text preserved");
    CHECK(strstr(mb.last_rendered_prompt, "PRIVATE_RECALL_EVIDENCE_DO_NOT_PERSIST") == NULL,
          "P1 recall_evidence NEVER persisted");
    CHECK(strstr(mb.last_rendered_prompt, "INJECTED_TAG_BLOCK") == NULL,
          "<tripi_recall> stripped before storage");
    CHECK(strstr(mb.last_rendered_prompt, "COMMENT_RECALL") == NULL,
          "<!-- tripi:recall:start --> stripped before storage");
    CHECK(strstr(mb.last_rendered_prompt, "SECRET_HIDDEN_REASONING_TOKEN") == NULL,
          "assistant hidden reasoning NEVER leaked into continuation prompt");
    CHECK(strstr(mb.last_rendered_prompt, "USER_HIDDEN_THINK") == NULL,
          "hidden think tag stripped");

    TriPiJson *j2 = tripi_json_parse(r2.body, r2.body_len);
    char id2[80];
    snprintf(id2, sizeof(id2), "%s", tripi_json_get_str(j2, "id", ""));
    tripi_json_free(j2);
    http_test_resp_free(&r2);

    /* Turn 3a: Resending IDENTICAL function_call_output(call1, "RTT=2ms") is deduplicated! */
    snprintf(mb.next_output, sizeof(mb.next_output), "All green.");
    char req3_dup[512];
    snprintf(req3_dup, sizeof(req3_dup),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\","
             "\"input\":["
               "{\"type\":\"function_call_output\",\"call_id\":\"%s\",\"output\":\"RTT=2ms\"},"
               "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Confirm status\"}"
             "]}", id2, call1);
    HttpTestResp r3 = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", req3_dup);
    CHECK(r3.status == 200, "idempotent resent tool output succeeds");
    const char *first_rtt = strstr(mb.last_rendered_prompt, "RTT=2ms");
    CHECK(first_rtt != NULL && strstr(first_rtt + 7, "RTT=2ms") == NULL,
          "tool output MUST appear exactly ONCE (zero duplication!)");
    http_test_resp_free(&r3);

    /* Turn 3b: Conflicting duplicate function_call_output for call1 -> 400! */
    char req3_conflict[512];
    snprintf(req3_conflict, sizeof(req3_conflict),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\","
             "\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"%s\",\"output\":\"RTT=999ms\"}]}",
             id2, call1);
    HttpTestResp r3c = http_roundtrip(&router, "POST", "/v1/responses", "tenantA", req3_conflict);
    CHECK(r3c.status == 400 && strstr(r3c.body, "duplicate_tool_output") != NULL,
          "conflicting duplicate tool output rejected 400");
    http_test_resp_free(&r3c);

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p6_no_dup_tools_no_privacy_leaks\n");
}

/* ============================================================================
 * Test 10: P6 Per-Tenant & Global Byte Quota FIFO Eviction (Across Restart)
 * ============================================================================ */

static void test_p6_byte_quota_fifo_eviction(void) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_quota_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    __atomic_store_n(&g_test_clock_sec, 1750000000LL, __ATOMIC_SEQ_CST);
    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled          = true;
    scfg.tenant_max_bytes = 2000u; /* ~2 records per tenant */
    scfg.global_max_bytes = 3200u; /* ~3 records total across tenants */
    scfg.max_record_bytes = 1800u;
    scfg.clock_fn         = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open quota store");

    TriPiJson *in_m  = tripi_json_parse("[{\"role\":\"user\",\"content\":\"hello\"}]", 35u);
    TriPiJson *out_m = tripi_json_parse("[{\"role\":\"assistant\",\"content\":\"world\"}]", 40u);
    const char *cfg_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    /* Build ~600-byte response JSON payload so each record is ~900 bytes */
    char pad[401];
    memset(pad, 'x', 400u);
    pad[400] = '\0';
    char rjson[600];
    int rjlen = snprintf(rjson, sizeof(rjson), "{\"id\":\"r\",\"pad\":\"%s\"}", pad);

    const char *ids[5] = {
        "resp_10000000000000000000000000000001", /* t1 #1 */
        "resp_10000000000000000000000000000002", /* t1 #2 */
        "resp_10000000000000000000000000000003", /* t1 #3 -> evicts t1 #1 (tenant FIFO!) */
        "resp_20000000000000000000000000000001", /* t2 #1 -> triggers global FIFO evicting t1 #2! */
        "resp_20000000000000000000000000000002", /* t2 #2 -> triggers global FIFO evicting t1 #3! */
    };
    const char *tenants[5] = { "t1", "t1", "t1", "t2", "t2" };

    for (int i = 0; i < 3; i++) {
        TriPiResponseStorePut p;
        memset(&p, 0, sizeof(p));
        p.response_id       = ids[i];
        p.tenant_id         = tenants[i];
        p.model_id          = "m1";
        p.config_digest     = cfg_hex;
        p.turn_tokens       = 10;
        p.input_msgs        = in_m;
        p.output_msgs       = out_m;
        p.response_json     = rjson;
        p.response_json_len = (size_t)rjlen;
        CHECK(tripi_response_store_put(store, &p, NULL, 0u) == TRIPI_RESP_STORE_OK, "put t1");
    }

    TriPiResponseStoreRecord rec;
    CHECK(tripi_response_store_get(store, "t1", ids[0], &rec, NULL, 0u) == TRIPI_RESP_STORE_ERR_NOT_FOUND,
          "t1 #1 evicted by per-tenant FIFO");
    CHECK(tripi_response_store_get(store, "t1", ids[1], &rec, NULL, 0u) == TRIPI_RESP_STORE_OK,
          "t1 #2 kept");
    tripi_response_store_record_free(&rec);
    CHECK(tripi_response_store_get(store, "t1", ids[2], &rec, NULL, 0u) == TRIPI_RESP_STORE_OK,
          "t1 #3 kept");
    tripi_response_store_record_free(&rec);

    /* Reopen store and insert t2 #1 and t2 #2 to verify FIFO order persists across restart! */
    tripi_response_store_close(store);
    store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "reopen quota store");

    for (int i = 3; i < 5; i++) {
        TriPiResponseStorePut p;
        memset(&p, 0, sizeof(p));
        p.response_id       = ids[i];
        p.tenant_id         = tenants[i];
        p.model_id          = "m1";
        p.config_digest     = cfg_hex;
        p.turn_tokens       = 10;
        p.input_msgs        = in_m;
        p.output_msgs       = out_m;
        p.response_json     = rjson;
        p.response_json_len = (size_t)rjlen;
        CHECK(tripi_response_store_put(store, &p, NULL, 0u) == TRIPI_RESP_STORE_OK, "put t2");
    }

    TriPiResponseStoreStats st;
    tripi_response_store_get_stats(store, &st);
    CHECK(st.total_bytes <= scfg.global_max_bytes, "global byte quota respected");
    CHECK(tripi_response_store_tenant_bytes(store, "t1") <= scfg.tenant_max_bytes, "t1 quota respected");
    CHECK(tripi_response_store_tenant_bytes(store, "t2") <= scfg.tenant_max_bytes, "t2 quota respected");
    CHECK(tripi_response_store_get(store, "t1", ids[1], &rec, NULL, 0u) == TRIPI_RESP_STORE_ERR_NOT_FOUND,
          "oldest surviving t1 #2 evicted globally first after restart");

    /* Oversized single record rejected with TOO_LARGE without wiping existing records */
    size_t live_before = st.live_entries;
    char big[2200];
    memset(big, 'z', 2100u);
    big[2100] = '\0';
    char big_json[2300];
    int blen = snprintf(big_json, sizeof(big_json), "{\"big\":\"%s\"}", big);
    TriPiResponseStorePut pbig;
    memset(&pbig, 0, sizeof(pbig));
    pbig.response_id       = "resp_99999999999999999999999999999999";
    pbig.tenant_id         = "t2";
    pbig.model_id          = "m1";
    pbig.config_digest     = cfg_hex;
    pbig.input_msgs        = in_m;
    pbig.output_msgs       = out_m;
    pbig.response_json     = big_json;
    pbig.response_json_len = (size_t)blen;
    CHECK(tripi_response_store_put(store, &pbig, NULL, 0u) == TRIPI_RESP_STORE_ERR_TOO_LARGE,
          "oversized record rejected TOO_LARGE");
    tripi_response_store_get_stats(store, &st);
    CHECK(st.live_entries == live_before, "oversized rejection did NOT wipe live records");

    tripi_json_free(in_m);
    tripi_json_free(out_m);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p6_byte_quota_fifo_eviction\n");
}

/* ============================================================================
 * Test 11: Concurrent 8-Thread TSan Stress Test
 * ============================================================================ */

typedef struct {
    TriPiResponseStore *store;
    int                 tid;
    const char         *cfg_hex;
} StressArg;

static void *stress_worker(void *varg) {
    StressArg *a = (StressArg *)varg;
    char tenant[32];
    snprintf(tenant, sizeof(tenant), "tenant_%d", a->tid % 4);
    char other_tenant[32];
    snprintf(other_tenant, sizeof(other_tenant), "tenant_%d", (a->tid + 1) % 4);

    TriPiJson *in_m  = tripi_json_parse("[{\"role\":\"user\",\"content\":\"ping\"}]", 34u);
    TriPiJson *out_m = tripi_json_parse("[{\"role\":\"assistant\",\"content\":\"pong\"}]", 39u);
    CHECK(in_m && out_m, "stress msgs");

    char prev_id[TRIPI_RESP_STORE_ID_MAX_LEN] = {0};
    for (int iter = 0; iter < 25; iter++) {
        char rid[TRIPI_RESP_STORE_ID_MAX_LEN];
        CHECK(tripi_response_store_generate_id("resp_", rid, sizeof(rid)) == 0, "gen id");

        char rjson[256];
        int rlen = snprintf(rjson, sizeof(rjson),
                            "{\"id\":\"%s\",\"object\":\"response\",\"status\":\"completed\"}", rid);

        TriPiResponseStorePut put;
        memset(&put, 0, sizeof(put));
        put.response_id        = rid;
        put.tenant_id          = tenant;
        put.model_id           = "m-stress";
        put.config_digest      = a->cfg_hex;
        put.parent_response_id = (iter % 3 != 0 && prev_id[0]) ? prev_id : NULL;
        put.turn_tokens        = 16;
        put.input_msgs         = in_m;
        put.output_msgs        = out_m;
        put.response_json      = rjson;
        put.response_json_len  = (size_t)rlen;

        TriPiRespStoreStatus ps = tripi_response_store_put(a->store, &put, NULL, 0u);
        /* Under heavy concurrent FIFO eviction, parent may have been evicted between turns */
        CHECK(ps == TRIPI_RESP_STORE_OK || ps == TRIPI_RESP_STORE_ERR_NOT_FOUND, "stress put status");
        if (ps == TRIPI_RESP_STORE_OK) {
            TriPiResponseStoreRecord rec;
            TriPiRespStoreStatus gs = tripi_response_store_get(a->store, tenant, rid, &rec, NULL, 0u);
            if (gs == TRIPI_RESP_STORE_OK) tripi_response_store_record_free(&rec);

            /* Cross-tenant get MUST ALWAYS be NOT_FOUND */
            CHECK(tripi_response_store_get(a->store, other_tenant, rid, &rec, NULL, 0u) ==
                  TRIPI_RESP_STORE_ERR_NOT_FOUND, "stress cross-tenant miss");

            TriPiResponseChain ch;
            TriPiRespStoreStatus rs = tripi_response_store_reconstruct_chain(
                a->store, tenant, "m-stress", a->cfg_hex, rid, 16u, 4096, &ch, NULL, 0u);
            if (rs == TRIPI_RESP_STORE_OK) tripi_response_chain_free(&ch);

            if (iter % 5 == 4) {
                (void)tripi_response_store_delete(a->store, tenant, rid, NULL, 0u);
                prev_id[0] = '\0';
            } else {
                snprintf(prev_id, sizeof(prev_id), "%s", rid);
            }
        } else {
            prev_id[0] = '\0';
        }

        if (iter % 7 == 0) {
            TriPiResponseStoreStats st;
            tripi_response_store_get_stats(a->store, &st);
            (void)tripi_response_store_purge_expired(a->store);
        }
    }

    tripi_json_free(in_m);
    tripi_json_free(out_m);
    return NULL;
}

static void test_p6_concurrent_tsan_stress(void) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_tsan_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled          = true;
    scfg.disable_fsync    = true; /* fast high-contention concurrency under TSan */
    scfg.tenant_max_bytes = 8192u;
    scfg.global_max_bytes = 24576u;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open stress store");

    const char *cfg_hex = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
    pthread_t ths[8];
    StressArg args[8];
    for (int i = 0; i < 8; i++) {
        args[i].store   = store;
        args[i].tid     = i;
        args[i].cfg_hex = cfg_hex;
        CHECK(pthread_create(&ths[i], NULL, stress_worker, &args[i]) == 0, "create stress worker");
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(ths[i], NULL);
    }

    TriPiResponseStoreStats st;
    tripi_response_store_get_stats(store, &st);
    CHECK(st.total_puts > 50u && st.total_cross_tenant_misses > 0u, "stress executed cleanly");
    CHECK(st.total_bytes <= scfg.global_max_bytes, "post-stress global quota holds");

    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p6_concurrent_tsan_stress (puts=%llu, evict_t=%llu, evict_g=%llu)\n",
           (unsigned long long)st.total_puts,
           (unsigned long long)st.total_evictions_tenant,
           (unsigned long long)st.total_evictions_global);
}

/* ============================================================================
 * Test 12: Streaming Persistence + Fragmented Tool Args + Schema Content Filter + Path Safety
 * ============================================================================ */

static void direct_sse_sink(const char *data, size_t len, void *user) {
    TriPiJsonBuf *jb = (TriPiJsonBuf *)user;
    if (jb && data && len > 0u) tripi_jb_raw(jb, data, len);
}

static void test_p5_p6_stream_persist_frag_args_and_schema(const TriPiTokenizer *tok) {
    /* 12a. Direct TriPiResponsesStream multi-chunk fragmented function_call_arguments.delta + incomplete */
    TriPiResponsesParsedReq parsed;
    TriPiResponsesError err;
    const char *rq = "{\"model\":\"smolswarm-9b\",\"stream\":true,\"input\":\"Run tool\"}";
    CHECK(tripi_responses_parse_request(rq, strlen(rq), false, &parsed, &err) == 0, "parse stream req");

    TriPiJsonBuf sse_buf;
    tripi_jb_init(&sse_buf, 1024u);
    TriPiResponsesStream *st = tripi_responses_stream_create(
        &parsed, "resp_11111111111111111111111111111111", "smolswarm-9b", 1750000000LL,
        direct_sse_sink, &sse_buf);
    CHECK(st != NULL && tripi_responses_stream_begin(st) == 0, "stream begin");

    TriPiPromptDelta d;
    memset(&d, 0, sizeof(d));
    d.kind = TRIPI_PROMPT_DELTA_TOOL_HEAD;
    d.tool_index = 0;
    d.name = "run_query";
    CHECK(tripi_responses_stream_on_delta(st, &d) == 0, "tool head");

    const char *arg_frags[] = { "{", "\"sql\":", "\"SELECT 1\"", "}" };
    for (size_t i = 0; i < 4u; i++) {
        memset(&d, 0, sizeof(d));
        d.kind = TRIPI_PROMPT_DELTA_TOOL_ARGS;
        d.tool_index = 0;
        d.data = arg_frags[i];
        d.len  = strlen(arg_frags[i]);
        CHECK(tripi_responses_stream_on_delta(st, &d) == 0, "frag tool arg");
    }
    CHECK(tripi_responses_stream_complete(st, TRIPI_RESP_STATUS_INCOMPLETE,
                                          "max_output_tokens", NULL, NULL,
                                          20, 4, 15, 0) == 0, "stream incomplete");

    ParsedSseEvent evs[32];
    size_t nev = parse_sse_frames(sse_buf.buf, sse_buf.len, evs, 32u);
    /* created, in_progress, item.added, 4x args.delta, args.done, item.done, incomplete = 10 events */
    CHECKF(nev == 10u, "expected 10 fragmented tool events got %zu", nev);
    CHECK(strcmp(evs[3].event, "response.function_call_arguments.delta") == 0, "delta 1");
    CHECK(strcmp(evs[6].event, "response.function_call_arguments.delta") == 0, "delta 4");
    CHECK(strcmp(evs[7].event, "response.function_call_arguments.done") == 0, "args.done");
    CHECK(strcmp(tripi_json_get_str(evs[7].data, "arguments", ""), "{\"sql\":\"SELECT 1\"}") == 0,
          "reassembled fragmented args exact");
    CHECK(strcmp(evs[9].event, "response.incomplete") == 0, "terminal response.incomplete");
    free_sse_events(evs, nev);
    tripi_responses_stream_destroy(st);
    tripi_jb_free(&sse_buf);
    tripi_responses_parsed_req_free(&parsed);

    /* 12b. Completed streaming turn persists cleanly to P6 store & continues on Turn 2! */
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_spersist_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled   = true;
    scfg.max_depth = 2u;
    scfg.clock_fn  = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open stream-persist store");

    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    snprintf(mb.next_output, sizeof(mb.next_output), "<think>Plan</think>\nStreamed Turn 1 reply.");
    mb.stream_chunk_size = 3u;
    HttpTestResp rs1 = http_roundtrip(&router, "POST", "/v1/responses", "tenantS",
                                      "{\"model\":\"smolswarm-9b\",\"stream\":true,\"store\":true,\"input\":\"Stream turn 1\"}");
    CHECK(rs1.status == 200, "stream turn 1 -> 200");
    ParsedSseEvent s1evs[64];
    size_t ns1 = parse_sse_frames(rs1.body, rs1.body_len, s1evs, 64u);
    CHECK(ns1 >= 5u && strcmp(s1evs[ns1 - 1u].event, "response.completed") == 0, "stream 1 completed");
    const TriPiJson *sr1 = tripi_json_get(s1evs[ns1 - 1u].data, "response");
    char sid1[80];
    snprintf(sid1, sizeof(sid1), "%s", tripi_json_get_str(sr1, "id", ""));
    CHECK(tripi_response_store_id_valid(sid1), "streamed resp id valid");
    free_sse_events(s1evs, ns1);
    http_test_resp_free(&rs1);

    /* GET streamed response from store */
    char gpath[128];
    snprintf(gpath, sizeof(gpath), "/v1/responses/%s", sid1);
    HttpTestResp rgs = http_roundtrip(&router, "GET", gpath, "tenantS", NULL);
    CHECK(rgs.status == 200 && strstr(rgs.body, "Streamed Turn 1 reply.") != NULL,
          "streamed response persisted & readable via GET");
    http_test_resp_free(&rgs);

    /* Continue from streamed response on Turn 2, then verify depth=2 cap blocks Turn 4! */
    snprintf(mb.next_output, sizeof(mb.next_output), "Turn 2 reply.");
    mb.stream_chunk_size = 0u;
    char t2body[256];
    snprintf(t2body, sizeof(t2body),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Turn 2 follow-up\"}",
             sid1);
    HttpTestResp rt2 = http_roundtrip(&router, "POST", "/v1/responses", "tenantS", t2body);
    CHECK(rt2.status == 200, "Turn 2 from streamed parent -> 200");
    CHECK(strstr(mb.last_rendered_prompt, "Stream turn 1") != NULL &&
          strstr(mb.last_rendered_prompt, "Streamed Turn 1 reply.") != NULL &&
          strstr(mb.last_rendered_prompt, "Plan") == NULL,
          "Turn 2 reconstructed clean streamed turn 1 without hidden reasoning");
    TriPiJson *jt2 = tripi_json_parse(rt2.body, rt2.body_len);
    char sid2[80];
    snprintf(sid2, sizeof(sid2), "%s", tripi_json_get_str(jt2, "id", ""));
    tripi_json_free(jt2);
    http_test_resp_free(&rt2);

    /* Turn 3 (depth=2) succeeds, Turn 4 (depth=3 > store->cfg.max_depth=2) returns 400! */
    char t3body[256];
    snprintf(t3body, sizeof(t3body),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Turn 3\"}", sid2);
    HttpTestResp rt3 = http_roundtrip(&router, "POST", "/v1/responses", "tenantS", t3body);
    CHECK(rt3.status == 200, "Turn 3 (chain depth 2 == max_depth 2) -> 200");
    TriPiJson *jt3 = tripi_json_parse(rt3.body, rt3.body_len);
    char sid3[80];
    snprintf(sid3, sizeof(sid3), "%s", tripi_json_get_str(jt3, "id", ""));
    tripi_json_free(jt3);
    http_test_resp_free(&rt3);

    char t4body[256];
    snprintf(t4body, sizeof(t4body),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Turn 4\"}", sid3);
    HttpTestResp rt4 = http_roundtrip(&router, "POST", "/v1/responses", "tenantS", t4body);
    CHECK(rt4.status == 400 && strstr(rt4.body, "continuation_depth_exceeded") != NULL,
          "store max_depth ceiling enforced on HTTP continuation -> 400");
    http_test_resp_free(&rt4);

    /* 12c. text.format json_schema invalid output -> incomplete (content_filter) & NOT persisted */
    snprintf(mb.next_output, sizeof(mb.next_output), "not valid json");
    const char *sch_req =
        "{\"model\":\"smolswarm-9b\",\"store\":true,\"input\":\"Return JSON\","
        "\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"strict_ok\",\"strict\":true,"
          "\"schema\":{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}}}}";
    HttpTestResp rsch = http_roundtrip(&router, "POST", "/v1/responses", "tenantS", sch_req);
    CHECK(rsch.status == 200, "schema mismatch returns 200 incomplete");
    TriPiJson *jsch = tripi_json_parse(rsch.body, rsch.body_len);
    CHECK(strcmp(tripi_json_get_str(jsch, "status", ""), "incomplete") == 0, "status=incomplete");
    CHECK(strcmp(tripi_json_get_str(tripi_json_get(jsch, "incomplete_details"), "reason", ""),
                 "content_filter") == 0, "reason=content_filter");
    CHECK(mb.last_constraint_kind == TRIPI_CONSTRAINT_JSON_SCHEMA && mb.last_constraint_strict,
          "P2 constraint hook reached backend");
    const char *sch_id = tripi_json_get_str(jsch, "id", "");
    snprintf(gpath, sizeof(gpath), "/v1/responses/%s", sch_id);
    HttpTestResp rgsch = http_roundtrip(&router, "GET", gpath, "tenantS", NULL);
    CHECK(rgsch.status == 404, "incomplete response NOT persisted");
    http_test_resp_free(&rgsch);
    tripi_json_free(jsch);
    http_test_resp_free(&rsch);

    /* 12d. Path traversal / malformed ID on GET & DELETE safely returns 404 */
    HttpTestResp rtrav1 = http_roundtrip(&router, "GET", "/v1/responses/../etc/passwd", "tenantS", NULL);
    CHECK(rtrav1.status == 404, "GET path traversal -> 404");
    http_test_resp_free(&rtrav1);
    HttpTestResp rtrav2 = http_roundtrip(&router, "DELETE", "/v1/responses/resp_bad_id!", "tenantS", NULL);
    CHECK(rtrav2.status == 404, "DELETE invalid ID -> 404");
    http_test_resp_free(&rtrav2);

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p5_p6_stream_persist_frag_args_and_schema\n");
}

/* ============================================================================
 * Test 13: Streaming Persistence Linearizability (Visible BEFORE response.completed Flush!)
 * ============================================================================ */

static void test_p6_stream_persist_before_completed_linearizable(const TriPiTokenizer *tok) {
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "/tmp/tripi_resp_unit_lin_%d", (int)getpid());
    rm_rf_tmp_dir(sdir);

    __atomic_store_n(&g_test_clock_sec, 1750000000LL, __ATOMIC_SEQ_CST);
    TriPiResponseStoreConfig scfg;
    tripi_response_store_config_default(&scfg);
    scfg.enabled  = true;
    scfg.clock_fn = test_clock_fn;
    snprintf(scfg.dir, sizeof(scfg.dir), "%s", sdir);
    TriPiResponseStore *store = tripi_response_store_open(&scfg, NULL, 0u);
    CHECK(store != NULL, "open linearizability store");

    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);
    mb.tmax = 32768; /* headroom for large instructions payload */
    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, store, test_clock_fn);

    /* Shrink socket buffers and craft a ~24 KiB instructions string so event: response.completed
     * exceeds the kernel buffer, deterministically keeping the server thread inside
     * pump_responses_stream() while the client reads the opening of response.completed! */
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
    int tiny_buf = 4096;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_RCVBUF, &tiny_buf, sizeof(tiny_buf));
    (void)setsockopt(sv[1], SOL_SOCKET, SO_SNDBUF, &tiny_buf, sizeof(tiny_buf));

    snprintf(mb.next_output, sizeof(mb.next_output), "Linearizable streamed reply.");
    mb.stream_chunk_size = 7u;

    const size_t inst_len = 24576u;
    char *big_inst = (char *)malloc(inst_len + 1u);
    CHECK(big_inst != NULL, "oom big_inst");
    memset(big_inst, 'A', inst_len);
    big_inst[inst_len] = '\0';

    TriPiJsonBuf body;
    tripi_jb_init(&body, inst_len + 256u);
    tripi_jb_puts(&body, "{\"model\":\"smolswarm-9b\",\"stream\":true,\"store\":true,\"instructions\":");
    tripi_jb_str(&body, big_inst, inst_len);
    tripi_jb_puts(&body, ",\"input\":\"Linearizable Turn 1 prompt\"}");
    free(big_inst);

    DispatchArg da = { &router, sv[1] };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, dispatch_thread_fn, &da) == 0, "pthread_create stream");

    TriPiJsonBuf req;
    tripi_jb_init(&req, body.len + 256u);
    tripi_jb_printf(&req,
                    "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\n"
                    "X-Tenant-Id: tenantL\r\nContent-Type: application/json\r\n"
                    "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                    body.len);
    tripi_jb_raw(&req, body.buf, body.len);
    tripi_jb_free(&body);

    size_t sent = 0u;
    while (sent < req.len) {
        ssize_t w = send(sv[0], req.buf + sent, req.len - sent, MSG_NOSIGNAL);
        CHECK(w > 0, "send stream req");
        sent += (size_t)w;
    }
    tripi_jb_free(&req);

    /* Read incrementally until event: response.completed and its response.id appear,
     * WITHOUT reading to EOF, closing sv[0], or joining the streaming server thread! */
    TriPiJsonBuf rx;
    tripi_jb_init(&rx, 65536u);
    char chunk[256];
    const char *comp_pos = NULL;
    char resp_id[TRIPI_RESP_STORE_ID_MAX_LEN] = {0};

    while (!resp_id[0]) {
        ssize_t r = recv(sv[0], chunk, sizeof(chunk), 0);
        CHECK(r > 0, "recv until response.completed");
        tripi_jb_raw(&rx, chunk, (size_t)r);
        comp_pos = strstr(rx.buf, "event: response.completed\n");
        if (comp_pos) {
            const char *idp = strstr(comp_pos, "\"id\":\"resp_");
            if (idp && (size_t)((rx.buf + rx.len) - (idp + 6)) >= 37u) {
                memcpy(resp_id, idp + 6, 37u);
                resp_id[37] = '\0';
            }
        }
    }
    CHECK(tripi_response_store_id_valid(resp_id), "parsed valid resp_id from response.completed");

    /* AT THIS EXACT INSTANT (before EOF, before close, while server is STILL flushing tx):
     * 1. Direct store lookup MUST already succeed! */
    TriPiResponseStoreRecord rec;
    CHECK(tripi_response_store_get(store, "tenantL", resp_id, &rec, NULL, 0u) == TRIPI_RESP_STORE_OK,
          "streamed response MUST be visible in store BEFORE response.completed finishes flushing!");
    CHECK(strstr(rec.response_json, "Linearizable streamed reply.") != NULL, "stored snapshot exact");
    tripi_response_store_record_free(&rec);

    /* 2. Concurrent GET /v1/responses/{id} MUST immediately return 200 OK! */
    char gpath[128];
    snprintf(gpath, sizeof(gpath), "/v1/responses/%s", resp_id);
    HttpTestResp rget = http_roundtrip(&router, "GET", gpath, "tenantL", NULL);
    CHECKF(rget.status == 200, "immediate GET on response.completed got %d (expected 200)", rget.status);
    http_test_resp_free(&rget);

    /* 3. Concurrent Turn 2 POST /v1/responses with previous_response_id MUST immediately return 200! */
    pthread_mutex_lock(&mb.mu);
    snprintf(mb.next_output, sizeof(mb.next_output), "Immediate Turn 2 reply.");
    mb.stream_chunk_size = 0u;
    pthread_mutex_unlock(&mb.mu);

    char t2_body[256];
    snprintf(t2_body, sizeof(t2_body),
             "{\"model\":\"smolswarm-9b\",\"previous_response_id\":\"%s\",\"input\":\"Immediate Turn 2\"}",
             resp_id);
    HttpTestResp rt2 = http_roundtrip(&router, "POST", "/v1/responses", "tenantL", t2_body);
    CHECKF(rt2.status == 200, "immediate Turn 2 on response.completed got %d: %s",
           rt2.status, rt2.body ? rt2.body : "");
    http_test_resp_free(&rt2);

    /* Now finish draining Turn 1's SSE stream cleanly and join the server thread */
    for (;;) {
        ssize_t r = recv(sv[0], chunk, sizeof(chunk), 0);
        if (r > 0) tripi_jb_raw(&rx, chunk, (size_t)r);
        else break;
    }
    close(sv[0]);
    pthread_join(th, NULL);

    const char *sse_start = strstr(rx.buf, "\r\n\r\n");
    CHECK(sse_start != NULL, "http header sep");
    sse_start += 4;
    ParsedSseEvent evs[64];
    size_t nev = parse_sse_frames(sse_start, rx.len - (size_t)(sse_start - rx.buf), evs, 64u);
    CHECK(nev >= 5u && strcmp(evs[nev - 1u].event, "response.completed") == 0,
          "full Turn 1 SSE stream valid");
    free_sse_events(evs, nev);
    tripi_jb_free(&rx);

    TriPiResponseStoreStats st;
    tripi_response_store_get_stats(store, &st);
    CHECK(st.total_puts == 2u && st.live_entries == 2u, "Turn 1 + Turn 2 each persisted exactly once");

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    tripi_response_store_close(store);
    rm_rf_tmp_dir(sdir);
    printf("  [PASS] test_p6_stream_persist_before_completed_linearizable\n");
}

/* V3(a): Quota / backpressure submit errors preserve HTTP 429 + Retry-After header
 * instead of collapsing to 503 execution_submit_failed. */
static void test_v3a_submit_quota_429_and_retry_after(const TriPiTokenizer *tok) {
    MockRespBackend mb;
    mock_backend_init(&mb, tok, "smolswarm-9b", NULL);

    TriPiHttpRouter router;
    TriPiHttpTransport tp;
    TriPiResponsesContext rctx;
    setup_responses_router(&router, &tp, &rctx, &mb, NULL, NULL);

    /* 1. Quota denial -> HTTP 429 + Retry-After: 7 + rate_limit_error / rate_limit_exceeded */
    pthread_mutex_lock(&mb.mu);
    mb.fail_submit_http_status   = 429;
    mb.fail_submit_retry_after_s = 7;
    snprintf(mb.fail_submit_type, sizeof(mb.fail_submit_type), "rate_limit_error");
    snprintf(mb.fail_submit_code, sizeof(mb.fail_submit_code), "rate_limit_exceeded");
    snprintf(mb.fail_submit_msg,  sizeof(mb.fail_submit_msg),  "tenant RPM quota exceeded");
    pthread_mutex_unlock(&mb.mu);

    HttpTestResp r429 = http_roundtrip(&router, "POST", "/v1/responses", "tenant-q",
                                       "{\"model\":\"smolswarm-9b\",\"input\":\"hello\"}");
    CHECKF(r429.status == 429, "V3(a): expected HTTP 429, got %d (raw=%s)",
           r429.status, r429.raw ? r429.raw : "");
    CHECK(r429.raw && strstr(r429.raw, "Retry-After: 7\r\n") != NULL,
          "V3(a): HTTP 429 MUST carry Retry-After: 7 header");
    CHECK(r429.body && strstr(r429.body, "\"type\":\"rate_limit_error\"") != NULL &&
          strstr(r429.body, "\"code\":\"rate_limit_exceeded\"") != NULL &&
          strstr(r429.body, "tenant RPM quota exceeded") != NULL,
          "V3(a): HTTP 429 JSON carries rate_limit_error + rate_limit_exceeded");
    http_test_resp_free(&r429);

    /* 2. Streaming request hitting quota denial BEFORE headers -> still 429 + Retry-After */
    HttpTestResp r429s = http_roundtrip(&router, "POST", "/v1/responses", "tenant-q",
                                        "{\"model\":\"smolswarm-9b\",\"input\":\"hello\",\"stream\":true}");
    CHECKF(r429s.status == 429, "V3(a): streaming quota denial expected 429, got %d", r429s.status);
    CHECK(r429s.raw && strstr(r429s.raw, "Retry-After: 7\r\n") != NULL,
          "V3(a): streaming 429 carries Retry-After: 7 header");
    http_test_resp_free(&r429s);

    /* 3. Unstructured submit failure (http_status == 0) still defaults cleanly to 503 */
    pthread_mutex_lock(&mb.mu);
    mb.fail_submit_http_status   = 503;
    mb.fail_submit_retry_after_s = 2;
    mb.fail_submit_type[0]       = '\0';
    mb.fail_submit_code[0]       = '\0';
    snprintf(mb.fail_submit_msg, sizeof(mb.fail_submit_msg), "scheduler busy");
    pthread_mutex_unlock(&mb.mu);

    HttpTestResp r503 = http_roundtrip(&router, "POST", "/v1/responses", "tenant-q",
                                       "{\"model\":\"smolswarm-9b\",\"input\":\"hello\"}");
    CHECKF(r503.status == 503, "V3(a): scheduler busy expected 503, got %d", r503.status);
    CHECK(r503.raw && strstr(r503.raw, "Retry-After: 2\r\n") != NULL,
          "V3(a): 503 preserves Retry-After: 2 header");
    CHECK(r503.body && strstr(r503.body, "\"code\":\"execution_submit_failed\"") != NULL,
          "V3(a): 503 keeps execution_submit_failed code");
    http_test_resp_free(&r503);

    tripi_responses_ctx_destroy(&rctx);
    mock_backend_destroy(&mb);
    printf("  [PASS] test_v3a_submit_quota_429_and_retry_after\n");
}

int main(void) {
    printf("=== TriPi P5+P6 OpenAI Responses API & Continuation Store Unit Suite ===\n");
    TriPiTokenizer *tok = build_synthetic_bpe_tok();

    test_p5_parse_and_unsupported_400();
    test_p5_stateless_nonstream(tok);
    test_p5_stateless_tools_roundtrip(tok);
    test_p5_streaming_ordered_sse(tok);
    test_p5_p6_disconnect_and_cancel(tok);
    test_p6_continuation_parity_cold_warm_restart(tok);
    test_p6_optout_ttl_branching_delete(tok);
    test_p6_mismatch_cross_tenant_and_guards(tok);
    test_p6_no_dup_tools_no_privacy_leaks(tok);
    test_p6_byte_quota_fifo_eviction();
    test_p6_concurrent_tsan_stress();
    test_p5_p6_stream_persist_frag_args_and_schema(tok);
    test_p6_stream_persist_before_completed_linearizable(tok);
    test_v3a_submit_quota_429_and_retry_after(tok);

    tripi_tok_free(tok);
    printf("=== ALL 14 P5+P6 TESTS PASSED ===\n");
    return 0;
}
