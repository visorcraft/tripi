/*
 * tripi_embed_batch.c - Micro-Batched Embedding Scheduler & Co-Residency Admission (V3).
 */
#define _GNU_SOURCE

#include "tripi_embed_batch.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * Internal Helpers (Errors, Allocator, Monotonic Clock, Metadata Validation)
 * ============================================================================ */
static void eb_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *eb_alloc(const TriPiEmbedAllocOps *a, size_t nbytes) {
    if (nbytes == 0u) nbytes = 1u;
    if (a && a->malloc_fn) return a->malloc_fn(nbytes, a->ctx);
    return malloc(nbytes);
}

static void *eb_calloc(const TriPiEmbedAllocOps *a, size_t count, size_t elem_sz) {
    if (count > 0u && elem_sz > SIZE_MAX / count) return NULL;
    size_t total = count * elem_sz;
    void *p = eb_alloc(a, total ? total : 1u);
    if (p && total > 0u) memset(p, 0, total);
    return p;
}

static void eb_free(const TriPiEmbedAllocOps *a, void *ptr) {
    if (!ptr) return;
    if (a && a->free_fn) a->free_fn(ptr, a->ctx);
    else free(ptr);
}

static uint64_t eb_mono_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool eb_model_id_valid(const char *s) {
    if (!s || !s[0]) return false;
    size_t len = strnlen(s, 128u);
    if (len == 0u || len >= 128u) return false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x21u || c == 0x7Fu) return false;
    }
    return true;
}

static void eb_sanitize_tenant(const char *tenant_opt,
                               char out[TRIPI_EMBED_BATCH_TENANT_MAX_LEN + 1u]) {
    if (!tenant_opt || !tenant_opt[0]) {
        snprintf(out, TRIPI_EMBED_BATCH_TENANT_MAX_LEN + 1u, "%s", "default");
        return;
    }
    size_t len = strnlen(tenant_opt, TRIPI_EMBED_BATCH_TENANT_MAX_LEN);
    memcpy(out, tenant_opt, len);
    out[len] = '\0';
}

static bool eb_dim_allowed_meta(const TriPiEmbedModelMeta *m, int32_t dim) {
    if (!m || dim <= 0 || dim > m->hidden_dim) return false;
    if (dim == m->hidden_dim) return true;
    if (!m->mrl_supported) return false;
    if (m->n_allowed_dims > 0u) {
        for (size_t i = 0; i < m->n_allowed_dims; i++) {
            if (m->allowed_dims[i] == dim) return true;
        }
        return false;
    }
    int32_t min_d = (m->mrl_min_dim > 0) ? m->mrl_min_dim : 1;
    return (dim >= min_d && dim <= m->hidden_dim);
}

static int eb_cond_init_monotonic(pthread_cond_t *cv) {
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) != 0) return -1;
    (void)pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
    int rc = pthread_cond_init(cv, &attr);
    pthread_condattr_destroy(&attr);
    return rc;
}

/* ============================================================================
 * Scheduler Data Structures
 * ============================================================================ */
typedef struct {
    size_t   orig_index;
    int32_t *token_ids;
    uint8_t *attention_mask;
    int32_t  seq_len;
    int32_t  active_len;
    int32_t  pool_pos;
    int32_t  prompt_tokens;
    int32_t  used_tokens;
    uint8_t  truncated;
} BatchPreparedItem;

struct TriPiEmbedBatchJob {
    pthread_mutex_t     mu;
    pthread_cond_t      cv;
    int                 refcount; /* guarded by job->mu */

    uint64_t            request_id;
    char                tenant_id[TRIPI_EMBED_BATCH_TENANT_MAX_LEN + 1u];

    /* Owned deep copy of submitted request */
    char               *owned_model;
    TriPiEmbedInput    *owned_inputs;
    char              **owned_texts;
    int32_t           **owned_tok_bufs;
    size_t              n_inputs;
    TriPiEmbedRequest   req;

    /* Worker-owned preparation & progressive output state (touched ONLY by worker
     * until published into job->resp before job->done = true under job->mu) */
    bool                prepared;
    bool                in_scheduler; /* guarded by sched->mu */
    int32_t             out_dim;
    int32_t             max_tok;
    BatchPreparedItem  *items;
    size_t              next_item_idx;
    size_t              completed_items;
    size_t              in_flight_items;
    float              *vectors;
    int32_t            *prompt_tokens;
    int32_t            *used_tokens;
    uint8_t            *truncated;
    int64_t             total_prompt;
    int64_t             total_used;
    bool                failed;
    TriPiEmbedStatus    fail_status;
    TriPiEmbedCtxDetail fail_detail;
    char                fail_err[256];
    TriPiEmbedAllocOps  alloc;

    /* Cooperative cancellation (lock-free atomic flag) */
    atomic_bool         cancel_flag;

    /* Terminal result (published once before done = true under job->mu) */
    bool                done;
    bool                resp_moved;
    TriPiEmbedStatus    status;
    TriPiEmbedCtxDetail detail;
    char                err_msg[256];
    TriPiEmbedResponse  resp;
};

typedef struct {
    char                 tenant_id[TRIPI_EMBED_BATCH_TENANT_MAX_LEN + 1u];
    TriPiEmbedBatchJob **jobs;
    size_t               n_jobs;
    size_t               cap_jobs;
    size_t               job_cursor;
} TenantQueue;

struct TriPiEmbedBatchScheduler {
    char                      model_id[128];
    const TriPiTokenizer     *tok;
    TriPiEmbedBatchBackendOps ops;
    void                     *backend_ctx;
    bool                      own_backend;

    TriPiEmbedModelMeta       meta;
    int32_t                   default_dim;
    int32_t                   max_tokens_per_input;
    size_t                    max_inputs;
    size_t                    max_total_tokens;
    size_t                    max_input_bytes;
    size_t                    max_total_bytes;
    size_t                    max_output_floats;
    size_t                    max_mem_bytes;

    TriPiEmbedBatchExecMode   exec_mode;
    size_t                    max_batch_slots;
    size_t                    max_batch_tokens;
    size_t                    max_seq_len_delta;
    size_t                    max_queue_depth;
    TriPiEmbedAllocOps        alloc;

    pthread_mutex_t           mu;
    pthread_cond_t            cv;
    pthread_t                 worker;
    bool                      worker_started;
    bool                      worker_joined;
    bool                      stopping;
    bool                      drain_on_stop;

    /* Two-level fair round-robin queues (guarded by sched->mu) */
    TenantQueue              *tenants;
    size_t                    n_tenants;
    size_t                    cap_tenants;
    size_t                    tenant_cursor;
    size_t                    active_jobs;
    uint64_t                  next_req_id;

    TriPiEmbedBatchTelemetry  tel;
};

/* ============================================================================
 * Job Ownership & Cleanup Helpers
 * ============================================================================ */
static void job_free_prepared(TriPiEmbedBatchJob *job) {
    if (!job) return;
    if (job->items) {
        for (size_t i = 0; i < job->n_inputs; i++) {
            free(job->items[i].token_ids);
            free(job->items[i].attention_mask);
        }
        free(job->items);
        job->items = NULL;
    }
    eb_free(&job->alloc, job->vectors);
    eb_free(&job->alloc, job->prompt_tokens);
    eb_free(&job->alloc, job->used_tokens);
    eb_free(&job->alloc, job->truncated);
    job->vectors       = NULL;
    job->prompt_tokens = NULL;
    job->used_tokens   = NULL;
    job->truncated     = NULL;
}

static void job_free_payload(TriPiEmbedBatchJob *job) {
    if (!job) return;
    free(job->owned_model);
    if (job->owned_texts) {
        for (size_t i = 0; i < job->n_inputs; i++) free(job->owned_texts[i]);
        free(job->owned_texts);
    }
    if (job->owned_tok_bufs) {
        for (size_t i = 0; i < job->n_inputs; i++) free(job->owned_tok_bufs[i]);
        free(job->owned_tok_bufs);
    }
    free(job->owned_inputs);
    job->owned_model    = NULL;
    job->owned_texts    = NULL;
    job->owned_tok_bufs = NULL;
    job->owned_inputs   = NULL;
}

static void job_ref(TriPiEmbedBatchJob *job) {
    if (!job) return;
    pthread_mutex_lock(&job->mu);
    job->refcount++;
    pthread_mutex_unlock(&job->mu);
}

static void job_unref(TriPiEmbedBatchJob *job) {
    if (!job) return;
    pthread_mutex_lock(&job->mu);
    int rem = --job->refcount;
    pthread_mutex_unlock(&job->mu);
    if (rem > 0) return;

    job_free_prepared(job);
    job_free_payload(job);
    if (!job->resp_moved) {
        tripi_embed_response_free(&job->resp);
    }
    pthread_cond_destroy(&job->cv);
    pthread_mutex_destroy(&job->mu);
    free(job);
}

static void job_complete_failure(
    TriPiEmbedBatchJob *job,
    TriPiEmbedStatus st,
    TriPiEmbedCtxDetail detail,
    const char *err_msg
) {
    job_free_prepared(job);
    pthread_mutex_lock(&job->mu);
    if (!job->done) {
        job->status = st;
        job->detail = detail;
        snprintf(job->err_msg, sizeof(job->err_msg), "%s", err_msg ? err_msg : "");
        job->done = true;
        pthread_cond_broadcast(&job->cv);
    }
    pthread_mutex_unlock(&job->mu);
}

static void job_complete_success(TriPiEmbedBatchScheduler *sched, TriPiEmbedBatchJob *job) {
    /* Move ownership of vectors/token arrays into job->resp before releasing prepared items. */
    TriPiEmbedResponse resp;
    memset(&resp, 0, sizeof(resp));
    resp.role                = TRIPI_EMBED_ROLE_CONTEXTUAL;
    snprintf(resp.role_label, sizeof(resp.role_label), "%s",
             tripi_embed_role_name(TRIPI_EMBED_ROLE_CONTEXTUAL));
    snprintf(resp.model, sizeof(resp.model), "%s", sched->model_id);
    resp.n_inputs            = job->n_inputs;
    resp.dim                 = job->out_dim;
    resp.vectors             = job->vectors;
    resp.prompt_tokens       = job->prompt_tokens;
    resp.used_tokens         = job->used_tokens;
    resp.truncated           = job->truncated;
    resp.total_prompt_tokens = job->total_prompt;
    resp.total_used_tokens   = job->total_used;
    resp.normalized          = job->req.normalize;
    resp.truncation          = job->req.truncation;
    resp.max_tokens          = job->max_tok;
    resp.encoding_format     = job->req.encoding_format;
    resp.alloc               = job->alloc;

    /* Detach moved pointers before freeing prepared token arrays */
    job->vectors       = NULL;
    job->prompt_tokens = NULL;
    job->used_tokens   = NULL;
    job->truncated     = NULL;
    job_free_prepared(job);

    pthread_mutex_lock(&job->mu);
    if (!job->done) {
        job->resp       = resp;
        job->resp_moved = false;
        job->status     = TRIPI_EMBED_OK;
        job->detail     = TRIPI_EMBED_CTX_OK;
        job->err_msg[0] = '\0';
        job->done       = true;
        pthread_cond_broadcast(&job->cv);
    } else {
        tripi_embed_response_free(&resp);
    }
    pthread_mutex_unlock(&job->mu);
}

/* ============================================================================
 * Tenant Queue Management (Called with sched->mu HELD)
 * ============================================================================ */
static int tenant_queue_add_job_locked(TriPiEmbedBatchScheduler *sched, TriPiEmbedBatchJob *job) {
    TenantQueue *tq = NULL;
    for (size_t i = 0; i < sched->n_tenants; i++) {
        if (strcmp(sched->tenants[i].tenant_id, job->tenant_id) == 0) {
            tq = &sched->tenants[i];
            break;
        }
    }
    if (!tq) {
        if (sched->n_tenants >= sched->cap_tenants) {
            size_t nc = sched->cap_tenants ? sched->cap_tenants * 2u : 8u;
            TenantQueue *nt = (TenantQueue *)realloc(sched->tenants, nc * sizeof(TenantQueue));
            if (!nt) return -1;
            sched->tenants     = nt;
            sched->cap_tenants = nc;
        }
        tq = &sched->tenants[sched->n_tenants++];
        memset(tq, 0, sizeof(*tq));
        snprintf(tq->tenant_id, sizeof(tq->tenant_id), "%s", job->tenant_id);
    }

    if (tq->n_jobs >= tq->cap_jobs) {
        size_t nc = tq->cap_jobs ? tq->cap_jobs * 2u : 4u;
        TriPiEmbedBatchJob **nj = (TriPiEmbedBatchJob **)realloc(
            tq->jobs, nc * sizeof(TriPiEmbedBatchJob *));
        if (!nj) return -1;
        tq->jobs     = nj;
        tq->cap_jobs = nc;
    }
    tq->jobs[tq->n_jobs++] = job;
    job->in_scheduler      = true;
    sched->active_jobs++;
    sched->tel.active_jobs = sched->active_jobs;
    if (sched->active_jobs > sched->tel.peak_active_jobs) {
        sched->tel.peak_active_jobs = sched->active_jobs;
    }
    return 0;
}

static bool tenant_queue_remove_job_locked(TriPiEmbedBatchScheduler *sched, TriPiEmbedBatchJob *job) {
    if (!job || !job->in_scheduler) return false;
    for (size_t ti = 0; ti < sched->n_tenants; ti++) {
        TenantQueue *tq = &sched->tenants[ti];
        for (size_t ji = 0; ji < tq->n_jobs; ji++) {
            if (tq->jobs[ji] == job) {
                for (size_t k = ji + 1u; k < tq->n_jobs; k++) {
                    tq->jobs[k - 1u] = tq->jobs[k];
                }
                tq->n_jobs--;
                if (tq->n_jobs == 0u) {
                    free(tq->jobs);
                    for (size_t t = ti + 1u; t < sched->n_tenants; t++) {
                        sched->tenants[t - 1u] = sched->tenants[t];
                    }
                    sched->n_tenants--;
                    if (sched->n_tenants == 0u) {
                        sched->tenant_cursor = 0u;
                    } else if (ti < sched->tenant_cursor) {
                        sched->tenant_cursor--;
                    } else if (sched->tenant_cursor >= sched->n_tenants) {
                        sched->tenant_cursor = 0u;
                    }
                } else {
                    if (ji < tq->job_cursor) {
                        tq->job_cursor--;
                    } else if (tq->job_cursor >= tq->n_jobs) {
                        tq->job_cursor = 0u;
                    }
                }
                job->in_scheduler = false;
                if (sched->active_jobs > 0u) sched->active_jobs--;
                sched->tel.active_jobs = sched->active_jobs;
                return true;
            }
        }
    }
    job->in_scheduler = false;
    return false;
}

/* ============================================================================
 * Per-Job Validation & Token/Mask/Pool-Position Preparation (Worker Thread)
 * ============================================================================ */
static bool prepare_job_worker(TriPiEmbedBatchScheduler *sched, TriPiEmbedBatchJob *job) {
    const TriPiEmbedRequest *req = &job->req;
    char *eb = job->fail_err;
    size_t ecap = sizeof(job->fail_err);

    if (atomic_load_explicit(&job->cancel_flag, memory_order_acquire)) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_INVALID_ARG;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_CANCELLED;
        eb_set_err(eb, ecap, "embedding request cancelled before preparation");
        return false;
    }

    if (req->required_role != TRIPI_EMBED_ROLE_NONE &&
        req->required_role != TRIPI_EMBED_ROLE_CONTEXTUAL) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "requested role \"%s\" incompatible with contextual batch scheduler",
                   tripi_embed_role_name(req->required_role));
        return false;
    }
    if (req->model && req->model[0] && strcmp(req->model, sched->model_id) != 0) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_MODEL_NOT_FOUND;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "model \"%s\" not found", req->model);
        return false;
    }
    if (!req->inputs || req->n_inputs == 0u) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_EMPTY_INPUT;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "empty input list");
        return false;
    }
    if (req->n_inputs > sched->max_inputs) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "input count %zu exceeds limit %zu",
                   req->n_inputs, sched->max_inputs);
        return false;
    }
    if (req->encoding_format != TRIPI_EMBED_FORMAT_FLOAT &&
        req->encoding_format != TRIPI_EMBED_FORMAT_BASE64) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_INVALID_ARG;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "unsupported encoding_format");
        return false;
    }
    if (req->truncation != TRIPI_EMBED_TRUNC_FIRST_N &&
        req->truncation != TRIPI_EMBED_TRUNC_REJECT) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_INVALID_ARG;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "unsupported truncation policy");
        return false;
    }

    int32_t out_dim = (req->dimensions > 0) ? req->dimensions : sched->default_dim;
    if (req->dimensions < 0 || !eb_dim_allowed_meta(&sched->meta, out_dim)) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_DIM_UNSUPPORTED;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "requested dimensions %d unsupported (native=%d, mrl=%s)",
                   req->dimensions, sched->meta.hidden_dim,
                   sched->meta.mrl_supported ? "true" : "false");
        return false;
    }

    int32_t max_tok = (req->max_tokens > 0) ? req->max_tokens : sched->max_tokens_per_input;
    if (req->max_tokens < 0 || max_tok > sched->max_tokens_per_input) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_INVALID_ARG;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "max_tokens %d exceeds limit %d",
                   req->max_tokens, sched->max_tokens_per_input);
        return false;
    }

    if (req->n_inputs > SIZE_MAX / (size_t)out_dim) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "output element count overflow");
        return false;
    }
    size_t out_floats = req->n_inputs * (size_t)out_dim;
    if (out_floats > sched->max_output_floats || out_floats > SIZE_MAX / sizeof(float)) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "output element count %zu exceeds limit %zu",
                   out_floats, sched->max_output_floats);
        return false;
    }
    size_t est_bytes = out_floats * sizeof(float)
                     + req->n_inputs * (2u * sizeof(int32_t) + sizeof(uint8_t));
    if (est_bytes > sched->max_mem_bytes) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(eb, ecap, "request output estimate (%zu B) exceeds budget (%zu B)",
                   est_bytes, sched->max_mem_bytes);
        return false;
    }

    size_t total_text_bytes = 0u;
    for (size_t i = 0; i < req->n_inputs; i++) {
        const TriPiEmbedInput *in = &req->inputs[i];
        if (in->kind == TRIPI_EMBED_INPUT_TEXT) {
            if (!in->text || in->text_len == 0u) {
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_EMPTY_INPUT;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "input[%zu] is empty text", i);
                return false;
            }
            if (in->text_len > sched->max_input_bytes) {
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "input[%zu] byte length %zu exceeds limit %zu",
                           i, in->text_len, sched->max_input_bytes);
                return false;
            }
            if (in->text_len > sched->max_total_bytes - total_text_bytes) {
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "aggregate input bytes exceed limit %zu",
                           sched->max_total_bytes);
                return false;
            }
            total_text_bytes += in->text_len;
        } else if (in->kind == TRIPI_EMBED_INPUT_TOKENS) {
            if (!in->token_ids || in->n_tokens == 0u) {
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_EMPTY_INPUT;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "input[%zu] has empty token_ids", i);
                return false;
            }
            if (in->n_tokens > sched->max_total_tokens) {
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "input[%zu] token count %zu exceeds budget %zu",
                           i, in->n_tokens, sched->max_total_tokens);
                return false;
            }
        } else {
            job->failed      = true;
            job->fail_status = TRIPI_EMBED_ERR_INVALID_ARG;
            job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
            eb_set_err(eb, ecap, "input[%zu] has invalid kind %d", i, (int)in->kind);
            return false;
        }
    }

    job->out_dim       = out_dim;
    job->max_tok       = max_tok;
    job->items         = (BatchPreparedItem *)calloc(req->n_inputs, sizeof(BatchPreparedItem));
    job->vectors       = (float   *)eb_calloc(&job->alloc, out_floats, sizeof(float));
    job->prompt_tokens = (int32_t *)eb_calloc(&job->alloc, req->n_inputs, sizeof(int32_t));
    job->used_tokens   = (int32_t *)eb_calloc(&job->alloc, req->n_inputs, sizeof(int32_t));
    job->truncated     = (uint8_t *)eb_calloc(&job->alloc, req->n_inputs, sizeof(uint8_t));

    if (!job->items || !job->vectors || !job->prompt_tokens ||
        !job->used_tokens || !job->truncated) {
        job->failed      = true;
        job->fail_status = TRIPI_EMBED_ERR_OOM;
        job->fail_detail = TRIPI_EMBED_CTX_ERR_BACKEND;
        eb_set_err(eb, ecap, "out of memory allocating batch job buffers");
        job_free_prepared(job);
        return false;
    }

    int64_t total_prompt = 0;
    int64_t total_used   = 0;

    for (size_t i = 0; i < req->n_inputs; i++) {
        if (atomic_load_explicit(&job->cancel_flag, memory_order_acquire)) {
            job->failed      = true;
            job->fail_status = TRIPI_EMBED_ERR_INVALID_ARG;
            job->fail_detail = TRIPI_EMBED_CTX_ERR_CANCELLED;
            eb_set_err(eb, ecap, "embedding request cancelled during preparation");
            job_free_prepared(job);
            return false;
        }

        const TriPiEmbedInput *in = &req->inputs[i];
        int32_t *tok_owned = NULL;
        const int32_t *raw_ids = NULL;
        size_t raw_n = 0u;

        if (in->kind == TRIPI_EMBED_INPUT_TEXT) {
            if (!sched->tok) {
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_TOKENIZE;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "tokenizer unavailable for text input[%zu]", i);
                job_free_prepared(job);
                return false;
            }
            int add_bos_arg = sched->meta.add_bos ? 1 : 0;
            int32_t nt = tripi_tok_encode(sched->tok, in->text, in->text_len,
                                          add_bos_arg, false, &tok_owned);
            if (nt < 0) {
                free(tok_owned);
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_TOKENIZE;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "tokenization failed for input[%zu]", i);
                job_free_prepared(job);
                return false;
            }
            if (nt == 0 || !tok_owned) {
                free(tok_owned);
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_EMPTY_INPUT;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "input[%zu] produced zero tokens", i);
                job_free_prepared(job);
                return false;
            }
            raw_ids = tok_owned;
            raw_n   = (size_t)nt;
        } else {
            raw_ids = in->token_ids;
            raw_n   = in->n_tokens;
        }

        for (size_t r = 0; r < raw_n; r++) {
            if (raw_ids[r] < 0 || raw_ids[r] >= sched->meta.vocab_size) {
                int32_t bad_id = raw_ids[r];
                free(tok_owned);
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_INVALID_TOKEN_ID;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "input[%zu] token_id[%zu]=%d out of range [0, %d)",
                           i, r, bad_id, sched->meta.vocab_size);
                job_free_prepared(job);
                return false;
            }
        }

        bool need_append_eos = (in->kind == TRIPI_EMBED_INPUT_TEXT &&
                                sched->meta.add_eos &&
                                sched->meta.eos_id >= 0 &&
                                sched->meta.eos_id < sched->meta.vocab_size &&
                                raw_ids[raw_n - 1u] != sched->meta.eos_id);
        size_t logical_n = raw_n + (need_append_eos ? 1u : 0u);

        if ((size_t)total_prompt > sched->max_total_tokens ||
            logical_n > sched->max_total_tokens - (size_t)total_prompt) {
            free(tok_owned);
            job->failed      = true;
            job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
            job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
            eb_set_err(eb, ecap, "total token count exceeds budget (%zu)",
                       sched->max_total_tokens);
            job_free_prepared(job);
            return false;
        }

        bool is_trunc = false;
        size_t use_n = logical_n;
        if (use_n > (size_t)max_tok) {
            if (req->truncation == TRIPI_EMBED_TRUNC_REJECT) {
                free(tok_owned);
                job->failed      = true;
                job->fail_status = TRIPI_EMBED_ERR_TOO_LONG;
                job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
                eb_set_err(eb, ecap, "input[%zu] has %zu tokens (exceeds max_tokens=%d)",
                           i, logical_n, max_tok);
                job_free_prepared(job);
                return false;
            }
            use_n    = (size_t)max_tok;
            is_trunc = true;
        }
        if (use_n > sched->max_batch_tokens) {
            free(tok_owned);
            job->failed      = true;
            job->fail_status = TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
            job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
            eb_set_err(eb, ecap, "input[%zu] seq_len %zu exceeds max_batch_tokens %zu",
                       i, use_n, sched->max_batch_tokens);
            job_free_prepared(job);
            return false;
        }

        int32_t *seq_ids  = (int32_t *)malloc(use_n * sizeof(int32_t));
        uint8_t *seq_mask = (uint8_t *)malloc(use_n * sizeof(uint8_t));
        if (!seq_ids || !seq_mask) {
            free(seq_ids);
            free(seq_mask);
            free(tok_owned);
            job->failed      = true;
            job->fail_status = TRIPI_EMBED_ERR_OOM;
            job->fail_detail = TRIPI_EMBED_CTX_ERR_BACKEND;
            eb_set_err(eb, ecap, "out of memory preparing item[%zu]", i);
            job_free_prepared(job);
            return false;
        }

        if (need_append_eos) {
            if (use_n == 1u) {
                seq_ids[0] = sched->meta.eos_id;
            } else {
                size_t copy_n = (use_n - 1u < raw_n) ? (use_n - 1u) : raw_n;
                memcpy(seq_ids, raw_ids, copy_n * sizeof(int32_t));
                seq_ids[copy_n] = sched->meta.eos_id;
                use_n = copy_n + 1u;
            }
        } else {
            memcpy(seq_ids, raw_ids, use_n * sizeof(int32_t));
        }
        free(tok_owned);

        memset(seq_mask, 1u, use_n);
        int32_t active_tokens = (int32_t)use_n;
        int32_t last_active   = (int32_t)use_n - 1;
        if (sched->meta.pad_id >= 0 && in->kind == TRIPI_EMBED_INPUT_TOKENS) {
            active_tokens = 0;
            last_active   = -1;
            for (size_t r = 0; r < use_n; r++) {
                if (seq_ids[r] == sched->meta.pad_id) {
                    seq_mask[r] = 0u;
                } else {
                    active_tokens++;
                    last_active = (int32_t)r;
                }
            }
        }
        if (active_tokens <= 0 || last_active < 0) {
            free(seq_ids);
            free(seq_mask);
            job->failed      = true;
            job->fail_status = TRIPI_EMBED_ERR_EMPTY_INPUT;
            job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
            eb_set_err(eb, ecap, "input[%zu] contains only padding tokens", i);
            job_free_prepared(job);
            return false;
        }
        if (sched->meta.pooling == TRIPI_EMBED_POOL_CLS && seq_mask[0] == 0u) {
            free(seq_ids);
            free(seq_mask);
            job->failed      = true;
            job->fail_status = TRIPI_EMBED_ERR_EMPTY_INPUT;
            job->fail_detail = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
            eb_set_err(eb, ecap, "input[%zu] token 0 is masked as pad for CLS pooling", i);
            job_free_prepared(job);
            return false;
        }

        int32_t pool_pos = -1;
        if (sched->meta.pooling == TRIPI_EMBED_POOL_LAST) {
            pool_pos = last_active;
        } else if (sched->meta.pooling == TRIPI_EMBED_POOL_CLS) {
            pool_pos = 0;
        }

        BatchPreparedItem *it = &job->items[i];
        it->orig_index        = i;
        it->token_ids         = seq_ids;
        it->attention_mask    = seq_mask;
        it->seq_len           = (int32_t)use_n;
        it->active_len        = active_tokens;
        it->pool_pos          = pool_pos;
        it->prompt_tokens     = (int32_t)logical_n;
        it->used_tokens       = (int32_t)use_n;
        it->truncated         = is_trunc ? 1u : 0u;

        job->prompt_tokens[i] = (int32_t)logical_n;
        job->used_tokens[i]   = (int32_t)use_n;
        job->truncated[i]     = is_trunc ? 1u : 0u;
        total_prompt         += (int64_t)logical_n;
        total_used           += (int64_t)use_n;
    }

    job->total_prompt = total_prompt;
    job->total_used   = total_used;
    job->prepared     = true;
    return true;
}

/* ============================================================================
 * Dedicated Fair Micro-Batch Worker Loop
 * ============================================================================ */
typedef struct {
    TriPiEmbedBatchJob *job;
    size_t              item_idx;
} ScheduledSlot;

static void throughput_record(
    TriPiEmbedThroughputStats *st,
    size_t n_slots,
    uint64_t active_tokens,
    uint64_t elapsed_ns
) {
    st->passes++;
    if (n_slots > 1u) st->multi_slot_passes++;
    st->inputs_encoded += (uint64_t)n_slots;
    st->tokens_encoded += active_tokens;
    st->total_exec_ns  += elapsed_ns;
    if (n_slots > st->max_slots_used) st->max_slots_used = n_slots;
    st->avg_slots_per_pass = (double)st->inputs_encoded / (double)st->passes;
    if (st->total_exec_ns > 0u) {
        double sec = (double)st->total_exec_ns * 1e-9;
        st->inputs_per_sec = (double)st->inputs_encoded / sec;
        st->tokens_per_sec = (double)st->tokens_encoded / sec;
    }
}

static bool ptr_in_list(TriPiEmbedBatchJob *const *list, size_t n, const TriPiEmbedBatchJob *j) {
    for (size_t i = 0; i < n; i++) {
        if (list[i] == j) return true;
    }
    return false;
}

static void *batch_worker_main(void *arg) {
    TriPiEmbedBatchScheduler *sched = (TriPiEmbedBatchScheduler *)arg;
    const bool want_all_hidden = (sched->meta.pooling != TRIPI_EMBED_POOL_LAST);
    const size_t Hsz = (size_t)sched->meta.hidden_dim;

    for (;;) {
        TriPiEmbedBatchJob *cancelled_list[TRIPI_EMBED_BATCH_HARD_MAX_QUEUE_DEPTH];
        size_t n_cancelled = 0u;
        TriPiEmbedBatchJob *unprepared_list[TRIPI_EMBED_BATCH_HARD_MAX_QUEUE_DEPTH];
        size_t n_unprepared = 0u;

        ScheduledSlot pass_slots[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        size_t picked = 0u;
        bool use_kernel_batch = false;

        pthread_mutex_lock(&sched->mu);

        /* 1. Prune cancelled jobs and collect unprepared jobs */
        for (size_t ti = 0; ti < sched->n_tenants; ) {
            TenantQueue *tq = &sched->tenants[ti];
            bool tenant_removed = false;
            for (size_t ji = 0; ji < tq->n_jobs; ) {
                TriPiEmbedBatchJob *j = tq->jobs[ji];
                bool force_cancel = (sched->stopping && !sched->drain_on_stop);
                bool is_cancelled = force_cancel ||
                                    atomic_load_explicit(&j->cancel_flag, memory_order_acquire);
                if (is_cancelled) {
                    size_t prev_tenants = sched->n_tenants;
                    tenant_queue_remove_job_locked(sched, j);
                    sched->tel.requests_cancelled++;
                    if (n_cancelled < TRIPI_EMBED_BATCH_HARD_MAX_QUEUE_DEPTH) {
                        cancelled_list[n_cancelled++] = j; /* takes scheduler's ref */
                    } else {
                        /* Should never occur since active_jobs <= max_queue_depth <= 1024 */
                        job_unref(j);
                    }
                    if (sched->n_tenants < prev_tenants) {
                        tenant_removed = true;
                        break;
                    }
                    continue; /* ji now points to next job */
                }
                if (!j->prepared && n_unprepared < TRIPI_EMBED_BATCH_HARD_MAX_QUEUE_DEPTH) {
                    job_ref(j);
                    unprepared_list[n_unprepared++] = j;
                }
                ji++;
            }
            if (!tenant_removed) ti++;
        }

        if (n_cancelled == 0u && n_unprepared == 0u && sched->active_jobs == 0u) {
            if (sched->stopping) {
                pthread_mutex_unlock(&sched->mu);
                break;
            }
            pthread_cond_wait(&sched->cv, &sched->mu);
            pthread_mutex_unlock(&sched->mu);
            continue;
        }

        /* Release lock to finish cancelled jobs and prepare any newly admitted jobs */
        if (n_cancelled > 0u || n_unprepared > 0u) {
            pthread_mutex_unlock(&sched->mu);

            for (size_t i = 0; i < n_cancelled; i++) {
                job_complete_failure(cancelled_list[i],
                                     TRIPI_EMBED_ERR_INVALID_ARG,
                                     TRIPI_EMBED_CTX_ERR_CANCELLED,
                                     "embedding request cancelled");
                job_unref(cancelled_list[i]);
            }

            for (size_t i = 0; i < n_unprepared; i++) {
                TriPiEmbedBatchJob *j = unprepared_list[i];
                bool ok = prepare_job_worker(sched, j);
                if (!ok) {
                    bool was_detached = false;
                    pthread_mutex_lock(&sched->mu);
                    was_detached = tenant_queue_remove_job_locked(sched, j);
                    if (j->fail_detail == TRIPI_EMBED_CTX_ERR_CANCELLED) {
                        sched->tel.requests_cancelled++;
                    } else {
                        sched->tel.requests_failed++;
                    }
                    pthread_mutex_unlock(&sched->mu);

                    job_complete_failure(j, j->fail_status, j->fail_detail, j->fail_err);
                    if (was_detached) job_unref(j); /* release scheduler ref */
                }
                job_unref(j); /* release unprepared_list ref */
            }
            continue;
        }

        /* 2. Build next compatible micro-batch using two-level fair round-robin
         *    (Level 1: across tenants; Level 2: across jobs within each tenant). */
        use_kernel_batch = (sched->exec_mode == TRIPI_EMBED_BATCH_EXEC_KERNEL_BATCH) ||
                           (sched->exec_mode == TRIPI_EMBED_BATCH_EXEC_AUTO &&
                            sched->ops.forward_batch_hidden != NULL);
        size_t effective_cap = use_kernel_batch ? sched->max_batch_slots : 1u;
        if (effective_cap > TRIPI_EMBED_BATCH_HARD_MAX_SLOTS) {
            effective_cap = TRIPI_EMBED_BATCH_HARD_MAX_SLOTS;
        }

        size_t batch_tokens = 0u;
        int32_t min_len = 0;
        int32_t max_len = 0;
        size_t stalled_tenants = 0u;
        bool   has_skipped_tenant = false;
        size_t first_skipped_tenant = 0u;

        while (picked < effective_cap &&
               sched->n_tenants > 0u &&
               stalled_tenants < sched->n_tenants) {
            size_t ti = sched->tenant_cursor % sched->n_tenants;
            sched->tenant_cursor = (ti + 1u) % sched->n_tenants;

            TenantQueue *tq = &sched->tenants[ti];
            bool tenant_picked = false;
            bool tenant_had_compat_skip = false;

            for (size_t tries = 0; tries < tq->n_jobs; tries++) {
                size_t ji = (tq->job_cursor + tries) % tq->n_jobs;
                TriPiEmbedBatchJob *j = tq->jobs[ji];
                if (!j->prepared || j->failed) continue;
                if (atomic_load_explicit(&j->cancel_flag, memory_order_acquire)) continue;
                if (j->next_item_idx >= j->n_inputs) continue;

                const BatchPreparedItem *it = &j->items[j->next_item_idx];
                if (picked > 0u) {
                    if (batch_tokens + (size_t)it->seq_len > sched->max_batch_tokens) {
                        tenant_had_compat_skip = true;
                        continue;
                    }
                    int32_t nmin = (it->seq_len < min_len) ? it->seq_len : min_len;
                    int32_t nmax = (it->seq_len > max_len) ? it->seq_len : max_len;
                    if (sched->max_seq_len_delta > 0u &&
                        (size_t)(nmax - nmin) > sched->max_seq_len_delta) {
                        tenant_had_compat_skip = true;
                        continue;
                    }
                    min_len = nmin;
                    max_len = nmax;
                } else {
                    min_len = it->seq_len;
                    max_len = it->seq_len;
                }

                job_ref(j);
                pass_slots[picked].job      = j;
                pass_slots[picked].item_idx = j->next_item_idx;
                picked++;

                j->next_item_idx++;
                j->in_flight_items++;
                batch_tokens += (size_t)it->seq_len;
                tq->job_cursor = (ji + 1u) % tq->n_jobs;
                tenant_picked = true;
                break;
            }

            if (tenant_picked) {
                stalled_tenants = 0u;
            } else {
                if (tenant_had_compat_skip && !has_skipped_tenant) {
                    has_skipped_tenant   = true;
                    first_skipped_tenant = ti;
                }
                stalled_tenants++;
            }
        }
        if (has_skipped_tenant && sched->n_tenants > 0u) {
            sched->tenant_cursor = first_skipped_tenant % sched->n_tenants;
        }

        pthread_mutex_unlock(&sched->mu);

        if (picked == 0u) {
            continue;
        }

        /* 3. Execute micro-batch pass OUTSIDE sched->mu with 0x7FC0BEEF sentinel checks */
        TriPiEmbedBatchSlotInput slot_inputs[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        float *slot_hbufs[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        size_t slot_helems[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        memset(slot_hbufs, 0, sizeof(slot_hbufs));
        memset(slot_helems, 0, sizeof(slot_helems));

        uint64_t pass_active_tokens = 0u;
        bool alloc_ok = true;
        for (size_t s = 0; s < picked; s++) {
            TriPiEmbedBatchJob *j = pass_slots[s].job;
            const BatchPreparedItem *it = &j->items[pass_slots[s].item_idx];
            slot_inputs[s].token_ids      = it->token_ids;
            slot_inputs[s].attention_mask = it->attention_mask;
            slot_inputs[s].seq_len        = it->seq_len;
            slot_inputs[s].active_len     = it->active_len;
            slot_inputs[s].pool_pos       = it->pool_pos;
            slot_inputs[s].orig_index     = it->orig_index;
            slot_inputs[s].request_id     = j->request_id;
            pass_active_tokens           += (uint64_t)it->active_len;

            size_t rows = want_all_hidden ? (size_t)it->seq_len : 1u;
            if (rows > SIZE_MAX / Hsz || rows * Hsz > SIZE_MAX / sizeof(float)) {
                alloc_ok = false;
                break;
            }
            slot_helems[s] = rows * Hsz;
            slot_hbufs[s]  = (float *)malloc(slot_helems[s] * sizeof(float));
            if (!slot_hbufs[s]) {
                alloc_ok = false;
                break;
            }
            tripi_embed_fill_sentinel(slot_hbufs[s], slot_helems[s]);
        }

        uint64_t t0 = eb_mono_ns();
        int backend_rc = 0;
        char berr[192] = {0};

        if (!alloc_ok) {
            backend_rc = -1;
            snprintf(berr, sizeof(berr), "out of memory allocating micro-batch hidden buffers");
        } else {
            if (sched->ops.reset) sched->ops.reset(sched->backend_ctx);
            if (use_kernel_batch) {
                backend_rc = sched->ops.forward_batch_hidden(
                    sched->backend_ctx, slot_inputs, picked, want_all_hidden,
                    slot_hbufs, berr, sizeof(berr));
            } else {
                backend_rc = sched->ops.forward_single_hidden(
                    sched->backend_ctx,
                    slot_inputs[0].token_ids,
                    slot_inputs[0].attention_mask,
                    slot_inputs[0].seq_len,
                    want_all_hidden,
                    slot_hbufs[0],
                    berr, sizeof(berr));
            }
        }

        /* Verify sentinel + pool + normalize per slot, isolating per-slot failures */
        bool                slot_ok[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        TriPiEmbedStatus    slot_st[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        TriPiEmbedCtxDetail slot_dt[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        char                slot_err[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS][256];
        uint64_t            pass_sentinel_failures = 0u;

        for (size_t s = 0; s < picked; s++) {
            slot_ok[s]     = false;
            slot_st[s]     = TRIPI_EMBED_OK;
            slot_dt[s]     = TRIPI_EMBED_CTX_OK;
            slot_err[s][0] = '\0';

            if (!alloc_ok) {
                slot_st[s] = TRIPI_EMBED_ERR_OOM;
                slot_dt[s] = TRIPI_EMBED_CTX_ERR_BACKEND;
                snprintf(slot_err[s], sizeof(slot_err[s]), "%s", berr);
                continue;
            }
            if (backend_rc != 0) {
                slot_st[s] = TRIPI_EMBED_ERR_MISSING_MATRIX;
                slot_dt[s] = TRIPI_EMBED_CTX_ERR_BACKEND;
                snprintf(slot_err[s], sizeof(slot_err[s]),
                         "embedding backend forward failed: %s",
                         berr[0] ? berr : "forward error");
                continue;
            }

            TriPiEmbedBatchJob *j = pass_slots[s].job;
            const BatchPreparedItem *it = &j->items[pass_slots[s].item_idx];

            /* Verify EVERY active hidden float was overwritten and finite */
            TriPiEmbedSentinelReport srep;
            memset(&srep, 0, sizeof(srep));
            srep.ok = true;
            if (!want_all_hidden) {
                (void)tripi_embed_verify_sentinel(slot_hbufs[s], Hsz, &srep);
            } else {
                bool first_bad_set = false;
                for (int32_t t = 0; t < it->seq_len; t++) {
                    if (it->attention_mask[t] == 0u) continue;
                    TriPiEmbedSentinelReport rrep;
                    if (!tripi_embed_verify_sentinel(slot_hbufs[s] + (size_t)t * Hsz, Hsz, &rrep)) {
                        srep.ok = false;
                        if (!first_bad_set) {
                            srep.first_bad_index = (size_t)t * Hsz + rrep.first_bad_index;
                            first_bad_set = true;
                        }
                        if (rrep.unwritten_sentinel) {
                            srep.unwritten_sentinel = true;
                            srep.sentinel_count    += rrep.sentinel_count;
                        }
                        if (rrep.nonfinite_value) {
                            srep.nonfinite_value = true;
                            srep.nonfinite_count += rrep.nonfinite_count;
                        }
                    }
                }
            }

            if (!srep.ok) {
                if (srep.unwritten_sentinel) {
                    pass_sentinel_failures++;
                    slot_st[s] = TRIPI_EMBED_ERR_MISSING_MATRIX;
                    slot_dt[s] = TRIPI_EMBED_CTX_ERR_SENTINEL;
                    snprintf(slot_err[s], sizeof(slot_err[s]),
                             "input[%zu] hidden buffer retained sentinel 0x7FC0BEEF (%zu unwritten, first idx=%zu)",
                             it->orig_index, srep.sentinel_count, srep.first_bad_index);
                } else {
                    slot_st[s] = TRIPI_EMBED_ERR_DEGENERATE_NORM;
                    slot_dt[s] = TRIPI_EMBED_CTX_ERR_NONFINITE;
                    snprintf(slot_err[s], sizeof(slot_err[s]),
                             "input[%zu] hidden buffer contained %zu non-finite float(s) (first idx=%zu)",
                             it->orig_index, srep.nonfinite_count, srep.first_bad_index);
                }
                continue;
            }

            /* Pool & normalize directly into caller's exact original output index */
            float *dst = j->vectors + it->orig_index * (size_t)j->out_dim;
            TriPiEmbedStatus pst = tripi_embed_pool_and_normalize(
                slot_hbufs[s],
                it->seq_len,
                sched->meta.hidden_dim,
                it->attention_mask,
                sched->meta.pooling,
                !want_all_hidden,
                j->out_dim,
                sched->meta.mrl_supported,
                j->req.normalize,
                dst,
                slot_err[s],
                sizeof(slot_err[s])
            );
            if (pst != TRIPI_EMBED_OK) {
                slot_st[s] = pst;
                slot_dt[s] = (pst == TRIPI_EMBED_ERR_DEGENERATE_NORM)
                           ? TRIPI_EMBED_CTX_ERR_NONFINITE
                           : TRIPI_EMBED_CTX_ERR_BACKEND;
                continue;
            }
            slot_ok[s] = true;
        }

        uint64_t t1 = eb_mono_ns();
        uint64_t elapsed_ns = (t1 >= t0) ? (t1 - t0) : 0u;

        for (size_t s = 0; s < picked; s++) {
            free(slot_hbufs[s]);
        }

        /* 4. Commit telemetry and finalize completed/failed/cancelled jobs */
        TriPiEmbedBatchJob *done_jobs[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS];
        uint8_t             done_kind[TRIPI_EMBED_BATCH_HARD_MAX_SLOTS]; /* 0=ok, 1=fail, 2=cancel */
        size_t              n_done_jobs = 0u;

        bool mixed_jobs = false;
        for (size_t s = 1; s < picked; s++) {
            if (pass_slots[s].job != pass_slots[0].job) {
                mixed_jobs = true;
                break;
            }
        }

        pthread_mutex_lock(&sched->mu);

        if (use_kernel_batch) {
            throughput_record(&sched->tel.kernel_batch_stats, picked, pass_active_tokens, elapsed_ns);
        } else {
            throughput_record(&sched->tel.serial_stats, picked, pass_active_tokens, elapsed_ns);
        }
        sched->tel.sentinel_failures += pass_sentinel_failures;
        if (mixed_jobs) sched->tel.fairness_interleaves++;

        for (size_t s = 0; s < picked; s++) {
            TriPiEmbedBatchJob *j = pass_slots[s].job;
            if (j->in_flight_items > 0u) j->in_flight_items--;
            if (!slot_ok[s]) {
                if (!j->failed) {
                    j->failed      = true;
                    j->fail_status = slot_st[s];
                    j->fail_detail = slot_dt[s];
                    snprintf(j->fail_err, sizeof(j->fail_err), "%.*s",
                             (int)(sizeof(j->fail_err) - 1u), slot_err[s]);
                }
            } else {
                j->completed_items++;
            }
        }

        for (size_t s = 0; s < picked; s++) {
            TriPiEmbedBatchJob *j = pass_slots[s].job;
            if (ptr_in_list(done_jobs, n_done_jobs, j)) continue;

            bool is_cancelled = atomic_load_explicit(&j->cancel_flag, memory_order_acquire) ||
                                (sched->stopping && !sched->drain_on_stop);
            if (j->failed) {
                if (tenant_queue_remove_job_locked(sched, j)) {
                    sched->tel.requests_failed++;
                    done_jobs[n_done_jobs] = j;
                    done_kind[n_done_jobs] = 1u;
                    n_done_jobs++;
                }
            } else if (is_cancelled && j->completed_items < j->n_inputs) {
                if (tenant_queue_remove_job_locked(sched, j)) {
                    sched->tel.requests_cancelled++;
                    done_jobs[n_done_jobs] = j;
                    done_kind[n_done_jobs] = 2u;
                    n_done_jobs++;
                }
            } else if (j->completed_items == j->n_inputs) {
                if (tenant_queue_remove_job_locked(sched, j)) {
                    sched->tel.requests_completed++;
                    done_jobs[n_done_jobs] = j;
                    done_kind[n_done_jobs] = 0u;
                    n_done_jobs++;
                }
            }
        }

        pthread_mutex_unlock(&sched->mu);

        /* Publish results & wake waiters strictly OUTSIDE sched->mu */
        for (size_t i = 0; i < n_done_jobs; i++) {
            TriPiEmbedBatchJob *j = done_jobs[i];
            if (done_kind[i] == 0u) {
                job_complete_success(sched, j);
            } else if (done_kind[i] == 1u) {
                job_complete_failure(j, j->fail_status, j->fail_detail, j->fail_err);
            } else {
                job_complete_failure(j,
                                     TRIPI_EMBED_ERR_INVALID_ARG,
                                     TRIPI_EMBED_CTX_ERR_CANCELLED,
                                     "embedding request cancelled between micro-batch passes");
            }
            job_unref(j); /* release scheduler's reference */
        }

        for (size_t s = 0; s < picked; s++) {
            job_unref(pass_slots[s].job); /* release pass_slots reference */
        }
    }

    return NULL;
}

/* ============================================================================
 * Public Scheduler API
 * ============================================================================ */
void tripi_embed_batch_config_init(TriPiEmbedBatchConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->meta.bos_id  = -1;
    cfg->meta.eos_id  = -1;
    cfg->meta.pad_id  = -1;
    cfg->meta.cls_id  = -1;
    cfg->meta.sep_id  = -1;
    cfg->exec_mode    = TRIPI_EMBED_BATCH_EXEC_AUTO;
    cfg->max_batch_slots = TRIPI_EMBED_BATCH_DEFAULT_SLOTS;
    cfg->max_queue_depth = TRIPI_EMBED_BATCH_DEFAULT_QUEUE_DEPTH;
}

TriPiEmbedBatchScheduler *tripi_embed_batch_scheduler_create(
    const char *model_id,
    const TriPiTokenizer *tok_opt,
    const TriPiEmbedBatchBackendOps *ops,
    void *backend_ctx,
    const TriPiEmbedBatchConfig *cfg,
    char *err_buf,
    size_t err_cap
) {
    if (!eb_model_id_valid(model_id)) {
        eb_set_err(err_buf, err_cap, "batch scheduler requires a valid explicit model_id");
        return NULL;
    }
    if (!ops || !cfg) {
        eb_set_err(err_buf, err_cap, "batch scheduler requires non-NULL ops and cfg");
        return NULL;
    }
    if (cfg->exec_mode == TRIPI_EMBED_BATCH_EXEC_KERNEL_BATCH && !ops->forward_batch_hidden) {
        eb_set_err(err_buf, err_cap, "EXEC_KERNEL_BATCH requires non-NULL forward_batch_hidden");
        return NULL;
    }
    if (cfg->exec_mode == TRIPI_EMBED_BATCH_EXEC_SERIAL && !ops->forward_single_hidden) {
        eb_set_err(err_buf, err_cap, "EXEC_SERIAL requires non-NULL forward_single_hidden");
        return NULL;
    }
    if (!ops->forward_batch_hidden && !ops->forward_single_hidden) {
        eb_set_err(err_buf, err_cap, "at least one forward callback must be provided");
        return NULL;
    }

    const TriPiEmbedModelMeta *m = &cfg->meta;
    if (m->hidden_dim <= 0 || m->hidden_dim > 65536 || m->vocab_size <= 0) {
        eb_set_err(err_buf, err_cap, "invalid model geometry (H=%d vocab=%d)",
                   m->hidden_dim, m->vocab_size);
        return NULL;
    }
    if (m->pooling != TRIPI_EMBED_POOL_LAST &&
        m->pooling != TRIPI_EMBED_POOL_MEAN &&
        m->pooling != TRIPI_EMBED_POOL_CLS &&
        m->pooling != TRIPI_EMBED_POOL_MAX) {
        eb_set_err(err_buf, err_cap, "unsupported pooling mode (%s)",
                   tripi_embed_pooling_name(m->pooling));
        return NULL;
    }

    int32_t def_dim = (cfg->default_dim > 0) ? cfg->default_dim : m->hidden_dim;
    if (!eb_dim_allowed_meta(m, def_dim)) {
        eb_set_err(err_buf, err_cap, "default_dim=%d not permitted by MRL metadata", def_dim);
        return NULL;
    }

    TriPiEmbedBatchScheduler *sched = (TriPiEmbedBatchScheduler *)calloc(1u, sizeof(*sched));
    if (!sched) {
        eb_set_err(err_buf, err_cap, "out of memory allocating batch scheduler");
        return NULL;
    }

    snprintf(sched->model_id, sizeof(sched->model_id), "%s", model_id);
    sched->tok         = tok_opt;
    sched->ops         = *ops;
    sched->backend_ctx = backend_ctx;
    sched->own_backend = cfg->own_backend;
    sched->meta        = *m;
    sched->default_dim = def_dim;
    sched->alloc       = cfg->alloc;
    sched->exec_mode   = cfg->exec_mode;

    int32_t mt = cfg->max_tokens_per_input;
    if (mt <= 0) {
        mt = (m->context_length > 0 && m->context_length < TRIPI_EMBED_CTX_DEFAULT_MAX_TOKENS)
           ? m->context_length : TRIPI_EMBED_CTX_DEFAULT_MAX_TOKENS;
    }
    if (mt > TRIPI_EMBED_CTX_HARD_MAX_TOKENS) mt = TRIPI_EMBED_CTX_HARD_MAX_TOKENS;
    if (m->context_length > 0 && mt > m->context_length) mt = m->context_length;
    sched->max_tokens_per_input = mt;

    size_t mi = cfg->max_inputs ? cfg->max_inputs : TRIPI_EMBED_DEFAULT_MAX_INPUTS;
    if (mi > TRIPI_EMBED_HARD_MAX_INPUTS) mi = TRIPI_EMBED_HARD_MAX_INPUTS;
    sched->max_inputs        = mi;
    sched->max_total_tokens  = cfg->max_total_tokens  ? cfg->max_total_tokens  : TRIPI_EMBED_DEFAULT_MAX_TOTAL_TOKENS;
    sched->max_input_bytes   = cfg->max_input_bytes   ? cfg->max_input_bytes   : TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES;
    sched->max_total_bytes   = cfg->max_total_bytes   ? cfg->max_total_bytes   : TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES;
    sched->max_output_floats = cfg->max_output_floats ? cfg->max_output_floats : TRIPI_EMBED_DEFAULT_MAX_OUTPUT_FLOATS;
    sched->max_mem_bytes     = cfg->max_mem_bytes     ? cfg->max_mem_bytes     : (64u * 1024u * 1024u);

    size_t slots = cfg->max_batch_slots ? cfg->max_batch_slots : TRIPI_EMBED_BATCH_DEFAULT_SLOTS;
    if (slots > TRIPI_EMBED_BATCH_HARD_MAX_SLOTS) slots = TRIPI_EMBED_BATCH_HARD_MAX_SLOTS;
    sched->max_batch_slots = slots;

    size_t mbt = cfg->max_batch_tokens;
    if (mbt == 0u) {
        mbt = slots * (size_t)mt;
    }
    if (mbt < (size_t)mt) mbt = (size_t)mt;
    sched->max_batch_tokens  = mbt;
    sched->max_seq_len_delta = cfg->max_seq_len_delta;

    size_t qd = cfg->max_queue_depth ? cfg->max_queue_depth : TRIPI_EMBED_BATCH_DEFAULT_QUEUE_DEPTH;
    if (qd > TRIPI_EMBED_BATCH_HARD_MAX_QUEUE_DEPTH) qd = TRIPI_EMBED_BATCH_HARD_MAX_QUEUE_DEPTH;
    sched->max_queue_depth     = qd;
    sched->tel.max_batch_slots = slots;
    sched->next_req_id         = 1u;

    if (pthread_mutex_init(&sched->mu, NULL) != 0) {
        free(sched);
        eb_set_err(err_buf, err_cap, "failed to initialize scheduler mutex");
        return NULL;
    }
    if (eb_cond_init_monotonic(&sched->cv) != 0) {
        pthread_mutex_destroy(&sched->mu);
        free(sched);
        eb_set_err(err_buf, err_cap, "failed to initialize scheduler condvar");
        return NULL;
    }
    if (pthread_create(&sched->worker, NULL, batch_worker_main, sched) != 0) {
        pthread_cond_destroy(&sched->cv);
        pthread_mutex_destroy(&sched->mu);
        free(sched);
        eb_set_err(err_buf, err_cap, "failed to start batch scheduler worker thread");
        return NULL;
    }
    sched->worker_started = true;
    return sched;
}

void tripi_embed_batch_scheduler_shutdown(TriPiEmbedBatchScheduler *sched, bool drain) {
    if (!sched) return;
    pthread_mutex_lock(&sched->mu);
    sched->stopping          = true;
    sched->drain_on_stop     = drain;
    sched->tel.shutting_down = true;
    if (!drain) {
        for (size_t ti = 0; ti < sched->n_tenants; ti++) {
            TenantQueue *tq = &sched->tenants[ti];
            for (size_t ji = 0; ji < tq->n_jobs; ji++) {
                atomic_store_explicit(&tq->jobs[ji]->cancel_flag, true, memory_order_release);
            }
        }
    }
    pthread_cond_broadcast(&sched->cv);
    bool should_join = (sched->worker_started && !sched->worker_joined);
    if (should_join) sched->worker_joined = true;
    pthread_mutex_unlock(&sched->mu);

    if (should_join) {
        (void)pthread_join(sched->worker, NULL);
    }
}

void tripi_embed_batch_scheduler_destroy(TriPiEmbedBatchScheduler *sched) {
    if (!sched) return;
    tripi_embed_batch_scheduler_shutdown(sched, false);
    for (size_t ti = 0; ti < sched->n_tenants; ti++) {
        free(sched->tenants[ti].jobs);
    }
    free(sched->tenants);
    if (sched->own_backend && sched->ops.destroy && sched->backend_ctx) {
        sched->ops.destroy(sched->backend_ctx);
    }
    pthread_cond_destroy(&sched->cv);
    pthread_mutex_destroy(&sched->mu);
    free(sched);
}

TriPiEmbedCtxDetail tripi_embed_batch_submit(
    TriPiEmbedBatchScheduler *sched,
    const char *tenant_id_opt,
    const TriPiEmbedRequest *req,
    TriPiEmbedBatchJob **out_job,
    char *err_buf,
    size_t err_cap
) {
    if (out_job) *out_job = NULL;
    if (!sched || !req || !out_job) {
        eb_set_err(err_buf, err_cap, "invalid batch submit arguments");
        return TRIPI_EMBED_CTX_ERR_INVALID_ARG;
    }

    TriPiEmbedBatchJob *job = (TriPiEmbedBatchJob *)calloc(1u, sizeof(*job));
    if (!job) {
        eb_set_err(err_buf, err_cap, "out of memory allocating batch job");
        return TRIPI_EMBED_CTX_ERR_BACKEND;
    }
    if (pthread_mutex_init(&job->mu, NULL) != 0) {
        free(job);
        eb_set_err(err_buf, err_cap, "failed to initialize job mutex");
        return TRIPI_EMBED_CTX_ERR_BACKEND;
    }
    if (eb_cond_init_monotonic(&job->cv) != 0) {
        pthread_mutex_destroy(&job->mu);
        free(job);
        eb_set_err(err_buf, err_cap, "failed to initialize job condvar");
        return TRIPI_EMBED_CTX_ERR_BACKEND;
    }

    job->refcount = 2; /* 1 for caller + 1 for scheduler */
    job->alloc    = sched->alloc;
    atomic_init(&job->cancel_flag, false);
    eb_sanitize_tenant(tenant_id_opt, job->tenant_id);

    /* Deep-copy request payload for concurrent caller isolation */
    job->req = *req;
    if (req->model && req->model[0]) {
        job->owned_model = strdup(req->model);
        if (!job->owned_model) goto oom;
        job->req.model = job->owned_model;
    } else {
        job->req.model = NULL;
    }

    job->n_inputs = req->n_inputs;
    if (req->n_inputs > 0u && req->inputs) {
        job->owned_inputs   = (TriPiEmbedInput *)calloc(req->n_inputs, sizeof(TriPiEmbedInput));
        job->owned_texts    = (char **)calloc(req->n_inputs, sizeof(char *));
        job->owned_tok_bufs = (int32_t **)calloc(req->n_inputs, sizeof(int32_t *));
        if (!job->owned_inputs || !job->owned_texts || !job->owned_tok_bufs) goto oom;

        for (size_t i = 0; i < req->n_inputs; i++) {
            const TriPiEmbedInput *src = &req->inputs[i];
            TriPiEmbedInput *dst = &job->owned_inputs[i];
            dst->kind = src->kind;
            if (src->kind == TRIPI_EMBED_INPUT_TEXT) {
                dst->text_len = src->text_len;
                if (src->text && src->text_len > 0u) {
                    char *cp = (char *)malloc(src->text_len + 1u);
                    if (!cp) goto oom;
                    memcpy(cp, src->text, src->text_len);
                    cp[src->text_len]   = '\0';
                    job->owned_texts[i] = cp;
                    dst->text           = cp;
                }
            } else if (src->kind == TRIPI_EMBED_INPUT_TOKENS) {
                dst->n_tokens = src->n_tokens;
                if (src->token_ids && src->n_tokens > 0u) {
                    if (src->n_tokens > SIZE_MAX / sizeof(int32_t)) goto oom;
                    int32_t *cp = (int32_t *)malloc(src->n_tokens * sizeof(int32_t));
                    if (!cp) goto oom;
                    memcpy(cp, src->token_ids, src->n_tokens * sizeof(int32_t));
                    job->owned_tok_bufs[i] = cp;
                    dst->token_ids         = cp;
                }
            }
        }
        job->req.inputs = job->owned_inputs;
    } else {
        job->req.inputs   = NULL;
        job->req.n_inputs = 0u;
    }

    pthread_mutex_lock(&sched->mu);
    if (sched->stopping) {
        sched->tel.requests_rejected_shutdown++;
        pthread_mutex_unlock(&sched->mu);
        job->refcount = 1;
        job_unref(job);
        eb_set_err(err_buf, err_cap, "embedding batch scheduler is shutting down");
        return TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN;
    }
    if (sched->active_jobs >= sched->max_queue_depth) {
        sched->tel.requests_rejected_full++;
        pthread_mutex_unlock(&sched->mu);
        job->refcount = 1;
        job_unref(job);
        eb_set_err(err_buf, err_cap, "embedding batch scheduler queue full (limit=%zu)",
                   sched->max_queue_depth);
        return TRIPI_EMBED_CTX_ERR_QUEUE_FULL;
    }

    job->request_id = sched->next_req_id++;
    if (tenant_queue_add_job_locked(sched, job) != 0) {
        pthread_mutex_unlock(&sched->mu);
        job->refcount = 1;
        job_unref(job);
        eb_set_err(err_buf, err_cap, "out of memory admitting batch job");
        return TRIPI_EMBED_CTX_ERR_BACKEND;
    }
    sched->tel.requests_submitted++;
    pthread_cond_signal(&sched->cv);
    pthread_mutex_unlock(&sched->mu);

    *out_job = job;
    return TRIPI_EMBED_CTX_OK;

oom:
    job->refcount = 1;
    job_unref(job);
    eb_set_err(err_buf, err_cap, "out of memory deep-copying batch embed request");
    return TRIPI_EMBED_CTX_ERR_BACKEND;
}

void tripi_embed_batch_cancel(TriPiEmbedBatchScheduler *sched, TriPiEmbedBatchJob *job) {
    if (!job) return;
    atomic_store_explicit(&job->cancel_flag, true, memory_order_release);
    if (sched) {
        pthread_mutex_lock(&sched->mu);
        pthread_cond_signal(&sched->cv);
        pthread_mutex_unlock(&sched->mu);
    }
}

TriPiEmbedStatus tripi_embed_batch_wait(
    TriPiEmbedBatchJob *job,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
) {
    if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_OK;
    if (out_resp) memset(out_resp, 0, sizeof(*out_resp));
    if (!job || !out_resp) {
        if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_ERR_INVALID_ARG;
        eb_set_err(err_buf, err_cap, "invalid batch wait arguments");
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    struct timespec deadline;
    bool has_deadline = (timeout_ms > 0u);
    if (has_deadline) {
        clock_gettime(CLOCK_MONOTONIC, &deadline);
        uint64_t add_ns = (uint64_t)timeout_ms * 1000000ULL;
        uint64_t tot_ns = (uint64_t)deadline.tv_nsec + add_ns;
        deadline.tv_sec  += (time_t)(tot_ns / 1000000000ULL);
        deadline.tv_nsec  = (long)(tot_ns % 1000000000ULL);
    }

    pthread_mutex_lock(&job->mu);
    while (!job->done) {
        if (has_deadline) {
            int rc = pthread_cond_timedwait(&job->cv, &job->mu, &deadline);
            if (rc == ETIMEDOUT && !job->done) {
                pthread_mutex_unlock(&job->mu);
                if (out_detail_opt) *out_detail_opt = TRIPI_EMBED_CTX_ERR_TIMEOUT;
                eb_set_err(err_buf, err_cap, "batch embed wait timed out after %u ms", timeout_ms);
                return TRIPI_EMBED_ERR_INVALID_ARG;
            }
        } else {
            pthread_cond_wait(&job->cv, &job->mu);
        }
    }

    TriPiEmbedStatus    st     = job->status;
    TriPiEmbedCtxDetail detail = job->detail;
    if (st == TRIPI_EMBED_OK && !job->resp_moved) {
        *out_resp       = job->resp;
        job->resp_moved = true;
        memset(&job->resp, 0, sizeof(job->resp));
    } else if (st != TRIPI_EMBED_OK) {
        eb_set_err(err_buf, err_cap, "%s", job->err_msg);
    }
    pthread_mutex_unlock(&job->mu);

    if (out_detail_opt) *out_detail_opt = detail;
    return st;
}

void tripi_embed_batch_job_release(TriPiEmbedBatchJob *job) {
    job_unref(job);
}

TriPiEmbedStatus tripi_embed_batch_encode_sync(
    TriPiEmbedBatchScheduler *sched,
    const char *tenant_id_opt,
    const TriPiEmbedRequest *req,
    uint32_t timeout_ms,
    TriPiEmbedResponse *out_resp,
    TriPiEmbedCtxDetail *out_detail_opt,
    char *err_buf,
    size_t err_cap
) {
    TriPiEmbedBatchJob *job = NULL;
    TriPiEmbedCtxDetail sub = tripi_embed_batch_submit(sched, tenant_id_opt, req,
                                                       &job, err_buf, err_cap);
    if (sub != TRIPI_EMBED_CTX_OK) {
        if (out_detail_opt) *out_detail_opt = sub;
        if (out_resp) memset(out_resp, 0, sizeof(*out_resp));
        return (sub == TRIPI_EMBED_CTX_ERR_QUEUE_FULL ||
                sub == TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN)
             ? TRIPI_EMBED_ERR_BUDGET_EXCEEDED
             : TRIPI_EMBED_ERR_INVALID_ARG;
    }

    TriPiEmbedCtxDetail det = TRIPI_EMBED_CTX_OK;
    TriPiEmbedStatus st = tripi_embed_batch_wait(job, timeout_ms, out_resp,
                                                 &det, err_buf, err_cap);
    if (out_detail_opt) *out_detail_opt = det;
    if (st != TRIPI_EMBED_OK && det == TRIPI_EMBED_CTX_ERR_TIMEOUT) {
        tripi_embed_batch_cancel(sched, job);
    }
    tripi_embed_batch_job_release(job);
    return st;
}

void tripi_embed_batch_telemetry_snapshot(
    const TriPiEmbedBatchScheduler *sched,
    TriPiEmbedBatchTelemetry *out_tel
) {
    if (!out_tel) return;
    memset(out_tel, 0, sizeof(*out_tel));
    if (!sched) return;
    TriPiEmbedBatchScheduler *m = (TriPiEmbedBatchScheduler *)sched;
    pthread_mutex_lock(&m->mu);
    *out_tel = m->tel;
    pthread_mutex_unlock(&m->mu);
}

void tripi_embed_batch_telemetry_reset(TriPiEmbedBatchScheduler *sched) {
    if (!sched) return;
    pthread_mutex_lock(&sched->mu);
    size_t cur_active  = sched->active_jobs;
    size_t slots       = sched->max_batch_slots;
    bool   shutting    = sched->stopping;
    memset(&sched->tel, 0, sizeof(sched->tel));
    sched->tel.active_jobs     = cur_active;
    sched->tel.max_batch_slots = slots;
    sched->tel.shutting_down   = shutting;
    pthread_mutex_unlock(&sched->mu);
}

/* ============================================================================
 * Optional `--embed-model` Co-Residency Admission Helper
 * ============================================================================ */
const char *tripi_embed_residency_mode_name(TriPiEmbedResidencyMode mode) {
    switch (mode) {
        case TRIPI_EMBED_RESIDENCY_CORESIDENT: return "coresident";
        case TRIPI_EMBED_RESIDENCY_DEDICATED:
        default:                               return "dedicated";
    }
}

const char *tripi_embed_coresidency_reason_name(TriPiEmbedCoresidencyReason reason) {
    switch (reason) {
        case TRIPI_EMBED_CORES_ADMITTED:               return "admitted";
        case TRIPI_EMBED_CORES_DENIED_DISABLED:        return "disabled_default_dedicated";
        case TRIPI_EMBED_CORES_DENIED_INVALID_ARGS:    return "invalid_args";
        case TRIPI_EMBED_CORES_DENIED_WRONG_ROLE:      return "wrong_model_role";
        case TRIPI_EMBED_CORES_DENIED_RAM_BUDGET:      return "ram_budget_exceeded";
        case TRIPI_EMBED_CORES_DENIED_HEADROOM:        return "insufficient_headroom";
        case TRIPI_EMBED_CORES_DENIED_ACCEL_CONFLICT:  return "accelerator_lease_conflict";
        case TRIPI_EMBED_CORES_DENIED_DEV_QUARANTINED: return "device_domain_quarantined";
        case TRIPI_EMBED_CORES_DENIED_MGR_SHUTDOWN:    return "model_manager_shutting_down";
        default:                                       return "unknown";
    }
}

void tripi_embed_coresidency_request_init(TriPiEmbedCoresidencyRequest *req) {
    if (!req) return;
    memset(req, 0, sizeof(*req));
    req->enable_coresidency  = false;
    req->embed_role          = TRIPI_MODEL_ROLE_EMBED;
    req->embed_device_policy = TRIPI_DEV_POLICY_CPU;
}

static uint32_t derive_embed_domains(TriPiDevicePolicy policy, uint32_t explicit_domains) {
    if (explicit_domains != 0u) return explicit_domains;
    switch (policy) {
        case TRIPI_DEV_POLICY_CPU:
        case TRIPI_DEV_POLICY_AUTO:
            /* S2 isolation: unreserved co-resident models default to CPU-only */
            return TRIPI_LEASE_DEV_CPU;
        case TRIPI_DEV_POLICY_NPU:
            return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU;
        case TRIPI_DEV_POLICY_GPU:
            return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_GPU_CHAIN;
        case TRIPI_DEV_POLICY_ACCEL:
            return TRIPI_LEASE_DEV_CPU | TRIPI_LEASE_DEV_NPU | TRIPI_LEASE_DEV_GPU_CHAIN;
        default:
            return TRIPI_LEASE_DEV_CPU;
    }
}

TriPiEmbedResidencyMode tripi_embed_coresidency_check(
    TriPiModelManager *mgr_opt,
    TriPiDeviceLeaseRegistry *lease_reg_opt,
    const TriPiEmbedCoresidencyRequest *req,
    TriPiEmbedCoresidencyDecision *out_decision
) {
    TriPiEmbedCoresidencyDecision dec;
    memset(&dec, 0, sizeof(dec));
    dec.mode = TRIPI_EMBED_RESIDENCY_DEDICATED; /* fail-safe default */

    if (!req) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_INVALID_ARGS;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "co-residency request is NULL; defaulting to dedicated mode");
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }

    if (!req->enable_coresidency) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_DISABLED;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "--embed-model co-residency not enabled; using dedicated mode");
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }

    if (req->embed_role != TRIPI_MODEL_ROLE_EMBED &&
        req->embed_role != TRIPI_MODEL_ROLE_EMBED_STATIC) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_WRONG_ROLE;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "model role \"%s\" is not an embedding role; refusing co-residency",
                 tripi_model_role_name(req->embed_role));
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }

    uint64_t embed_steady = 0u;
    uint64_t embed_peak   = 0u;
    if (tripi_model_mem_estimate_steady(&req->embed_mem, &embed_steady) != 0 ||
        tripi_model_mem_estimate_peak(&req->embed_mem, &embed_peak) != 0 ||
        embed_steady == 0u) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_INVALID_ARGS;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "invalid or zero embedding RAM estimate; defaulting to dedicated mode");
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }
    dec.embed_steady_bytes = embed_steady;
    dec.embed_peak_bytes   = embed_peak;

    /* 1. Gather shared RAM budget, current reservations & headroom from TriPiModelManager */
    uint64_t ram_budget       = req->ram_budget_bytes;
    uint64_t current_reserved = req->primary_reserved_bytes;
    uint64_t req_headroom     = req->min_headroom_bytes;

    if (mgr_opt) {
        TriPiModelManagerStats mstats;
        memset(&mstats, 0, sizeof(mstats));
        if (tripi_model_manager_stats(mgr_opt, &mstats) != TRIPI_MM_OK) {
            dec.reason = TRIPI_EMBED_CORES_DENIED_INVALID_ARGS;
            snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                     "failed to query TriPiModelManager stats; defaulting to dedicated mode");
            if (out_decision) *out_decision = dec;
            return dec.mode;
        }
        if (mstats.shutting_down) {
            dec.reason = TRIPI_EMBED_CORES_DENIED_MGR_SHUTDOWN;
            snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                     "TriPiModelManager is shutting down; refusing co-residency");
            if (out_decision) *out_decision = dec;
            return dec.mode;
        }
        if (ram_budget == 0u) ram_budget = mstats.ram_budget_bytes;
        /* Note: TriPiModelManager::total_reserved_bytes already includes server_headroom_bytes;
         * subtract server_headroom_bytes here so headroom is accounted exactly once below. */
        uint64_t mgr_models_reserved = (mstats.total_reserved_bytes >= mstats.server_headroom_bytes)
                                     ? (mstats.total_reserved_bytes - mstats.server_headroom_bytes)
                                     : 0u;
        if (mgr_models_reserved > current_reserved) {
            current_reserved = mgr_models_reserved;
        }
        if (mstats.server_headroom_bytes > req_headroom) {
            req_headroom = mstats.server_headroom_bytes;
        }
    }

    dec.ram_budget_bytes        = ram_budget;
    dec.current_reserved_bytes  = current_reserved;
    dec.required_headroom_bytes = req_headroom;

    if (ram_budget == 0u) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_INVALID_ARGS;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "shared RAM budget is 0; defaulting to dedicated mode");
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }

    if (current_reserved > UINT64_MAX - embed_peak) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_RAM_BUDGET;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "projected co-resident RAM overflow; defaulting to dedicated mode");
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }
    uint64_t projected_peak   = current_reserved + embed_peak;
    uint64_t projected_steady = current_reserved + embed_steady;
    dec.projected_peak_bytes  = projected_peak;

    if (projected_peak > ram_budget) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_RAM_BUDGET;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "co-residency peak (%llu B = primary %llu + embed %llu) exceeds RAM budget (%llu B); defaulting to dedicated mode",
                 (unsigned long long)projected_peak,
                 (unsigned long long)current_reserved,
                 (unsigned long long)embed_peak,
                 (unsigned long long)ram_budget);
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }

    uint64_t rem_peak   = ram_budget - projected_peak;
    uint64_t rem_steady = (projected_steady <= ram_budget) ? (ram_budget - projected_steady) : 0u;
    dec.remaining_after_peak_bytes   = rem_peak;
    dec.remaining_after_steady_bytes = rem_steady;

    if (rem_peak < req_headroom) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_HEADROOM;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "remaining RAM headroom after peak (%llu B) below required headroom (%llu B); defaulting to dedicated mode",
                 (unsigned long long)rem_peak,
                 (unsigned long long)req_headroom);
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }

    /* 2. Check TriPiDeviceLease accelerator exclusivity & timeout quarantine */
    uint32_t embed_domains = derive_embed_domains(req->embed_device_policy, req->embed_device_domains);
    dec.requested_embed_domains = embed_domains;

    uint32_t active_accel      = (req->primary_device_domains & TRIPI_LEASE_DEV_ACCEL_MASK);
    uint32_t quarantined_mask  = 0u;
    bool     vk_busy           = false;

    if (lease_reg_opt && tripi_dev_lease_snapshot_in) {
        TriPiDevLeaseSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        tripi_dev_lease_snapshot_in(lease_reg_opt, &snap);
        active_accel     |= (snap.active_accel_domains & TRIPI_LEASE_DEV_ACCEL_MASK);
        if (snap.active_accel_owners > 0u && active_accel == 0u) {
            active_accel = TRIPI_LEASE_DEV_NPU; /* conservatively mark exclusive accel busy */
        }
        quarantined_mask  = snap.quarantined_mask;
        vk_busy           = (snap.vk_shutdown_deferred || snap.vk_shutting_down);
    }

    dec.active_accel_domains = active_accel;
    dec.quarantined_domains  = quarantined_mask;

    if ((embed_domains & quarantined_mask) != 0u) {
        dec.reason = TRIPI_EMBED_CORES_DENIED_DEV_QUARANTINED;
        snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                 "requested embedding device domains (0x%x) intersect quarantined domains (0x%x); defaulting to dedicated mode",
                 embed_domains, quarantined_mask);
        if (out_decision) *out_decision = dec;
        return dec.mode;
    }

    if ((embed_domains & TRIPI_LEASE_DEV_ACCEL_MASK) != 0u) {
        if (active_accel != 0u || vk_busy) {
            dec.reason = TRIPI_EMBED_CORES_DENIED_ACCEL_CONFLICT;
            snprintf(dec.diagnostic, sizeof(dec.diagnostic),
                     "embedding model requested accelerator domains (0x%x) while exclusive accelerator lease is active (0x%x, vk_busy=%d); defaulting to dedicated mode",
                     embed_domains & TRIPI_LEASE_DEV_ACCEL_MASK,
                     active_accel, (int)vk_busy);
            if (out_decision) *out_decision = dec;
            return dec.mode;
        }
    }

    /* All budgets, headroom, and device exclusivity checks passed */
    dec.mode   = TRIPI_EMBED_RESIDENCY_CORESIDENT;
    dec.reason = TRIPI_EMBED_CORES_ADMITTED;
    snprintf(dec.diagnostic, sizeof(dec.diagnostic),
             "co-residency admitted (peak=%llu/%llu B, headroom_rem=%llu B, domains=0x%x)",
             (unsigned long long)projected_peak,
             (unsigned long long)ram_budget,
             (unsigned long long)rem_peak,
             embed_domains);
    if (out_decision) *out_decision = dec;
    return dec.mode;
}
