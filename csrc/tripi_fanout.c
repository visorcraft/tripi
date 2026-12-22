/*
 * tripi_fanout.c - Bounded Multi-Choice (`n > 1`) & `best_of` Candidate Fan-Out,
 *                  Deterministic Seed Derivation, Aggregate Quota Reservation,
 *                  Partial-Admission Rollback, Interleaved SSE Streaming, Exact
 *                  Logprob Sequence Ranking, and Atomic Cascade Cancellation (X1).
 *
 * Pure GNU C11 library: zero abort()/exit() calls anywhere.
 */
#define _GNU_SOURCE

#include "tripi_fanout.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

static void fanout_set_err(TriPiFanoutError *err,
                           int http_status,
                           int retry_after_s,
                           const char *param,
                           const char *fmt, ...) {
    if (!err) return;
    memset(err, 0, sizeof(*err));
    err->http_status   = http_status;
    err->retry_after_s = retry_after_s;
    if (param && param[0]) {
        snprintf(err->param, sizeof(err->param), "%s", param);
    }
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        (void)vsnprintf(err->message, sizeof(err->message), fmt, ap);
        va_end(ap);
    }
}

static bool fanout_json_i64(const TriPiJson *node, int64_t *out) {
    if (!node || node->type != TRIPI_JSON_NUMBER) return false;
    if ((node->num_flags & TRIPI_JSON_NUM_HAS_INT64) != 0u) {
        if (out) *out = node->num_exact.i64;
        return true;
    }
    if ((node->num_flags & (TRIPI_JSON_NUM_HAS_FRAC | TRIPI_JSON_NUM_HAS_EXP |
                            TRIPI_JSON_NUM_INT_OVERFLOW | TRIPI_JSON_NUM_F64_OVERFLOW)) != 0u) {
        return false;
    }
    double v = node->v.num;
    if (!isfinite(v) || floor(v) != v || v < (double)INT64_MIN || v >= 9223372036854775808.0) {
        return false;
    }
    if (out) *out = (int64_t)v;
    return true;
}

static bool fanout_json_u64(const TriPiJson *node, uint64_t *out) {
    if (!node || node->type != TRIPI_JSON_NUMBER) return false;
    if ((node->num_flags & TRIPI_JSON_NUM_HAS_UINT64) != 0u) {
        if (out) *out = node->num_exact.u64;
        return true;
    }
    int64_t iv = 0;
    if (!fanout_json_i64(node, &iv) || iv < 0) return false;
    if (out) *out = (uint64_t)iv;
    return true;
}

static bool fanout_json_f64(const TriPiJson *node, double *out) {
    if (!node || node->type != TRIPI_JSON_NUMBER) return false;
    if ((node->num_flags & TRIPI_JSON_NUM_F64_OVERFLOW) != 0u) return false;
    if (!isfinite(node->v.num)) return false;
    if (out) *out = node->v.num;
    return true;
}

static uint64_t fanout_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static bool fanout_client_disconnected(int client_fd) {
    if (client_fd < 0) return false;
    struct pollfd pfd;
    pfd.fd      = client_fd;
    pfd.events  = POLLIN | POLLERR | POLLHUP;
#ifdef POLLRDHUP
    pfd.events |= POLLRDHUP;
#endif
    pfd.revents = 0;
    int pr = poll(&pfd, 1u, 0);
    if (pr <= 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
#ifdef POLLRDHUP
    if (pfd.revents & POLLRDHUP) return true;
#endif
    if (pfd.revents & POLLIN) {
        char probe = 0;
        ssize_t n = recv(client_fd, &probe, 1u, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

/* ============================================================================
 * Policy & Request Validation
 * ============================================================================ */

void tripi_fanout_policy_default(TriPiFanoutPolicy *pol) {
    if (!pol) return;
    pol->max_n             = TRIPI_FANOUT_DEFAULT_MAX_N;
    pol->max_best_of       = TRIPI_FANOUT_DEFAULT_MAX_BEST_OF;
    pol->length_norm_alpha = TRIPI_FANOUT_DEFAULT_LEN_ALPHA;
}

int tripi_fanout_policy_validate(const TriPiFanoutPolicy *pol,
                                 char *err_buf, size_t err_cap) {
    if (!pol) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "NULL fanout policy");
        return -1;
    }
    if (pol->max_n < 1 || pol->max_n > TRIPI_FANOUT_HARD_MAX_N) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "max_n %d out of range [1, %d]",
                     pol->max_n, TRIPI_FANOUT_HARD_MAX_N);
        }
        return -1;
    }
    if (pol->max_best_of < pol->max_n || pol->max_best_of > TRIPI_FANOUT_HARD_MAX_BEST_OF) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "max_best_of %d out of range [%d, %d]",
                     pol->max_best_of, pol->max_n, TRIPI_FANOUT_HARD_MAX_BEST_OF);
        }
        return -1;
    }
    if (!isfinite(pol->length_norm_alpha) ||
        pol->length_norm_alpha < 0.0 ||
        pol->length_norm_alpha > TRIPI_FANOUT_MAX_LEN_ALPHA) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "length_norm_alpha must be finite in [0.0, %.1f]",
                     TRIPI_FANOUT_MAX_LEN_ALPHA);
        }
        return -1;
    }
    return 0;
}

void tripi_fanout_spec_default(TriPiFanoutSpec *spec) {
    if (!spec) return;
    memset(spec, 0, sizeof(*spec));
    spec->n                 = 1;
    spec->best_of           = 1;
    spec->length_norm_alpha = TRIPI_FANOUT_DEFAULT_LEN_ALPHA;
}

int tripi_fanout_validate_spec(const TriPiFanoutSpec *spec,
                               const TriPiFanoutPolicy *policy_opt,
                               TriPiFanoutError *err) {
    if (!spec) {
        fanout_set_err(err, 400, 0, NULL, "missing fan-out specification");
        return -1;
    }
    TriPiFanoutPolicy pol;
    if (policy_opt) {
        pol = *policy_opt;
    } else {
        tripi_fanout_policy_default(&pol);
    }
    char perr[192] = {0};
    if (tripi_fanout_policy_validate(&pol, perr, sizeof(perr)) != 0) {
        fanout_set_err(err, 500, 0, NULL, "%s", perr[0] ? perr : "invalid fan-out policy");
        return -1;
    }
    if (spec->n < 1 || spec->n > pol.max_n) {
        fanout_set_err(err, 400, 0, "n",
                       "n must be an integer between 1 and %d", pol.max_n);
        return -1;
    }
    if (spec->best_of < 1 || spec->best_of > pol.max_best_of) {
        fanout_set_err(err, 400, 0, "best_of",
                       "best_of must be an integer between 1 and %d", pol.max_best_of);
        return -1;
    }
    if (spec->best_of < spec->n) {
        fanout_set_err(err, 400, 0, "best_of",
                       "best_of (%d) must be greater than or equal to n (%d)",
                       spec->best_of, spec->n);
        return -1;
    }
    if (!isfinite(spec->length_norm_alpha) ||
        spec->length_norm_alpha < 0.0 ||
        spec->length_norm_alpha > TRIPI_FANOUT_MAX_LEN_ALPHA) {
        fanout_set_err(err, 400, 0, "best_of_length_penalty",
                       "best_of_length_penalty must be a finite number in [0.0, %.1f]",
                       TRIPI_FANOUT_MAX_LEN_ALPHA);
        return -1;
    }
    if (spec->stream && spec->best_of > spec->n) {
        fanout_set_err(err, 400, 0, "best_of",
                       "streaming is not supported when best_of (%d) > n (%d) because winners cannot be determined before completion",
                       spec->best_of, spec->n);
        return -1;
    }
    return 0;
}

int tripi_fanout_parse_json(const TriPiJson *body,
                            bool is_chat,
                            const TriPiFanoutPolicy *policy_opt,
                            TriPiFanoutSpec *out_spec,
                            TriPiFanoutError *err) {
    if (!out_spec) {
        fanout_set_err(err, 400, 0, NULL, "output spec pointer is NULL");
        return -1;
    }
    TriPiFanoutPolicy pol;
    if (policy_opt) pol = *policy_opt;
    else            tripi_fanout_policy_default(&pol);

    tripi_fanout_spec_default(out_spec);
    out_spec->is_chat           = is_chat;
    out_spec->length_norm_alpha = pol.length_norm_alpha;

    if (!body || body->type != TRIPI_JSON_OBJECT) {
        fanout_set_err(err, 400, 0, NULL, "request body must be a JSON object");
        return -1;
    }

    const TriPiJson *jstream = tripi_json_get(body, "stream");
    if (jstream && jstream->type != TRIPI_JSON_NULL) {
        if (jstream->type != TRIPI_JSON_BOOL) {
            fanout_set_err(err, 400, 0, "stream", "stream must be a boolean");
            return -1;
        }
        out_spec->stream = jstream->v.b;
    }

    const TriPiJson *jn = tripi_json_get(body, "n");
    if (jn && jn->type != TRIPI_JSON_NULL) {
        int64_t nv = 0;
        if (!fanout_json_i64(jn, &nv) || nv < 1 || nv > (int64_t)pol.max_n) {
            fanout_set_err(err, 400, 0, "n",
                           "n must be an integer between 1 and %d", pol.max_n);
            return -1;
        }
        out_spec->n     = (int)nv;
        out_spec->has_n = true;
    }

    const TriPiJson *jbo = tripi_json_get(body, "best_of");
    if (jbo && jbo->type != TRIPI_JSON_NULL) {
        int64_t bv = 0;
        if (!fanout_json_i64(jbo, &bv) || bv < 1 || bv > (int64_t)pol.max_best_of) {
            fanout_set_err(err, 400, 0, "best_of",
                           "best_of must be an integer between 1 and %d", pol.max_best_of);
            return -1;
        }
        out_spec->best_of     = (int)bv;
        out_spec->has_best_of = true;
    } else {
        out_spec->best_of = out_spec->n;
    }

    const TriPiJson *jalpha = tripi_json_get(body, "best_of_length_penalty");
    if (!jalpha) jalpha = tripi_json_get(body, "length_norm_alpha");
    if (jalpha && jalpha->type != TRIPI_JSON_NULL) {
        double av = 0.0;
        if (!fanout_json_f64(jalpha, &av) || av < 0.0 || av > TRIPI_FANOUT_MAX_LEN_ALPHA) {
            fanout_set_err(err, 400, 0, "best_of_length_penalty",
                           "best_of_length_penalty must be a finite number in [0.0, %.1f]",
                           TRIPI_FANOUT_MAX_LEN_ALPHA);
            return -1;
        }
        out_spec->length_norm_alpha = av;
    }

    const TriPiJson *jseed = tripi_json_get(body, "seed");
    if (jseed && jseed->type != TRIPI_JSON_NULL) {
        uint64_t sv = 0ULL;
        if (!fanout_json_u64(jseed, &sv)) {
            fanout_set_err(err, 400, 0, "seed", "seed must be a non-negative integer");
            return -1;
        }
        out_spec->has_base_seed = true;
        out_spec->base_seed     = sv;
    }

    return tripi_fanout_validate_spec(out_spec, &pol, err);
}

/* ============================================================================
 * Deterministic Seed Derivation & Sequence Ranking
 * ============================================================================ */

static _Atomic uint64_t g_fanout_unseeded_salt = 0x517cc1b727220a95ULL;

uint64_t tripi_fanout_derive_seed(uint64_t base_seed,
                                  bool has_base_seed,
                                  uint32_t choice_idx) {
    if (has_base_seed) {
        uint64_t eff_base = (base_seed != 0ULL) ? base_seed : 42ULL;
        uint64_t derived  = eff_base + (uint64_t)choice_idx;
        if (derived == 0ULL) derived = 1ULL;
        return derived;
    }
    struct timespec ts;
    uint64_t tmix = 0ULL;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        tmix = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec;
    }
    uint64_t seq = atomic_fetch_add_explicit(&g_fanout_unseeded_salt, 1ULL, memory_order_relaxed);
    uint64_t s = fanout_splitmix64(seq ^ tmix ^ ((uint64_t)choice_idx * 0x9e3779b97f4a7c15ULL));
    return (s != 0ULL) ? s : 1ULL;
}

double tripi_fanout_score_sequence(double sum_logprob,
                                   int32_t n_tokens,
                                   double alpha) {
    if (n_tokens <= 0 || !isfinite(sum_logprob) || !isfinite(alpha) || alpha < 0.0) {
        return -INFINITY;
    }
    double denom = 1.0;
    if (alpha == 0.0) {
        denom = 1.0;
    } else if (alpha == 1.0) {
        denom = (double)n_tokens;
    } else {
        denom = pow((double)n_tokens, alpha);
    }
    if (!isfinite(denom) || denom <= 0.0) return -INFINITY;
    double sc = sum_logprob / denom;
    return isfinite(sc) ? sc : -INFINITY;
}

static int cmp_rank_item_desc(const void *pa, const void *pb) {
    const TriPiFanoutRankItem *a = (const TriPiFanoutRankItem *)pa;
    const TriPiFanoutRankItem *b = (const TriPiFanoutRankItem *)pb;

    if (a->completed_ok != b->completed_ok) {
        return a->completed_ok ? -1 : 1;
    }
    double sa = isfinite(a->score) ? a->score : -INFINITY;
    double sb = isfinite(b->score) ? b->score : -INFINITY;
    if (sa > sb) return -1;
    if (sa < sb) return 1;
    if (a->orig_index < b->orig_index) return -1;
    if (a->orig_index > b->orig_index) return 1;
    return 0;
}

int tripi_fanout_rank_candidates(const TriPiFanoutRankItem *cands,
                                 int n_cands,
                                 int n_select,
                                 uint32_t *out_winner_indices,
                                 TriPiFanoutRankItem *out_sorted_opt) {
    if (!cands || !out_winner_indices || n_cands < 1 || n_cands > TRIPI_FANOUT_HARD_MAX_BEST_OF ||
        n_select < 1 || n_select > n_cands) {
        return -1;
    }
    TriPiFanoutRankItem tmp[TRIPI_FANOUT_HARD_MAX_BEST_OF];
    for (int i = 0; i < n_cands; i++) {
        tmp[i] = cands[i];
    }
    qsort(tmp, (size_t)n_cands, sizeof(TriPiFanoutRankItem), cmp_rank_item_desc);
    for (int i = 0; i < n_select; i++) {
        out_winner_indices[i] = tmp[i].orig_index;
    }
    if (out_sorted_opt) {
        memcpy(out_sorted_opt, tmp, (size_t)n_cands * sizeof(TriPiFanoutRankItem));
    }
    return 0;
}

int tripi_fanout_calc_reserve_tokens(int32_t n_prompt,
                                     int32_t max_new,
                                     int best_of,
                                     uint64_t *out_tokens) {
    if (!out_tokens || n_prompt < 0 || max_new < 0 || best_of < 1 ||
        best_of > TRIPI_FANOUT_HARD_MAX_BEST_OF) {
        return -1;
    }
    uint64_t up = (uint64_t)n_prompt;
    uint64_t um = (uint64_t)max_new;
    uint64_t ub = (uint64_t)best_of;
    if (um > 0ULL && ub > UINT64_MAX / um) return -1;
    uint64_t prod = um * ub;
    if (prod > UINT64_MAX - up) return -1;
    *out_tokens = up + prod;
    return 0;
}

/* ============================================================================
 * Built-In H2 TriPiAuth Aggregate Quota Adapter
 * ============================================================================ */

/* Serialize multi-slot lease acquisition across fan-out requests so concurrent
 * fan-outs cannot suffer mutual partial-acquire collisions and cannot exceed
 * per-tenant max_concurrent (strict lock order: g_fanout_quota_acq_mu -> tb->mu). */
static pthread_mutex_t g_fanout_quota_acq_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int                 n_leases;
    TriPiAuthQuotaLease leases[TRIPI_FANOUT_HARD_MAX_BEST_OF];
} FanoutAuthQuotaHandle;

static int fanout_auth_quota_reserve(void *user,
                                     int n_slots,
                                     uint64_t reserve_tokens,
                                     void **out_handle,
                                     TriPiFanoutError *err) {
    TriPiFanoutAuthQuotaCtx *qctx = (TriPiFanoutAuthQuotaCtx *)user;
    if (!out_handle) return -1;
    *out_handle = NULL;
    if (!qctx || !qctx->auth || !qctx->principal) {
        return 0; /* No auth configured */
    }
    if (n_slots < 1 || n_slots > TRIPI_FANOUT_HARD_MAX_BEST_OF) {
        fanout_set_err(err, 400, 0, "best_of", "invalid fan-out slot count");
        return -1;
    }

    FanoutAuthQuotaHandle *h = (FanoutAuthQuotaHandle *)calloc(1u, sizeof(FanoutAuthQuotaHandle));
    if (!h) {
        fanout_set_err(err, 500, 0, NULL, "out of memory allocating quota lease");
        return -1;
    }
    for (int i = 0; i < n_slots; i++) {
        tripi_auth_quota_lease_init(&h->leases[i]);
    }

    TriPiAuthRouteClass rc = (qctx->route_class != 0)
                           ? qctx->route_class : TRIPI_AUTH_ROUTE_INFERENCE;
    TriPiAuthQuotaResult qres;
    memset(&qres, 0, sizeof(qres));

    pthread_mutex_lock(&g_fanout_quota_acq_mu);

    /* Fast-fail check against per-tenant max_concurrent before acquiring multi-slot leases */
    if (tripi_auth_mode(qctx->auth) == TRIPI_AUTH_MODE_SCOPED &&
        qctx->principal->tenant_id[0] != '\0') {
        TriPiAuthQuotaSnapshot snap;
        memset(&snap, 0, sizeof(snap));
        if (tripi_auth_tenant_quota_snapshot(qctx->auth, qctx->principal->tenant_id, &snap) == 0) {
            if (snap.limits.max_concurrent > 0ULL &&
                ((uint64_t)n_slots > snap.limits.max_concurrent ||
                 snap.in_flight > snap.limits.max_concurrent - (uint64_t)n_slots)) {
                pthread_mutex_unlock(&g_fanout_quota_acq_mu);
                free(h);
                fanout_set_err(err, 429, 1, "best_of",
                               "fan-out width (%d) exceeds tenant available concurrency (%llu/%llu)",
                               n_slots, (unsigned long long)snap.in_flight,
                               (unsigned long long)snap.limits.max_concurrent);
                return -1;
            }
        }
    }

    /* Hold n_slots individual H2 leases so tb->in_flight accounts all active fan-out slots:
     * lease 0 reserves aggregate prompt+all-candidate tokens; leases 1..n_slots-1 reserve 0. */
    int acquired = 0;
    for (int i = 0; i < n_slots; i++) {
        uint64_t tok_res = (i == 0) ? reserve_tokens : 0ULL;
        memset(&qres, 0, sizeof(qres));
        if (tripi_auth_quota_acquire_for_route(qctx->auth, rc, qctx->principal,
                                               tok_res, &h->leases[i], &qres) != TRIPI_AUTH_QUOTA_OK) {
            for (int j = acquired - 1; j >= 0; j--) {
                if (tripi_auth_quota_lease_is_active(&h->leases[j])) {
                    (void)tripi_auth_quota_reconcile(&h->leases[j], 0u, 0u);
                    (void)tripi_auth_quota_release(&h->leases[j]);
                }
            }
            pthread_mutex_unlock(&g_fanout_quota_acq_mu);
            free(h);
            fanout_set_err(err,
                           (qres.http_status >= 400) ? qres.http_status : 429,
                           (qres.retry_after_s > 0) ? qres.retry_after_s : 1,
                           NULL,
                           "%s", qres.message[0] ? qres.message : "tenant quota exceeded");
            return -1;
        }
        acquired++;
    }

    pthread_mutex_unlock(&g_fanout_quota_acq_mu);
    h->n_leases = acquired;
    *out_handle = h;
    return 0;
}

static void fanout_auth_quota_reconcile_and_release(void *user,
                                                    void *handle,
                                                    uint64_t actual_prompt_tokens,
                                                    uint64_t actual_all_completion_tokens) {
    (void)user;
    FanoutAuthQuotaHandle *h = (FanoutAuthQuotaHandle *)handle;
    if (!h) return;
    for (int i = 0; i < h->n_leases && i < TRIPI_FANOUT_HARD_MAX_BEST_OF; i++) {
        if (tripi_auth_quota_lease_is_active(&h->leases[i])) {
            if (i == 0) {
                (void)tripi_auth_quota_reconcile(&h->leases[i],
                                                 actual_prompt_tokens,
                                                 actual_all_completion_tokens);
            } else {
                (void)tripi_auth_quota_reconcile(&h->leases[i], 0u, 0u);
            }
            (void)tripi_auth_quota_release(&h->leases[i]);
        }
    }
    free(h);
}

const TriPiFanoutQuotaOps k_tripi_fanout_auth_quota_ops = {
    .reserve               = fanout_auth_quota_reserve,
    .reconcile_and_release = fanout_auth_quota_reconcile_and_release,
};

/* ============================================================================
 * Per-Choice Thread-Safe Logprob Collector
 * ============================================================================ */

int tripi_fanout_lp_init(TriPiFanoutLogprobCollector *c,
                         bool collect_entries,
                         bool accumulate_sum) {
    if (!c) return -1;
    memset(c, 0, sizeof(*c));
    if (pthread_mutex_init(&c->mu, NULL) != 0) return -1;
    c->mu_init         = true;
    c->collect_entries = collect_entries;
    c->accumulate_sum  = accumulate_sum;
    tripi_openai_logprobs_init(&c->buf);
    return 0;
}

void tripi_fanout_lp_destroy(TriPiFanoutLogprobCollector *c) {
    if (!c) return;
    if (c->mu_init) {
        pthread_mutex_lock(&c->mu);
        tripi_openai_logprobs_free(&c->buf);
        pthread_mutex_unlock(&c->mu);
        pthread_mutex_destroy(&c->mu);
        c->mu_init = false;
    } else {
        tripi_openai_logprobs_free(&c->buf);
    }
    memset(c, 0, sizeof(*c));
}

int tripi_fanout_lp_sink_cb(const TriPiTokenLogprob *entry, void *user) {
    TriPiFanoutLogprobCollector *c = (TriPiFanoutLogprobCollector *)user;
    if (!c || !entry || !c->mu_init) return 0;

    int rc = 0;
    pthread_mutex_lock(&c->mu);
    if (c->accumulate_sum) {
        if (isfinite(entry->logprob)) {
            c->sum_logprob += (double)entry->logprob;
        } else {
            c->sum_logprob = -INFINITY;
        }
        c->n_scored_tokens++;
    }
    if (c->collect_entries) {
        if (tripi_openai_logprobs_push(&c->buf, entry) != 0) {
            rc = 1; /* Cancel cleanly on OOM */
        }
    }
    pthread_mutex_unlock(&c->mu);
    return rc;
}

void tripi_fanout_lp_snapshot_sum(TriPiFanoutLogprobCollector *c,
                                  double *out_sum_logprob,
                                  int32_t *out_n_tokens) {
    if (out_sum_logprob) *out_sum_logprob = 0.0;
    if (out_n_tokens)    *out_n_tokens    = 0;
    if (!c || !c->mu_init) return;
    pthread_mutex_lock(&c->mu);
    if (out_sum_logprob) *out_sum_logprob = c->sum_logprob;
    if (out_n_tokens)    *out_n_tokens    = c->n_scored_tokens;
    pthread_mutex_unlock(&c->mu);
}

/* ============================================================================
 * Fan-Out Manager Implementation
 * ============================================================================ */

typedef struct {
    uint32_t                    orig_index;
    uint64_t                    derived_seed;
    void                       *exec_handle;
    bool                        admitted;
    bool                        finished;
    bool                        ok;
    bool                        cancelled;
    bool                        timed_out;
    TriPiGenStats               stats;
    TriPiFanoutLogprobCollector lp;
    bool                        lp_inited;
} FanoutSlot;

struct TriPiFanoutManager {
    TriPiFanoutSpec            spec;
    int32_t                    n_prompt;
    bool                       client_wants_logprobs;
    bool                       need_ranking_logprobs;

    const TriPiFanoutQuotaOps *quota_ops;
    void                      *quota_user;
    void                      *quota_handle;
    bool                       quota_reserved;
    bool                       quota_released;

    TriPiFanoutExecOps         exec_ops;
    void                      *exec_user;

    pthread_mutex_t            mu;
    bool                       mu_init;
    atomic_bool                cancelled;
    char                       cancel_reason[32];

    int                        n_slots; /* == spec.best_of */
    FanoutSlot                 slots[TRIPI_FANOUT_HARD_MAX_BEST_OF];
};

static void fanout_release_quota_once(TriPiFanoutManager *mgr,
                                      uint64_t actual_prompt,
                                      uint64_t actual_all_comp) {
    if (!mgr) return;
    void *qh = NULL;
    const TriPiFanoutQuotaOps *qops = NULL;
    void *quser = NULL;

    pthread_mutex_lock(&mgr->mu);
    if (mgr->quota_reserved && !mgr->quota_released) {
        mgr->quota_released = true;
        qh    = mgr->quota_handle;
        qops  = mgr->quota_ops;
        quser = mgr->quota_user;
        mgr->quota_handle = NULL;
    }
    pthread_mutex_unlock(&mgr->mu);

    if (qops && qops->reconcile_and_release) {
        qops->reconcile_and_release(quser, qh, actual_prompt, actual_all_comp);
    }
}

TriPiFanoutManager *tripi_fanout_create(const TriPiFanoutSpec *spec,
                                        const TriPiFanoutPolicy *policy_opt,
                                        int32_t n_prompt,
                                        const TriPiGenParams *base_gp,
                                        const TriPiReqOptions *base_opts_opt,
                                        const TriPiFanoutQuotaOps *quota_ops_opt,
                                        void *quota_user_opt,
                                        const TriPiFanoutExecOps *exec_ops,
                                        void *exec_user,
                                        TriPiFanoutError *err) {
    if (!spec || !base_gp || !exec_ops || !exec_ops->submit_choice || !exec_ops->release) {
        fanout_set_err(err, 400, 0, NULL, "invalid fan-out create arguments");
        return NULL;
    }
    if (tripi_fanout_validate_spec(spec, policy_opt, err) != 0) {
        return NULL;
    }
    uint64_t reserve_tokens = 0ULL;
    int32_t eff_max_new = (base_gp->max_new > 0) ? base_gp->max_new : 0;
    if (tripi_fanout_calc_reserve_tokens(n_prompt > 0 ? n_prompt : 0,
                                         eff_max_new, spec->best_of,
                                         &reserve_tokens) != 0) {
        fanout_set_err(err, 400, 0, "best_of", "aggregate token reservation overflow");
        return NULL;
    }

    TriPiFanoutManager *mgr = (TriPiFanoutManager *)calloc(1u, sizeof(TriPiFanoutManager));
    if (!mgr) {
        fanout_set_err(err, 500, 0, NULL, "out of memory allocating fan-out manager");
        return NULL;
    }
    if (pthread_mutex_init(&mgr->mu, NULL) != 0) {
        free(mgr);
        fanout_set_err(err, 500, 0, NULL, "failed to initialize fan-out mutex");
        return NULL;
    }
    mgr->mu_init               = true;
    mgr->spec                  = *spec;
    mgr->n_prompt              = n_prompt;
    mgr->n_slots               = spec->best_of;
    mgr->client_wants_logprobs = (base_opts_opt != NULL && base_opts_opt->logprobs);
    mgr->need_ranking_logprobs = (spec->best_of > spec->n);
    mgr->quota_ops             = quota_ops_opt;
    mgr->quota_user            = quota_user_opt;
    mgr->exec_ops              = *exec_ops;
    mgr->exec_user             = exec_user;
    atomic_init(&mgr->cancelled, false);

    /* 1. Reserve aggregate tenant tokens & concurrency BEFORE admitting any child slot */
    if (quota_ops_opt && quota_ops_opt->reserve) {
        if (quota_ops_opt->reserve(quota_user_opt, spec->best_of, reserve_tokens,
                                   &mgr->quota_handle, err) != 0) {
            tripi_fanout_destroy(mgr);
            return NULL;
        }
        mgr->quota_reserved = true;
    }

    /* 2. Admit all K = best_of independent child slots with atomic partial-admission rollback */
    int admitted_count = 0;
    for (int i = 0; i < mgr->n_slots; i++) {
        FanoutSlot *sl = &mgr->slots[i];
        sl->orig_index   = (uint32_t)i;
        sl->derived_seed = tripi_fanout_derive_seed(spec->base_seed, spec->has_base_seed, (uint32_t)i);

        bool need_lp_sink = (mgr->client_wants_logprobs || mgr->need_ranking_logprobs);
        if (need_lp_sink) {
            if (tripi_fanout_lp_init(&sl->lp, mgr->client_wants_logprobs, true) != 0) {
                fanout_set_err(err, 500, 0, NULL, "out of memory initializing choice logprob buffer");
                goto rollback;
            }
            sl->lp_inited = true;
        }

        TriPiGenParams child_gp = *base_gp;
        child_gp.seed = sl->derived_seed;

        TriPiReqOptions child_opts;
        tripi_req_opts_init_default(&child_opts);
        if (tripi_req_opts_clone(base_opts_opt, &child_opts) != 0) {
            fanout_set_err(err, 500, 0, NULL, "out of memory cloning request options for choice %d", i);
            goto rollback;
        }
        child_opts.choice_index = (uint32_t)i;
        if (need_lp_sink) {
            child_opts.logprobs          = true;
            child_opts.logprob_sink      = tripi_fanout_lp_sink_cb;
            child_opts.logprob_sink_user = &sl->lp;
        }

        /* Pin shared split-prefix checkpoint on choice 0 while fan-out runs */
        bool pin_prefix = (i == 0 && mgr->n_slots > 1);
        TriPiFanoutError sub_err;
        memset(&sub_err, 0, sizeof(sub_err));
        int src = mgr->exec_ops.submit_choice(
            mgr->exec_user, (uint32_t)i, &child_gp, &child_opts,
            spec->stream, pin_prefix, &sl->exec_handle, &sub_err);
        tripi_req_opts_destroy(&child_opts);

        if (src != 0 || !sl->exec_handle) {
            if (err) {
                if (sub_err.http_status >= 400) {
                    *err = sub_err;
                } else {
                    fanout_set_err(err, 503, 1, NULL,
                                   "failed to admit candidate choice %d of %d",
                                   i + 1, mgr->n_slots);
                }
            }
            goto rollback;
        }
        sl->admitted = true;
        admitted_count++;
    }

    return mgr;

rollback:
    /* Partial-admission clean rollback: cancel all previously admitted children 0..admitted_count-1,
     * wait/drain cleanly, release handles, and roll back aggregate quota reservation with 0 tokens. */
    atomic_store_explicit(&mgr->cancelled, true, memory_order_release);
    for (int j = 0; j < admitted_count; j++) {
        FanoutSlot *sl = &mgr->slots[j];
        if (sl->admitted && sl->exec_handle) {
            if (mgr->exec_ops.cancel) {
                mgr->exec_ops.cancel(mgr->exec_user, sl->exec_handle, "partial_admission_rollback");
            }
        }
    }
    for (int j = 0; j < admitted_count; j++) {
        FanoutSlot *sl = &mgr->slots[j];
        if (sl->admitted && sl->exec_handle) {
            if (mgr->exec_ops.wait_done) {
                (void)mgr->exec_ops.wait_done(mgr->exec_user, sl->exec_handle,
                                              NULL, NULL, NULL, NULL, NULL);
            }
            mgr->exec_ops.release(mgr->exec_user, sl->exec_handle);
            sl->exec_handle = NULL;
            sl->admitted    = false;
        }
    }
    fanout_release_quota_once(mgr, 0ULL, 0ULL);
    tripi_fanout_destroy(mgr);
    return NULL;
}

void tripi_fanout_cancel_all(TriPiFanoutManager *mgr, const char *reason) {
    if (!mgr) return;
    const char *r = (reason && reason[0]) ? reason : "cancelled";

    void *handles[TRIPI_FANOUT_HARD_MAX_BEST_OF];
    int n_h = 0;

    pthread_mutex_lock(&mgr->mu);
    bool first = !atomic_exchange_explicit(&mgr->cancelled, true, memory_order_acq_rel);
    if (first && !mgr->cancel_reason[0]) {
        snprintf(mgr->cancel_reason, sizeof(mgr->cancel_reason), "%s", r);
    }
    int n_slots = mgr->n_slots;
    if (n_slots < 0) n_slots = 0;
    if (n_slots > TRIPI_FANOUT_HARD_MAX_BEST_OF) n_slots = TRIPI_FANOUT_HARD_MAX_BEST_OF;
    for (int i = 0; i < n_slots; i++) {
        if (mgr->slots[i].admitted && mgr->slots[i].exec_handle) {
            handles[n_h++] = mgr->slots[i].exec_handle;
        }
    }
    pthread_mutex_unlock(&mgr->mu);

    if (mgr->exec_ops.cancel) {
        for (int i = 0; i < n_h; i++) {
            mgr->exec_ops.cancel(mgr->exec_user, handles[i], r);
        }
    }
}

bool tripi_fanout_is_cancelled(const TriPiFanoutManager *mgr) {
    if (!mgr) return false;
    return atomic_load_explicit(&mgr->cancelled, memory_order_acquire);
}

int tripi_fanout_num_candidates(const TriPiFanoutManager *mgr) {
    return mgr ? mgr->n_slots : 0;
}

int tripi_fanout_num_winners(const TriPiFanoutManager *mgr) {
    return mgr ? mgr->spec.n : 0;
}

uint64_t tripi_fanout_slot_seed(const TriPiFanoutManager *mgr, int slot_idx) {
    if (!mgr || slot_idx < 0 || slot_idx >= mgr->n_slots) return 0ULL;
    return mgr->slots[slot_idx].derived_seed;
}

/* ============================================================================
 * Interleaved Round-Robin SSE Streaming (`stream == true && best_of == n`)
 * ============================================================================ */

typedef struct {
    TriPiFanoutManager *mgr;
    FanoutSlot         *slot;
    TriPiFanoutStreamCb cb;
    void               *cb_user;
    bool                aborted;
} StreamDrainCtx;

static void fanout_stream_chunk_cb(int32_t tok_id, const char *data, size_t len, void *user) {
    StreamDrainCtx *dc = (StreamDrainCtx *)user;
    if (!dc || dc->aborted || !dc->cb) return;
    TriPiFanoutStreamEvent ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind         = TRIPI_FANOUT_EV_CHUNK;
    ev.choice_index = dc->slot->orig_index;
    ev.tok_id       = tok_id;
    ev.piece        = data;
    ev.piece_len    = len;
    ev.lp_collector = dc->slot->lp_inited ? &dc->slot->lp : NULL;
    if (dc->cb(&ev, dc->cb_user) != 0) {
        dc->aborted = true;
        tripi_fanout_cancel_all(dc->mgr, "client_disconnect");
    }
}

int tripi_fanout_run_stream(TriPiFanoutManager *mgr,
                            int client_fd,
                            int stop_efd,
                            TriPiFanoutStreamCb cb,
                            void *cb_user,
                            TriPiFanoutUsage *out_usage) {
    if (out_usage) memset(out_usage, 0, sizeof(*out_usage));
    if (!mgr || !mgr->spec.stream || mgr->spec.best_of != mgr->spec.n) {
        return -1;
    }
    if (mgr->spec.n <= 0 || mgr->spec.n > TRIPI_FANOUT_HARD_MAX_N ||
        mgr->n_slots <= 0 || mgr->n_slots > TRIPI_FANOUT_HARD_MAX_BEST_OF ||
        mgr->spec.n > mgr->n_slots) {
        return -1;
    }

    int remaining = mgr->n_slots;
    int rr_cursor = 0;
    bool aborted  = false;

    while (remaining > 0) {
        if (tripi_fanout_is_cancelled(mgr)) {
            aborted = true;
            break;
        }
        if (fanout_client_disconnected(client_fd)) {
            tripi_fanout_cancel_all(mgr, "client_disconnect");
            aborted = true;
            break;
        }

        bool made_progress = false;
        /* Fair round-robin sweep across all active choice slots */
        for (int step = 0; step < mgr->n_slots && !aborted; step++) {
            int i = (rr_cursor + step) % mgr->n_slots;
            FanoutSlot *sl = &mgr->slots[i];
            if (sl->finished || !sl->admitted || !sl->exec_handle) continue;

            StreamDrainCtx dctx = { mgr, sl, cb, cb_user, false };
            int drc = mgr->exec_ops.drain_chunks
                    ? mgr->exec_ops.drain_chunks(mgr->exec_user, sl->exec_handle,
                                                 fanout_stream_chunk_cb, &dctx)
                    : -1;
            if (dctx.aborted) {
                aborted = true;
                break;
            }
            if (drc > 0) {
                made_progress = true;
            } else if (drc < 0) {
                /* Choice reached terminal state: wait/collect stats and emit CHOICE_DONE */
                TriPiGenStats st;
                memset(&st, 0, sizeof(st));
                int wrc = mgr->exec_ops.wait_done
                        ? mgr->exec_ops.wait_done(mgr->exec_user, sl->exec_handle,
                                                  NULL, NULL, NULL, NULL, &st)
                        : 0;
                bool was_canc = mgr->exec_ops.was_cancelled
                              ? mgr->exec_ops.was_cancelled(mgr->exec_user, sl->exec_handle) : false;
                bool was_to   = mgr->exec_ops.was_timed_out
                              ? mgr->exec_ops.was_timed_out(mgr->exec_user, sl->exec_handle) : false;

                sl->finished  = true;
                sl->stats     = st;
                sl->cancelled = was_canc;
                sl->timed_out = was_to;
                sl->ok        = (wrc == 0 && !was_canc && !was_to);
                remaining--;
                made_progress = true;

                if (cb && !tripi_fanout_is_cancelled(mgr)) {
                    TriPiFanoutStreamEvent ev;
                    memset(&ev, 0, sizeof(ev));
                    ev.kind          = TRIPI_FANOUT_EV_CHOICE_DONE;
                    ev.choice_index  = sl->orig_index;
                    ev.lp_collector  = sl->lp_inited ? &sl->lp : NULL;
                    ev.finish_reason = st.finish_reason[0]
                                     ? st.finish_reason
                                     : (was_canc ? "cancelled" : (was_to ? "timeout" : (sl->ok ? "stop" : "error")));
                    ev.stats         = st;
                    ev.ok            = sl->ok;
                    ev.cancelled     = was_canc;
                    ev.timed_out     = was_to;
                    if (cb(&ev, cb_user) != 0) {
                        tripi_fanout_cancel_all(mgr, "client_disconnect");
                        aborted = true;
                        break;
                    }
                }
            }
        }
        rr_cursor = (rr_cursor + 1) % mgr->n_slots;

        if (aborted || remaining <= 0) break;
        if (made_progress) continue;

        /* Poll all active child wake_fds + optional client_fd + optional stop_efd */
        struct pollfd pfds[TRIPI_FANOUT_HARD_MAX_BEST_OF + 2];
        nfds_t nfds = 0u;
        int client_idx = -1, stop_idx = -1;

        for (int i = 0; i < mgr->n_slots; i++) {
            FanoutSlot *sl = &mgr->slots[i];
            if (sl->finished || !sl->admitted || !sl->exec_handle) continue;
            int wfd = mgr->exec_ops.wake_fd
                    ? mgr->exec_ops.wake_fd(mgr->exec_user, sl->exec_handle) : -1;
            if (wfd >= 0) {
                pfds[nfds].fd      = wfd;
                pfds[nfds].events  = POLLIN;
                pfds[nfds].revents = 0;
                nfds++;
            }
        }
        if (client_fd >= 0) {
            client_idx = (int)nfds;
            pfds[nfds].fd      = client_fd;
            pfds[nfds].events  = POLLIN | POLLERR | POLLHUP;
#ifdef POLLRDHUP
            pfds[nfds].events |= POLLRDHUP;
#endif
            pfds[nfds].revents = 0;
            nfds++;
        }
        if (stop_efd >= 0) {
            stop_idx = (int)nfds;
            pfds[nfds].fd      = stop_efd;
            pfds[nfds].events  = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        if (nfds == 0u) {
            struct timespec ts = { 0, 2000000L }; /* 2 ms fallback poll for mock handles without wake_fd */
            nanosleep(&ts, NULL);
            continue;
        }
        int pr = poll(pfds, nfds, 25);
        if (pr < 0) {
            if (errno == EINTR) continue;
            tripi_fanout_cancel_all(mgr, "poll_error");
            aborted = true;
            break;
        }
        if (stop_idx >= 0 && (pfds[stop_idx].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
            tripi_fanout_cancel_all(mgr, "shutdown");
            aborted = true;
            break;
        }
        if (client_idx >= 0 && pfds[client_idx].revents != 0) {
            if (fanout_client_disconnected(client_fd)) {
                tripi_fanout_cancel_all(mgr, "client_disconnect");
                aborted = true;
                break;
            }
        }
    }

    /* Ensure every slot has finished cleanly after cancellation */
    if (aborted) {
        tripi_fanout_cancel_all(mgr, "cancelled");
        for (int i = 0; i < mgr->n_slots; i++) {
            FanoutSlot *sl = &mgr->slots[i];
            if (!sl->finished && sl->admitted && sl->exec_handle) {
                if (mgr->exec_ops.wait_done) {
                    (void)mgr->exec_ops.wait_done(mgr->exec_user, sl->exec_handle,
                                                  NULL, NULL, NULL, NULL, &sl->stats);
                }
                sl->finished  = true;
                sl->cancelled = true;
                sl->ok        = false;
            }
        }
    }

    /* Aggregate billed usage across ALL choices & reconcile tenant quota */
    int32_t prompt_toks = mgr->n_prompt;
    int32_t max_cached  = 0;
    int64_t comp_sum    = 0;
    for (int i = 0; i < mgr->n_slots; i++) {
        FanoutSlot *sl = &mgr->slots[i];
        if (sl->stats.prompt_tokens > prompt_toks) prompt_toks = sl->stats.prompt_tokens;
        if (sl->stats.generated_tokens > 0) comp_sum += (int64_t)sl->stats.generated_tokens;
        if (mgr->exec_ops.cached_tokens && sl->exec_handle) {
            int c = mgr->exec_ops.cached_tokens(mgr->exec_user, sl->exec_handle);
            if (c > max_cached) max_cached = c;
        }
    }
    /* Release finished backend slot handles strictly BEFORE releasing H2 concurrency leases */
    for (int i = 0; i < mgr->n_slots; i++) {
        FanoutSlot *sl = &mgr->slots[i];
        if (sl->admitted && sl->exec_handle && sl->finished) {
            if (mgr->exec_ops.release) {
                mgr->exec_ops.release(mgr->exec_user, sl->exec_handle);
            }
            sl->exec_handle = NULL;
            sl->admitted    = false;
        }
    }

    int32_t billed_comp = (comp_sum > INT32_MAX) ? INT32_MAX : (int32_t)comp_sum;
    fanout_release_quota_once(mgr,
                              prompt_toks > 0 ? (uint64_t)prompt_toks : 0ULL,
                              billed_comp > 0 ? (uint64_t)billed_comp : 0ULL);

    if (out_usage) {
        out_usage->prompt_tokens            = prompt_toks;
        out_usage->cached_tokens            = max_cached;
        out_usage->completion_tokens        = billed_comp;
        out_usage->total_tokens             = prompt_toks + billed_comp;
        out_usage->winner_completion_tokens = billed_comp;
        out_usage->candidates_generated     = mgr->n_slots;
        out_usage->winners_returned         = mgr->spec.n;
    }

    return aborted ? -1 : 0;
}

/* ============================================================================
 * Buffered Execution & Offline `best_of` Ranking (`stream == false`)
 * ============================================================================ */

static void fanout_choice_result_free_fields(TriPiFanoutChoiceResult *c) {
    if (!c) return;
    free(c->gen_ids);
    free(c->text);
    tripi_openai_logprobs_free(&c->logprobs);
    memset(c, 0, sizeof(*c));
}

void tripi_fanout_result_free(TriPiFanoutResult *res) {
    if (!res) return;
    if (res->winners) {
        for (int i = 0; i < res->n_winners; i++) {
            fanout_choice_result_free_fields(&res->winners[i]);
        }
        free(res->winners);
    }
    memset(res, 0, sizeof(*res));
}

int tripi_fanout_run_buffered(TriPiFanoutManager *mgr,
                              int client_fd,
                              int stop_efd,
                              TriPiFanoutResult *out_result) {
    if (out_result) memset(out_result, 0, sizeof(*out_result));
    if (!mgr || !out_result || mgr->spec.stream) return -1;
    if (mgr->spec.n <= 0 || mgr->spec.n > TRIPI_FANOUT_HARD_MAX_N ||
        mgr->n_slots <= 0 || mgr->n_slots > TRIPI_FANOUT_HARD_MAX_BEST_OF ||
        mgr->spec.n > mgr->n_slots) {
        return -1;
    }

    /* Monitor disconnect/shutdown while all K = best_of candidates run to completion */
    if (client_fd >= 0 || stop_efd >= 0) {
        for (;;) {
            bool all_done = true;
            for (int i = 0; i < mgr->n_slots; i++) {
                FanoutSlot *sl = &mgr->slots[i];
                if (sl->admitted && sl->exec_handle && mgr->exec_ops.is_done &&
                    !mgr->exec_ops.is_done(mgr->exec_user, sl->exec_handle)) {
                    all_done = false;
                    break;
                }
            }
            if (all_done || tripi_fanout_is_cancelled(mgr)) break;
            if (fanout_client_disconnected(client_fd)) {
                tripi_fanout_cancel_all(mgr, "client_disconnect");
                break;
            }

            struct pollfd pfds[TRIPI_FANOUT_HARD_MAX_BEST_OF + 2];
            nfds_t nfds = 0u;
            int client_idx = -1, stop_idx = -1;
            for (int i = 0; i < mgr->n_slots; i++) {
                FanoutSlot *sl = &mgr->slots[i];
                if (!sl->admitted || !sl->exec_handle) continue;
                if (mgr->exec_ops.is_done && mgr->exec_ops.is_done(mgr->exec_user, sl->exec_handle)) continue;
                int wfd = mgr->exec_ops.wake_fd
                        ? mgr->exec_ops.wake_fd(mgr->exec_user, sl->exec_handle) : -1;
                if (wfd >= 0) {
                    pfds[nfds].fd      = wfd;
                    pfds[nfds].events  = POLLIN;
                    pfds[nfds].revents = 0;
                    nfds++;
                }
            }
            if (client_fd >= 0) {
                client_idx = (int)nfds;
                pfds[nfds].fd      = client_fd;
                pfds[nfds].events  = POLLIN | POLLERR | POLLHUP;
#ifdef POLLRDHUP
                pfds[nfds].events |= POLLRDHUP;
#endif
                pfds[nfds].revents = 0;
                nfds++;
            }
            if (stop_efd >= 0) {
                stop_idx = (int)nfds;
                pfds[nfds].fd      = stop_efd;
                pfds[nfds].events  = POLLIN;
                pfds[nfds].revents = 0;
                nfds++;
            }
            int pr = poll(pfds, nfds, 25);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (stop_idx >= 0 && (pfds[stop_idx].revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
                tripi_fanout_cancel_all(mgr, "shutdown");
                break;
            }
            if (client_idx >= 0 && pfds[client_idx].revents != 0) {
                if (fanout_client_disconnected(client_fd)) {
                    tripi_fanout_cancel_all(mgr, "client_disconnect");
                    break;
                }
            }
        }
    }

    TriPiFanoutChoiceResult all_cands[TRIPI_FANOUT_HARD_MAX_BEST_OF];
    TriPiFanoutRankItem     rank_in[TRIPI_FANOUT_HARD_MAX_BEST_OF];
    memset(all_cands, 0, sizeof(all_cands));
    memset(rank_in, 0, sizeof(rank_in));

    int32_t prompt_toks = mgr->n_prompt;
    int32_t max_cached  = 0;
    int64_t comp_sum    = 0;
    bool    any_canc    = tripi_fanout_is_cancelled(mgr);
    bool    any_to      = false;
    bool    all_ok      = true;

    for (int i = 0; i < mgr->n_slots; i++) {
        FanoutSlot *sl = &mgr->slots[i];
        TriPiFanoutChoiceResult *cr = &all_cands[i];
        cr->orig_index   = sl->orig_index;
        cr->derived_seed = sl->derived_seed;
        tripi_openai_logprobs_init(&cr->logprobs);

        int wrc = -1;
        if (sl->admitted && sl->exec_handle && mgr->exec_ops.wait_done) {
            wrc = mgr->exec_ops.wait_done(mgr->exec_user, sl->exec_handle,
                                          &cr->gen_ids, &cr->n_gen,
                                          &cr->text, &cr->text_len,
                                          &cr->stats);
        }
        bool was_canc = (sl->exec_handle && mgr->exec_ops.was_cancelled)
                      ? mgr->exec_ops.was_cancelled(mgr->exec_user, sl->exec_handle) : false;
        bool was_to   = (sl->exec_handle && mgr->exec_ops.was_timed_out)
                      ? mgr->exec_ops.was_timed_out(mgr->exec_user, sl->exec_handle) : false;

        sl->finished  = true;
        sl->stats     = cr->stats;
        sl->cancelled = was_canc;
        sl->timed_out = was_to;
        sl->ok        = (wrc == 0 && !was_canc && !was_to);

        cr->ok            = sl->ok;
        cr->cancelled     = was_canc;
        cr->timed_out     = was_to;
        cr->prefix_hit    = (sl->exec_handle && mgr->exec_ops.was_prefix_hit)
                          ? mgr->exec_ops.was_prefix_hit(mgr->exec_user, sl->exec_handle) : false;
        cr->cached_tokens = (sl->exec_handle && mgr->exec_ops.cached_tokens)
                          ? mgr->exec_ops.cached_tokens(mgr->exec_user, sl->exec_handle) : 0;

        if (sl->lp_inited) {
            tripi_fanout_lp_snapshot_sum(&sl->lp, &cr->sum_logprob, &cr->n_scored_tokens);
            if (mgr->client_wants_logprobs) {
                /* Transfer owned logprobs buffer into candidate result cleanly */
                pthread_mutex_lock(&sl->lp.mu);
                cr->logprobs = sl->lp.buf;
                tripi_openai_logprobs_init(&sl->lp.buf);
                pthread_mutex_unlock(&sl->lp.mu);
            }
        }
        cr->rank_score = tripi_fanout_score_sequence(cr->sum_logprob,
                                                     cr->n_scored_tokens,
                                                     mgr->spec.length_norm_alpha);

        rank_in[i].orig_index   = cr->orig_index;
        rank_in[i].completed_ok = cr->ok;
        rank_in[i].sum_logprob  = cr->sum_logprob;
        rank_in[i].n_tokens     = cr->n_scored_tokens;
        rank_in[i].score        = cr->rank_score;

        if (cr->stats.prompt_tokens > prompt_toks) prompt_toks = cr->stats.prompt_tokens;
        if (cr->cached_tokens > max_cached)        max_cached  = cr->cached_tokens;
        int32_t gen_toks = (cr->stats.generated_tokens > 0) ? cr->stats.generated_tokens : cr->n_gen;
        if (gen_toks > 0) comp_sum += (int64_t)gen_toks;
        if (was_canc) any_canc = true;
        if (was_to)   any_to   = true;
        if (!cr->ok)  all_ok   = false;
    }

    /* Release finished backend slot handles strictly BEFORE releasing H2 concurrency leases */
    for (int i = 0; i < mgr->n_slots; i++) {
        FanoutSlot *sl = &mgr->slots[i];
        if (sl->admitted && sl->exec_handle && sl->finished) {
            if (mgr->exec_ops.release) {
                mgr->exec_ops.release(mgr->exec_user, sl->exec_handle);
            }
            sl->exec_handle = NULL;
            sl->admitted    = false;
        }
    }

    int32_t billed_comp = (comp_sum > INT32_MAX) ? INT32_MAX : (int32_t)comp_sum;
    fanout_release_quota_once(mgr,
                              prompt_toks > 0 ? (uint64_t)prompt_toks : 0ULL,
                              billed_comp > 0 ? (uint64_t)billed_comp : 0ULL);

    const int n_winners = mgr->spec.n;
    const int n_slots   = mgr->n_slots;
    if (n_winners <= 0 || n_winners > TRIPI_FANOUT_HARD_MAX_N ||
        n_slots <= 0 || n_slots > TRIPI_FANOUT_HARD_MAX_BEST_OF ||
        n_winners > n_slots) {
        for (int i = 0; i < TRIPI_FANOUT_HARD_MAX_BEST_OF; i++) {
            fanout_choice_result_free_fields(&all_cands[i]);
        }
        return -1;
    }

    /* Determine winning indices: rank iff best_of > n, else preserve stable 0..n-1 */
    uint32_t winners_idx[TRIPI_FANOUT_HARD_MAX_N];
    if (mgr->spec.best_of > n_winners) {
        if (tripi_fanout_rank_candidates(rank_in, n_slots, n_winners,
                                         winners_idx, NULL) != 0) {
            for (int i = 0; i < n_slots; i++) fanout_choice_result_free_fields(&all_cands[i]);
            return -1;
        }
    } else {
        for (int i = 0; i < n_winners; i++) winners_idx[i] = (uint32_t)i;
    }

    TriPiFanoutChoiceResult *winners = (TriPiFanoutChoiceResult *)calloc(
        (size_t)n_winners, sizeof(TriPiFanoutChoiceResult));
    if (!winners) {
        for (int i = 0; i < n_slots; i++) fanout_choice_result_free_fields(&all_cands[i]);
        return -1;
    }

    bool chosen[TRIPI_FANOUT_HARD_MAX_BEST_OF];
    memset(chosen, 0, sizeof(chosen));
    int64_t winner_comp_sum = 0;
    bool winners_ok = true;
    for (int w = 0; w < n_winners; w++) {
        uint32_t oi = winners_idx[w];
        if (oi >= (uint32_t)n_slots || chosen[oi]) {
            for (int k = 0; k < w; k++) fanout_choice_result_free_fields(&winners[k]);
            free(winners);
            for (int i = 0; i < n_slots; i++) {
                if (!chosen[i]) fanout_choice_result_free_fields(&all_cands[i]);
            }
            return -1;
        }
        chosen[oi]              = true;
        winners[w]              = all_cands[oi];
        winners[w].output_index = (uint32_t)w;
        if (!winners[w].ok) winners_ok = false;
        int32_t wt = (winners[w].stats.generated_tokens > 0)
                   ? winners[w].stats.generated_tokens : winners[w].n_gen;
        if (wt > 0) winner_comp_sum += (int64_t)wt;
    }
    /* Free non-winning candidate buffers cleanly */
    for (int i = 0; i < n_slots; i++) {
        if (!chosen[i]) {
            fanout_choice_result_free_fields(&all_cands[i]);
        }
    }

    out_result->n_winners                      = n_winners;
    out_result->n_candidates                   = n_slots;
    out_result->winners                        = winners;
    out_result->usage.prompt_tokens            = prompt_toks;
    out_result->usage.cached_tokens            = max_cached;
    out_result->usage.completion_tokens        = billed_comp;
    out_result->usage.total_tokens             = prompt_toks + billed_comp;
    out_result->usage.winner_completion_tokens = (winner_comp_sum > INT32_MAX) ? INT32_MAX : (int32_t)winner_comp_sum;
    out_result->usage.candidates_generated     = n_slots;
    out_result->usage.winners_returned         = n_winners;
    out_result->any_cancelled                  = any_canc;
    out_result->any_timed_out                  = any_to;
    out_result->all_ok                         = all_ok;

    return (any_canc || !winners_ok) ? -1 : 0;
}

void tripi_fanout_destroy(TriPiFanoutManager *mgr) {
    if (!mgr) return;

    /* Cancel any still-running children before waiting & releasing */
    int n_slots = mgr->n_slots;
    if (n_slots < 0) n_slots = 0;
    if (n_slots > TRIPI_FANOUT_HARD_MAX_BEST_OF) n_slots = TRIPI_FANOUT_HARD_MAX_BEST_OF;

    bool any_live = false;
    for (int i = 0; i < n_slots; i++) {
        FanoutSlot *sl = &mgr->slots[i];
        if (sl->admitted && sl->exec_handle && !sl->finished) {
            any_live = true;
            break;
        }
    }
    if (any_live) {
        tripi_fanout_cancel_all(mgr, "destroy");
    }

    for (int i = 0; i < n_slots; i++) {
        FanoutSlot *sl = &mgr->slots[i];
        if (sl->admitted && sl->exec_handle) {
            if (!sl->finished && mgr->exec_ops.wait_done) {
                (void)mgr->exec_ops.wait_done(mgr->exec_user, sl->exec_handle,
                                              NULL, NULL, NULL, NULL, NULL);
            }
            if (mgr->exec_ops.release) {
                mgr->exec_ops.release(mgr->exec_user, sl->exec_handle);
            }
            sl->exec_handle = NULL;
            sl->admitted    = false;
        }
        if (sl->lp_inited) {
            tripi_fanout_lp_destroy(&sl->lp);
            sl->lp_inited = false;
        }
    }

    fanout_release_quota_once(mgr, 0ULL, 0ULL);

    if (mgr->mu_init) {
        pthread_mutex_destroy(&mgr->mu);
        mgr->mu_init = false;
    }
    free(mgr);
}
