/*
 * tripi_sampler_ext.c - Wave 5 / X2 Advanced Sampling & Accelerated Exact Paths
 *
 * Pure C11, strictly request-local, fail-closed (no process termination) implementation of:
 *   1. TriPiPenaltyWindow (bounded O(1) frequency/presence table + O(1) snapshot/rollback)
 *   2. Opt-in DRY, XTC, Mirostat v2, and combined tripi_engine_sample_advanced()
 *   3. Exact sparse bias / penalty-aware fast top-k (tripi_sampler_sparse_topk_exact)
 *   4. Speculative verification with per-position penalty & grammar snapshots
 *      (tripi_spec_verify_ex: greedy, seeded-exact, and lossless rejection sampling)
 */
#include "tripi_sampler_ext.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Internal Shared Helpers (Exact Parity with csrc/tripi_sampler.c)
 * ============================================================================ */

static inline uint64_t ext_splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double ext_uniform01(uint64_t *state) {
    return (double)(ext_splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
    int32_t id;
    float   val;
} ExtCandPair;

typedef struct {
    int32_t id;
    float   val;
    double  prob;
    double  dev;
} ExtTypicalItem;

typedef struct {
    int32_t id;
    float   prob;
} ExtQEntry;

static int ext_cmp_cand_desc(const void *pa, const void *pb) {
    const ExtCandPair *a = (const ExtCandPair *)pa;
    const ExtCandPair *b = (const ExtCandPair *)pb;
    if (tripi_sampler_cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (tripi_sampler_cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static int ext_cmp_i32_asc(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static int ext_cmp_logit_bias_asc(const void *pa, const void *pb) {
    const TriPiLogitBias *a = (const TriPiLogitBias *)pa;
    const TriPiLogitBias *b = (const TriPiLogitBias *)pb;
    return (a->token_id < b->token_id) ? -1 : ((a->token_id > b->token_id) ? 1 : 0);
}

static int ext_cmp_typ_dev_asc(const void *pa, const void *pb) {
    const ExtTypicalItem *a = (const ExtTypicalItem *)pa;
    const ExtTypicalItem *b = (const ExtTypicalItem *)pb;
    if (a->dev < b->dev) return -1;
    if (a->dev > b->dev) return 1;
    if (tripi_sampler_cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (tripi_sampler_cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static int ext_cmp_typ_cand_desc(const void *pa, const void *pb) {
    const ExtTypicalItem *a = (const ExtTypicalItem *)pa;
    const ExtTypicalItem *b = (const ExtTypicalItem *)pb;
    if (tripi_sampler_cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (tripi_sampler_cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static int ext_cmp_qentry_asc(const void *pa, const void *pb) {
    const ExtQEntry *a = (const ExtQEntry *)pa;
    const ExtQEntry *b = (const ExtQEntry *)pb;
    return (a->id < b->id) ? -1 : ((a->id > b->id) ? 1 : 0);
}

static inline float ext_clamp_logprob_f32(double lp) {
    if (isnan(lp)) return -INFINITY;
    if (lp > 0.0) lp = 0.0;
    float f = (float)lp;
    return (f == 0.0f) ? 0.0f : f;
}

/* Self-contained validation & canonicalization of E4 sampler options matching tripi_sampler.c. */
static int ext_validate_and_canon_opts(
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    TriPiLogitBias bias_sorted[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS],
    size_t *out_n_bias
) {
    *out_n_bias = 0u;
    if (vocab <= 0) return -1;

    if (p) {
        if (!isfinite(p->temperature) || !isfinite(p->top_p) || !isfinite(p->repeat_penalty)) {
            return -1;
        }
    }
    if (!opts) return 0;

    if (opts->version != 0u && opts->version != TRIPI_REQ_OPTS_VERSION) return -1;
    if (!isfinite(opts->min_p) || opts->min_p < 0.0f || opts->min_p > 1.0f) return -1;
    if (!isfinite(opts->typical_p) || opts->typical_p < 0.0f || opts->typical_p > 1.0f) return -1;
    if (!isfinite(opts->presence_penalty) ||
        opts->presence_penalty < -2.0f || opts->presence_penalty > 2.0f) return -1;
    if (!isfinite(opts->frequency_penalty) ||
        opts->frequency_penalty < -2.0f || opts->frequency_penalty > 2.0f) return -1;
    if (opts->penalty_window < 0 || opts->penalty_window > TRIPI_REQ_OPTS_MAX_PENALTY_WINDOW) return -1;
    if (opts->top_logprobs < 0 || opts->top_logprobs > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) return -1;
    if (opts->top_logprobs > 0 && !opts->logprobs) return -1;
    if (opts->logprob_sink != NULL && !opts->logprobs) return -1;

    if (opts->n_logit_biases > TRIPI_REQ_OPTS_MAX_LOGIT_BIAS) return -1;
    if ((opts->n_logit_biases > 0u && !opts->logit_biases) ||
        (opts->n_logit_biases == 0u && opts->logit_biases != NULL)) {
        return -1;
    }

    if (opts->n_logit_biases > 0u) {
        bool strictly_asc = true;
        for (size_t i = 0u; i < opts->n_logit_biases; i++) {
            int32_t tid = opts->logit_biases[i].token_id;
            float   b   = opts->logit_biases[i].bias;
            if (tid < 0 || tid >= vocab) return -1;
            if (!isfinite(b) || b < -100.0f || b > 100.0f) return -1;
            bias_sorted[i].token_id = tid;
            bias_sorted[i].bias     = b;
            if (i > 0u && tid <= bias_sorted[i - 1u].token_id) {
                strictly_asc = false;
            }
        }
        if (!strictly_asc) {
            qsort(bias_sorted, opts->n_logit_biases, sizeof(TriPiLogitBias),
                  ext_cmp_logit_bias_asc);
            for (size_t i = 1u; i < opts->n_logit_biases; i++) {
                if (bias_sorted[i].token_id == bias_sorted[i - 1u].token_id) {
                    return -1;
                }
            }
        }
        *out_n_bias = opts->n_logit_biases;
    }
    return 0;
}

/* Exact unit-temperature log-softmax over full transformed row z[0..vocab-1],
 * matching compute_full_logprobs() in csrc/tripi_sampler.c bit-for-bit. */
static void ext_compute_full_logprobs(
    const float *z,
    const uint8_t *allowed_mask,
    int vocab,
    int32_t chosen_id,
    int top_lp,
    TriPiSampleResult *out_res
) {
    if (top_lp > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) top_lp = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
    if (top_lp < 0) top_lp = 0;

    ExtCandPair top_alt[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
    int n_alt = 0;
    float min_alt_val = 0.0f;
    int32_t min_alt_id = 0;
    int min_alt_idx = 0;

    bool has_finite = false;
    float z_max = -INFINITY;
    int n_pos_inf = 0;

    for (int i = 0; i < vocab; i++) {
        if (allowed_mask && !allowed_mask[i]) continue;
        float v = z[i];
        if (isinf(v) && v > 0.0f) {
            n_pos_inf++;
        } else if (isfinite(v)) {
            if (!has_finite || v > z_max) {
                z_max = v;
                has_finite = true;
            }
        }
        if (top_lp > 0) {
            if (n_alt < top_lp) {
                top_alt[n_alt].id  = i;
                top_alt[n_alt].val = v;
                if (n_alt == 0 || tripi_sampler_cand_worse(v, i, min_alt_val, min_alt_id)) {
                    min_alt_val = v;
                    min_alt_id  = i;
                    min_alt_idx = n_alt;
                }
                n_alt++;
            } else if (tripi_sampler_cand_worse(min_alt_val, min_alt_id, v, i)) {
                top_alt[min_alt_idx].id  = i;
                top_alt[min_alt_idx].val = v;
                min_alt_val = top_alt[0].val;
                min_alt_id  = top_alt[0].id;
                min_alt_idx = 0;
                for (int j = 1; j < n_alt; j++) {
                    if (tripi_sampler_cand_worse(top_alt[j].val, top_alt[j].id, min_alt_val, min_alt_id)) {
                        min_alt_val = top_alt[j].val;
                        min_alt_id  = top_alt[j].id;
                        min_alt_idx = j;
                    }
                }
            }
        }
    }

    if (n_alt > 1) {
        qsort(top_alt, (size_t)n_alt, sizeof(ExtCandPair), ext_cmp_cand_desc);
    }

    double lse = 0.0;
    float pos_inf_lp = -INFINITY;
    if (n_pos_inf > 0) {
        pos_inf_lp = (n_pos_inf == 1) ? 0.0f : ext_clamp_logprob_f32(-log((double)n_pos_inf));
    } else if (has_finite) {
        double sum_exp = 0.0;
        for (int i = 0; i < vocab; i++) {
            if (allowed_mask && !allowed_mask[i]) continue;
            float v = z[i];
            if (isfinite(v)) {
                sum_exp += exp((double)v - (double)z_max);
            }
        }
        lse = (double)z_max + log(sum_exp);
    }

    float cv = (chosen_id >= 0 && chosen_id < vocab && (!allowed_mask || allowed_mask[chosen_id]))
             ? z[chosen_id] : -INFINITY;
    if (n_pos_inf > 0) {
        out_res->logprob = (isinf(cv) && cv > 0.0f) ? pos_inf_lp : -INFINITY;
    } else if (has_finite && isfinite(cv)) {
        out_res->logprob = ext_clamp_logprob_f32((double)cv - lse);
    } else {
        out_res->logprob = -INFINITY;
    }

    out_res->n_top_logprobs = n_alt;
    for (int k = 0; k < n_alt; k++) {
        out_res->top_logprobs[k].token_id = top_alt[k].id;
        float av = top_alt[k].val;
        if (n_pos_inf > 0) {
            out_res->top_logprobs[k].logprob = (isinf(av) && av > 0.0f) ? pos_inf_lp : -INFINITY;
        } else if (has_finite && isfinite(av)) {
            out_res->top_logprobs[k].logprob = ext_clamp_logprob_f32((double)av - lse);
        } else {
            out_res->top_logprobs[k].logprob = -INFINITY;
        }
    }
    out_res->has_logprobs = true;
}

static bool ext_mask_allow_cb(int32_t token_id, void *user) {
    const uint8_t *mask = (const uint8_t *)user;
    return mask[token_id] != 0u;
}

static bool ext_bias_lookup(const TriPiLogitBias *bias_sorted, size_t n_bias,
                            int32_t tid, float *out_bias) {
    size_t lo = 0u, hi = n_bias;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int32_t mid_id = bias_sorted[mid].token_id;
        if (mid_id == tid) {
            *out_bias = bias_sorted[mid].bias;
            return true;
        }
        if (mid_id < tid) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

/* ============================================================================
 * 1. Extended Request-Local Penalty History (TriPiPenaltyWindow)
 * ============================================================================ */

static inline uint32_t pw_hash_id(int32_t tid) {
    uint32_t h = (uint32_t)tid * 2654435761u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return h;
}

static inline bool pw_is_valid_tok(const TriPiPenaltyWindow *w, int32_t tid) {
    return (tid >= 0) && (w->vocab <= 0 || tid < w->vocab);
}

static void pw_table_inc(TriPiPenaltyWindow *w, int32_t tid) {
    uint32_t idx = pw_hash_id(tid) & w->table_mask;
    while (w->slots[idx].count > 0) {
        if (w->slots[idx].token_id == tid) {
            w->slots[idx].count++;
            return;
        }
        idx = (idx + 1u) & w->table_mask;
    }
    w->slots[idx].token_id   = tid;
    w->slots[idx].count      = 1;
    w->slots[idx].active_pos = w->n_active;
    w->active_ids[w->n_active++] = tid;
}

static void pw_table_dec(TriPiPenaltyWindow *w, int32_t tid) {
    uint32_t idx = pw_hash_id(tid) & w->table_mask;
    while (w->slots[idx].count > 0) {
        if (w->slots[idx].token_id == tid) {
            if (w->slots[idx].count > 1) {
                w->slots[idx].count--;
                return;
            }
            /* Swap-remove from dense active_ids[] BEFORE breaking slot idx's probe chain! */
            uint32_t pos = w->slots[idx].active_pos;
            w->n_active--;
            if (pos < w->n_active) {
                int32_t moved = w->active_ids[w->n_active];
                w->active_ids[pos] = moved;
                uint32_t midx = pw_hash_id(moved) & w->table_mask;
                while (w->slots[midx].count > 0) {
                    if (w->slots[midx].token_id == moved) {
                        w->slots[midx].active_pos = pos;
                        break;
                    }
                    midx = (midx + 1u) & w->table_mask;
                }
            }
            /* Zero-tombstone backward-shift deletion */
            uint32_t hole = idx;
            uint32_t cur  = (hole + 1u) & w->table_mask;
            while (w->slots[cur].count > 0) {
                uint32_t home = pw_hash_id(w->slots[cur].token_id) & w->table_mask;
                if (((hole - home) & w->table_mask) < ((cur - home) & w->table_mask)) {
                    w->slots[hole] = w->slots[cur];
                    hole = cur;
                }
                cur = (cur + 1u) & w->table_mask;
            }
            w->slots[hole].token_id   = 0;
            w->slots[hole].count      = 0;
            w->slots[hole].active_pos = 0u;
            return;
        }
        idx = (idx + 1u) & w->table_mask;
    }
}

int tripi_penalty_window_init_ex(TriPiPenaltyWindow *w,
                                 int32_t window_size,
                                 int32_t vocab,
                                 int32_t rollback_cap) {
    if (!w) return -1;
    memset(w, 0, sizeof(*w));

    int32_t eff_win = (window_size == 0) ? TRIPI_PENALTY_WINDOW_DEFAULT : window_size;
    if (eff_win < 1 || eff_win > TRIPI_PENALTY_WINDOW_MAX) return -1;
    if (rollback_cap < 0 || rollback_cap > TRIPI_PENALTY_ROLLBACK_MAX_CAP) return -1;

    uint32_t ring_cap = (uint32_t)eff_win + (uint32_t)rollback_cap;
    uint32_t min_tab  = 2u * (uint32_t)eff_win + 16u;
    uint32_t tab_cap  = 16u;
    while (tab_cap < min_tab) {
        if (tab_cap > (UINT32_MAX >> 1)) return -1;
        tab_cap <<= 1;
    }

    int32_t *ring = (int32_t *)calloc((size_t)ring_cap, sizeof(int32_t));
    TriPiPenaltySlot *slots = (TriPiPenaltySlot *)calloc((size_t)tab_cap, sizeof(TriPiPenaltySlot));
    int32_t *active_ids = (int32_t *)calloc((size_t)eff_win, sizeof(int32_t));
    if (!ring || !slots || !active_ids) {
        free(ring);
        free(slots);
        free(active_ids);
        return -1;
    }

    w->window_size  = eff_win;
    w->vocab        = vocab;
    w->rollback_cap = rollback_cap;
    w->ring_cap     = ring_cap;
    w->table_cap    = tab_cap;
    w->table_mask   = tab_cap - 1u;
    w->total_pushed = 0ULL;
    w->generation   = 1ULL;
    w->n_active     = 0u;
    w->ring         = ring;
    w->slots        = slots;
    w->active_ids   = active_ids;
    w->initialized  = true;
    return 0;
}

int tripi_penalty_window_init(TriPiPenaltyWindow *w, int32_t window_size, int32_t vocab) {
    return tripi_penalty_window_init_ex(w, window_size, vocab, TRIPI_PENALTY_ROLLBACK_DEFAULT_CAP);
}

int tripi_penalty_window_clone(const TriPiPenaltyWindow *src, TriPiPenaltyWindow *dst) {
    if (!src || !src->initialized || !dst) return -1;
    if (tripi_penalty_window_init_ex(dst, src->window_size, src->vocab, src->rollback_cap) != 0) {
        return -1;
    }
    memcpy(dst->ring, src->ring, (size_t)src->ring_cap * sizeof(int32_t));
    memcpy(dst->slots, src->slots, (size_t)src->table_cap * sizeof(TriPiPenaltySlot));
    memcpy(dst->active_ids, src->active_ids, (size_t)src->window_size * sizeof(int32_t));
    dst->total_pushed = src->total_pushed;
    dst->generation   = src->generation;
    dst->n_active     = src->n_active;
    return 0;
}

void tripi_penalty_window_destroy(TriPiPenaltyWindow *w) {
    if (!w) return;
    free(w->ring);
    free(w->slots);
    free(w->active_ids);
    memset(w, 0, sizeof(*w));
}

void tripi_penalty_window_reset(TriPiPenaltyWindow *w) {
    if (!w || !w->initialized) return;
    memset(w->slots, 0, (size_t)w->table_cap * sizeof(TriPiPenaltySlot));
    w->total_pushed = 0ULL;
    w->n_active     = 0u;
    w->generation++;
    if (w->generation == 0ULL) w->generation = 1ULL;
}

int tripi_penalty_window_push(TriPiPenaltyWindow *w, int32_t token_id) {
    if (!w || !w->initialized) return -1;
    if (w->total_pushed >= (uint64_t)w->window_size) {
        uint64_t evict_idx = w->total_pushed - (uint64_t)w->window_size;
        int32_t evicted = w->ring[evict_idx % (uint64_t)w->ring_cap];
        if (pw_is_valid_tok(w, evicted)) {
            pw_table_dec(w, evicted);
        }
    }
    w->ring[w->total_pushed % (uint64_t)w->ring_cap] = token_id;
    w->total_pushed++;
    if (pw_is_valid_tok(w, token_id)) {
        pw_table_inc(w, token_id);
    }
    return 0;
}

int tripi_penalty_window_push_batch(TriPiPenaltyWindow *w, const int32_t *ids, int32_t n) {
    if (!w || !w->initialized || n < 0 || (n > 0 && !ids)) return -1;
    for (int32_t i = 0; i < n; i++) {
        (void)tripi_penalty_window_push(w, ids[i]);
    }
    return 0;
}

int32_t tripi_penalty_window_count(const TriPiPenaltyWindow *w, int32_t token_id) {
    if (!w || !w->initialized || !pw_is_valid_tok(w, token_id) || w->n_active == 0u) return 0;
    uint32_t idx = pw_hash_id(token_id) & w->table_mask;
    while (w->slots[idx].count > 0) {
        if (w->slots[idx].token_id == token_id) {
            return w->slots[idx].count;
        }
        idx = (idx + 1u) & w->table_mask;
    }
    return 0;
}

bool tripi_penalty_window_present(const TriPiPenaltyWindow *w, int32_t token_id) {
    return tripi_penalty_window_count(w, token_id) > 0;
}

int32_t tripi_penalty_window_len(const TriPiPenaltyWindow *w) {
    if (!w || !w->initialized) return 0;
    return (w->total_pushed >= (uint64_t)w->window_size)
         ? w->window_size : (int32_t)w->total_pushed;
}

int32_t tripi_penalty_window_distinct_count(const TriPiPenaltyWindow *w) {
    if (!w || !w->initialized) return 0;
    return (int32_t)w->n_active;
}

const int32_t *tripi_penalty_window_distinct_ids(const TriPiPenaltyWindow *w) {
    if (!w || !w->initialized) return NULL;
    return w->active_ids;
}

int32_t tripi_penalty_window_copy_recent(const TriPiPenaltyWindow *w,
                                         int32_t *out_ids,
                                         int32_t max_out) {
    if (!w || !w->initialized || !out_ids || max_out <= 0) return 0;
    int32_t avail = tripi_penalty_window_len(w);
    int32_t take  = (avail < max_out) ? avail : max_out;
    uint64_t start = w->total_pushed - (uint64_t)take;
    for (int32_t i = 0; i < take; i++) {
        out_ids[i] = w->ring[(start + (uint64_t)i) % (uint64_t)w->ring_cap];
    }
    return take;
}

TriPiPenaltySnapshot tripi_penalty_window_snapshot(const TriPiPenaltyWindow *w) {
    TriPiPenaltySnapshot snap;
    memset(&snap, 0, sizeof(snap));
    if (!w || !w->initialized) return snap;
    snap.total_pushed = w->total_pushed;
    snap.generation   = w->generation;
    snap.valid        = true;
    return snap;
}

int tripi_penalty_window_rollback(TriPiPenaltyWindow *w, TriPiPenaltySnapshot snap) {
    if (!w || !w->initialized || !snap.valid) return -1;
    if (snap.generation != w->generation) return -1;
    if (snap.total_pushed > w->total_pushed) return -1;
    uint64_t delta = w->total_pushed - snap.total_pushed;
    if (delta > (uint64_t)w->rollback_cap) return -1;

    while (w->total_pushed > snap.total_pushed) {
        w->total_pushed--;
        uint64_t idx = w->total_pushed;
        int32_t removed = w->ring[idx % (uint64_t)w->ring_cap];
        if (pw_is_valid_tok(w, removed)) {
            pw_table_dec(w, removed);
        }
        if (idx >= (uint64_t)w->window_size) {
            uint64_t restore_idx = idx - (uint64_t)w->window_size;
            int32_t restored = w->ring[restore_idx % (uint64_t)w->ring_cap];
            if (pw_is_valid_tok(w, restored)) {
                pw_table_inc(w, restored);
            }
        }
    }
    return 0;
}

/* Apply canonical E4 Stages 1-4 onto z_out[0..vocab-1] using O(1) TriPiPenaltyWindow
 * counts (or temporary window from recent_ids when win_opt == NULL).
 * Returns n_allowed >= 0 on success, -1 on OOM. */
static int ext_apply_prerank_row(
    const float *logits,
    int vocab,
    float rp,
    const TriPiLogitBias *bias_sorted,
    size_t n_bias,
    float pres,
    float freq,
    int eff_win_size,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    float *z_out,
    uint8_t *allowed_mask_opt
) {
    TriPiPenaltyWindow tmp_win;
    bool use_tmp = false;
    const TriPiPenaltyWindow *win = win_opt;

    bool need_pen = (rp > 1.0001f || pres != 0.0f || freq != 0.0f);
    if (need_pen && !win && recent_ids && n_recent > 0) {
        int look = (n_recent > eff_win_size) ? eff_win_size : n_recent;
        if (tripi_penalty_window_init_ex(&tmp_win, eff_win_size, vocab, 0) != 0) {
            return -1;
        }
        use_tmp = true;
        (void)tripi_penalty_window_push_batch(&tmp_win, recent_ids + (n_recent - look), look);
        win = &tmp_win;
    }

    int n_allowed = 0;
    size_t bcur = 0u;
    for (int i = 0; i < vocab; i++) {
        bool has_b = false;
        float bval = 0.0f;
        if (bcur < n_bias && bias_sorted[bcur].token_id == i) {
            has_b = true;
            bval  = bias_sorted[bcur].bias;
            bcur++;
        }

        if (allow_fn && !allow_fn((int32_t)i, allow_user)) {
            if (allowed_mask_opt) allowed_mask_opt[i] = 0u;
            z_out[i] = -INFINITY;
            continue;
        }
        if (allowed_mask_opt) allowed_mask_opt[i] = 1u;
        n_allowed++;

        float v = logits[i];
        if (!isnan(v)) {
            int32_t hcount = (need_pen && win) ? tripi_penalty_window_count(win, (int32_t)i) : 0;
            if (hcount > 0 && rp > 1.0001f) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
            if (has_b) {
                v += bval;
            }
            if (hcount > 0 && (pres != 0.0f || freq != 0.0f)) {
                v -= pres + freq * (float)hcount;
            }
        }
        z_out[i] = v;
    }

    if (use_tmp) {
        tripi_penalty_window_destroy(&tmp_win);
    }
    return n_allowed;
}

int tripi_engine_sample_ex_window(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiPenaltyWindow *win,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
) {
    if (!logits || vocab <= 0 || !out_res) return -1;
    if (win && !win->initialized) return -1;

    TriPiLogitBias bias_sorted[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS];
    size_t n_bias = 0u;
    if (ext_validate_and_canon_opts(vocab, p, opts, bias_sorted, &n_bias) != 0) {
        return -1;
    }

    const float rp   = (p && p->repeat_penalty > 1.0001f) ? p->repeat_penalty : 1.0f;
    const float pres = (opts && opts->presence_penalty != 0.0f) ? opts->presence_penalty : 0.0f;
    const float freq = (opts && opts->frequency_penalty != 0.0f) ? opts->frequency_penalty : 0.0f;

    /* If no window supplied, delegate straight to tripi_engine_sample_ex. */
    if (!win) {
        return tripi_engine_sample_ex(logits, vocab, p, opts, rng_state,
                                      NULL, 0, allow_fn, allow_user, out_res);
    }

    float z_stack[512];
    uint8_t mask_stack[512];
    float *z_heap = NULL;
    uint8_t *mask_heap = NULL;
    float *z_buf = z_stack;
    uint8_t *mask_buf = NULL;

    if (vocab > 512) {
        z_heap = (float *)malloc((size_t)vocab * sizeof(float));
        if (!z_heap) return -1;
        z_buf = z_heap;
    }
    if (allow_fn) {
        mask_buf = mask_stack;
        if (vocab > 512) {
            mask_heap = (uint8_t *)malloc((size_t)vocab);
            if (!mask_heap) {
                free(z_heap);
                return -1;
            }
            mask_buf = mask_heap;
        }
    }

    int n_allowed = ext_apply_prerank_row(
        logits, vocab, rp, bias_sorted, n_bias, pres, freq, win->window_size,
        win, NULL, 0, allow_fn, allow_user, z_buf, mask_buf);
    if (n_allowed <= 0) {
        free(mask_heap);
        free(z_heap);
        return -1;
    }

    TriPiGenParams p_clean;
    if (p) p_clean = *p;
    else memset(&p_clean, 0, sizeof(p_clean));
    p_clean.repeat_penalty = 1.0f;

    TriPiReqOptions opts_clean;
    memset(&opts_clean, 0, sizeof(opts_clean));
    if (opts) {
        opts_clean.version      = opts->version;
        opts_clean.min_p        = opts->min_p;
        opts_clean.typical_p    = opts->typical_p;
        opts_clean.logprobs     = opts->logprobs;
        opts_clean.top_logprobs = opts->top_logprobs;
    }

    int rc = tripi_engine_sample_ex(
        z_buf, vocab, &p_clean, opts ? &opts_clean : NULL, rng_state,
        NULL, 0, mask_buf ? ext_mask_allow_cb : NULL, mask_buf, out_res);

    free(mask_heap);
    free(z_heap);
    return rc;
}

/* ============================================================================
 * 2. Individual Opt-In Advanced Samplers (DRY, XTC, Mirostat v2)
 * ============================================================================ */

void tripi_dry_params_default(TriPiDryParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->multiplier     = 0.0f;
    p->base           = TRIPI_DRY_DEFAULT_BASE;
    p->allowed_length = TRIPI_DRY_DEFAULT_ALLOWED_LENGTH;
    p->penalty_last_n = TRIPI_DRY_DEFAULT_PENALTY_LAST_N;
}

int tripi_dry_params_validate(const TriPiDryParams *p) {
    if (!p) return 0;
    if (!isfinite(p->multiplier) || p->multiplier < 0.0f) return -1;
    if (!isfinite(p->base) || p->base < 0.0f) return -1;
    if (p->base > 0.0f && p->base < 1.0f) return -1;
    if (p->allowed_length < 0) return -1;
    if (p->penalty_last_n < -1) return -1;
    if (p->n_seq_breakers > 0u && !p->seq_breakers) return -1;
    return 0;
}

void tripi_xtc_params_default(TriPiXtcParams *p) {
    if (!p) return;
    p->probability = 0.0f;
    p->threshold   = 0.1f;
}

int tripi_xtc_params_validate(const TriPiXtcParams *p) {
    if (!p) return 0;
    if (!isfinite(p->probability) || p->probability < 0.0f || p->probability > 1.0f) return -1;
    if (!isfinite(p->threshold) || p->threshold < 0.0f || p->threshold > 0.5f) return -1;
    if (p->probability > 0.0f && p->threshold <= 0.0f) return -1;
    return 0;
}

void tripi_mirostat_v2_params_default(TriPiMirostatV2Params *p) {
    if (!p) return;
    p->enabled = false;
    p->tau     = 5.0f;
    p->eta     = 0.1f;
}

int tripi_mirostat_v2_params_validate(const TriPiMirostatV2Params *p) {
    if (!p) return 0;
    if (!isfinite(p->tau) || p->tau < 0.0f) return -1;
    if (!isfinite(p->eta) || p->eta < 0.0f) return -1;
    if (p->enabled) {
        if (p->tau <= 0.0f) return -1;
        if (p->eta <= 0.0f) return -1;
    }
    return 0;
}

int tripi_mirostat_v2_state_init(TriPiMirostatV2State *st, float tau) {
    if (!st || !isfinite(tau) || tau <= 0.0f) return -1;
    st->mu             = 2.0f * tau;
    st->last_surprisal = 0.0f;
    st->steps          = 0ULL;
    st->initialized    = true;
    return 0;
}

void tripi_advanced_sampler_params_default(TriPiAdvancedSamplerParams *p) {
    if (!p) return;
    tripi_dry_params_default(&p->dry);
    tripi_xtc_params_default(&p->xtc);
    tripi_mirostat_v2_params_default(&p->mirostat_v2);
}

/* ---- 2A. DRY implementation ---- */

static bool dry_is_breaker(int32_t tok, const int32_t *breakers_sorted, size_t n_breakers,
                           bool sorted) {
    if (n_breakers == 0u || !breakers_sorted) return false;
    if (!sorted) {
        for (size_t i = 0u; i < n_breakers; i++) {
            if (breakers_sorted[i] == tok) return true;
        }
        return false;
    }
    size_t lo = 0u, hi = n_breakers;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int32_t v = breakers_sorted[mid];
        if (v == tok) return true;
        if (v < tok) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

typedef struct {
    int32_t token_id;
    int32_t max_len;
} DryMatchSlot;

static int32_t dry_map_get(const DryMatchSlot *tab, uint32_t mask, int32_t tid) {
    uint32_t idx = pw_hash_id(tid) & mask;
    while (tab[idx].max_len > 0) {
        if (tab[idx].token_id == tid) return tab[idx].max_len;
        idx = (idx + 1u) & mask;
    }
    return 0;
}

static void dry_map_set_max(DryMatchSlot *tab, uint32_t mask, int32_t tid, int32_t mlen) {
    uint32_t idx = pw_hash_id(tid) & mask;
    while (tab[idx].max_len > 0) {
        if (tab[idx].token_id == tid) {
            if (mlen > tab[idx].max_len) tab[idx].max_len = mlen;
            return;
        }
        idx = (idx + 1u) & mask;
    }
    tab[idx].token_id = tid;
    tab[idx].max_len  = mlen;
}

int tripi_sampler_apply_dry(
    float *logits,
    int vocab,
    const int32_t *recent_ids,
    int n_recent,
    const TriPiDryParams *params,
    int32_t *out_n_penalized_opt
) {
    if (out_n_penalized_opt) *out_n_penalized_opt = 0;
    if (!logits || vocab <= 0) return -1;
    if (n_recent < 0 || (n_recent > 0 && !recent_ids)) return -1;
    if (tripi_dry_params_validate(params) != 0) return -1;

    if (!params || params->multiplier <= 0.0f || params->penalty_last_n == 0 || n_recent < 2) {
        return 0;
    }

    const float eff_base    = (params->base > 0.0f) ? params->base : TRIPI_DRY_DEFAULT_BASE;
    const int32_t eff_allow = (params->allowed_length > 0)
                            ? params->allowed_length : TRIPI_DRY_DEFAULT_ALLOWED_LENGTH;

    int L = n_recent;
    if (params->penalty_last_n > 0 && L > params->penalty_last_n) {
        L = params->penalty_last_n;
    }
    if (L < 2) return 0;

    const int32_t *seq = recent_ids + (n_recent - L);

    /* Optional sorted breaker array for O(log B) checks when B > 16 */
    int32_t *brk_heap = NULL;
    const int32_t *breakers = params->seq_breakers;
    size_t n_breakers = params->n_seq_breakers;
    bool brk_sorted = false;
    if (n_breakers > 16u) {
        brk_heap = (int32_t *)malloc(n_breakers * sizeof(int32_t));
        if (!brk_heap) return -1;
        memcpy(brk_heap, params->seq_breakers, n_breakers * sizeof(int32_t));
        qsort(brk_heap, n_breakers, sizeof(int32_t), ext_cmp_i32_asc);
        breakers = brk_heap;
        brk_sorted = true;
    }

    /* Compute max suffix length from seq[L-1] before hitting any sequence breaker */
    int suffix_limit = 0;
    while (suffix_limit < L &&
           !dry_is_breaker(seq[L - 1 - suffix_limit], breakers, n_breakers, brk_sorted)) {
        suffix_limit++;
    }
    if (suffix_limit == 0) {
        free(brk_heap);
        return 0;
    }

    /* Small hash table tracking max_match_len per candidate next_tok (at most L-1 entries) */
    uint32_t tab_cap = 32u;
    uint32_t need_cap = 2u * (uint32_t)L + 16u;
    while (tab_cap < need_cap) {
        if (tab_cap > (UINT32_MAX >> 1)) {
            free(brk_heap);
            return -1;
        }
        tab_cap <<= 1;
    }
    DryMatchSlot tab_stack[256];
    DryMatchSlot *tab_heap = NULL;
    DryMatchSlot *tab = tab_stack;
    if (tab_cap > 256u) {
        tab_heap = (DryMatchSlot *)calloc((size_t)tab_cap, sizeof(DryMatchSlot));
        if (!tab_heap) {
            free(brk_heap);
            return -1;
        }
        tab = tab_heap;
    } else {
        memset(tab_stack, 0, (size_t)tab_cap * sizeof(DryMatchSlot));
    }
    uint32_t tab_mask = tab_cap - 1u;

    const int32_t last_tok = seq[L - 1];
    /* Descending scan with upper-bound pruning gives O(L) worst-case even on periodic runs! */
    for (int i = L - 2; i >= 0; i--) {
        if (seq[i] != last_tok) continue;
        int32_t next_tok = seq[i + 1];
        if (next_tok < 0 || next_tok >= vocab) continue;
        if (dry_is_breaker(next_tok, breakers, n_breakers, brk_sorted)) continue;

        int max_possible = (i + 1 < suffix_limit) ? (i + 1) : suffix_limit;
        if (max_possible < eff_allow) continue;

        int32_t prev_best = dry_map_get(tab, tab_mask, next_tok);
        if (prev_best >= max_possible) continue;

        int m = 1;
        while (m < max_possible && seq[i - m] == seq[L - 1 - m]) {
            m++;
        }
        if (m >= eff_allow && m > prev_best) {
            dry_map_set_max(tab, tab_mask, next_tok, (int32_t)m);
        }
    }

    int32_t n_pen = 0;
    for (uint32_t s = 0u; s < tab_cap; s++) {
        if (tab[s].max_len < eff_allow) continue;
        int32_t tid = tab[s].token_id;
        float v = logits[tid];
        if (isnan(v)) continue;
        int32_t expo = tab[s].max_len - eff_allow;
        double pen = (double)params->multiplier * pow((double)eff_base, (double)expo);
        if (isfinite(v)) {
            if (!isfinite(pen) || pen >= (double)FLT_MAX) {
                logits[tid] = -INFINITY;
            } else {
                logits[tid] = (float)((double)v - pen);
            }
            n_pen++;
        }
        /* +Inf and -Inf remain untouched to avoid +Inf - Inf = NaN */
    }

    if (out_n_penalized_opt) *out_n_penalized_opt = n_pen;
    free(tab_heap);
    free(brk_heap);
    return 0;
}

int tripi_sampler_apply_dry_window(
    float *logits,
    int vocab,
    const TriPiPenaltyWindow *win,
    const TriPiDryParams *params,
    int32_t *out_n_penalized_opt
) {
    if (out_n_penalized_opt) *out_n_penalized_opt = 0;
    if (!logits || vocab <= 0 || !win || !win->initialized) return -1;
    if (tripi_dry_params_validate(params) != 0) return -1;
    if (!params || params->multiplier <= 0.0f || params->penalty_last_n == 0) return 0;

    int32_t avail = tripi_penalty_window_len(win);
    if (avail < 2) return 0;
    int32_t take = avail;
    if (params->penalty_last_n > 0 && take > params->penalty_last_n) {
        take = params->penalty_last_n;
    }

    int32_t stack_buf[512];
    int32_t *heap_buf = NULL;
    int32_t *buf = stack_buf;
    if (take > 512) {
        heap_buf = (int32_t *)malloc((size_t)take * sizeof(int32_t));
        if (!heap_buf) return -1;
        buf = heap_buf;
    }
    int32_t copied = tripi_penalty_window_copy_recent(win, buf, take);
    int rc = tripi_sampler_apply_dry(logits, vocab, buf, copied, params, out_n_penalized_opt);
    free(heap_buf);
    return rc;
}

/* ---- 2B. XTC implementation ---- */

int tripi_sampler_apply_xtc_probs(
    int32_t *ids,
    double *probs,
    int *io_n,
    const TriPiXtcParams *params,
    uint64_t *rng_state,
    bool *out_triggered_opt,
    int32_t *out_n_excluded_opt
) {
    if (out_triggered_opt)  *out_triggered_opt  = false;
    if (out_n_excluded_opt) *out_n_excluded_opt = 0;
    if (!ids || !probs || !io_n || *io_n <= 0) return -1;
    if (tripi_xtc_params_validate(params) != 0) return -1;

    if (!params || params->probability <= 0.0f) {
        /* Disabled: strict no-op, 0 RNG draws */
        return 0;
    }

    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;
    double u_xtc = ext_uniform01(rp_rng);

    if (u_xtc >= (double)params->probability) {
        return 0;
    }
    if (out_triggered_opt) *out_triggered_opt = true;

    int n = *io_n;
    int n_above = 0;
    while (n_above < n && probs[n_above] >= (double)params->threshold) {
        n_above++;
    }
    if (n_above <= 1) {
        /* Keep at least the lowest above-threshold token -> 0 excluded */
        return 0;
    }

    /* Exclude ranks [0 .. n_above - 2], keeping rank (n_above - 1) .. (n - 1) */
    int n_excl = n_above - 1;
    int n_keep = n - n_excl;
    memmove(ids, ids + n_excl, (size_t)n_keep * sizeof(int32_t));
    memmove(probs, probs + n_excl, (size_t)n_keep * sizeof(double));

    double sum = 0.0;
    for (int i = 0; i < n_keep; i++) {
        sum += probs[i];
    }
    if (sum > 0.0 && isfinite(sum)) {
        double inv_s = 1.0 / sum;
        for (int i = 0; i < n_keep; i++) {
            probs[i] *= inv_s;
        }
    } else {
        probs[0] = 1.0;
        for (int i = 1; i < n_keep; i++) probs[i] = 0.0;
    }

    *io_n = n_keep;
    if (out_n_excluded_opt) *out_n_excluded_opt = (int32_t)n_excl;
    return 0;
}

/* ---- Exact Post-Truncation Target Distribution Builder ----
 * Computes the exact post-E4-truncation support (ids[0..n_sup-1], probs[0..n_sup-1])
 * over a pre-transformed row z[0..vocab-1] + allowed_mask[0..vocab-1].
 * Matches tripi_engine_sample_ex() CDF ordering and float64 renormalization:
 *   - Greedy (temp <= 1e-6): n_sup = 1, probs[0] = 1.0
 *   - Case 1 (top_k > 0 && top_k < n_allowed): descending cand_worse order
 *   - Case 2a/2b (typical_p < 1 || top_p < 1): descending cand_worse order
 *   - Case 2c (top_k == 0, typical_p == 1, top_p == 1): ascending token_id order
 * Caller frees *out_ids and *out_probs. Returns 0 on success, -1 on OOM/error. */
static int ext_build_target_dist(
    const float *z,
    const uint8_t *allowed_mask,
    int vocab,
    int n_allowed,
    float temp,
    int32_t top_k,
    float min_p,
    float typical_p,
    float top_p,
    bool force_sorted_desc,
    int32_t **out_ids,
    double **out_probs,
    int *out_n
) {
    *out_ids   = NULL;
    *out_probs = NULL;
    *out_n     = 0;
    if (n_allowed <= 0) return -1;

    /* Find canonical best candidate */
    int32_t best_id = -1;
    float best_val  = 0.0f;
    for (int i = 0; i < vocab; i++) {
        if (allowed_mask && !allowed_mask[i]) continue;
        float v = z[i];
        if (best_id < 0 || tripi_sampler_cand_worse(best_val, best_id, v, i)) {
            best_val = v;
            best_id  = i;
        }
    }

    /* Greedy or single-candidate or non-finite max -> point mass on best_id */
    if (temp <= 1e-6f || n_allowed == 1 || !isfinite(best_val)) {
        int32_t *ids = (int32_t *)malloc(sizeof(int32_t));
        double *prb  = (double *)malloc(sizeof(double));
        if (!ids || !prb) { free(ids); free(prb); return -1; }
        ids[0] = best_id;
        prb[0] = 1.0;
        *out_ids = ids; *out_probs = prb; *out_n = 1;
        return 0;
    }

    const double inv_t = 1.0 / (double)temp;

    /* Helper: collect descending sorted candidates and run E4 float64 truncation pipeline */
    if ((top_k > 0 && top_k < n_allowed) || typical_p < 1.0f || top_p < 1.0f || force_sorted_desc) {
        ExtCandPair *cands = (ExtCandPair *)malloc((size_t)n_allowed * sizeof(ExtCandPair));
        if (!cands) return -1;
        int n_cands = 0;
        if (top_k > 0 && top_k < n_allowed) {
            for (int i = 0; i < vocab; i++) {
                if (allowed_mask && !allowed_mask[i]) continue;
                cands[n_cands].id  = i;
                cands[n_cands].val = z[i];
                n_cands++;
            }
            qsort(cands, (size_t)n_cands, sizeof(ExtCandPair), ext_cmp_cand_desc);
            n_cands = top_k;
        } else {
            /* Full-vocab branch: compute full_sum first for exact min_p threshold */
            double full_sum = 0.0;
            for (int i = 0; i < vocab; i++) {
                if (allowed_mask && !allowed_mask[i]) continue;
                float v = z[i];
                if (isfinite(v)) {
                    double w = exp(((double)v - (double)best_val) * inv_t);
                    if (isfinite(w)) full_sum += w;
                }
            }
            if (!(full_sum > 0.0) || !isfinite(full_sum)) {
                free(cands);
                int32_t *ids = (int32_t *)malloc(sizeof(int32_t));
                double *prb  = (double *)malloc(sizeof(double));
                if (!ids || !prb) { free(ids); free(prb); return -1; }
                ids[0] = best_id; prb[0] = 1.0;
                *out_ids = ids; *out_probs = prb; *out_n = 1;
                return 0;
            }
            double inv_full = 1.0 / full_sum;
            double min_p_thresh = (double)min_p * inv_full;
            for (int i = 0; i < vocab; i++) {
                if (allowed_mask && !allowed_mask[i]) continue;
                float v = z[i];
                if (!isfinite(v)) continue;
                if (min_p > 0.0f && i != best_id) {
                    double w = exp(((double)v - (double)best_val) * inv_t);
                    if (!isfinite(w) || (w * inv_full) < min_p_thresh) continue;
                }
                cands[n_cands].id  = i;
                cands[n_cands].val = v;
                n_cands++;
            }
            if (n_cands == 0) {
                cands[0].id  = best_id;
                cands[0].val = best_val;
                n_cands = 1;
            }
            qsort(cands, (size_t)n_cands, sizeof(ExtCandPair), ext_cmp_cand_desc);
            min_p = 0.0f; /* already applied against full-vocab p_max */
        }

        double *probs = (double *)malloc((size_t)n_cands * sizeof(double));
        if (!probs) { free(cands); return -1; }

        double max_v = (double)cands[0].val;
        double sum = 0.0;
        for (int i = 0; i < n_cands; i++) {
            double w = isfinite(cands[i].val) ? exp(((double)cands[i].val - max_v) * inv_t) : 0.0;
            if (!isfinite(w)) w = 0.0;
            probs[i] = w;
            sum += w;
        }
        if (!(sum > 0.0) || !isfinite(sum)) {
            int32_t *ids = (int32_t *)malloc(sizeof(int32_t));
            double *prb  = (double *)malloc(sizeof(double));
            if (!ids || !prb) { free(ids); free(prb); free(probs); free(cands); return -1; }
            ids[0] = cands[0].id; prb[0] = 1.0;
            free(probs); free(cands);
            *out_ids = ids; *out_probs = prb; *out_n = 1;
            return 0;
        }
        double inv_s = 1.0 / sum;
        for (int i = 0; i < n_cands; i++) probs[i] *= inv_s;

        /* Stage 1: min_p (for top_k branch) */
        if (min_p > 0.0f && n_cands > 1) {
            double thresh = (double)min_p * probs[0];
            int keep = 1;
            while (keep < n_cands && probs[keep] >= thresh) keep++;
            if (keep < n_cands) {
                n_cands = keep;
                double ksum = 0.0;
                for (int i = 0; i < n_cands; i++) ksum += probs[i];
                if (ksum > 0.0 && isfinite(ksum)) {
                    double iks = 1.0 / ksum;
                    for (int i = 0; i < n_cands; i++) probs[i] *= iks;
                }
            }
        }

        /* Stage 2: typical_p */
        if (typical_p > 0.0f && typical_p < 1.0f && n_cands > 1) {
            double H = 0.0;
            for (int i = 0; i < n_cands; i++) {
                if (probs[i] > 0.0) H -= probs[i] * log(probs[i]);
            }
            ExtTypicalItem *items = (ExtTypicalItem *)malloc((size_t)n_cands * sizeof(ExtTypicalItem));
            if (!items) { free(probs); free(cands); return -1; }
            for (int i = 0; i < n_cands; i++) {
                items[i].id   = cands[i].id;
                items[i].val  = cands[i].val;
                items[i].prob = probs[i];
                items[i].dev  = (probs[i] > 0.0) ? fabs(-log(probs[i]) - H) : (double)INFINITY;
            }
            qsort(items, (size_t)n_cands, sizeof(ExtTypicalItem), ext_cmp_typ_dev_asc);
            double acc = 0.0;
            int cut = n_cands;
            for (int i = 0; i < n_cands; i++) {
                acc += items[i].prob;
                if (acc >= (double)typical_p) { cut = i + 1; break; }
            }
            if (cut > 1) {
                qsort(items, (size_t)cut, sizeof(ExtTypicalItem), ext_cmp_typ_cand_desc);
            }
            double ksum = 0.0;
            for (int i = 0; i < cut; i++) {
                cands[i].id  = items[i].id;
                cands[i].val = items[i].val;
                probs[i]     = items[i].prob;
                ksum        += probs[i];
            }
            n_cands = cut;
            if (ksum > 0.0 && isfinite(ksum)) {
                double iks = 1.0 / ksum;
                for (int i = 0; i < n_cands; i++) probs[i] *= iks;
            }
            free(items);
        }

        /* Stage 3: top_p */
        if (top_p > 0.0f && top_p < 1.0f && n_cands > 1) {
            double acc = 0.0;
            int cut = n_cands;
            for (int i = 0; i < n_cands; i++) {
                acc += probs[i];
                if (acc >= (double)top_p) { cut = i + 1; break; }
            }
            n_cands = cut;
            double ksum = 0.0;
            for (int i = 0; i < n_cands; i++) ksum += probs[i];
            if (ksum > 0.0 && isfinite(ksum)) {
                double iks = 1.0 / ksum;
                for (int i = 0; i < n_cands; i++) probs[i] *= iks;
            }
        }

        int32_t *ids = (int32_t *)malloc((size_t)n_cands * sizeof(int32_t));
        if (!ids) { free(probs); free(cands); return -1; }
        for (int i = 0; i < n_cands; i++) ids[i] = cands[i].id;
        free(cands);
        *out_ids   = ids;
        *out_probs = probs;
        *out_n     = n_cands;
        return 0;
    }

    /* Subcase 2c: full-vocab ascending-ID scan with optional min_p */
    double full_sum = 0.0;
    for (int i = 0; i < vocab; i++) {
        if (allowed_mask && !allowed_mask[i]) continue;
        float v = z[i];
        if (isfinite(v)) {
            double w = exp(((double)v - (double)best_val) * inv_t);
            if (isfinite(w)) full_sum += w;
        }
    }
    if (!(full_sum > 0.0) || !isfinite(full_sum)) {
        int32_t *ids = (int32_t *)malloc(sizeof(int32_t));
        double *prb  = (double *)malloc(sizeof(double));
        if (!ids || !prb) { free(ids); free(prb); return -1; }
        ids[0] = best_id; prb[0] = 1.0;
        *out_ids = ids; *out_probs = prb; *out_n = 1;
        return 0;
    }

    double inv_full = 1.0 / full_sum;
    double min_p_thresh = (double)min_p * inv_full;
    int32_t *ids = (int32_t *)malloc((size_t)n_allowed * sizeof(int32_t));
    double *prb  = (double *)malloc((size_t)n_allowed * sizeof(double));
    if (!ids || !prb) { free(ids); free(prb); return -1; }

    int n_sup = 0;
    double kept_sum = 0.0;
    for (int i = 0; i < vocab; i++) {
        if (allowed_mask && !allowed_mask[i]) continue;
        float v = z[i];
        if (!isfinite(v)) continue;
        double w = exp(((double)v - (double)best_val) * inv_t);
        if (!isfinite(w) || !(w > 0.0)) continue;
        if (min_p > 0.0f && i != best_id && (w * inv_full) < min_p_thresh) continue;
        ids[n_sup] = i;
        prb[n_sup] = w;
        kept_sum  += w;
        n_sup++;
    }
    if (n_sup == 0 || !(kept_sum > 0.0)) {
        ids[0] = best_id;
        prb[0] = 1.0;
        n_sup  = 1;
    } else {
        double ik = 1.0 / kept_sum;
        for (int i = 0; i < n_sup; i++) prb[i] *= ik;
    }
    *out_ids   = ids;
    *out_probs = prb;
    *out_n     = n_sup;
    return 0;
}

static int ext_draw_from_probs(const int32_t *ids, const double *probs, int n,
                               uint64_t *rp_rng, int32_t *out_tok, float *out_draw_prob) {
    if (!ids || !probs || n <= 0) return -1;
    double csum = 0.0;
    for (int i = 0; i < n; i++) csum += probs[i];
    double u01 = ext_uniform01(rp_rng);
    if (!(csum > 0.0) || !isfinite(csum)) {
        *out_tok       = ids[0];
        *out_draw_prob = 1.0f;
        return 0;
    }
    double target = u01 * csum;
    double run = 0.0;
    int chosen = n - 1;
    for (int i = 0; i < n; i++) {
        run += probs[i];
        if (run >= target) {
            chosen = i;
            break;
        }
    }
    *out_tok       = ids[chosen];
    *out_draw_prob = (float)(probs[chosen] / csum);
    return 0;
}

/* ---- 2C. Combined & Individual Advanced Sampler Entry Points ---- */

int tripi_engine_sample_advanced(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiAdvancedSamplerParams *adv,
    TriPiMirostatV2State *mirostat_state_opt,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
) {
    if (!logits || vocab <= 0 || !out_res) return -1;
    if (win_opt && !win_opt->initialized) return -1;
    if (!win_opt && (n_recent < 0 || (n_recent > 0 && !recent_ids))) return -1;

    TriPiLogitBias bias_sorted[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS];
    size_t n_bias = 0u;
    if (ext_validate_and_canon_opts(vocab, p, opts, bias_sorted, &n_bias) != 0) {
        return -1;
    }
    if (adv) {
        if (tripi_dry_params_validate(&adv->dry) != 0) return -1;
        if (tripi_xtc_params_validate(&adv->xtc) != 0) return -1;
        if (tripi_mirostat_v2_params_validate(&adv->mirostat_v2) != 0) return -1;
    }

    const bool dry_on  = (adv && adv->dry.multiplier > 0.0f && adv->dry.penalty_last_n != 0);
    const bool xtc_on  = (adv && adv->xtc.probability > 0.0f);
    const bool miro_on = (adv && adv->mirostat_v2.enabled);

    /* XTC and Mirostat v2 are mutually exclusive terminal selection policies */
    if (xtc_on && miro_on) return -1;
    if (miro_on) {
        if (!mirostat_state_opt) return -1;
        if (mirostat_state_opt->initialized && !isfinite(mirostat_state_opt->mu)) return -1;
        if (p && p->temperature < 0.0f) return -1;
    }

    /* Fast exact no-op path when all advanced samplers are disabled */
    if (!dry_on && !xtc_on && !miro_on) {
        if (win_opt) {
            return tripi_engine_sample_ex_window(logits, vocab, p, opts, win_opt,
                                                 rng_state, allow_fn, allow_user, out_res);
        }
        return tripi_engine_sample_ex(logits, vocab, p, opts, rng_state,
                                      recent_ids, n_recent, allow_fn, allow_user, out_res);
    }

    const float temp      = (p && p->temperature > 1e-6f) ? p->temperature : 0.0f;
    const float rp        = (p && p->repeat_penalty > 1.0001f) ? p->repeat_penalty : 1.0f;
    int32_t     top_k     = (p && p->top_k > 0) ? p->top_k : 0;
    if (top_k >= vocab) top_k = 0;
    const float top_p     = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
    const float min_p     = (opts && opts->min_p > 0.0f) ? opts->min_p : 0.0f;
    const float typical_p = (opts && opts->typical_p > 0.0f && opts->typical_p < 1.0f) ? opts->typical_p : 1.0f;
    const float pres      = (opts && opts->presence_penalty != 0.0f) ? opts->presence_penalty : 0.0f;
    const float freq      = (opts && opts->frequency_penalty != 0.0f) ? opts->frequency_penalty : 0.0f;
    const int   eff_win   = win_opt ? win_opt->window_size
                          : ((opts && opts->penalty_window > 0) ? opts->penalty_window : 64);
    const bool  want_lp   = (opts && opts->logprobs);
    const int   top_lp    = want_lp ? opts->top_logprobs : 0;

    float *z_buf = (float *)malloc((size_t)vocab * sizeof(float));
    uint8_t *mask_buf = allow_fn ? (uint8_t *)malloc((size_t)vocab) : NULL;
    if (!z_buf || (allow_fn && !mask_buf)) {
        free(z_buf);
        free(mask_buf);
        return -1;
    }

    /* Stages 1-4: canonical E4 pre-ranking transforms */
    int n_allowed = ext_apply_prerank_row(
        logits, vocab, rp, bias_sorted, n_bias, pres, freq, eff_win,
        win_opt, recent_ids, n_recent, allow_fn, allow_user, z_buf, mask_buf);
    if (n_allowed <= 0) {
        free(z_buf);
        free(mask_buf);
        return -1;
    }

    /* Stage 5 (opt-in): DRY suffix-matching penalty (0 RNG draws; masked tokens stay -Inf) */
    if (dry_on) {
        int dry_rc = win_opt
            ? tripi_sampler_apply_dry_window(z_buf, vocab, win_opt, &adv->dry, NULL)
            : tripi_sampler_apply_dry(z_buf, vocab, recent_ids, n_recent, &adv->dry, NULL);
        if (dry_rc != 0) {
            free(z_buf);
            free(mask_buf);
            return -1;
        }
        /* Guarantee masked tokens remain strictly -INFINITY */
        if (mask_buf) {
            for (int i = 0; i < vocab; i++) {
                if (!mask_buf[i]) z_buf[i] = -INFINITY;
            }
        }
    }

    /* If only DRY is enabled, delegate straight to E4 tripi_engine_sample_ex() */
    if (!xtc_on && !miro_on) {
        TriPiGenParams p_clean;
        if (p) p_clean = *p;
        else memset(&p_clean, 0, sizeof(p_clean));
        p_clean.repeat_penalty = 1.0f;

        TriPiReqOptions opts_clean;
        memset(&opts_clean, 0, sizeof(opts_clean));
        if (opts) {
            opts_clean.version      = opts->version;
            opts_clean.min_p        = opts->min_p;
            opts_clean.typical_p    = opts->typical_p;
            opts_clean.logprobs     = opts->logprobs;
            opts_clean.top_logprobs = opts->top_logprobs;
        }

        int rc = tripi_engine_sample_ex(
            z_buf, vocab, &p_clean, opts ? &opts_clean : NULL, rng_state,
            NULL, 0, mask_buf ? ext_mask_allow_cb : NULL, mask_buf, out_res);
        free(z_buf);
        free(mask_buf);
        return rc;
    }

    memset(out_res, 0, sizeof(*out_res));
    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;

    /* ---- Mirostat v2 terminal selection ---- */
    if (miro_on) {
        const float miro_temp = (temp > 1e-6f) ? temp : 1.0f;
        int32_t *ids = NULL;
        double *probs = NULL;
        int n_sup = 0;
        if (ext_build_target_dist(z_buf, mask_buf, vocab, n_allowed,
                                  miro_temp, 0, 0.0f, 1.0f, 1.0f, true,
                                  &ids, &probs, &n_sup) != 0) {
            free(z_buf);
            free(mask_buf);
            return -1;
        }

        if (!mirostat_state_opt->initialized) {
            mirostat_state_opt->mu             = 2.0f * adv->mirostat_v2.tau;
            mirostat_state_opt->last_surprisal = 0.0f;
            mirostat_state_opt->steps          = 0ULL;
            mirostat_state_opt->initialized    = true;
        }

        /* Truncate candidates with base-2 surprisal -log2(p_i) > mu (always keep >= 1) */
        const double mu_d = (double)mirostat_state_opt->mu;
        int cut = 0;
        for (int i = 0; i < n_sup; i++) {
            double s_i = (probs[i] > 0.0) ? (-log2(probs[i])) : (double)INFINITY;
            if (s_i > mu_d) break;
            cut++;
        }
        if (cut == 0) cut = 1;

        /* Renormalize truncated probabilities in float64 */
        double ksum = 0.0;
        for (int i = 0; i < cut; i++) ksum += probs[i];
        if (ksum > 0.0 && isfinite(ksum)) {
            double iks = 1.0 / ksum;
            for (int i = 0; i < cut; i++) probs[i] *= iks;
        } else {
            probs[0] = 1.0;
            for (int i = 1; i < cut; i++) probs[i] = 0.0;
        }

        /* Single deterministic SplitMix64 draw */
        double u01 = ext_uniform01(rp_rng);
        double run = 0.0;
        int chosen = cut - 1;
        for (int i = 0; i < cut; i++) {
            run += probs[i];
            if (run >= u01) {
                chosen = i;
                break;
            }
        }

        double p_chosen = probs[chosen];
        double obs_surprisal = (p_chosen >= 1.0) ? 0.0
                             : ((p_chosen > 0.0) ? (-log2(p_chosen)) : (double)FLT_MAX);
        double new_mu = mu_d - (double)adv->mirostat_v2.eta * (obs_surprisal - (double)adv->mirostat_v2.tau);
        if (!isfinite(new_mu)) new_mu = mu_d;

        mirostat_state_opt->mu             = (float)new_mu;
        mirostat_state_opt->last_surprisal = (float)obs_surprisal;
        mirostat_state_opt->steps++;

        out_res->token_id  = ids[chosen];
        out_res->draw_prob = (float)p_chosen;
        if (want_lp) {
            ext_compute_full_logprobs(z_buf, mask_buf, vocab, out_res->token_id, top_lp, out_res);
        }

        free(ids);
        free(probs);
        free(z_buf);
        free(mask_buf);
        return 0;
    }

    /* ---- XTC selection (with optional E4 top_k / min_p / typical_p / top_p) ---- */
    const float xtc_temp = (temp > 1e-6f) ? temp : 1.0f;
    int32_t *ids = NULL;
    double *probs = NULL;
    int n_sup = 0;
    if (ext_build_target_dist(z_buf, mask_buf, vocab, n_allowed,
                              xtc_temp, top_k, min_p, typical_p, top_p, true,
                              &ids, &probs, &n_sup) != 0) {
        free(z_buf);
        free(mask_buf);
        return -1;
    }

    /* XTC consumes 1 SplitMix64 draw BEFORE the final categorical draw */
    if (tripi_sampler_apply_xtc_probs(ids, probs, &n_sup, &adv->xtc, rp_rng, NULL, NULL) != 0) {
        free(ids);
        free(probs);
        free(z_buf);
        free(mask_buf);
        return -1;
    }

    if (temp <= 1e-6f) {
        /* Greedy after unit-temperature XTC: rank 0 survivor, 0 extra draws */
        out_res->token_id  = ids[0];
        out_res->draw_prob = 1.0f;
    } else {
        int32_t tok = 0;
        float dp = 1.0f;
        (void)ext_draw_from_probs(ids, probs, n_sup, rp_rng, &tok, &dp);
        out_res->token_id  = tok;
        out_res->draw_prob = dp;
    }

    if (want_lp) {
        ext_compute_full_logprobs(z_buf, mask_buf, vocab, out_res->token_id, top_lp, out_res);
    }

    free(ids);
    free(probs);
    free(z_buf);
    free(mask_buf);
    return 0;
}

int tripi_sampler_sample_dry(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiDryParams *dry,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
) {
    TriPiAdvancedSamplerParams adv;
    tripi_advanced_sampler_params_default(&adv);
    if (dry) adv.dry = *dry;
    return tripi_engine_sample_advanced(logits, vocab, p, opts, &adv, NULL,
                                        win_opt, recent_ids, n_recent,
                                        rng_state, allow_fn, allow_user, out_res);
}

int tripi_sampler_sample_xtc(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiXtcParams *xtc,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
) {
    TriPiAdvancedSamplerParams adv;
    tripi_advanced_sampler_params_default(&adv);
    if (xtc) adv.xtc = *xtc;
    return tripi_engine_sample_advanced(logits, vocab, p, opts, &adv, NULL,
                                        win_opt, recent_ids, n_recent,
                                        rng_state, allow_fn, allow_user, out_res);
}

int tripi_sampler_sample_mirostat_v2(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiMirostatV2Params *mirostat,
    TriPiMirostatV2State *state,
    const TriPiPenaltyWindow *win_opt,
    const int32_t *recent_ids,
    int n_recent,
    uint64_t *rng_state,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
) {
    TriPiAdvancedSamplerParams adv;
    tripi_advanced_sampler_params_default(&adv);
    if (mirostat) adv.mirostat_v2 = *mirostat;
    return tripi_engine_sample_advanced(logits, vocab, p, opts, &adv, state,
                                        win_opt, recent_ids, n_recent,
                                        rng_state, allow_fn, allow_user, out_res);
}

/* ============================================================================
 * 3. Exact Sparse Bias / Penalty-Aware Fast Top-K
 * ============================================================================ */

typedef struct {
    int32_t token_id;
    float   raw_val;
    uint8_t occupied;
} SparseCandSlot;

typedef struct {
    SparseCandSlot *slots;
    uint32_t        cap;
    uint32_t        mask;
    int32_t         count;
} SparseCandMap;

static int sparse_map_init(SparseCandMap *m, size_t max_entries) {
    memset(m, 0, sizeof(*m));
    uint32_t cap = 32u;
    size_t need = 2u * max_entries + 16u;
    while ((size_t)cap < need) {
        if (cap > (UINT32_MAX >> 1)) return -1;
        cap <<= 1;
    }
    m->slots = (SparseCandSlot *)calloc((size_t)cap, sizeof(SparseCandSlot));
    if (!m->slots) return -1;
    m->cap  = cap;
    m->mask = cap - 1u;
    return 0;
}

static void sparse_map_destroy(SparseCandMap *m) {
    free(m->slots);
    memset(m, 0, sizeof(*m));
}

static inline bool f32_same_raw(float a, float b) {
    if (isnan(a) && isnan(b)) return true;
    return a == b;
}

/* Insert (tid, raw_val).
 * Returns: 1 if newly inserted, 0 if already present with matching raw_val,
 * -1 if already present with conflicting raw_val (or duplicate when reject_dup). */
static int sparse_map_insert(SparseCandMap *m, int32_t tid, float raw_val, bool reject_dup) {
    uint32_t idx = pw_hash_id(tid) & m->mask;
    while (m->slots[idx].occupied) {
        if (m->slots[idx].token_id == tid) {
            if (reject_dup) return -1;
            return f32_same_raw(m->slots[idx].raw_val, raw_val) ? 0 : -1;
        }
        idx = (idx + 1u) & m->mask;
    }
    m->slots[idx].token_id = tid;
    m->slots[idx].raw_val  = raw_val;
    m->slots[idx].occupied = 1u;
    m->count++;
    return 1;
}

static bool sparse_map_contains(const SparseCandMap *m, int32_t tid) {
    uint32_t idx = pw_hash_id(tid) & m->mask;
    while (m->slots[idx].occupied) {
        if (m->slots[idx].token_id == tid) return true;
        idx = (idx + 1u) & m->mask;
    }
    return false;
}

static inline float ext_apply_single_transform(
    float raw_v,
    int32_t hcount,
    float rp,
    bool has_bias,
    float bias_val,
    float pres,
    float freq
) {
    float v = raw_v;
    if (!isnan(v)) {
        if (hcount > 0 && rp > 1.0001f) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
        }
        if (has_bias) {
            v += bias_val;
        }
        if (hcount > 0 && (pres != 0.0f || freq != 0.0f)) {
            v -= pres + freq * (float)hcount;
        }
    }
    return v;
}

TriPiSparseTopkStatus tripi_sampler_sparse_topk_exact(
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    const TriPiSparseTopkInput *in,
    uint64_t *rng_state,
    TriPiSampleResult *out_res,
    TriPiSparseTopkDiag *diag_opt
) {
    if (diag_opt) memset(diag_opt, 0, sizeof(*diag_opt));
    if (!in || !out_res || vocab <= 0) return TRIPI_SPARSE_TOPK_ERR_INVALID;
    if (!in->raw_top_ids || !in->raw_top_vals || in->n_raw_top <= 0 || in->n_raw_top > vocab) {
        return TRIPI_SPARSE_TOPK_ERR_INVALID;
    }
    if (in->n_affected < 0 || (in->n_affected > 0 && (!in->affected_ids || !in->affected_vals))) {
        return TRIPI_SPARSE_TOPK_ERR_INVALID;
    }
    if (in->penalty_win) {
        if (!in->penalty_win->initialized) return TRIPI_SPARSE_TOPK_ERR_INVALID;
        if (opts && opts->penalty_window > 0 && opts->penalty_window != in->penalty_win->window_size) {
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
    }
    if (!in->penalty_win && (in->n_recent < 0 || (in->n_recent > 0 && !in->recent_ids))) {
        return TRIPI_SPARSE_TOPK_ERR_INVALID;
    }

    TriPiLogitBias bias_sorted[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS];
    size_t n_bias = 0u;
    if (ext_validate_and_canon_opts(vocab, p, opts, bias_sorted, &n_bias) != 0) {
        return TRIPI_SPARSE_TOPK_ERR_INVALID;
    }

    const float temp      = (p && p->temperature > 1e-6f) ? p->temperature : 0.0f;
    const float rp        = (p && p->repeat_penalty > 1.0001f) ? p->repeat_penalty : 1.0f;
    int32_t     top_k     = (p && p->top_k > 0) ? p->top_k : 0;
    if (top_k >= vocab) top_k = 0;
    const float pres      = (opts && opts->presence_penalty != 0.0f) ? opts->presence_penalty : 0.0f;
    const float freq      = (opts && opts->frequency_penalty != 0.0f) ? opts->frequency_penalty : 0.0f;
    const bool  need_pen  = (rp > 1.0001f || pres != 0.0f || freq != 0.0f);
    const int   eff_win   = in->penalty_win ? in->penalty_win->window_size
                          : ((opts && opts->penalty_window > 0) ? opts->penalty_window : 64);

    /* Build temporary O(1) window only when penalties active and caller passed recent_ids */
    TriPiPenaltyWindow tmp_win;
    bool use_tmp_win = false;
    const TriPiPenaltyWindow *win = in->penalty_win;
    if (need_pen && !win && in->recent_ids && in->n_recent > 0) {
        int look = (in->n_recent > eff_win) ? eff_win : in->n_recent;
        if (tripi_penalty_window_init_ex(&tmp_win, eff_win, vocab, 0) != 0) {
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
        use_tmp_win = true;
        (void)tripi_penalty_window_push_batch(&tmp_win, in->recent_ids + (in->n_recent - look), look);
        win = &tmp_win;
    }

    int32_t n_pen_distinct = (need_pen && win) ? tripi_penalty_window_distinct_count(win) : 0;
    const int32_t *pen_ids = (need_pen && win) ? tripi_penalty_window_distinct_ids(win) : NULL;

    size_t max_entries = (size_t)in->n_raw_top + (size_t)in->n_affected +
                         n_bias + (size_t)n_pen_distinct;
    SparseCandMap cmap;
    if (sparse_map_init(&cmap, max_entries) != 0) {
        if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
        return TRIPI_SPARSE_TOPK_ERR_INVALID;
    }

    /* 1. Ingest raw_top[0..M-1], verifying uniqueness & finding worst raw element (v_min, i_min) */
    float   v_min = 0.0f;
    int32_t i_min = 0;
    for (int32_t i = 0; i < in->n_raw_top; i++) {
        int32_t tid = in->raw_top_ids[i];
        float   val = in->raw_top_vals[i];
        if (tid < 0 || tid >= vocab) {
            sparse_map_destroy(&cmap);
            if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
        if (sparse_map_insert(&cmap, tid, val, true) < 0) {
            sparse_map_destroy(&cmap);
            if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
        if (i == 0 || tripi_sampler_cand_worse(val, tid, v_min, i_min)) {
            v_min = val;
            i_min = tid;
        }
    }

    /* 2. Ingest pre-fetched affected tokens (deduplicating against raw_top) */
    for (int32_t i = 0; i < in->n_affected; i++) {
        int32_t tid = in->affected_ids[i];
        float   val = in->affected_vals[i];
        if (tid < 0 || tid >= vocab) {
            sparse_map_destroy(&cmap);
            if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
        if (sparse_map_insert(&cmap, tid, val, false) < 0) {
            sparse_map_destroy(&cmap);
            if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
    }

    /* 3. Lazily fetch missing affected tokens (bias + active penalty window) if raw_logit_fn
     *    is provided, and compute the exact IEEE-754 FP32 monotonic upper bound over every
     *    STILL-unseen affected token (since every stage of ext_apply_single_transform is
     *    monotonically non-decreasing in raw_v, u_max = transform(v_min) is an exact FP32
     *    upper bound immune to cancellation and rounding)! */
    float   best_unseen_val  = v_min;
    int32_t best_unseen_id   = i_min;
    int32_t unseen_pos_count = 0;

    for (size_t i = 0u; i < n_bias; i++) {
        int32_t tid = bias_sorted[i].token_id;
        if (sparse_map_contains(&cmap, tid)) continue;
        float raw_v = 0.0f;
        if (in->raw_logit_fn && in->raw_logit_fn(tid, in->raw_logit_user, &raw_v) == 0) {
            (void)sparse_map_insert(&cmap, tid, raw_v, false);
            continue;
        }
        if (in->allow_fn && !in->allow_fn(tid, in->allow_user)) continue;
        int32_t hc = (need_pen && win) ? tripi_penalty_window_count(win, tid) : 0;
        float u_max = ext_apply_single_transform(v_min, hc, rp, true, bias_sorted[i].bias,
                                                 pres, freq);
        if (tripi_sampler_cand_worse(v_min, i_min, u_max, tid)) {
            unseen_pos_count++;
        }
        if (tripi_sampler_cand_worse(best_unseen_val, best_unseen_id, u_max, tid)) {
            best_unseen_val = u_max;
            best_unseen_id  = tid;
        }
    }

    for (int32_t i = 0; i < n_pen_distinct; i++) {
        int32_t tid = pen_ids[i];
        if (tid < 0 || tid >= vocab) continue;
        if (sparse_map_contains(&cmap, tid)) continue;
        float raw_v = 0.0f;
        if (in->raw_logit_fn && in->raw_logit_fn(tid, in->raw_logit_user, &raw_v) == 0) {
            (void)sparse_map_insert(&cmap, tid, raw_v, false);
            continue;
        }
        float bval = 0.0f;
        bool has_b = ext_bias_lookup(bias_sorted, n_bias, tid, &bval);
        if (has_b) continue; /* already accounted for in the n_bias loop above */
        if (in->allow_fn && !in->allow_fn(tid, in->allow_user)) continue;
        int32_t hc = tripi_penalty_window_count(win, tid);
        float u_max = ext_apply_single_transform(v_min, hc, rp, false, 0.0f, pres, freq);
        if (tripi_sampler_cand_worse(v_min, i_min, u_max, tid)) {
            unseen_pos_count++;
        }
        if (tripi_sampler_cand_worse(best_unseen_val, best_unseen_id, u_max, tid)) {
            best_unseen_val = u_max;
            best_unseen_id  = tid;
        }
    }

    const int32_t req_k = (temp <= 1e-6f) ? 1 : top_k;
    if (diag_opt) {
        diag_opt->candidates_evaluated     = cmap.count;
        diag_opt->required_k               = req_k;
        diag_opt->unseen_positive_affected = unseen_pos_count;
        diag_opt->min_raw_topk_logit       = v_min;
        diag_opt->min_raw_topk_id          = i_min;
        diag_opt->full_vocab_covered       = (cmap.count == vocab);
    }

    /* 4. Special case: full vocabulary already covered in C -> exact evaluation for ANY mode */
    if (cmap.count == vocab) {
        float *full_raw = (float *)malloc((size_t)vocab * sizeof(float));
        if (!full_raw) {
            sparse_map_destroy(&cmap);
            if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
        for (uint32_t s = 0u; s < cmap.cap; s++) {
            if (cmap.slots[s].occupied) {
                full_raw[cmap.slots[s].token_id] = cmap.slots[s].raw_val;
            }
        }
        int rc = win
            ? tripi_engine_sample_ex_window(full_raw, vocab, p, opts, win,
                                            rng_state, in->allow_fn, in->allow_user, out_res)
            : tripi_engine_sample_ex(full_raw, vocab, p, opts, rng_state,
                                     NULL, 0, in->allow_fn, in->allow_user, out_res);
        free(full_raw);
        sparse_map_destroy(&cmap);
        if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
        if (rc != 0) return TRIPI_SPARSE_TOPK_ERR_INVALID;
        if (diag_opt) diag_opt->bound_verified = true;
        return TRIPI_SPARSE_TOPK_OK;
    }

    /* 5. Partial coverage (|C| < vocab): full-vocab logprobs or full-vocab stochastic
     *    normalization (top_k == 0) cannot be proven without scanning all V logits. */
    if ((opts && opts->logprobs) || (temp > 1e-6f && top_k == 0)) {
        sparse_map_destroy(&cmap);
        if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
        return TRIPI_SPARSE_TOPK_FALLBACK_FULL;
    }

    /* 6. Transform all candidates in C using exact canonical E4 Stages 1-4 */
    ExtCandPair *cands = (ExtCandPair *)malloc((size_t)cmap.count * sizeof(ExtCandPair));
    if (!cands) {
        sparse_map_destroy(&cmap);
        if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
        return TRIPI_SPARSE_TOPK_ERR_INVALID;
    }
    int32_t n_allowed_c = 0;
    for (uint32_t s = 0u; s < cmap.cap; s++) {
        if (!cmap.slots[s].occupied) continue;
        int32_t tid = cmap.slots[s].token_id;
        if (in->allow_fn && !in->allow_fn(tid, in->allow_user)) continue;

        int32_t hc = (need_pen && win) ? tripi_penalty_window_count(win, tid) : 0;
        float bval = 0.0f;
        bool has_b = (n_bias > 0u) && ext_bias_lookup(bias_sorted, n_bias, tid, &bval);
        float adj = ext_apply_single_transform(cmap.slots[s].raw_val, hc, rp,
                                               has_b, bval, pres, freq);
        cands[n_allowed_c].id  = tid;
        cands[n_allowed_c].val = adj;
        n_allowed_c++;
    }

    if (diag_opt) diag_opt->allowed_candidates = n_allowed_c;

    /* Need at least req_k allowed candidates; plus when allow_fn != NULL and temp > 1e-6f,
     * need >= req_k + 1 allowed candidates to PROVE n_allowed_full > top_k (E4 Case 1). */
    if (n_allowed_c < req_k || (in->allow_fn != NULL && temp > 1e-6f && n_allowed_c <= req_k)) {
        free(cands);
        sparse_map_destroy(&cmap);
        if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
        return TRIPI_SPARSE_TOPK_FALLBACK_FULL;
    }

    qsort(cands, (size_t)n_allowed_c, sizeof(ExtCandPair), ext_cmp_cand_desc);

    const float   z_k = cands[req_k - 1].val;
    const int32_t c_k = cands[req_k - 1].id;

    /* 7. Exact IEEE-754 FP32 dominance check over EVERY unseen token u in V \ C:
     *    (best_unseen_val, best_unseen_id) is the strict-total-order maximum of
     *    (v_min, i_min) (bounding all unseen unaffected tokens, where u > i_min on ties)
     *    and every unseen affected token's exact FP32 upper bound (u_max, tid) where
     *    tid != c_k. Thus !tripi_sampler_cand_worse(z_k, c_k, best_unseen_val, best_unseen_id)
     *    holds iff (z_k, c_k) provably dominates every unseen token in V \ C. */
    const bool bound_ok = !tripi_sampler_cand_worse(z_k, c_k, best_unseen_val, best_unseen_id);

    if (diag_opt) {
        diag_opt->unseen_upper_bound = best_unseen_val;
        diag_opt->kth_adjusted_logit = z_k;
        diag_opt->kth_adjusted_id    = c_k;
        diag_opt->bound_verified     = bound_ok;
    }

    if (!bound_ok) {
        free(cands);
        sparse_map_destroy(&cmap);
        if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
        return TRIPI_SPARSE_TOPK_FALLBACK_FULL;
    }

    /* 8. Provably exact top-K obtained! Sample identically to tripi_engine_sample_ex(). */
    memset(out_res, 0, sizeof(*out_res));
    if (temp <= 1e-6f) {
        out_res->token_id  = cands[0].id;
        out_res->draw_prob = 1.0f;
        free(cands);
        sparse_map_destroy(&cmap);
        if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
        return TRIPI_SPARSE_TOPK_OK;
    }

    int32_t ids_stack[256];
    float   vals_stack[256];
    int32_t *ids_heap = NULL;
    float   *vals_heap = NULL;
    int32_t *top_ids  = ids_stack;
    float   *top_vals = vals_stack;
    if (req_k > 256) {
        ids_heap  = (int32_t *)malloc((size_t)req_k * sizeof(int32_t));
        vals_heap = (float *)malloc((size_t)req_k * sizeof(float));
        if (!ids_heap || !vals_heap) {
            free(ids_heap);
            free(vals_heap);
            free(cands);
            sparse_map_destroy(&cmap);
            if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
            return TRIPI_SPARSE_TOPK_ERR_INVALID;
        }
        top_ids  = ids_heap;
        top_vals = vals_heap;
    }
    for (int32_t i = 0; i < req_k; i++) {
        top_ids[i]  = cands[i].id;
        top_vals[i] = cands[i].val;
    }

    TriPiGenParams p_clean;
    if (p) p_clean = *p;
    else memset(&p_clean, 0, sizeof(p_clean));
    p_clean.repeat_penalty = 1.0f;
    p_clean.top_k          = 0;

    TriPiReqOptions opts_clean;
    memset(&opts_clean, 0, sizeof(opts_clean));
    if (opts) {
        opts_clean.version   = opts->version;
        opts_clean.min_p     = opts->min_p;
        opts_clean.typical_p = opts->typical_p;
    }

    int rc = tripi_engine_sample_topk_ex(top_ids, top_vals, req_k, vocab,
                                         &p_clean, opts ? &opts_clean : NULL,
                                         rng_state, out_res);

    free(ids_heap);
    free(vals_heap);
    free(cands);
    sparse_map_destroy(&cmap);
    if (use_tmp_win) tripi_penalty_window_destroy(&tmp_win);
    return (rc == 0) ? TRIPI_SPARSE_TOPK_OK : TRIPI_SPARSE_TOPK_ERR_INVALID;
}

/* ============================================================================
 * 4. Speculative Verification with Per-Position Penalty & Grammar Snapshots
 * ============================================================================ */

typedef struct {
    const TriPiSpecGrammarHooks *hooks;
    const void                  *state;
} SpecGrammarAllowCtx;

static bool spec_grammar_allow_adapter(int32_t token_id, void *user) {
    const SpecGrammarAllowCtx *ctx = (const SpecGrammarAllowCtx *)user;
    return ctx->hooks->allow(ctx->state, token_id, ctx->hooks->user);
}

static double spec_lookup_q_sorted(const ExtQEntry *q_sorted, int n_q,
                                   int32_t tid, int32_t draft_tok, bool has_explicit_q) {
    if (!has_explicit_q) {
        return (tid == draft_tok) ? 1.0 : 0.0;
    }
    int lo = 0, hi = n_q;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        int32_t mid_id = q_sorted[mid].id;
        if (mid_id == tid) return (double)q_sorted[mid].prob;
        if (mid_id < tid) lo = mid + 1;
        else hi = mid;
    }
    return 0.0;
}

static int spec_prepare_q_row(
    const int32_t *q_ids_row,
    const float *q_probs_row,
    int32_t q_width,
    int32_t vocab,
    ExtQEntry *out_sorted,
    int *out_n
) {
    int n = 0;
    for (int32_t i = 0; i < q_width; i++) {
        int32_t id = q_ids_row[i];
        float   pr = q_probs_row[i];
        if (!isfinite(pr) || pr < 0.0f) return -1;
        if (id < 0) {
            if (pr != 0.0f) return -1;
            continue;
        }
        if (id >= vocab) return -1;
        out_sorted[n].id   = id;
        out_sorted[n].prob = pr;
        n++;
    }
    if (n > 1) {
        qsort(out_sorted, (size_t)n, sizeof(ExtQEntry), ext_cmp_qentry_asc);
        for (int i = 1; i < n; i++) {
            if (out_sorted[i].id == out_sorted[i - 1].id) return -1;
        }
    }
    *out_n = n;
    return 0;
}

int tripi_spec_verify_ex(
    const TriPiSpecVerifyInput *in,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    TriPiPenaltyWindow *io_penalty_win,
    const TriPiSpecGrammarHooks *grammar_hooks,
    void **io_grammar_state,
    uint64_t *rng_state,
    TriPiSampleResult *out_committed,
    int32_t out_committed_cap,
    TriPiSpecVerifySummary *out_summary
) {
    if (!in || !in->target_logits || !out_committed || !out_summary) return -1;
    if (in->vocab <= 0 || in->n_drafted < 0 || in->n_drafted > TRIPI_SPEC_VERIFY_MAX_K) return -1;
    if (in->n_drafted > 0 && !in->draft_tokens) return -1;
    if (out_committed_cap < in->n_drafted + 1) return -1;
    const int32_t stride = (in->row_stride == 0) ? in->vocab : in->row_stride;
    if (stride < in->vocab) return -1;

    if (in->mode != TRIPI_SPEC_VERIFY_SEEDED_EXACT && in->mode != TRIPI_SPEC_VERIFY_REJECTION) {
        return -1;
    }

    const bool has_q = (in->draft_q_ids != NULL || in->draft_q_probs != NULL);
    if (has_q) {
        if (!in->draft_q_ids || !in->draft_q_probs || in->draft_q_width <= 0) return -1;
    }

    if (grammar_hooks) {
        if (!grammar_hooks->clone || !grammar_hooks->allow ||
            !grammar_hooks->advance || !grammar_hooks->destroy ||
            !io_grammar_state || !*io_grammar_state) {
            return -1;
        }
    }

    if (io_penalty_win) {
        if (!io_penalty_win->initialized) return -1;
        if (opts && opts->penalty_window > 0 && opts->penalty_window != io_penalty_win->window_size) {
            return -1;
        }
        /* Must have enough rollback headroom to roll back K + 1 tentative pushes on error! */
        if (io_penalty_win->rollback_cap < in->n_drafted + 1) return -1;
    } else if (in->n_recent < 0 || (in->n_recent > 0 && !in->recent_ids)) {
        return -1;
    }

    TriPiLogitBias bias_sorted[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS];
    size_t n_bias = 0u;
    if (ext_validate_and_canon_opts(in->vocab, p, opts, bias_sorted, &n_bias) != 0) {
        return -1;
    }

    /* Validate all explicit draft_q rows upfront before touching RNG or state */
    ExtQEntry *q_row_buf = NULL;
    if (has_q && in->n_drafted > 0) {
        q_row_buf = (ExtQEntry *)malloc((size_t)in->draft_q_width * sizeof(ExtQEntry));
        if (!q_row_buf) return -1;
        for (int32_t j = 0; j < in->n_drafted; j++) {
            int n_q_chk = 0;
            const int32_t *qids = in->draft_q_ids + (size_t)j * (size_t)in->draft_q_width;
            const float   *qprb = in->draft_q_probs + (size_t)j * (size_t)in->draft_q_width;
            if (spec_prepare_q_row(qids, qprb, in->draft_q_width, in->vocab,
                                   q_row_buf, &n_q_chk) != 0) {
                free(q_row_buf);
                return -1;
            }
        }
    }

    /* Prepare penalty window (either caller's with O(1) snapshot, or local temp window) */
    TriPiPenaltyWindow local_win;
    bool use_local_win = false;
    TriPiPenaltyWindow *win = io_penalty_win;
    if (!win) {
        int32_t eff_w = (opts && opts->penalty_window > 0) ? opts->penalty_window
                                                           : TRIPI_PENALTY_WINDOW_DEFAULT;
        if (tripi_penalty_window_init_ex(&local_win, eff_w, in->vocab, in->n_drafted + 1) != 0) {
            free(q_row_buf);
            return -1;
        }
        use_local_win = true;
        if (in->recent_ids && in->n_recent > 0) {
            int32_t look = (in->n_recent > eff_w) ? eff_w : in->n_recent;
            (void)tripi_penalty_window_push_batch(&local_win,
                                                  in->recent_ids + (in->n_recent - look), look);
        }
        win = &local_win;
    }

    const TriPiPenaltySnapshot win_snap = tripi_penalty_window_snapshot(win);
    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;
    const uint64_t saved_rng = *rp_rng;

    /* Clone tentative grammar state */
    void *tent_g = NULL;
    if (grammar_hooks) {
        tent_g = grammar_hooks->clone(*io_grammar_state, grammar_hooks->user);
        if (!tent_g) {
            free(q_row_buf);
            if (use_local_win) tripi_penalty_window_destroy(&local_win);
            return -1;
        }
    }

    const int   V         = in->vocab;
    const float temp      = (p && p->temperature > 1e-6f) ? p->temperature : 0.0f;
    const float rp        = (p && p->repeat_penalty > 1.0001f) ? p->repeat_penalty : 1.0f;
    int32_t     top_k     = (p && p->top_k > 0) ? p->top_k : 0;
    if (top_k >= V) top_k = 0;
    const float top_p     = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
    const float min_p     = (opts && opts->min_p > 0.0f) ? opts->min_p : 0.0f;
    const float typical_p = (opts && opts->typical_p > 0.0f && opts->typical_p < 1.0f) ? opts->typical_p : 1.0f;
    const float pres      = (opts && opts->presence_penalty != 0.0f) ? opts->presence_penalty : 0.0f;
    const float freq      = (opts && opts->frequency_penalty != 0.0f) ? opts->frequency_penalty : 0.0f;
    const bool  want_lp   = (opts && opts->logprobs);
    const int   top_lp    = want_lp ? opts->top_logprobs : 0;

    float   *z_buf    = NULL;
    uint8_t *mask_buf = NULL;
    const bool use_rejection = (in->mode == TRIPI_SPEC_VERIFY_REJECTION && temp > 1e-6f);
    if (use_rejection) {
        z_buf = (float *)malloc((size_t)V * sizeof(float));
        if (grammar_hooks) mask_buf = (uint8_t *)malloc((size_t)V);
        if (!z_buf || (grammar_hooks && !mask_buf)) {
            free(z_buf);
            free(mask_buf);
            free(q_row_buf);
            if (tent_g) grammar_hooks->destroy(tent_g, grammar_hooks->user);
            if (use_local_win) tripi_penalty_window_destroy(&local_win);
            return -1;
        }
    }

    int32_t n_accepted   = 0;
    bool    rejected     = false;
    int32_t rejected_pos = -1;
    int32_t final_tok    = 0;
    bool    failed       = false;

    for (int32_t j = 0; j < in->n_drafted; j++) {
        const float *row = in->target_logits + (size_t)j * (size_t)stride;
        const int32_t dtok = in->draft_tokens[j];
        SpecGrammarAllowCtx gctx = { grammar_hooks, tent_g };
        TriPiSamplerAllowFn afn  = grammar_hooks ? spec_grammar_allow_adapter : NULL;
        void               *ausr = grammar_hooks ? (void *)&gctx : NULL;

        if (!use_rejection) {
            /* Greedy (temp == 0) OR Exact Seed-Coupled Stochastic Verification:
             * calls exact E4 sampler backed by O(1) tentative TriPiPenaltyWindow + tent_g. */
            TriPiSampleResult row_res;
            if (tripi_engine_sample_ex_window(row, V, p, opts, win, rp_rng,
                                              afn, ausr, &row_res) != 0) {
                failed = true;
                break;
            }
            out_committed[j] = row_res;
            if (dtok == row_res.token_id) {
                /* Accept position j: advance tentative penalty window & grammar state */
                (void)tripi_penalty_window_push(win, dtok);
                if (grammar_hooks && grammar_hooks->advance(tent_g, dtok, grammar_hooks->user) != 0) {
                    failed = true;
                    break;
                }
                n_accepted++;
            } else {
                /* Reject at position j: emit exact correction token row_res.token_id */
                rejected     = true;
                rejected_pos = j;
                final_tok    = row_res.token_id;
                break;
            }
        } else {
            /* Exact Lossless Rejection Sampling with Residual Distribution norm(max(0, P - Q)) */
            int n_allowed = ext_apply_prerank_row(
                row, V, rp, bias_sorted, n_bias, pres, freq, win->window_size,
                win, NULL, 0, afn, ausr, z_buf, mask_buf);
            if (n_allowed <= 0) {
                failed = true;
                break;
            }

            int32_t *sup_ids   = NULL;
            double  *sup_probs = NULL;
            int      n_sup     = 0;
            if (ext_build_target_dist(z_buf, mask_buf, V, n_allowed,
                                      temp, top_k, min_p, typical_p, top_p, false,
                                      &sup_ids, &sup_probs, &n_sup) != 0) {
                failed = true;
                break;
            }

            int n_q = 0;
            if (has_q) {
                const int32_t *qids = in->draft_q_ids + (size_t)j * (size_t)in->draft_q_width;
                const float   *qprb = in->draft_q_probs + (size_t)j * (size_t)in->draft_q_width;
                (void)spec_prepare_q_row(qids, qprb, in->draft_q_width, V, q_row_buf, &n_q);
            }

            double px = 0.0;
            if (dtok >= 0 && dtok < V) {
                for (int k = 0; k < n_sup; k++) {
                    if (sup_ids[k] == dtok) {
                        px = sup_probs[k];
                        break;
                    }
                }
            }
            double qx = spec_lookup_q_sorted(q_row_buf, n_q, dtok, dtok, has_q);
            double u  = ext_uniform01(rp_rng);

            if (px > 0.0 && (qx <= 0.0 || px >= qx || u * qx < px)) {
                /* Accept dtok! */
                TriPiSampleResult acc_res;
                memset(&acc_res, 0, sizeof(acc_res));
                acc_res.token_id  = dtok;
                acc_res.draw_prob = (float)px;
                if (want_lp) {
                    ext_compute_full_logprobs(z_buf, mask_buf, V, dtok, top_lp, &acc_res);
                }
                out_committed[j] = acc_res;

                (void)tripi_penalty_window_push(win, dtok);
                if (grammar_hooks && grammar_hooks->advance(tent_g, dtok, grammar_hooks->user) != 0) {
                    free(sup_ids);
                    free(sup_probs);
                    failed = true;
                    break;
                }
                n_accepted++;
                free(sup_ids);
                free(sup_probs);
            } else {
                /* Reject at position j: sample correction token from exact residual norm(max(0, P - Q)) */
                double *r_probs = (double *)malloc((size_t)n_sup * sizeof(double));
                if (!r_probs) {
                    free(sup_ids);
                    free(sup_probs);
                    failed = true;
                    break;
                }
                double r_sum = 0.0;
                int last_pos = -1;
                for (int k = 0; k < n_sup; k++) {
                    double qk = spec_lookup_q_sorted(q_row_buf, n_q, sup_ids[k], dtok, has_q);
                    double rv = sup_probs[k] - qk;
                    if (rv < 0.0) rv = 0.0;
                    r_probs[k] = rv;
                    if (rv > 0.0) {
                        r_sum   += rv;
                        last_pos = k;
                    }
                }

                double u2 = ext_uniform01(rp_rng);
                int chosen = 0;
                float dp   = 1.0f;
                if (r_sum > 1e-15 && last_pos >= 0) {
                    double target = u2 * r_sum;
                    double run = 0.0;
                    chosen = last_pos;
                    for (int k = 0; k < n_sup; k++) {
                        if (r_probs[k] <= 0.0) continue;
                        run += r_probs[k];
                        if (run >= target) {
                            chosen = k;
                            break;
                        }
                    }
                    dp = (float)(r_probs[chosen] / r_sum);
                } else {
                    /* Numerical degenerate fallback when P <= Q everywhere up to rounding */
                    double run = 0.0;
                    chosen = n_sup - 1;
                    for (int k = 0; k < n_sup; k++) {
                        run += sup_probs[k];
                        if (run >= u2) {
                            chosen = k;
                            break;
                        }
                    }
                    dp = (float)sup_probs[chosen];
                }

                int32_t corr_tok = sup_ids[chosen];
                TriPiSampleResult corr_res;
                memset(&corr_res, 0, sizeof(corr_res));
                corr_res.token_id  = corr_tok;
                corr_res.draw_prob = dp;
                if (want_lp) {
                    ext_compute_full_logprobs(z_buf, mask_buf, V, corr_tok, top_lp, &corr_res);
                }
                out_committed[j] = corr_res;

                rejected     = true;
                rejected_pos = j;
                final_tok    = corr_tok;

                free(r_probs);
                free(sup_ids);
                free(sup_probs);
                break;
            }
        }
    }

    /* If all K drafted tokens were accepted, sample exact bonus token from row K */
    if (!failed && !rejected) {
        const float *bonus_row = in->target_logits + (size_t)in->n_drafted * (size_t)stride;
        SpecGrammarAllowCtx gctx = { grammar_hooks, tent_g };
        TriPiSamplerAllowFn afn  = grammar_hooks ? spec_grammar_allow_adapter : NULL;
        void               *ausr = grammar_hooks ? (void *)&gctx : NULL;

        TriPiSampleResult bonus_res;
        if (tripi_engine_sample_ex_window(bonus_row, V, p, opts, win, rp_rng,
                                          afn, ausr, &bonus_res) != 0) {
            failed = true;
        } else {
            out_committed[n_accepted] = bonus_res;
            final_tok = bonus_res.token_id;
        }
    }

    /* Optionally commit the emitted correction / bonus token into penalty window & grammar */
    if (!failed && in->commit_final_token) {
        (void)tripi_penalty_window_push(win, final_tok);
        if (grammar_hooks && grammar_hooks->advance(tent_g, final_tok, grammar_hooks->user) != 0) {
            failed = true;
        }
    }

    free(z_buf);
    free(mask_buf);
    free(q_row_buf);

    if (failed) {
        /* Atomic rollback: leave caller's penalty_win, grammar state, and rng_state untouched! */
        (void)tripi_penalty_window_rollback(win, win_snap);
        if (tent_g) grammar_hooks->destroy(tent_g, grammar_hooks->user);
        *rp_rng = saved_rng;
        if (use_local_win) tripi_penalty_window_destroy(&local_win);
        return -1;
    }

    /* Atomic commit of tentative grammar state */
    if (grammar_hooks) {
        grammar_hooks->destroy(*io_grammar_state, grammar_hooks->user);
        *io_grammar_state = tent_g;
    }
    if (use_local_win) {
        tripi_penalty_window_destroy(&local_win);
    }

    memset(out_summary, 0, sizeof(*out_summary));
    out_summary->n_drafted        = in->n_drafted;
    out_summary->n_accepted       = n_accepted;
    out_summary->n_committed      = n_accepted + 1;
    out_summary->rejected         = rejected;
    out_summary->rejected_pos     = rejected_pos;
    out_summary->correction_token = final_tok;
    out_summary->committed_final  = in->commit_final_token;
    return 0;
}
