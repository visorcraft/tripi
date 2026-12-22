/*
 * tripi_sampler.c - Deterministic token sampler (SplitMix64 + Top-K + Top-P + Repeat Penalty)
 *                   plus E4 extended sampler controls (allowed-token mask, adjustable penalty
 *                   window, canonical logit bias, presence/frequency penalties, min_p, typical_p,
 *                   exact large-k/nucleus > 256, and unit-temperature exact logprobs).
 */
#include "tripi_engine_c.h"
#include "tripi_req_opts.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

typedef struct {
    int32_t id;
    float   val;
} CandPair;

static inline int cand_worse(float va, int32_t ia, float vb, int32_t ib) {
    return tripi_sampler_cand_worse(va, ia, vb, ib);
}

static int cmp_cand_desc(const void *pa, const void *pb) {
    const CandPair *a = (const CandPair *)pa;
    const CandPair *b = (const CandPair *)pb;
    if (cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

void tripi_canonicalize_sampler(const TriPiGenParams *in, int vocab, TriPiCanonSampler *out) {
    if (!out) return;
    float temp = (in && in->temperature > 1e-6f) ? in->temperature : 0.0f;
    float rp   = (in && in->repeat_penalty > 1.0001f) ? in->repeat_penalty : 1.0f;
    int32_t tk = (in && in->top_k > 0) ? in->top_k : 0; /* 0 = full vocab (no top-k cutoff) */
    if (vocab > 0 && tk >= vocab) tk = 0;
    float tp   = (in && in->top_p > 0.0f && in->top_p < 1.0f) ? in->top_p : 1.0f;
    out->temperature            = temp;
    out->top_k                  = tk;
    out->top_p                  = tp;
    out->repeat_penalty         = rp;
    out->greedy                 = (temp <= 1e-6f && rp <= 1.0001f);
    out->stoch_verify_supported = (!out->greedy && rp <= 1.0001f && tk >= 0 && tk <= 256);
}

int32_t tripi_engine_sample_topk(
    const int32_t *top_ids,
    const float *top_vals,
    int n_top,
    int vocab,
    const TriPiGenParams *p,
    uint64_t *rng_state
) {
    if (!top_ids || !top_vals || n_top <= 0) return 0;
    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;
    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(p, vocab, &cs);
    if (cs.temperature <= 1e-6f || n_top == 1) {
        /* When temperature > 0 and n_top == 1, preserve exact RNG draw parity with tripi_engine_sample! */
        if (cs.temperature > 1e-6f) (void)splitmix64_next(rp_rng);
        return top_ids[0];
    }
    if (n_top > 256) n_top = 256;
    float inv_t = 1.0f / cs.temperature;
    float max_v = top_vals[0];
    if (!isfinite(max_v)) {
        (void)splitmix64_next(rp_rng);
        return top_ids[0];
    }
    float probs[256];
    double sum = 0.0;
    for (int i = 0; i < n_top; i++) {
        float e = isnan(top_vals[i]) ? 0.0f : expf((top_vals[i] - max_v) * inv_t);
        if (!isfinite(e)) e = 0.0f;
        probs[i] = e;
        sum += (double)e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        (void)splitmix64_next(rp_rng);
        return top_ids[0];
    }
    float inv_s = (float)(1.0 / sum);
    for (int i = 0; i < n_top; i++) probs[i] *= inv_s;

    int cut = n_top;
    if (cs.top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < n_top; i++) {
            acc += (double)probs[i];
            if (acc >= (double)cs.top_p) { cut = i + 1; break; }
        }
    }
    double csum = 0.0;
    for (int i = 0; i < cut; i++) csum += (double)probs[i];
    double u = ((double)(splitmix64_next(rp_rng) >> 11) * (1.0 / 9007199254740992.0)) * csum;
    double acc = 0.0;
    for (int i = 0; i < cut; i++) {
        acc += (double)probs[i];
        if (u <= acc) return top_ids[i];
    }
    return top_ids[cut - 1];
}

static int build_sorted_recent(const int32_t *recent, int n_recent, int vocab, int32_t out_sorted[64]) {
    if (!recent || n_recent <= 0 || vocab <= 0) return 0;
    int look = (n_recent > 64) ? 64 : n_recent;
    int32_t tmp[64];
    for (int i = 0; i < look; i++) tmp[i] = recent[n_recent - look + i];
    for (int i = 1; i < look; i++) {
        int32_t x = tmp[i];
        int j = i - 1;
        while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = x;
    }
    int n_out = 0;
    for (int i = 0; i < look; i++) {
        if (tmp[i] >= 0 && tmp[i] < vocab && (n_out == 0 || tmp[i] != out_sorted[n_out - 1])) {
            out_sorted[n_out++] = tmp[i];
        }
    }
    return n_out;
}

int32_t tripi_engine_sample(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    uint64_t *rng_state,
    const int32_t *recent_ids,
    int n_recent
) {
    if (!logits || vocab <= 0) return 0;
    TriPiCanonSampler cs;
    tripi_canonicalize_sampler(p, vocab, &cs);
    float rp = cs.repeat_penalty;
    int32_t rec_sorted[64];
    int n_rec = (rp > 1.0001f) ? build_sorted_recent(recent_ids, n_recent, vocab, rec_sorted) : 0;

    if (cs.temperature <= 1e-6f) {
        int32_t best = 0;
        int rp_cur = 0;
        float bval = logits[0];
        if (rp_cur < n_rec && rec_sorted[rp_cur] == 0) {
            bval = (bval > 0.0f) ? (bval / rp) : (bval * rp);
            rp_cur++;
        }
        for (int i = 1; i < vocab; i++) {
            float v = logits[i];
            if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
                rp_cur++;
            }
            if (cand_worse(bval, best, v, i)) { bval = v; best = i; }
        }
        return best;
    }

    float inv_t = 1.0f / cs.temperature;
    int keep_k = (cs.top_k > 0 && cs.top_k <= 256) ? cs.top_k : 256;
    if (keep_k > vocab) keep_k = vocab;

    /* Collect top-keep_k candidates under exact strict total order (val desc, id asc, NaN last)
     * with O(1) sorted repeat-penalty cursor applied before ranking! */
    CandPair top[256];
    int n_top = 0;
    float min_top = 0.0f;
    int32_t min_id = 0;
    int min_idx = 0;
    int rp_cur = 0;

    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
            rp_cur++;
        }
        if (n_top < keep_k) {
            top[n_top].id  = i;
            top[n_top].val = v;
            if (n_top == 0 || cand_worse(v, i, min_top, min_id)) {
                min_top = v; min_id = i; min_idx = n_top;
            }
            n_top++;
        } else if (cand_worse(min_top, min_id, v, i)) {
            top[min_idx].id  = i;
            top[min_idx].val = v;
            min_top = top[0].val;
            min_id  = top[0].id;
            min_idx = 0;
            for (int j = 1; j < n_top; j++) {
                if (cand_worse(top[j].val, top[j].id, min_top, min_id)) {
                    min_top = top[j].val; min_id = top[j].id; min_idx = j;
                }
            }
        }
    }

    qsort(top, (size_t)n_top, sizeof(CandPair), cmp_cand_desc);

    /* Case A: Explicit top_k in [1..256] -> exact top-K (+ optional top-P) softmax */
    if (cs.top_k > 0 && cs.top_k <= 256) {
        int32_t tids[256];
        float   tvals[256];
        for (int i = 0; i < n_top; i++) { tids[i] = top[i].id; tvals[i] = top[i].val; }
        return tripi_engine_sample_topk(tids, tvals, n_top, vocab, p, rng_state);
    }

    /* Case B: Full-vocab sampling (top_k == 0 or top_k > 256) matching v2_verify_stochastic_batch! */
    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;
    float full_max = top[0].val;
    if (!isfinite(full_max)) {
        (void)splitmix64_next(rp_rng);
        return top[0].id;
    }
    double full_sum = 0.0;
    rp_cur = 0;
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
            rp_cur++;
        }
        if (!isnan(v)) {
            float e = expf((v - full_max) * inv_t);
            if (isfinite(e)) full_sum += (double)e;
        }
    }
    if (!(full_sum > 0.0) || !isfinite(full_sum)) {
        (void)splitmix64_next(rp_rng);
        return top[0].id;
    }

    double u01 = (double)(splitmix64_next(rp_rng) >> 11) * (1.0 / 9007199254740992.0);
    if (cs.top_p < 1.0f) {
        double inv_full = 1.0 / full_sum;
        double acc = 0.0;
        int cut = -1;
        for (int i = 0; i < n_top; i++) {
            float e = isnan(top[i].val) ? 0.0f : expf((top[i].val - full_max) * inv_t);
            if (!isfinite(e)) e = 0.0f;
            acc += (double)e * inv_full;
            if (acc >= (double)cs.top_p) { cut = i + 1; break; }
        }
        if (cut > 0) {
            double target = u01 * acc, run = 0.0;
            for (int i = 0; i < cut; i++) {
                float e = isnan(top[i].val) ? 0.0f : expf((top[i].val - full_max) * inv_t);
                if (!isfinite(e)) e = 0.0f;
                run += (double)e * inv_full;
                if (run >= target) return top[i].id;
            }
            return top[cut - 1].id;
        }
    }
    double target = u01 * full_sum, run = 0.0;
    int32_t last_valid = top[0].id;
    rp_cur = 0;
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (__builtin_expect(rp_cur < n_rec && i == rec_sorted[rp_cur], 0)) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
            rp_cur++;
        }
        if (!isnan(v)) {
            last_valid = i;
            float e = expf((v - full_max) * inv_t);
            if (isfinite(e) && e > 0.0f) {
                run += (double)e;
                if (run >= target) return i;
            }
        }
    }
    return last_valid;
}

/* ============================================================================
 * E4 Extended Sampler & Exact Unit-Temperature Log-Probability Reporting
 * ============================================================================ */

typedef struct {
    int32_t id;
    int32_t count;
} SamplerHistEntry;

typedef struct {
    int32_t id;
    float   val;
    double  prob;
    double  dev;
} TypicalItem;

static int cmp_i32_asc_sampler(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static int cmp_logit_bias_asc_sampler(const void *pa, const void *pb) {
    const TriPiLogitBias *a = (const TriPiLogitBias *)pa;
    const TriPiLogitBias *b = (const TriPiLogitBias *)pb;
    return (a->token_id < b->token_id) ? -1 : ((a->token_id > b->token_id) ? 1 : 0);
}

static int cmp_typ_dev_asc(const void *pa, const void *pb) {
    const TypicalItem *a = (const TypicalItem *)pa;
    const TypicalItem *b = (const TypicalItem *)pb;
    if (a->dev < b->dev) return -1;
    if (a->dev > b->dev) return 1;
    /* Deterministic tie-break: higher logit/prob first, then lower token_id */
    if (cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static int cmp_typ_cand_desc(const void *pa, const void *pb) {
    const TypicalItem *a = (const TypicalItem *)pa;
    const TypicalItem *b = (const TypicalItem *)pb;
    if (cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

/* Self-contained validation & one-shot canonicalization of sampler options so
 * tripi_sampler.c remains linkable standalone (without tripi_req_opts.c). */
static int sampler_validate_and_canon(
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
        for (size_t i = 0; i < opts->n_logit_biases; i++) {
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
                  cmp_logit_bias_asc_sampler);
            for (size_t i = 1u; i < opts->n_logit_biases; i++) {
                if (bias_sorted[i].token_id == bias_sorted[i - 1u].token_id) {
                    return -1; /* duplicate logit_bias token_id rejected before lookup */
                }
            }
        }
        *out_n_bias = opts->n_logit_biases;
    }
    return 0;
}

static int sampler_build_history(
    const int32_t *recent_ids,
    int n_recent,
    int vocab,
    int window,
    SamplerHistEntry stack_hist[64],
    SamplerHistEntry **out_hist,
    SamplerHistEntry **out_heap,
    int *out_n_hist
) {
    *out_hist   = stack_hist;
    *out_heap   = NULL;
    *out_n_hist = 0;

    if (!recent_ids || n_recent <= 0 || vocab <= 0 || window <= 0) return 0;

    int look = (n_recent > window) ? window : n_recent;
    int32_t stack_ids[64];
    int32_t *ids_tmp  = stack_ids;
    int32_t *ids_heap = NULL;
    if (look > 64) {
        ids_heap = (int32_t *)malloc((size_t)look * sizeof(int32_t));
        if (!ids_heap) return -1;
        ids_tmp = ids_heap;
    }
    memcpy(ids_tmp, recent_ids + (n_recent - look), (size_t)look * sizeof(int32_t));
    if (look <= 64) {
        for (int i = 1; i < look; i++) {
            int32_t x = ids_tmp[i];
            int j = i - 1;
            while (j >= 0 && ids_tmp[j] > x) { ids_tmp[j + 1] = ids_tmp[j]; j--; }
            ids_tmp[j + 1] = x;
        }
    } else {
        qsort(ids_tmp, (size_t)look, sizeof(int32_t), cmp_i32_asc_sampler);
    }

    SamplerHistEntry *hist = stack_hist;
    if (look > 64) {
        *out_heap = (SamplerHistEntry *)malloc((size_t)look * sizeof(SamplerHistEntry));
        if (!*out_heap) {
            free(ids_heap);
            return -1;
        }
        hist = *out_heap;
    }

    int n_hist = 0;
    for (int i = 0; i < look; i++) {
        int32_t tid = ids_tmp[i];
        if (tid < 0 || tid >= vocab) continue;
        if (n_hist > 0 && hist[n_hist - 1].id == tid) {
            hist[n_hist - 1].count++;
        } else {
            hist[n_hist].id    = tid;
            hist[n_hist].count = 1;
            n_hist++;
        }
    }
    free(ids_heap);
    *out_hist   = hist;
    *out_n_hist = n_hist;
    return 0;
}

static inline float clamp_logprob_f32(double lp) {
    if (isnan(lp)) return -INFINITY;
    if (lp > 0.0) lp = 0.0;
    float f = (float)lp;
    return (f == 0.0f) ? 0.0f : f;
}

/* Compute exact unit-temperature log-softmax over full transformed row z[0..vocab-1]
 * AFTER allowed-token masking and logit transforms, BEFORE stochastic truncation. */
static void compute_full_logprobs(
    const float *z,
    const uint8_t *allowed_mask,
    int vocab,
    int32_t chosen_id,
    int top_lp,
    TriPiSampleResult *out_res
) {
    if (top_lp > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) top_lp = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
    if (top_lp < 0) top_lp = 0;

    CandPair top_alt[TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS];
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
                if (n_alt == 0 || cand_worse(v, i, min_alt_val, min_alt_id)) {
                    min_alt_val = v; min_alt_id = i; min_alt_idx = n_alt;
                }
                n_alt++;
            } else if (cand_worse(min_alt_val, min_alt_id, v, i)) {
                top_alt[min_alt_idx].id  = i;
                top_alt[min_alt_idx].val = v;
                min_alt_val = top_alt[0].val;
                min_alt_id  = top_alt[0].id;
                min_alt_idx = 0;
                for (int j = 1; j < n_alt; j++) {
                    if (cand_worse(top_alt[j].val, top_alt[j].id, min_alt_val, min_alt_id)) {
                        min_alt_val = top_alt[j].val;
                        min_alt_id  = top_alt[j].id;
                        min_alt_idx = j;
                    }
                }
            }
        }
    }

    if (n_alt > 1) {
        qsort(top_alt, (size_t)n_alt, sizeof(CandPair), cmp_cand_desc);
    }

    double lse = 0.0;
    float pos_inf_lp = -INFINITY;
    if (n_pos_inf > 0) {
        pos_inf_lp = (n_pos_inf == 1) ? 0.0f : clamp_logprob_f32(-log((double)n_pos_inf));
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

    /* Chosen token logprob */
    float cv = (chosen_id >= 0 && chosen_id < vocab && (!allowed_mask || allowed_mask[chosen_id]))
             ? z[chosen_id] : -INFINITY;
    if (n_pos_inf > 0) {
        out_res->logprob = (isinf(cv) && cv > 0.0f) ? pos_inf_lp : -INFINITY;
    } else if (has_finite && isfinite(cv)) {
        out_res->logprob = clamp_logprob_f32((double)cv - lse);
    } else {
        out_res->logprob = -INFINITY;
    }

    /* Top alternative logprobs */
    out_res->n_top_logprobs = n_alt;
    for (int k = 0; k < n_alt; k++) {
        out_res->top_logprobs[k].token_id = top_alt[k].id;
        float av = top_alt[k].val;
        if (n_pos_inf > 0) {
            out_res->top_logprobs[k].logprob = (isinf(av) && av > 0.0f) ? pos_inf_lp : -INFINITY;
        } else if (has_finite && isfinite(av)) {
            out_res->top_logprobs[k].logprob = clamp_logprob_f32((double)av - lse);
        } else {
            out_res->top_logprobs[k].logprob = -INFINITY;
        }
    }
    out_res->has_logprobs = true;
}

/* Compute exact unit-temperature log-softmax over a pre-ranked candidate list cands[0..n_cands-1]. */
static void compute_cands_logprobs(
    const CandPair *cands,
    int n_cands,
    int32_t chosen_id,
    int top_lp,
    TriPiSampleResult *out_res
) {
    if (top_lp > TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS) top_lp = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
    if (top_lp < 0) top_lp = 0;

    bool has_finite = false;
    float z_max = -INFINITY;
    int n_pos_inf = 0;
    float cv = -INFINITY;
    bool found_chosen = false;

    for (int i = 0; i < n_cands; i++) {
        float v = cands[i].val;
        if (!found_chosen && cands[i].id == chosen_id) {
            cv = v;
            found_chosen = true;
        }
        if (isinf(v) && v > 0.0f) {
            n_pos_inf++;
        } else if (isfinite(v)) {
            if (!has_finite || v > z_max) {
                z_max = v;
                has_finite = true;
            }
        }
    }

    double lse = 0.0;
    float pos_inf_lp = -INFINITY;
    if (n_pos_inf > 0) {
        pos_inf_lp = (n_pos_inf == 1) ? 0.0f : clamp_logprob_f32(-log((double)n_pos_inf));
    } else if (has_finite) {
        double sum_exp = 0.0;
        for (int i = 0; i < n_cands; i++) {
            if (isfinite(cands[i].val)) {
                sum_exp += exp((double)cands[i].val - (double)z_max);
            }
        }
        lse = (double)z_max + log(sum_exp);
    }

    if (n_pos_inf > 0) {
        out_res->logprob = (found_chosen && isinf(cv) && cv > 0.0f) ? pos_inf_lp : -INFINITY;
    } else if (has_finite && found_chosen && isfinite(cv)) {
        out_res->logprob = clamp_logprob_f32((double)cv - lse);
    } else {
        out_res->logprob = -INFINITY;
    }

    int n_alt = (top_lp < n_cands) ? top_lp : n_cands;
    out_res->n_top_logprobs = n_alt;
    for (int k = 0; k < n_alt; k++) {
        out_res->top_logprobs[k].token_id = cands[k].id;
        float av = cands[k].val;
        if (n_pos_inf > 0) {
            out_res->top_logprobs[k].logprob = (isinf(av) && av > 0.0f) ? pos_inf_lp : -INFINITY;
        } else if (has_finite && isfinite(av)) {
            out_res->top_logprobs[k].logprob = clamp_logprob_f32((double)av - lse);
        } else {
            out_res->top_logprobs[k].logprob = -INFINITY;
        }
    }
    out_res->has_logprobs = true;
}

/*
 * Core stochastic sampler over candidates ALREADY sorted descending by cand_worse.
 * Applies: temperature softmax -> min_p -> typical_p -> top_p -> SplitMix64 draw,
 * with float64 renormalization between every active truncation stage.
 * Modifies `cands` in place. Always consumes 1 SplitMix64 draw when temp > 1e-6f.
 */
static int sample_sorted_cands_ex(
    CandPair *cands,
    int n_cands,
    float temp,
    float min_p,
    float typical_p,
    float top_p,
    uint64_t *rp_rng,
    int32_t *out_tok,
    float *out_draw_prob
) {
    if (!cands || n_cands <= 0) return -1;

    if (n_cands == 1 || !isfinite(cands[0].val)) {
        (void)splitmix64_next(rp_rng);
        *out_tok       = cands[0].id;
        *out_draw_prob = 1.0f;
        return 0;
    }

    double p_stack[256];
    double *p_heap = NULL;
    double *probs  = p_stack;
    if (n_cands > 256) {
        p_heap = (double *)malloc((size_t)n_cands * sizeof(double));
        if (!p_heap) return -1;
        probs = p_heap;
    }

    const double max_v = (double)cands[0].val;
    const double inv_t = 1.0 / (double)temp;
    double sum = 0.0;
    for (int i = 0; i < n_cands; i++) {
        double w = isfinite(cands[i].val) ? exp(((double)cands[i].val - max_v) * inv_t) : 0.0;
        if (!isfinite(w)) w = 0.0;
        probs[i] = w;
        sum += w;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        (void)splitmix64_next(rp_rng);
        *out_tok       = cands[0].id;
        *out_draw_prob = 1.0f;
        free(p_heap);
        return 0;
    }
    double inv_s = 1.0 / sum;
    for (int i = 0; i < n_cands; i++) probs[i] *= inv_s;

    /* Stage 1: min_p on temperature-scaled probabilities (always keep rank 0) */
    if (min_p > 0.0f && n_cands > 1) {
        const double thresh = (double)min_p * probs[0];
        int keep = 1;
        while (keep < n_cands && probs[keep] >= thresh) {
            keep++;
        }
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

    /* Stage 2: typical_p using normalized surprisal | -ln(p_i) - H | */
    if (typical_p > 0.0f && typical_p < 1.0f && n_cands > 1) {
        double H = 0.0;
        for (int i = 0; i < n_cands; i++) {
            if (probs[i] > 0.0) {
                H -= probs[i] * log(probs[i]);
            }
        }

        TypicalItem t_stack[256];
        TypicalItem *t_heap = NULL;
        TypicalItem *items  = t_stack;
        if (n_cands > 256) {
            t_heap = (TypicalItem *)malloc((size_t)n_cands * sizeof(TypicalItem));
            if (!t_heap) {
                free(p_heap);
                return -1;
            }
            items = t_heap;
        }

        for (int i = 0; i < n_cands; i++) {
            items[i].id   = cands[i].id;
            items[i].val  = cands[i].val;
            items[i].prob = probs[i];
            items[i].dev  = (probs[i] > 0.0) ? fabs(-log(probs[i]) - H) : (double)INFINITY;
        }
        qsort(items, (size_t)n_cands, sizeof(TypicalItem), cmp_typ_dev_asc);

        double acc = 0.0;
        int cut = n_cands;
        for (int i = 0; i < n_cands; i++) {
            acc += items[i].prob;
            if (acc >= (double)typical_p) {
                cut = i + 1;
                break;
            }
        }

        /* Re-sort surviving candidates into canonical descending (val, -id) order for top_p & draw */
        if (cut > 1) {
            qsort(items, (size_t)cut, sizeof(TypicalItem), cmp_typ_cand_desc);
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
        free(t_heap);
    }

    /* Stage 3: top_p nucleus truncation in canonical descending (val, -id) order */
    if (top_p > 0.0f && top_p < 1.0f && n_cands > 1) {
        double acc = 0.0;
        int cut = n_cands;
        for (int i = 0; i < n_cands; i++) {
            acc += probs[i];
            if (acc >= (double)top_p) {
                cut = i + 1;
                break;
            }
        }
        n_cands = cut;
    }

    double csum = 0.0;
    for (int i = 0; i < n_cands; i++) csum += probs[i];
    double u01 = (double)(splitmix64_next(rp_rng) >> 11) * (1.0 / 9007199254740992.0);
    double target = u01 * csum;
    double run = 0.0;
    int chosen = n_cands - 1;
    for (int i = 0; i < n_cands; i++) {
        run += probs[i];
        if (run >= target) {
            chosen = i;
            break;
        }
    }

    *out_tok       = cands[chosen].id;
    *out_draw_prob = (csum > 0.0 && isfinite(csum)) ? (float)(probs[chosen] / csum) : 1.0f;
    free(p_heap);
    return 0;
}

int tripi_engine_sample_topk_ex(
    const int32_t *top_ids,
    const float *top_vals,
    int n_top,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    uint64_t *rng_state,
    TriPiSampleResult *out_res
) {
    if (!top_ids || !top_vals || n_top <= 0 || vocab <= 0 || !out_res) return -1;
    memset(out_res, 0, sizeof(*out_res));

    TriPiLogitBias bias_sorted[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS];
    size_t n_bias = 0u;
    if (sampler_validate_and_canon(vocab, p, opts, bias_sorted, &n_bias) != 0) {
        return -1;
    }
    /* Pre-ranking full-vocab transforms cannot be applied safely to a truncated top-k slice. */
    if (n_top < vocab && opts &&
        (n_bias > 0u || opts->presence_penalty != 0.0f || opts->frequency_penalty != 0.0f ||
         opts->penalty_window > 0)) {
        return -1;
    }

    for (int i = 0; i < n_top; i++) {
        if (top_ids[i] < 0 || top_ids[i] >= vocab) return -1;
    }

    CandPair c_stack[256];
    CandPair *c_heap = NULL;
    CandPair *cands  = c_stack;
    if (n_top > 256) {
        c_heap = (CandPair *)malloc((size_t)n_top * sizeof(CandPair));
        if (!c_heap) return -1;
        cands = c_heap;
    }
    bool sorted_desc = true;
    for (int i = 0; i < n_top; i++) {
        cands[i].id  = top_ids[i];
        cands[i].val = top_vals[i];
        if (i > 0 && cand_worse(cands[i - 1].val, cands[i - 1].id, cands[i].val, cands[i].id)) {
            sorted_desc = false;
        }
    }
    if (!sorted_desc) {
        qsort(cands, (size_t)n_top, sizeof(CandPair), cmp_cand_desc);
    }

    /* Preserve a pristine copy of pre-truncation candidates if logprobs are requested */
    CandPair lp_stack[256];
    CandPair *lp_heap = NULL;
    const CandPair *lp_cands = cands;
    const bool want_lp = (opts && opts->logprobs);
    const int top_lp   = want_lp ? opts->top_logprobs : 0;

    const float temp      = (p && p->temperature > 1e-6f) ? p->temperature : 0.0f;
    const float top_p     = (p && p->top_p > 0.0f && p->top_p < 1.0f) ? p->top_p : 1.0f;
    const float min_p     = (opts && opts->min_p > 0.0f) ? opts->min_p : 0.0f;
    const float typical_p = (opts && opts->typical_p > 0.0f && opts->typical_p < 1.0f) ? opts->typical_p : 1.0f;

    if (want_lp && temp > 1e-6f) {
        CandPair *dst = lp_stack;
        if (n_top > 256) {
            lp_heap = (CandPair *)malloc((size_t)n_top * sizeof(CandPair));
            if (!lp_heap) {
                free(c_heap);
                return -1;
            }
            dst = lp_heap;
        }
        memcpy(dst, cands, (size_t)n_top * sizeof(CandPair));
        lp_cands = dst;
    }

    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;

    int rc = 0;
    if (temp <= 1e-6f) {
        out_res->token_id  = cands[0].id;
        out_res->draw_prob = 1.0f;
    } else {
        int32_t tok = 0;
        float dp = 1.0f;
        rc = sample_sorted_cands_ex(cands, n_top, temp, min_p, typical_p, top_p, rp_rng, &tok, &dp);
        if (rc == 0) {
            out_res->token_id  = tok;
            out_res->draw_prob = dp;
        }
    }

    if (rc == 0 && want_lp) {
        compute_cands_logprobs(lp_cands, n_top, out_res->token_id, top_lp, out_res);
    }

    free(lp_heap);
    free(c_heap);
    return rc;
}

int tripi_engine_sample_ex(
    const float *logits,
    int vocab,
    const TriPiGenParams *p,
    const TriPiReqOptions *opts,
    uint64_t *rng_state,
    const int32_t *recent_ids,
    int n_recent,
    TriPiSamplerAllowFn allow_fn,
    void *allow_user,
    TriPiSampleResult *out_res
) {
    if (!logits || vocab <= 0 || !out_res) return -1;
    if (n_recent < 0 || (n_recent > 0 && !recent_ids)) return -1;
    memset(out_res, 0, sizeof(*out_res));

    TriPiLogitBias bias_sorted[TRIPI_REQ_OPTS_MAX_LOGIT_BIAS];
    size_t n_bias = 0u;
    if (sampler_validate_and_canon(vocab, p, opts, bias_sorted, &n_bias) != 0) {
        return -1;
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
    const int   win       = (opts && opts->penalty_window > 0) ? opts->penalty_window : 64;
    const bool  want_lp   = (opts && opts->logprobs);
    const int   top_lp    = want_lp ? opts->top_logprobs : 0;

    /* Build sorted (token_id, count) history over the active penalty window */
    SamplerHistEntry stack_hist[64];
    SamplerHistEntry *hist      = stack_hist;
    SamplerHistEntry *hist_heap = NULL;
    int n_hist = 0;
    const bool need_hist = (rp > 1.0001f || pres != 0.0f || freq != 0.0f) && n_recent > 0;
    if (need_hist) {
        if (sampler_build_history(recent_ids, n_recent, vocab, win,
                                  stack_hist, &hist, &hist_heap, &n_hist) != 0) {
            return -1;
        }
    }

    /* Apply pre-ranking transforms in canonical order ONCE per token:
     *   1. allowed-token mask (hook point for E5)
     *   2. repeat penalty over active penalty window
     *   3. canonical sorted logit bias
     *   4. presence & frequency penalties over active penalty window */
    float z_stack[512];
    uint8_t allow_stack[512];
    float *z_heap         = NULL;
    uint8_t *allow_heap   = NULL;
    const float *z        = logits;
    uint8_t *allowed_mask = NULL;
    int n_allowed         = vocab;

    const bool need_transform = (allow_fn != NULL || n_bias > 0u ||
                                 (n_hist > 0 && (rp > 1.0001f || pres != 0.0f || freq != 0.0f)));
    if (need_transform) {
        float *z_mut = z_stack;
        if (vocab > 512) {
            z_heap = (float *)malloc((size_t)vocab * sizeof(float));
            if (!z_heap) {
                free(hist_heap);
                return -1;
            }
            z_mut = z_heap;
        }
        if (allow_fn) {
            allowed_mask = allow_stack;
            if (vocab > 512) {
                allow_heap = (uint8_t *)malloc((size_t)vocab);
                if (!allow_heap) {
                    free(z_heap);
                    free(hist_heap);
                    return -1;
                }
                allowed_mask = allow_heap;
            }
        }

        n_allowed = 0;
        int hcur = 0;
        size_t bcur = 0u;
        for (int i = 0; i < vocab; i++) {
            int32_t hcount = 0;
            if (hcur < n_hist && hist[hcur].id == i) {
                hcount = hist[hcur].count;
                hcur++;
            }
            bool has_b = false;
            float bval = 0.0f;
            if (bcur < n_bias && bias_sorted[bcur].token_id == i) {
                has_b = true;
                bval  = bias_sorted[bcur].bias;
                bcur++;
            }

            if (allow_fn && !allow_fn((int32_t)i, allow_user)) {
                allowed_mask[i] = 0u;
                z_mut[i] = -INFINITY;
                continue;
            }
            if (allowed_mask) allowed_mask[i] = 1u;
            n_allowed++;

            float v = logits[i];
            if (!isnan(v)) {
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
            z_mut[i] = v;
        }
        z = z_mut;
    }
    free(hist_heap);
    hist_heap = NULL;

    /* Impossible continuation: allowed-token mask excluded every token in vocab */
    if (n_allowed <= 0) {
        free(allow_heap);
        free(z_heap);
        return -1;
    }

    int rc = 0;
    uint64_t fallback_rng = 1ULL;
    uint64_t *rp_rng = rng_state ? rng_state : &fallback_rng;

    /* Greedy path (temperature <= 1e-6f): zero RNG draws, exact argmax + optional logprobs */
    if (temp <= 1e-6f) {
        int32_t best = -1;
        float bval = 0.0f;
        for (int i = 0; i < vocab; i++) {
            if (allowed_mask && !allowed_mask[i]) continue;
            float v = z[i];
            if (best < 0 || cand_worse(bval, best, v, i)) {
                bval = v;
                best = i;
            }
        }
        out_res->token_id  = best;
        out_res->draw_prob = 1.0f;
        if (want_lp) {
            compute_full_logprobs(z, allowed_mask, vocab, best, top_lp, out_res);
        }
        free(allow_heap);
        free(z_heap);
        return 0;
    }

    /* Stochastic path (temperature > 1e-6f) */

    /* Case 1: Explicit top_k in [1 .. n_allowed - 1] (handles BOTH k <= 256 and large k > 256!) */
    if (top_k > 0 && top_k < n_allowed) {
        CandPair top_stack[256];
        CandPair *top_heap = NULL;
        CandPair *top      = top_stack;
        int n_top = 0;

        if (top_k <= 256) {
            float min_top = 0.0f;
            int32_t min_id = 0;
            int min_idx = 0;
            for (int i = 0; i < vocab; i++) {
                if (allowed_mask && !allowed_mask[i]) continue;
                float v = z[i];
                if (n_top < top_k) {
                    top[n_top].id  = i;
                    top[n_top].val = v;
                    if (n_top == 0 || cand_worse(v, i, min_top, min_id)) {
                        min_top = v; min_id = i; min_idx = n_top;
                    }
                    n_top++;
                } else if (cand_worse(min_top, min_id, v, i)) {
                    top[min_idx].id  = i;
                    top[min_idx].val = v;
                    min_top = top[0].val;
                    min_id  = top[0].id;
                    min_idx = 0;
                    for (int j = 1; j < n_top; j++) {
                        if (cand_worse(top[j].val, top[j].id, min_top, min_id)) {
                            min_top = top[j].val; min_id = top[j].id; min_idx = j;
                        }
                    }
                }
            }
            qsort(top, (size_t)n_top, sizeof(CandPair), cmp_cand_desc);
        } else {
            /* Exact large top_k > 256: collect all allowed candidates, sort once, slice exact top_k */
            top_heap = (CandPair *)malloc((size_t)n_allowed * sizeof(CandPair));
            if (!top_heap) {
                free(allow_heap);
                free(z_heap);
                return -1;
            }
            int idx = 0;
            for (int i = 0; i < vocab; i++) {
                if (allowed_mask && !allowed_mask[i]) continue;
                top_heap[idx].id  = i;
                top_heap[idx].val = z[i];
                idx++;
            }
            qsort(top_heap, (size_t)idx, sizeof(CandPair), cmp_cand_desc);
            top   = top_heap;
            n_top = top_k;
        }

        int32_t tok = 0;
        float dp = 1.0f;
        rc = sample_sorted_cands_ex(top, n_top, temp, min_p, typical_p, top_p, rp_rng, &tok, &dp);
        free(top_heap);
        if (rc == 0) {
            out_res->token_id  = tok;
            out_res->draw_prob = dp;
            if (want_lp) {
                compute_full_logprobs(z, allowed_mask, vocab, tok, top_lp, out_res);
            }
        }
        free(allow_heap);
        free(z_heap);
        return rc;
    }

    /* Case 2: Full-vocabulary branch (top_k == 0 or top_k >= n_allowed) */
    int32_t best_id = -1;
    float full_max  = 0.0f;
    for (int i = 0; i < vocab; i++) {
        if (allowed_mask && !allowed_mask[i]) continue;
        float v = z[i];
        if (best_id < 0 || cand_worse(full_max, best_id, v, i)) {
            full_max = v;
            best_id  = i;
        }
    }

    if (n_allowed == 1 || !isfinite(full_max)) {
        (void)splitmix64_next(rp_rng);
        out_res->token_id  = best_id;
        out_res->draw_prob = 1.0f;
        if (want_lp) {
            compute_full_logprobs(z, allowed_mask, vocab, best_id, top_lp, out_res);
        }
        free(allow_heap);
        free(z_heap);
        return 0;
    }

    const double inv_t = 1.0 / (double)temp;
    double full_sum = 0.0;
    for (int i = 0; i < vocab; i++) {
        if (allowed_mask && !allowed_mask[i]) continue;
        float v = z[i];
        if (isfinite(v)) {
            double w = exp(((double)v - (double)full_max) * inv_t);
            if (isfinite(w)) full_sum += w;
        }
    }
    if (!(full_sum > 0.0) || !isfinite(full_sum)) {
        (void)splitmix64_next(rp_rng);
        out_res->token_id  = best_id;
        out_res->draw_prob = 1.0f;
        if (want_lp) {
            compute_full_logprobs(z, allowed_mask, vocab, best_id, top_lp, out_res);
        }
        free(allow_heap);
        free(z_heap);
        return 0;
    }

    const double inv_full     = 1.0 / full_sum;
    const double p_max        = inv_full; /* w(best_id) == exp(0) == 1.0 */
    const double min_p_thresh = (double)min_p * p_max;

    /* Subcase 2a: typical_p active -> collect surviving post-min_p candidates & run exact pipeline */
    if (typical_p < 1.0f) {
        int kept_cnt = 0;
        for (int i = 0; i < vocab; i++) {
            if (allowed_mask && !allowed_mask[i]) continue;
            float v = z[i];
            if (!isfinite(v)) continue;
            if (min_p > 0.0f && i != best_id) {
                double w = exp(((double)v - (double)full_max) * inv_t);
                if (!isfinite(w) || (w * inv_full) < min_p_thresh) continue;
            }
            kept_cnt++;
        }
        if (kept_cnt <= 0) {
            kept_cnt = 1;
        }
        CandPair k_stack[256];
        CandPair *k_heap = NULL;
        CandPair *kcands = k_stack;
        if (kept_cnt > 256) {
            k_heap = (CandPair *)malloc((size_t)kept_cnt * sizeof(CandPair));
            if (!k_heap) {
                free(allow_heap);
                free(z_heap);
                return -1;
            }
            kcands = k_heap;
        }
        int idx = 0;
        for (int i = 0; i < vocab && idx < kept_cnt; i++) {
            if (allowed_mask && !allowed_mask[i]) continue;
            float v = z[i];
            if (!isfinite(v)) continue;
            if (min_p > 0.0f && i != best_id) {
                double w = exp(((double)v - (double)full_max) * inv_t);
                if (!isfinite(w) || (w * inv_full) < min_p_thresh) continue;
            }
            kcands[idx].id  = i;
            kcands[idx].val = v;
            idx++;
        }
        if (idx == 0) {
            kcands[0].id  = best_id;
            kcands[0].val = full_max;
            idx = 1;
        }
        qsort(kcands, (size_t)idx, sizeof(CandPair), cmp_cand_desc);

        /* min_p was already applied against full-vocab p_max; pass min_p=0.0f so we don't double-apply! */
        int32_t tok = 0;
        float dp = 1.0f;
        rc = sample_sorted_cands_ex(kcands, idx, temp, 0.0f, typical_p, top_p, rp_rng, &tok, &dp);
        free(k_heap);
        if (rc == 0) {
            out_res->token_id  = tok;
            out_res->draw_prob = dp;
            if (want_lp) {
                compute_full_logprobs(z, allowed_mask, vocab, tok, top_lp, out_res);
            }
        }
        free(allow_heap);
        free(z_heap);
        return rc;
    }

    /* Subcase 2b: top_p < 1.0f (with optional min_p) -> fast stack probe for nucleus <= 256,
     * exact full sort for nuclei beyond 256 (NO lossy Case B fallback!). */
    if (top_p < 1.0f) {
        CandPair top[256];
        int n_top = 0;
        float min_top = 0.0f;
        int32_t min_id = 0;
        int min_idx = 0;

        double kept_sum = 0.0;
        int kept_cnt = 0;

        for (int i = 0; i < vocab; i++) {
            if (allowed_mask && !allowed_mask[i]) continue;
            float v = z[i];
            if (!isfinite(v)) continue;
            double w = exp(((double)v - (double)full_max) * inv_t);
            if (!isfinite(w)) continue;
            if (min_p > 0.0f && i != best_id && (w * inv_full) < min_p_thresh) continue;

            kept_sum += w;
            kept_cnt++;

            if (n_top < 256) {
                top[n_top].id  = i;
                top[n_top].val = v;
                if (n_top == 0 || cand_worse(v, i, min_top, min_id)) {
                    min_top = v; min_id = i; min_idx = n_top;
                }
                n_top++;
            } else if (cand_worse(min_top, min_id, v, i)) {
                top[min_idx].id  = i;
                top[min_idx].val = v;
                min_top = top[0].val;
                min_id  = top[0].id;
                min_idx = 0;
                for (int j = 1; j < n_top; j++) {
                    if (cand_worse(top[j].val, top[j].id, min_top, min_id)) {
                        min_top = top[j].val; min_id = top[j].id; min_idx = j;
                    }
                }
            }
        }

        if (kept_cnt <= 0 || !(kept_sum > 0.0) || !isfinite(kept_sum)) {
            (void)splitmix64_next(rp_rng);
            out_res->token_id  = best_id;
            out_res->draw_prob = 1.0f;
            if (want_lp) {
                compute_full_logprobs(z, allowed_mask, vocab, best_id, top_lp, out_res);
            }
            free(allow_heap);
            free(z_heap);
            return 0;
        }

        qsort(top, (size_t)n_top, sizeof(CandPair), cmp_cand_desc);
        double inv_kept = 1.0 / kept_sum;
        double acc = 0.0;
        int cut = -1;
        for (int i = 0; i < n_top; i++) {
            double w = exp(((double)top[i].val - (double)full_max) * inv_t);
            if (!isfinite(w)) w = 0.0;
            acc += w * inv_kept;
            if (acc >= (double)top_p) {
                cut = i + 1;
                break;
            }
        }

        if (cut > 0 || kept_cnt <= n_top) {
            /* Exact nucleus fits within top-256 (or all surviving candidates fit within 256) */
            if (cut <= 0) cut = n_top;
            double csum = 0.0;
            double pcut[256];
            for (int i = 0; i < cut; i++) {
                double w = exp(((double)top[i].val - (double)full_max) * inv_t);
                if (!isfinite(w)) w = 0.0;
                pcut[i] = w * inv_kept;
                csum += pcut[i];
            }
            double u01 = (double)(splitmix64_next(rp_rng) >> 11) * (1.0 / 9007199254740992.0);
            double target = u01 * csum;
            double run = 0.0;
            int chosen = cut - 1;
            for (int i = 0; i < cut; i++) {
                run += pcut[i];
                if (run >= target) { chosen = i; break; }
            }
            out_res->token_id  = top[chosen].id;
            out_res->draw_prob = (csum > 0.0) ? (float)(pcut[chosen] / csum) : 1.0f;
        } else {
            /* Exact nucleus beyond 256: collect & sort ALL surviving post-min_p candidates */
            CandPair *all = (CandPair *)malloc((size_t)kept_cnt * sizeof(CandPair));
            if (!all) {
                free(allow_heap);
                free(z_heap);
                return -1;
            }
            int idx = 0;
            for (int i = 0; i < vocab && idx < kept_cnt; i++) {
                if (allowed_mask && !allowed_mask[i]) continue;
                float v = z[i];
                if (!isfinite(v)) continue;
                double w = exp(((double)v - (double)full_max) * inv_t);
                if (!isfinite(w)) continue;
                if (min_p > 0.0f && i != best_id && (w * inv_full) < min_p_thresh) continue;
                all[idx].id  = i;
                all[idx].val = v;
                idx++;
            }
            qsort(all, (size_t)idx, sizeof(CandPair), cmp_cand_desc);

            int32_t tok = 0;
            float dp = 1.0f;
            rc = sample_sorted_cands_ex(all, idx, temp, 0.0f, 1.0f, top_p, rp_rng, &tok, &dp);
            free(all);
            if (rc == 0) {
                out_res->token_id  = tok;
                out_res->draw_prob = dp;
            }
        }

        if (rc == 0 && want_lp) {
            compute_full_logprobs(z, allowed_mask, vocab, out_res->token_id, top_lp, out_res);
        }
        free(allow_heap);
        free(z_heap);
        return rc;
    }

    /* Subcase 2c: Full-vocabulary final scan (top_k == 0, typical_p == 1.0, top_p == 1.0)
     * Enforces min_p strictly inside the final scan! */
    double kept_sum = full_sum;
    if (min_p > 0.0f) {
        kept_sum = 0.0;
        for (int i = 0; i < vocab; i++) {
            if (allowed_mask && !allowed_mask[i]) continue;
            float v = z[i];
            if (!isfinite(v)) continue;
            double w = exp(((double)v - (double)full_max) * inv_t);
            if (!isfinite(w)) continue;
            if (i != best_id && (w * inv_full) < min_p_thresh) continue;
            kept_sum += w;
        }
        if (!(kept_sum > 0.0) || !isfinite(kept_sum)) {
            (void)splitmix64_next(rp_rng);
            out_res->token_id  = best_id;
            out_res->draw_prob = 1.0f;
            if (want_lp) {
                compute_full_logprobs(z, allowed_mask, vocab, best_id, top_lp, out_res);
            }
            free(allow_heap);
            free(z_heap);
            return 0;
        }
    }

    double u01 = (double)(splitmix64_next(rp_rng) >> 11) * (1.0 / 9007199254740992.0);
    double target = u01 * kept_sum;
    double run = 0.0;
    int32_t chosen_id = best_id;
    double  chosen_w  = 1.0;
    for (int i = 0; i < vocab; i++) {
        if (allowed_mask && !allowed_mask[i]) continue;
        float v = z[i];
        if (!isfinite(v)) continue;
        double w = exp(((double)v - (double)full_max) * inv_t);
        if (!isfinite(w) || !(w > 0.0)) continue;
        if (min_p > 0.0f && i != best_id && (w * inv_full) < min_p_thresh) continue;
        chosen_id = i;
        chosen_w  = w;
        run += w;
        if (run >= target) break;
    }

    out_res->token_id  = chosen_id;
    out_res->draw_prob = (kept_sum > 0.0) ? (float)(chosen_w / kept_sum) : 1.0f;
    if (want_lp) {
        compute_full_logprobs(z, allowed_mask, vocab, chosen_id, top_lp, out_res);
    }
    free(allow_heap);
    free(z_heap);
    return 0;
}
