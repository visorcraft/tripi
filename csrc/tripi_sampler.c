/*
 * tripi_sampler.c - Deterministic token sampler (SplitMix64 + Top-K + Top-P + Repeat Penalty).
 */
#include "tripi_engine_c.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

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
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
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
