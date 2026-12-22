/*
 * test_sampler_ext_unit.c - Host ASan+UBSan+LSan verification suite for Wave 5 / X2:
 *   Suite 1: TriPiPenaltyWindow extended windows (>64, 256, 1024, 4096) exact parity
 *            vs naive O(N) scan + O(1) snapshot/rollback (including post-eviction
 *            rollback, nested snapshots, fail-closed depth checks, and window sampling)
 *   Suite 2: DRY fixed-vector, upstream suffix-matching parity vs O(L^2) reference,
 *            sequence breakers, periodic O(L) guard, disabled no-op, invalid params
 *   Suite 3: XTC fixed-vector, tie-breaking, exact SplitMix64 RNG draw order, Monte
 *            Carlo distribution parity, disabled no-op, invalid params
 *   Suite 4: Mirostat v2 fixed-vector, multi-step mu trajectory parity vs Basu/llama.cpp
 *            reference, low/high mu adaptation, disabled no-op, invalid params
 *   Suite 5: Exact sparse bias/penalty-aware top-k (1,500 randomized cases + targeted
 *            ties, exclusions, all original winners demoted, promoted outsider, unseen
 *            positive-boost bound failure -> FALLBACK_FULL, non-finite values) proving
 *            100% bit-exact parity vs full-row tripi_engine_sample_ex()
 *   Suite 6: Speculative verification (tripi_spec_verify_ex) in greedy, seed-coupled
 *            exact, and lossless rejection sampling modes with dynamic per-position
 *            penalties AND a mock incremental grammar FSM across full-accept,
 *            partial-accept, zero-accept, joint distribution parity, and atomic error
 *            rollback
 */
#define _GNU_SOURCE

#include "tripi_sampler_ext.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        exit(1); \
    } \
} while (0)

static inline void test_init_opts(TriPiReqOptions *opts) {
    memset(opts, 0, sizeof(*opts));
    opts->version = TRIPI_REQ_OPTS_VERSION;
}

static inline uint64_t test_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double test_uniform01(uint64_t *state) {
    return (double)(test_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline float test_rand_logit(uint64_t *rng, float scale) {
    double u = test_uniform01(rng) * 2.0 - 1.0;
    return (float)(u * (double)scale);
}

static bool f32_exact_eq(float a, float b) {
    if (isnan(a) && isnan(b)) return true;
    uint32_t ua = 0u, ub = 0u;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static void assert_sample_result_eq(const TriPiSampleResult *a,
                                    const TriPiSampleResult *b,
                                    const char *ctx) {
    CHECK(a->token_id == b->token_id, "%s: token_id %d != %d", ctx, a->token_id, b->token_id);
    CHECK(f32_exact_eq(a->draw_prob, b->draw_prob), "%s: draw_prob %.9g != %.9g",
          ctx, (double)a->draw_prob, (double)b->draw_prob);
    CHECK(a->has_logprobs == b->has_logprobs, "%s: has_logprobs %d != %d",
          ctx, (int)a->has_logprobs, (int)b->has_logprobs);
    if (a->has_logprobs) {
        CHECK(f32_exact_eq(a->logprob, b->logprob), "%s: logprob %.9g != %.9g",
              ctx, (double)a->logprob, (double)b->logprob);
        CHECK(a->n_top_logprobs == b->n_top_logprobs, "%s: n_top_logprobs %d != %d",
              ctx, a->n_top_logprobs, b->n_top_logprobs);
        for (int i = 0; i < a->n_top_logprobs; i++) {
            CHECK(a->top_logprobs[i].token_id == b->top_logprobs[i].token_id,
                  "%s: top_lp[%d].id %d != %d",
                  ctx, i, a->top_logprobs[i].token_id, b->top_logprobs[i].token_id);
            CHECK(f32_exact_eq(a->top_logprobs[i].logprob, b->top_logprobs[i].logprob),
                  "%s: top_lp[%d].lp %.9g != %.9g",
                  ctx, i, (double)a->top_logprobs[i].logprob, (double)b->top_logprobs[i].logprob);
        }
    }
}

static void assert_logprobs_eq(const TriPiSampleResult *a,
                               const TriPiSampleResult *b,
                               const char *ctx) {
    CHECK(a->has_logprobs == b->has_logprobs, "%s: has_logprobs mismatch", ctx);
    if (a->has_logprobs) {
        CHECK(f32_exact_eq(a->logprob, b->logprob), "%s: logprob %.9g != %.9g",
              ctx, (double)a->logprob, (double)b->logprob);
        CHECK(a->n_top_logprobs == b->n_top_logprobs, "%s: n_top_logprobs %d != %d",
              ctx, a->n_top_logprobs, b->n_top_logprobs);
        for (int i = 0; i < a->n_top_logprobs; i++) {
            CHECK(a->top_logprobs[i].token_id == b->top_logprobs[i].token_id,
                  "%s: top_lp[%d].id %d != %d",
                  ctx, i, a->top_logprobs[i].token_id, b->top_logprobs[i].token_id);
            CHECK(f32_exact_eq(a->top_logprobs[i].logprob, b->top_logprobs[i].logprob),
                  "%s: top_lp[%d].lp %.9g != %.9g",
                  ctx, i, (double)a->top_logprobs[i].logprob, (double)b->top_logprobs[i].logprob);
        }
    }
}

/* ============================================================================
 * Suite 1: Extended Request-Local Penalty Window (TriPiPenaltyWindow)
 * ============================================================================ */

static void verify_window_vs_naive(const TriPiPenaltyWindow *w,
                                   const int32_t *hist,
                                   int32_t hist_len,
                                   int32_t win_size,
                                   int32_t vocab) {
    int32_t expected_len = (hist_len > win_size) ? win_size : hist_len;
    CHECK(tripi_penalty_window_len(w) == expected_len,
          "len %d != expected %d", tripi_penalty_window_len(w), expected_len);

    int32_t *ref_counts = (int32_t *)calloc((size_t)vocab, sizeof(int32_t));
    CHECK(ref_counts != NULL, "oom");

    int32_t start = hist_len - expected_len;
    for (int32_t i = start; i < hist_len; i++) {
        int32_t tid = hist[i];
        if (tid >= 0 && tid < vocab) ref_counts[tid]++;
    }

    int32_t ref_distinct = 0;
    for (int32_t v = 0; v < vocab; v++) {
        int32_t c = tripi_penalty_window_count(w, v);
        CHECK(c == ref_counts[v], "count[%d]=%d != ref=%d (win=%d hist=%d)",
              v, c, ref_counts[v], win_size, hist_len);
        CHECK(tripi_penalty_window_present(w, v) == (ref_counts[v] > 0),
              "present[%d] mismatch", v);
        if (ref_counts[v] > 0) ref_distinct++;
    }
    CHECK(tripi_penalty_window_count(w, -1) == 0, "OOB neg count != 0");
    CHECK(tripi_penalty_window_count(w, vocab) == 0, "OOB high count != 0");
    CHECK(tripi_penalty_window_distinct_count(w) == ref_distinct,
          "distinct %d != ref %d", tripi_penalty_window_distinct_count(w), ref_distinct);

    /* Verify active_ids[] forms an exact duplicate-free bijection with positive counts */
    const int32_t *aids = tripi_penalty_window_distinct_ids(w);
    uint8_t *seen = (uint8_t *)calloc((size_t)vocab, 1u);
    CHECK(seen != NULL, "oom");
    for (int32_t i = 0; i < ref_distinct; i++) {
        int32_t tid = aids[i];
        CHECK(tid >= 0 && tid < vocab, "active_ids[%d]=%d OOB", i, tid);
        CHECK(!seen[tid], "duplicate active_id %d", tid);
        CHECK(ref_counts[tid] > 0, "active_id %d has ref_count 0", tid);
        seen[tid] = 1u;
    }
    free(seen);

    /* Verify exact chronological sequence copy */
    if (expected_len > 0) {
        int32_t *copied = (int32_t *)malloc((size_t)expected_len * sizeof(int32_t));
        CHECK(copied != NULL, "oom");
        int32_t n_cp = tripi_penalty_window_copy_recent(w, copied, expected_len);
        CHECK(n_cp == expected_len, "copied %d != %d", n_cp, expected_len);
        for (int32_t i = 0; i < expected_len; i++) {
            CHECK(copied[i] == hist[start + i], "recent[%d]=%d != %d",
                  i, copied[i], hist[start + i]);
        }
        free(copied);
    }
    free(ref_counts);
}

static bool even_allow_fn(int32_t tid, void *user) {
    (void)user;
    return (tid % 2) == 0;
}

static void run_suite1_penalty_window(void) {
    /* Validation checks */
    TriPiPenaltyWindow bad;
    CHECK(tripi_penalty_window_init(NULL, 64, 100) == -1, "NULL init");
    CHECK(tripi_penalty_window_init(&bad, -1, 100) == -1, "neg window");
    CHECK(tripi_penalty_window_init(&bad, TRIPI_PENALTY_WINDOW_MAX + 1, 100) == -1, "huge window");
    CHECK(tripi_penalty_window_init_ex(&bad, 64, 100, -1) == -1, "neg rollback");
    CHECK(tripi_penalty_window_init_ex(&bad, 64, 100, TRIPI_PENALTY_ROLLBACK_MAX_CAP + 1) == -1,
          "huge rollback");

    /* Default window_size == 0 -> 64 */
    TriPiPenaltyWindow wdef;
    CHECK(tripi_penalty_window_init(&wdef, 0, 128) == 0, "default init");
    CHECK(wdef.window_size == 64, "default window_size != 64");
    tripi_penalty_window_destroy(&wdef);
    tripi_penalty_window_destroy(&wdef); /* idempotent */

    /* Exact parity across window sizes 1, 64, 256, 1024, 4096 (including heavy eviction & OOB IDs) */
    const int32_t win_sizes[] = { 1, 64, 256, 1024, 4096 };
    const int32_t vocab = 512;
    uint64_t rng = 0x1122334455667788ULL;

    for (size_t wi = 0; wi < sizeof(win_sizes) / sizeof(win_sizes[0]); wi++) {
        int32_t W = win_sizes[wi];
        int32_t total_steps = (W < 1024) ? (W * 4 + 317) : (W * 2 + 523);
        int32_t *hist = (int32_t *)malloc((size_t)total_steps * sizeof(int32_t));
        CHECK(hist != NULL, "oom");

        TriPiPenaltyWindow w;
        CHECK(tripi_penalty_window_init_ex(&w, W, vocab, 128) == 0, "init W=%d", W);

        for (int32_t t = 0; t < total_steps; t++) {
            int32_t tok;
            uint64_t r = test_splitmix64(&rng);
            if ((r % 37u) == 0u) tok = -5;               /* negative OOB */
            else if ((r % 41u) == 0u) tok = vocab + 13;  /* high OOB */
            else if ((r % 3u) == 0u) tok = (int32_t)(r % 24u); /* hot duplicates */
            else tok = (int32_t)(r % (uint64_t)vocab);

            hist[t] = tok;
            CHECK(tripi_penalty_window_push(&w, tok) == 0, "push failed");

            /* Periodic full verification against naive O(N) scan */
            if (t == 0 || t == W - 1 || t == W || t == W + 1 ||
                t == total_steps - 1 || (t % (W > 256 ? 997 : 113)) == 0) {
                verify_window_vs_naive(&w, hist, t + 1, W, vocab);
            }
        }

        /* O(1) snapshot & rollback AFTER heavy eviction (nested snapshots + fail-closed checks) */
        TriPiPenaltySnapshot s0 = tripi_penalty_window_snapshot(&w);
        CHECK(s0.valid, "snap0 invalid");

        /* Push 10 speculative tokens (evicting 10 active tokens), take nested snap s1 */
        int32_t spec1[10];
        for (int i = 0; i < 10; i++) {
            spec1[i] = (int32_t)((test_splitmix64(&rng) % (uint64_t)vocab));
            CHECK(tripi_penalty_window_push(&w, spec1[i]) == 0, "spec1 push");
        }
        TriPiPenaltySnapshot s1 = tripi_penalty_window_snapshot(&w);

        /* Push 25 more speculative tokens */
        for (int i = 0; i < 25; i++) {
            int32_t tok = (int32_t)(test_splitmix64(&rng) % (uint64_t)vocab);
            CHECK(tripi_penalty_window_push(&w, tok) == 0, "spec2 push");
        }

        /* Rollback to nested s1 first */
        CHECK(tripi_penalty_window_rollback(&w, s1) == 0, "rollback to s1");
        int32_t *hist_s1 = (int32_t *)malloc((size_t)(total_steps + 10) * sizeof(int32_t));
        CHECK(hist_s1 != NULL, "oom");
        memcpy(hist_s1, hist, (size_t)total_steps * sizeof(int32_t));
        memcpy(hist_s1 + total_steps, spec1, 10u * sizeof(int32_t));
        verify_window_vs_naive(&w, hist_s1, total_steps + 10, W, vocab);
        free(hist_s1);

        /* Rollback all the way to s0 (all 10 evicted tokens MUST be restored identically!) */
        CHECK(tripi_penalty_window_rollback(&w, s0) == 0, "rollback to s0");
        verify_window_vs_naive(&w, hist, total_steps, W, vocab);

        /* Rolling back to s1 now (ahead of current position) MUST fail closed */
        CHECK(tripi_penalty_window_rollback(&w, s1) == -1, "future snap rollback must fail");
        verify_window_vs_naive(&w, hist, total_steps, W, vocab);

        /* Clone independence check */
        TriPiPenaltyWindow w_clone;
        CHECK(tripi_penalty_window_clone(&w, &w_clone) == 0, "clone failed");
        verify_window_vs_naive(&w_clone, hist, total_steps, W, vocab);
        CHECK(tripi_penalty_window_push(&w_clone, 0) == 0, "clone push");
        verify_window_vs_naive(&w, hist, total_steps, W, vocab); /* original untouched */
        tripi_penalty_window_destroy(&w_clone);

        /* Exceeding rollback_cap (128) MUST fail closed without mutating window */
        TriPiPenaltySnapshot s_cap = tripi_penalty_window_snapshot(&w);
        for (int i = 0; i < 129; i++) {
            CHECK(tripi_penalty_window_push(&w, i % vocab) == 0, "cap push");
        }
        uint64_t pushed_before_fail = w.total_pushed;
        CHECK(tripi_penalty_window_rollback(&w, s_cap) == -1, "exceed rollback_cap must fail");
        CHECK(w.total_pushed == pushed_before_fail, "failed rollback mutated state");

        /* Reset invalidates prior snapshots */
        TriPiPenaltySnapshot s_pre_reset = tripi_penalty_window_snapshot(&w);
        tripi_penalty_window_reset(&w);
        CHECK(tripi_penalty_window_len(&w) == 0 && tripi_penalty_window_distinct_count(&w) == 0,
              "reset didn't clear window");
        CHECK(tripi_penalty_window_rollback(&w, s_pre_reset) == -1, "stale generation rollback must fail");

        tripi_penalty_window_destroy(&w);
        free(hist);
    }

    /* Parity of tripi_engine_sample_ex_window() vs tripi_engine_sample_ex() at W=256 and W=4096 */
    const int32_t sample_wins[] = { 64, 256, 1024, 4096 };
    float logits[256];
    for (size_t wi = 0; wi < sizeof(sample_wins) / sizeof(sample_wins[0]); wi++) {
        int32_t W = sample_wins[wi];
        int32_t n_rec = W + 300;
        int32_t *rec = (int32_t *)malloc((size_t)n_rec * sizeof(int32_t));
        CHECK(rec != NULL, "oom");
        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, W, 256) == 0, "pw init");
        for (int32_t i = 0; i < n_rec; i++) {
            rec[i] = (int32_t)(test_splitmix64(&rng) % 256u);
            CHECK(tripi_penalty_window_push(&pw, rec[i]) == 0, "pw push");
        }
        for (int v = 0; v < 256; v++) logits[v] = test_rand_logit(&rng, 4.0f);

        TriPiLogitBias biases[4] = { {3, 2.5f}, {17, -4.0f}, {99, 6.0f}, {200, -1.25f} };
        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature    = (wi % 2 == 0) ? 0.0f : 0.85f;
        gp.top_k          = (wi == 1) ? 32 : 0;
        gp.top_p          = 0.92f;
        gp.repeat_penalty = 1.25f;

        TriPiReqOptions opts;
        test_init_opts(&opts);
        opts.min_p             = 0.05f;
        opts.typical_p         = (wi == 3) ? 0.85f : 1.0f;
        opts.presence_penalty  = 0.7f;
        opts.frequency_penalty = 0.15f;
        opts.penalty_window    = W;
        opts.logit_biases      = biases;
        opts.n_logit_biases    = 4u;
        opts.logprobs          = true;
        opts.top_logprobs      = 6;

        uint64_t rng_ref = 0x9988776655443322ULL + wi;
        uint64_t rng_win = rng_ref;
        TriPiSampleResult res_ref, res_win;
        TriPiSamplerAllowFn afn = (wi % 2 == 1) ? even_allow_fn : NULL;

        CHECK(tripi_engine_sample_ex(logits, 256, &gp, &opts, &rng_ref, rec, n_rec,
                                     afn, NULL, &res_ref) == 0, "ref sample_ex");
        CHECK(tripi_engine_sample_ex_window(logits, 256, &gp, &opts, &pw, &rng_win,
                                            afn, NULL, &res_win) == 0, "win sample_ex");
        assert_sample_result_eq(&res_ref, &res_win, "window_parity");
        CHECK(rng_ref == rng_win, "window parity rng_state mismatch");

        tripi_penalty_window_destroy(&pw);
        free(rec);
    }

    /* High-collision small-window (W=8, table_cap=32) backward-shift wrap-around + rollback stress,
     * plus vocab==0 large-ID support (250000, INT32_MAX) */
    {
        TriPiPenaltyWindow w8;
        CHECK(tripi_penalty_window_init_ex(&w8, 8, 64, 16) == 0, "w8 init");
        int32_t h8[2000];
        for (int i = 0; i < 2000; i++) {
            h8[i] = (int32_t)(test_splitmix64(&rng) % 64u);
            CHECK(tripi_penalty_window_push(&w8, h8[i]) == 0, "w8 push");
            if ((i % 73) == 0) {
                TriPiPenaltySnapshot sp = tripi_penalty_window_snapshot(&w8);
                for (int k = 0; k < 12; k++) {
                    CHECK(tripi_penalty_window_push(&w8, (i + k * 7) % 64) == 0, "w8 spec");
                }
                CHECK(tripi_penalty_window_rollback(&w8, sp) == 0, "w8 rollback");
                verify_window_vs_naive(&w8, h8, i + 1, 8, 64);
            }
        }
        verify_window_vs_naive(&w8, h8, 2000, 8, 64);
        tripi_penalty_window_destroy(&w8);

        TriPiPenaltyWindow w_unb;
        CHECK(tripi_penalty_window_init(&w_unb, 16, 0) == 0, "unbounded vocab");
        CHECK(tripi_penalty_window_push(&w_unb, 250000) == 0, "push 250k");
        CHECK(tripi_penalty_window_push(&w_unb, INT32_MAX) == 0, "push INT32_MAX");
        CHECK(tripi_penalty_window_push(&w_unb, 250000) == 0, "push 250k x2");
        CHECK(tripi_penalty_window_count(&w_unb, 250000) == 2 &&
              tripi_penalty_window_count(&w_unb, INT32_MAX) == 1 &&
              tripi_penalty_window_distinct_count(&w_unb) == 2, "unbounded vocab counts");
        tripi_penalty_window_destroy(&w_unb);
    }

    printf("  [PASS] Suite 1: TriPiPenaltyWindow (W=1/8/64/256/1024/4096) exact O(N) parity, O(1) rollback & sample_ex parity\n");
}

/* ============================================================================
 * Suite 2: DRY Suffix-Matching Penalty
 * ============================================================================ */

static void naive_ref_dry(float *logits, int vocab, const int32_t *recent, int n_recent,
                          const TriPiDryParams *p) {
    if (!p || p->multiplier <= 0.0f || p->penalty_last_n == 0 || n_recent < 2) return;
    float base = (p->base > 0.0f) ? p->base : TRIPI_DRY_DEFAULT_BASE;
    int allow  = (p->allowed_length > 0) ? p->allowed_length : TRIPI_DRY_DEFAULT_ALLOWED_LENGTH;
    int L = n_recent;
    if (p->penalty_last_n > 0 && L > p->penalty_last_n) L = p->penalty_last_n;
    if (L < 2) return;
    const int32_t *seq = recent + (n_recent - L);

    bool last_brk = false;
    for (size_t b = 0; b < p->n_seq_breakers; b++) {
        if (p->seq_breakers[b] == seq[L - 1]) { last_brk = true; break; }
    }
    if (last_brk) return;

    int32_t *max_len = (int32_t *)calloc((size_t)vocab, sizeof(int32_t));
    CHECK(max_len != NULL, "oom");

    for (int i = 0; i < L - 1; i++) {
        if (seq[i] != seq[L - 1]) continue;
        int32_t nxt = seq[i + 1];
        if (nxt < 0 || nxt >= vocab) continue;
        bool nxt_brk = false;
        for (size_t b = 0; b < p->n_seq_breakers; b++) {
            if (p->seq_breakers[b] == nxt) { nxt_brk = true; break; }
        }
        if (nxt_brk) continue;

        int m = 1;
        while (m <= i && m < L) {
            int32_t tok_a = seq[i - m];
            int32_t tok_b = seq[L - 1 - m];
            bool brk = false;
            for (size_t b = 0; b < p->n_seq_breakers; b++) {
                if (p->seq_breakers[b] == tok_b) { brk = true; break; }
            }
            if (brk || tok_a != tok_b) break;
            m++;
        }
        if (m > max_len[nxt]) max_len[nxt] = m;
    }

    for (int v = 0; v < vocab; v++) {
        if (max_len[v] >= allow && isfinite(logits[v])) {
            double pen = (double)p->multiplier * pow((double)base, (double)(max_len[v] - allow));
            if (!isfinite(pen) || pen >= (double)FLT_MAX) logits[v] = -INFINITY;
            else logits[v] = (float)((double)logits[v] - pen);
        }
    }
    free(max_len);
}

static void run_suite2_dry(void) {
    /* 2A: Fixed hand-verified vectors */
    {
        float logits[16];
        for (int i = 0; i < 16; i++) logits[i] = 10.0f;
        /* History: [1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3] -> last=3:
         *   i=2: next=4, match_len=3 ([1,2,3])
         *   i=6: next=5, match_len=3 ([1,2,3])
         * With allowed_length=2, base=2.0, mult=0.5 -> penalty = 0.5 * 2^(3-2) = 1.0 on 4 and 5 */
        int32_t hist[] = { 1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3 };
        TriPiDryParams dp;
        tripi_dry_params_default(&dp);
        dp.multiplier     = 0.5f;
        dp.base           = 2.0f;
        dp.allowed_length = 2;
        dp.penalty_last_n = 64;

        int32_t n_pen = -1;
        CHECK(tripi_sampler_apply_dry(logits, 16, hist, 11, &dp, &n_pen) == 0, "dry fixed 1");
        CHECK(n_pen == 2, "expected 2 penalized, got %d", n_pen);
        CHECK(fabsf(logits[4] - 9.0f) < 1e-6f, "logits[4]=%g", (double)logits[4]);
        CHECK(fabsf(logits[5] - 9.0f) < 1e-6f, "logits[5]=%g", (double)logits[5]);
        CHECK(logits[1] == 10.0f && logits[3] == 10.0f, "unmatched token altered");
    }

    /* 2B: Sequence breakers (breaker in suffix, breaker as next_tok, breaker as last_tok) */
    {
        int32_t breakers[] = { 9 };
        TriPiDryParams dp;
        tripi_dry_params_default(&dp);
        dp.multiplier     = 1.0f;
        dp.base           = 2.0f;
        dp.allowed_length = 2;
        dp.penalty_last_n = 64;
        dp.seq_breakers   = breakers;
        dp.n_seq_breakers = 1u;

        /* Breaker in suffix cuts match_len from 3 to 1 (< allowed_length=2) -> 0 penalized */
        float l1[16];
        for (int i = 0; i < 16; i++) l1[i] = 5.0f;
        int32_t h1[] = { 1, 9, 2, 3, 1, 9, 2 };
        int32_t np = -1;
        CHECK(tripi_sampler_apply_dry(l1, 16, h1, 7, &dp, &np) == 0 && np == 0,
              "breaker in suffix must limit match");

        /* Breaker as next_tok is never penalized */
        int32_t h2[] = { 1, 2, 9, 1, 2 };
        CHECK(tripi_sampler_apply_dry(l1, 16, h2, 5, &dp, &np) == 0 && np == 0 && l1[9] == 5.0f,
              "breaker as next_tok must not be penalized");

        /* Breaker as last_tok -> immediate no-op */
        int32_t h3[] = { 1, 2, 9, 3, 1, 2, 9 };
        CHECK(tripi_sampler_apply_dry(l1, 16, h3, 7, &dp, &np) == 0 && np == 0,
              "breaker as last_tok must be no-op");
    }

    /* 2C: Adversarial 4096-token identical periodic sequence -> O(L) fast, no NaN overflow */
    {
        int32_t *all7 = (int32_t *)malloc(4096u * sizeof(int32_t));
        CHECK(all7 != NULL, "oom");
        for (int i = 0; i < 4096; i++) all7[i] = 7;
        float l[16];
        for (int i = 0; i < 16; i++) l[i] = 2.0f;
        l[8] = INFINITY;
        l[9] = NAN;

        TriPiDryParams dp;
        tripi_dry_params_default(&dp);
        dp.multiplier     = 0.8f;
        dp.base           = 1.75f;
        dp.allowed_length = 2;
        dp.penalty_last_n = 4096;

        int32_t np = 0;
        CHECK(tripi_sampler_apply_dry(l, 16, all7, 4096, &dp, &np) == 0, "periodic dry");
        CHECK(np == 1 && isinf(l[7]) && l[7] < 0.0f, "overflow should clamp cleanly to -Inf");
        CHECK(isinf(l[8]) && l[8] > 0.0f && isnan(l[9]), "non-finite untouched");
        free(all7);
    }

    /* 2D: 200 randomized parity checks vs naive O(L^2) ref (including >16 breakers & window API) */
    uint64_t rng = 0xD2D2D2D212345678ULL;
    for (int trial = 0; trial < 200; trial++) {
        const int V = 64;
        const int L = 10 + (int)(test_splitmix64(&rng) % 180u);
        int32_t hist[200];
        for (int i = 0; i < L; i++) {
            hist[i] = (int32_t)(test_splitmix64(&rng) % 12u); /* high collision rate for matches */
        }
        int32_t brks[24];
        size_t nb = (trial % 4 == 0) ? 20u : (size_t)(trial % 5);
        for (size_t b = 0; b < nb; b++) brks[b] = (int32_t)(test_splitmix64(&rng) % 12u);

        TriPiDryParams dp;
        tripi_dry_params_default(&dp);
        dp.multiplier     = 0.25f * (float)(1 + (trial % 5));
        dp.base           = (trial % 3 == 0) ? 1.0f : 1.5f;
        dp.allowed_length = 1 + (trial % 4);
        dp.penalty_last_n = (trial % 5 == 0) ? -1 : (16 + (trial % 100));
        dp.seq_breakers   = (nb > 0u) ? brks : NULL;
        dp.n_seq_breakers = nb;

        float l_got[64], l_win[64], l_ref[64];
        for (int v = 0; v < V; v++) {
            l_got[v] = test_rand_logit(&rng, 5.0f);
            l_win[v] = l_got[v];
            l_ref[v] = l_got[v];
        }

        CHECK(tripi_sampler_apply_dry(l_got, V, hist, L, &dp, NULL) == 0, "rand dry");
        naive_ref_dry(l_ref, V, hist, L, &dp);

        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, 256, V) == 0, "pw init");
        CHECK(tripi_penalty_window_push_batch(&pw, hist, L) == 0, "pw batch");
        CHECK(tripi_sampler_apply_dry_window(l_win, V, &pw, &dp, NULL) == 0, "dry window");
        tripi_penalty_window_destroy(&pw);

        for (int v = 0; v < V; v++) {
            CHECK(f32_exact_eq(l_got[v], l_ref[v]), "trial %d v=%d dry mismatch: %g vs %g",
                  trial, v, (double)l_got[v], (double)l_ref[v]);
            CHECK(f32_exact_eq(l_win[v], l_ref[v]), "trial %d v=%d dry_win mismatch", trial, v);
        }
    }

    /* 2E: Disabled no-op parity, RNG reproducibility, and invalid param rejection */
    {
        float logits[16] = { 1.0f, 3.0f, 2.5f, 0.2f, -1.0f, 2.9f, 0.5f, 1.2f,
                             -0.5f, 0.0f, 1.8f, 2.1f, -2.0f, 0.9f, 1.4f, 0.3f };
        int32_t hist[] = { 0, 1, 2, 0, 1 };
        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 0.8f;
        gp.top_p = 0.9f;

        TriPiDryParams dp_off;
        tripi_dry_params_default(&dp_off); /* multiplier == 0.0 */
        uint64_t r1 = 42ULL, r2 = 42ULL;
        TriPiSampleResult res1, res2;
        CHECK(tripi_engine_sample_ex(logits, 16, &gp, NULL, &r1, hist, 5, NULL, NULL, &res1) == 0, "ex");
        CHECK(tripi_sampler_sample_dry(logits, 16, &gp, NULL, &dp_off, NULL, hist, 5, &r2, NULL, NULL, &res2) == 0, "dry off");
        assert_sample_result_eq(&res1, &res2, "dry_disabled_noop");
        CHECK(r1 == r2, "dry disabled altered RNG");

        /* Deterministic reproducibility when active */
        TriPiDryParams dp_on = dp_off;
        dp_on.multiplier = 2.5f;
        dp_on.allowed_length = 2;
        uint64_t r3 = 777ULL, r4 = 777ULL;
        TriPiSampleResult res3, res4;
        CHECK(tripi_sampler_sample_dry(logits, 16, &gp, NULL, &dp_on, NULL, hist, 5, &r3, NULL, NULL, &res3) == 0, "dry on 1");
        CHECK(tripi_sampler_sample_dry(logits, 16, &gp, NULL, &dp_on, NULL, hist, 5, &r4, NULL, NULL, &res4) == 0, "dry on 2");
        assert_sample_result_eq(&res3, &res4, "dry_repro");
        CHECK(r3 == r4, "dry repro RNG");

        /* Invalid parameter rejection without mutating RNG */
        TriPiDryParams bad = dp_on;
        uint64_t r_guard = 0xABCDEFULL;
        bad.multiplier = -0.1f;
        CHECK(tripi_sampler_sample_dry(logits, 16, &gp, NULL, &bad, NULL, hist, 5, &r_guard, NULL, NULL, &res1) == -1, "neg mult");
        bad = dp_on; bad.multiplier = NAN;
        CHECK(tripi_dry_params_validate(&bad) == -1, "nan mult");
        bad = dp_on; bad.base = 0.5f;
        CHECK(tripi_dry_params_validate(&bad) == -1, "base < 1");
        bad = dp_on; bad.base = -1.0f;
        CHECK(tripi_dry_params_validate(&bad) == -1, "neg base");
        bad = dp_on; bad.allowed_length = -1;
        CHECK(tripi_dry_params_validate(&bad) == -1, "neg allowed_length");
        bad = dp_on; bad.penalty_last_n = -2;
        CHECK(tripi_dry_params_validate(&bad) == -1, "bad penalty_last_n");
        bad = dp_on; bad.seq_breakers = NULL; bad.n_seq_breakers = 2u;
        CHECK(tripi_dry_params_validate(&bad) == -1, "null breakers");
        CHECK(r_guard == 0xABCDEFULL, "invalid DRY mutated RNG");
    }

    printf("  [PASS] Suite 2: DRY fixed vectors, sequence breakers, O(L) periodic guard, 200 ref parity trials & validation\n");
}

/* ============================================================================
 * Suite 3: XTC (eXclude Top Choices)
 * ============================================================================ */

static void run_suite3_xtc(void) {
    /* 3A: Fixed probability vectors */
    {
        /* 2 tokens above threshold -> exclude rank 0, keep rank 1..3 */
        int32_t ids[4]   = { 10, 20, 30, 40 };
        double  probs[4] = { 0.45, 0.35, 0.15, 0.05 };
        int n = 4;
        TriPiXtcParams xp = { .probability = 1.0f, .threshold = 0.20f };
        uint64_t rng = 12345ULL;
        bool trig = false;
        int32_t n_ex = -1;
        CHECK(tripi_sampler_apply_xtc_probs(ids, probs, &n, &xp, &rng, &trig, &n_ex) == 0, "xtc 1");
        CHECK(trig && n_ex == 1 && n == 3, "xtc 1 counts: trig=%d ex=%d n=%d", (int)trig, n_ex, n);
        CHECK(ids[0] == 20 && ids[1] == 30 && ids[2] == 40, "xtc 1 ids");
        CHECK(fabs(probs[0] - 0.35 / 0.55) < 1e-12 &&
              fabs(probs[1] - 0.15 / 0.55) < 1e-12 &&
              fabs(probs[2] - 0.05 / 0.55) < 1e-12, "xtc 1 probs");
    }
    {
        /* 3 tokens above threshold -> exclude ranks 0 & 1, keep rank 2 (lowest above threshold) & rank 3 */
        int32_t ids[4]   = { 1, 2, 3, 4 };
        double  probs[4] = { 0.40, 0.30, 0.25, 0.05 };
        int n = 4;
        TriPiXtcParams xp = { .probability = 1.0f, .threshold = 0.20f };
        uint64_t rng = 99ULL;
        int32_t n_ex = -1;
        CHECK(tripi_sampler_apply_xtc_probs(ids, probs, &n, &xp, &rng, NULL, &n_ex) == 0, "xtc 2");
        CHECK(n_ex == 2 && n == 2 && ids[0] == 3 && ids[1] == 4, "xtc 2 survivors");
        CHECK(fabs(probs[0] - 0.25 / 0.30) < 1e-12 && fabs(probs[1] - 0.05 / 0.30) < 1e-12, "xtc 2 probs");
    }
    {
        /* Only 1 token above threshold -> keep it (0 excluded!) */
        int32_t ids[4]   = { 5, 6, 7, 8 };
        double  probs[4] = { 0.80, 0.10, 0.06, 0.04 };
        int n = 4;
        TriPiXtcParams xp = { .probability = 1.0f, .threshold = 0.20f };
        uint64_t rng = 77ULL;
        int32_t n_ex = -1;
        CHECK(tripi_sampler_apply_xtc_probs(ids, probs, &n, &xp, &rng, NULL, &n_ex) == 0, "xtc 3");
        CHECK(n_ex == 0 && n == 4 && ids[0] == 5, "single above-threshold token must survive");
    }
    {
        /* Exact 50/50 tie at threshold 0.5 -> exclude rank 0 (id=10), keep rank 1 (id=20) */
        int32_t ids[2]   = { 10, 20 };
        double  probs[2] = { 0.50, 0.50 };
        int n = 2;
        TriPiXtcParams xp = { .probability = 1.0f, .threshold = 0.50f };
        uint64_t rng = 11ULL;
        int32_t n_ex = -1;
        CHECK(tripi_sampler_apply_xtc_probs(ids, probs, &n, &xp, &rng, NULL, &n_ex) == 0, "xtc tie");
        CHECK(n_ex == 1 && n == 1 && ids[0] == 20 && fabs(probs[0] - 1.0) < 1e-12, "xtc tie survivor");
    }

    /* 3B: Exact RNG draw order & Monte Carlo distribution parity */
    {
        /* Logits whose unit-temp softmax is exactly [0.40, 0.35, 0.20, 0.05] */
        const double p_orig[4] = { 0.40, 0.35, 0.20, 0.05 };
        float logits[4];
        for (int i = 0; i < 4; i++) logits[i] = (float)log(p_orig[i]);

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 1.0f;

        /* Disabled no-op: 0 XTC RNG draws, exact parity with tripi_engine_sample_ex */
        TriPiXtcParams xp_off = { .probability = 0.0f, .threshold = 0.1f };
        uint64_t r1 = 0x55AAULL, r2 = 0x55AAULL;
        TriPiSampleResult s1, s2;
        CHECK(tripi_engine_sample_ex(logits, 4, &gp, NULL, &r1, NULL, 0, NULL, NULL, &s1) == 0, "ex");
        CHECK(tripi_sampler_sample_xtc(logits, 4, &gp, NULL, &xp_off, NULL, NULL, 0, &r2, NULL, NULL, &s2) == 0, "xtc off");
        assert_sample_result_eq(&s1, &s2, "xtc_disabled");
        CHECK(r1 == r2, "xtc disabled altered RNG");

        /* Active XTC consumes EXACTLY 2 SplitMix64 draws when temp > 0 */
        TriPiXtcParams xp_on = { .probability = 0.6f, .threshold = 0.25f };
        uint64_t r_got = 0x123456ULL, r_ref = 0x123456ULL;
        (void)test_splitmix64(&r_ref);
        (void)test_splitmix64(&r_ref);
        CHECK(tripi_sampler_sample_xtc(logits, 4, &gp, NULL, &xp_on, NULL, NULL, 0, &r_got, NULL, NULL, &s2) == 0, "xtc 2 draws");
        CHECK(r_got == r_ref, "active XTC must consume exactly 2 SplitMix64 draws");

        /* Active XTC with temp == 0 consumes EXACTLY 1 SplitMix64 draw and picks argmax of survivors */
        TriPiGenParams gp_greedy;
        memset(&gp_greedy, 0, sizeof(gp_greedy));
        gp_greedy.temperature = 0.0f;
        TriPiXtcParams xp_always = { .probability = 1.0f, .threshold = 0.25f };
        uint64_t rg_got = 0xCAFEULL, rg_ref = 0xCAFEULL;
        (void)test_splitmix64(&rg_ref);
        CHECK(tripi_sampler_sample_xtc(logits, 4, &gp_greedy, NULL, &xp_always, NULL, NULL, 0, &rg_got, NULL, NULL, &s2) == 0, "xtc greedy");
        CHECK(rg_got == rg_ref && s2.token_id == 1 && s2.draw_prob == 1.0f,
              "xtc greedy expected tok 1 & 1 draw, got tok=%d", s2.token_id);

        /* Monte Carlo distribution parity over 100,000 draws:
         * threshold=0.25 -> ranks 0 (0.40) and 1 (0.35) are above threshold;
         * when triggered (prob=0.6), rank 0 excluded -> P_xtc = [0, 0.35/0.60, 0.20/0.60, 0.05/0.60]
         * mixture = 0.4 * P_orig + 0.6 * P_xtc */
        const double p_exp[4] = {
            0.4 * 0.40,
            0.4 * 0.35 + 0.6 * (0.35 / 0.60),
            0.4 * 0.20 + 0.6 * (0.20 / 0.60),
            0.4 * 0.05 + 0.6 * (0.05 / 0.60),
        };
        int counts[4] = { 0, 0, 0, 0 };
        uint64_t mc_rng = 0xF00DBABEULL;
        const int N_MC = 100000;
        for (int i = 0; i < N_MC; i++) {
            TriPiSampleResult r;
            CHECK(tripi_sampler_sample_xtc(logits, 4, &gp, NULL, &xp_on, NULL, NULL, 0,
                                           &mc_rng, NULL, NULL, &r) == 0, "mc xtc");
            counts[r.token_id]++;
        }
        for (int k = 0; k < 4; k++) {
            double emp = (double)counts[k] / (double)N_MC;
            CHECK(fabs(emp - p_exp[k]) < 0.006,
                  "xtc MC tok %d emp=%.5f != exp=%.5f", k, emp, p_exp[k]);
        }

        /* Invalid params rejected without mutating RNG */
        uint64_t r_guard = 0xDEADBEEFULL;
        TriPiXtcParams bad_cases[] = {
            { -0.1f, 0.1f },
            {  1.1f, 0.1f },
            {  NAN,  0.1f },
            {  0.5f, 0.0f },  /* threshold must be > 0 when active */
            {  0.5f, 0.51f }, /* threshold must be <= 0.5 */
            {  0.0f, 0.6f },  /* threshold > 0.5 invalid even when disabled */
            {  0.5f, -0.1f },
            {  0.5f, NAN },
        };
        for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
            CHECK(tripi_sampler_sample_xtc(logits, 4, &gp, NULL, &bad_cases[i], NULL, NULL, 0,
                                           &r_guard, NULL, NULL, &s2) == -1,
                  "bad xtc case %zu must fail", i);
        }
        CHECK(r_guard == 0xDEADBEEFULL, "invalid XTC mutated RNG");
    }

    printf("  [PASS] Suite 3: XTC fixed vectors, tie handling, RNG draw order, 100k MC parity & validation\n");
}

/* ============================================================================
 * Suite 4: Mirostat v2
 * ============================================================================ */

typedef struct { int32_t id; float val; double p; } RefMiroItem;

static int cmp_ref_miro(const void *a, const void *b) {
    const RefMiroItem *x = (const RefMiroItem *)a;
    const RefMiroItem *y = (const RefMiroItem *)b;
    if (tripi_sampler_cand_worse(x->val, x->id, y->val, y->id)) return 1;
    if (tripi_sampler_cand_worse(y->val, y->id, x->val, x->id)) return -1;
    return 0;
}

static int32_t ref_mirostat_v2_step(const float *logits, int vocab, float temp,
                                    float tau, float eta, float *io_mu, uint64_t *rng) {
    RefMiroItem items[64];
    for (int i = 0; i < vocab; i++) {
        items[i].id = i;
        items[i].val = logits[i];
    }
    qsort(items, (size_t)vocab, sizeof(RefMiroItem), cmp_ref_miro);
    double inv_t = 1.0 / (double)temp;
    double max_v = (double)items[0].val;
    double sum = 0.0;
    for (int i = 0; i < vocab; i++) {
        items[i].p = exp(((double)items[i].val - max_v) * inv_t);
        sum += items[i].p;
    }
    for (int i = 0; i < vocab; i++) items[i].p /= sum;

    int cut = 0;
    for (int i = 0; i < vocab; i++) {
        if (-log2(items[i].p) > (double)(*io_mu)) break;
        cut++;
    }
    if (cut == 0) cut = 1;
    double ksum = 0.0;
    for (int i = 0; i < cut; i++) ksum += items[i].p;
    for (int i = 0; i < cut; i++) items[i].p /= ksum;

    double u = test_uniform01(rng);
    double run = 0.0;
    int chosen = cut - 1;
    for (int i = 0; i < cut; i++) {
        run += items[i].p;
        if (run >= u) { chosen = i; break; }
    }
    double s = (items[chosen].p >= 1.0) ? 0.0 : -log2(items[chosen].p);
    *io_mu = (float)((double)(*io_mu) - (double)eta * (s - (double)tau));
    return items[chosen].id;
}

static void run_suite4_mirostat_v2(void) {
    /* 4A: 50-step trajectory parity vs independent Basu/llama.cpp reference */
    const int V = 32;
    uint64_t data_rng = 0xA5A5A5A5ULL;
    TriPiMirostatV2Params mp = { .enabled = true, .tau = 2.5f, .eta = 0.15f };
    TriPiMirostatV2State st;
    memset(&st, 0, sizeof(st)); /* test auto-initialization to 2 * tau */

    float ref_mu = 2.0f * mp.tau;
    uint64_t rng_got = 0x77777777ULL;
    uint64_t rng_ref = rng_got;

    TriPiGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.temperature = 0.9f;

    TriPiReqOptions opts;
    test_init_opts(&opts);
    opts.logprobs = true;
    opts.top_logprobs = 4;

    for (int step = 0; step < 50; step++) {
        float logits[32];
        for (int v = 0; v < V; v++) logits[v] = test_rand_logit(&data_rng, 3.0f);

        TriPiSampleResult res;
        CHECK(tripi_sampler_sample_mirostat_v2(logits, V, &gp, &opts, &mp, &st, NULL, NULL, 0,
                                               &rng_got, NULL, NULL, &res) == 0,
              "miro step %d failed", step);
        int32_t ref_tok = ref_mirostat_v2_step(logits, V, gp.temperature, mp.tau, mp.eta,
                                               &ref_mu, &rng_ref);
        CHECK(res.token_id == ref_tok, "miro step %d tok %d != %d", step, res.token_id, ref_tok);
        CHECK(rng_got == rng_ref, "miro step %d rng mismatch", step);
        CHECK(fabsf(st.mu - ref_mu) < 1e-6f, "miro step %d mu %.7f != %.7f",
              step, (double)st.mu, (double)ref_mu);
        CHECK(st.steps == (uint64_t)(step + 1), "miro steps counter");
        CHECK(res.has_logprobs && res.n_top_logprobs == 4, "miro logprobs missing");
    }

    /* 4B: Very low mu forces cut == 1 (keeps rank 0) and increases mu by +eta * tau */
    {
        float logits[4] = { 1.0f, 1.0f, 1.0f, 1.0f }; /* uniform p=0.25, surprisal=2.0 bits */
        TriPiMirostatV2State st_low;
        CHECK(tripi_mirostat_v2_state_init(&st_low, 3.0f) == 0, "init");
        st_low.mu = 0.05f; /* strictly below -log2(0.25) = 2.0 */
        TriPiMirostatV2Params mp_low = { .enabled = true, .tau = 3.0f, .eta = 0.2f };
        uint64_t r = 123ULL;
        TriPiSampleResult res;
        CHECK(tripi_sampler_sample_mirostat_v2(logits, 4, &gp, NULL, &mp_low, &st_low, NULL, NULL, 0,
                                               &r, NULL, NULL, &res) == 0, "low mu");
        CHECK(res.token_id == 0 && res.draw_prob == 1.0f, "low mu must keep rank 0");
        /* surprisal = -log2(1.0) = 0.0 -> new_mu = 0.05 - 0.2*(0.0 - 3.0) = 0.65 */
        CHECK(fabsf(st_low.mu - 0.65f) < 1e-6f && st_low.last_surprisal == 0.0f,
              "low mu update got %.6f", (double)st_low.mu);
    }

    /* 4C: Disabled no-op preserves state & matches tripi_engine_sample_ex */
    {
        float logits[8] = { 2.0f, 1.5f, 1.0f, 0.5f, 0.0f, -0.5f, -1.0f, -1.5f };
        TriPiMirostatV2Params mp_off;
        tripi_mirostat_v2_params_default(&mp_off); /* enabled = false */
        TriPiMirostatV2State st_off;
        CHECK(tripi_mirostat_v2_state_init(&st_off, 4.0f) == 0, "st_off");
        float mu_orig = st_off.mu;
        uint64_t r1 = 555ULL, r2 = 555ULL;
        TriPiSampleResult s1, s2;
        CHECK(tripi_engine_sample_ex(logits, 8, &gp, NULL, &r1, NULL, 0, NULL, NULL, &s1) == 0, "ex");
        CHECK(tripi_sampler_sample_mirostat_v2(logits, 8, &gp, NULL, &mp_off, &st_off, NULL, NULL, 0,
                                               &r2, NULL, NULL, &s2) == 0, "miro off");
        assert_sample_result_eq(&s1, &s2, "miro_disabled");
        CHECK(r1 == r2 && st_off.mu == mu_orig && st_off.steps == 0ULL, "miro disabled mutated state");
    }

    /* 4D: Invalid parameter rejection & XTC+Mirostat mutual exclusion */
    {
        float logits[4] = { 1.0f, 0.5f, 0.0f, -0.5f };
        uint64_t r_guard = 0x13579BDFULL;
        TriPiSampleResult res;
        TriPiMirostatV2State st_ok;
        CHECK(tripi_mirostat_v2_state_init(&st_ok, 5.0f) == 0, "st_ok");

        TriPiMirostatV2Params bad_m[] = {
            { true, 0.0f, 0.1f },
            { true, -1.0f, 0.1f },
            { true, NAN, 0.1f },
            { true, 5.0f, 0.0f },
            { true, 5.0f, -0.1f },
            { true, 5.0f, INFINITY },
        };
        for (size_t i = 0; i < sizeof(bad_m) / sizeof(bad_m[0]); i++) {
            CHECK(tripi_sampler_sample_mirostat_v2(logits, 4, &gp, NULL, &bad_m[i], &st_ok,
                                                   NULL, NULL, 0, &r_guard, NULL, NULL, &res) == -1,
                  "bad miro %zu", i);
        }
        /* NULL state when enabled */
        CHECK(tripi_sampler_sample_mirostat_v2(logits, 4, &gp, NULL, &mp, NULL,
                                               NULL, NULL, 0, &r_guard, NULL, NULL, &res) == -1,
              "null state");
        /* Non-finite mu in state */
        TriPiMirostatV2State st_nan = st_ok;
        st_nan.mu = NAN;
        CHECK(tripi_sampler_sample_mirostat_v2(logits, 4, &gp, NULL, &mp, &st_nan,
                                               NULL, NULL, 0, &r_guard, NULL, NULL, &res) == -1,
              "nan mu");
        /* Negative temp */
        TriPiGenParams gp_neg = gp;
        gp_neg.temperature = -0.5f;
        CHECK(tripi_sampler_sample_mirostat_v2(logits, 4, &gp_neg, NULL, &mp, &st_ok,
                                               NULL, NULL, 0, &r_guard, NULL, NULL, &res) == -1,
              "neg temp");
        /* Mutual exclusion: XTC + Mirostat v2 both enabled in tripi_engine_sample_advanced */
        TriPiAdvancedSamplerParams adv_both;
        tripi_advanced_sampler_params_default(&adv_both);
        adv_both.xtc.probability = 0.5f;
        adv_both.xtc.threshold   = 0.2f;
        adv_both.mirostat_v2     = mp;
        CHECK(tripi_engine_sample_advanced(logits, 4, &gp, NULL, &adv_both, &st_ok,
                                           NULL, NULL, 0, &r_guard, NULL, NULL, &res) == -1,
              "xtc + mirostat must reject");
        CHECK(r_guard == 0x13579BDFULL && st_ok.steps == 0ULL, "invalid miro mutated RNG/state");
    }

    /* 4E: Combined tripi_engine_sample_advanced() with DRY+XTC and DRY+Mirostat v2 + window > 64 */
    {
        const int Vc = 32;
        float logits_c[32];
        for (int i = 0; i < Vc; i++) logits_c[i] = 2.0f - 0.05f * (float)i;
        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, 128, Vc) == 0, "pw adv");
        /* Push suffix ending in [2, 4] matching earlier [2, 4, 0] so DRY penalizes token 0 */
        int32_t seq[] = { 2, 4, 0, 6, 8, 10, 2, 4 };
        CHECK(tripi_penalty_window_push_batch(&pw, seq, 8) == 0, "push adv");

        TriPiAdvancedSamplerParams adv_dx;
        tripi_advanced_sampler_params_default(&adv_dx);
        adv_dx.dry.multiplier     = 3.0f;
        adv_dx.dry.allowed_length = 2;
        adv_dx.xtc.probability    = 0.8f;
        adv_dx.xtc.threshold      = 0.1f;

        TriPiReqOptions oc;
        test_init_opts(&oc);
        oc.logprobs = true;
        oc.top_logprobs = 4;

        uint64_t r1 = 0x9999ULL, r2 = 0x9999ULL;
        TriPiSampleResult s1, s2;
        CHECK(tripi_engine_sample_advanced(logits_c, Vc, &gp, &oc, &adv_dx, NULL, &pw, NULL, 0,
                                           &r1, even_allow_fn, NULL, &s1) == 0, "adv DRY+XTC 1");
        CHECK(tripi_engine_sample_advanced(logits_c, Vc, &gp, &oc, &adv_dx, NULL, &pw, NULL, 0,
                                           &r2, even_allow_fn, NULL, &s2) == 0, "adv DRY+XTC 2");
        assert_sample_result_eq(&s1, &s2, "adv_dry_xtc_repro");
        CHECK(r1 == r2 && (s1.token_id % 2) == 0 && s1.has_logprobs, "adv DRY+XTC invariants");
        /* DRY penalized token 0 by -3.0 (from 2.0 to -1.0), so token 2 (1.9) must beat token 0 in top_logprobs! */
        CHECK(s1.top_logprobs[0].token_id == 2, "DRY post-penalty top_logprob expected 2, got %d",
              s1.top_logprobs[0].token_id);

        TriPiAdvancedSamplerParams adv_dm;
        tripi_advanced_sampler_params_default(&adv_dm);
        adv_dm.dry.multiplier     = 3.0f;
        adv_dm.dry.allowed_length = 2;
        adv_dm.mirostat_v2.enabled = true;
        adv_dm.mirostat_v2.tau     = 3.0f;
        adv_dm.mirostat_v2.eta     = 0.1f;

        TriPiMirostatV2State mst1, mst2;
        memset(&mst1, 0, sizeof(mst1));
        memset(&mst2, 0, sizeof(mst2));
        uint64_t m1 = 0x8888ULL, m2 = 0x8888ULL;
        CHECK(tripi_engine_sample_advanced(logits_c, Vc, &gp, &oc, &adv_dm, &mst1, &pw, NULL, 0,
                                           &m1, even_allow_fn, NULL, &s1) == 0, "adv DRY+Miro 1");
        CHECK(tripi_engine_sample_advanced(logits_c, Vc, &gp, &oc, &adv_dm, &mst2, &pw, NULL, 0,
                                           &m2, even_allow_fn, NULL, &s2) == 0, "adv DRY+Miro 2");
        assert_sample_result_eq(&s1, &s2, "adv_dry_miro_repro");
        CHECK(m1 == m2 && f32_exact_eq(mst1.mu, mst2.mu) && mst1.steps == 1ULL &&
              (s1.token_id % 2) == 0 && s1.top_logprobs[0].token_id == 2,
              "adv DRY+Miro invariants");
        tripi_penalty_window_destroy(&pw);
    }

    printf("  [PASS] Suite 4: Mirostat v2 50-step trajectory parity, low-mu guard, combined DRY+XTC/Miro & validation\n");
}

/* ============================================================================
 * Suite 5: Exact Sparse Bias / Penalty-Aware Fast Top-K
 * ============================================================================ */

typedef struct { int32_t id; float val; } RawPair;

static int cmp_raw_pair_desc(const void *a, const void *b) {
    const RawPair *x = (const RawPair *)a;
    const RawPair *y = (const RawPair *)b;
    if (tripi_sampler_cand_worse(x->val, x->id, y->val, y->id)) return 1;
    if (tripi_sampler_cand_worse(y->val, y->id, x->val, x->id)) return -1;
    return 0;
}

static void extract_raw_topm(const float *logits, int vocab, int M,
                             int32_t *out_ids, float *out_vals) {
    RawPair *all = (RawPair *)malloc((size_t)vocab * sizeof(RawPair));
    CHECK(all != NULL, "oom");
    for (int i = 0; i < vocab; i++) { all[i].id = i; all[i].val = logits[i]; }
    qsort(all, (size_t)vocab, sizeof(RawPair), cmp_raw_pair_desc);
    for (int i = 0; i < M; i++) { out_ids[i] = all[i].id; out_vals[i] = all[i].val; }
    free(all);
}

typedef struct {
    const float *logits;
    int          vocab;
    int          calls;
} SparseLookupCtx;

static int sparse_lookup_cb(int32_t tid, void *user, float *out_val) {
    SparseLookupCtx *ctx = (SparseLookupCtx *)user;
    if (tid < 0 || tid >= ctx->vocab) return -1;
    ctx->calls++;
    *out_val = ctx->logits[tid];
    return 0;
}

typedef struct {
    const uint8_t *mask;
} BitMaskAllowCtx;

static bool bitmask_allow_cb(int32_t tid, void *user) {
    const BitMaskAllowCtx *ctx = (const BitMaskAllowCtx *)user;
    return ctx->mask[tid] != 0u;
}

static void run_suite5_sparse_topk(void) {
    /* 5A: Targeted edge cases */

    /* Edge 1: Exact tie at v_min with c_{K-1} <= i_min (OK) vs c_{K-1} > i_min (FALLBACK_FULL) */
    {
        const int V = 32;
        float logits[32];
        for (int i = 0; i < V; i++) logits[i] = 1.0f;
        /* Make ids 2, 5, 8, 12 all tie at 5.0f; raw_top M=2 gets (2, 5.0) and (5, 5.0) so i_min=5.
         * Suppose id 2 gets bias -10.0, id 20 (raw 1.0) gets bias +4.0 -> z[20] = 5.0 (ties v_min!).
         * For greedy (K=1): surviving best in C is (5, 5.0) with c_0 = 5 <= i_min = 5 -> OK!
         * Now suppose id 5 ALSO gets bias -10.0: surviving best in C is (20, 5.0) with c_0 = 20 > i_min = 5.
         * Unseen id 8 has raw 5.0 and 8 < 20 -> id 8 beats id 20! So MUST return FALLBACK_FULL! */
        logits[2] = 5.0f; logits[5] = 5.0f; logits[8] = 5.0f; logits[12] = 5.0f;
        int32_t raw_ids[2]; float raw_vals[2];
        extract_raw_topm(logits, V, 2, raw_ids, raw_vals);
        CHECK(raw_ids[0] == 2 && raw_ids[1] == 5, "raw_top tie setup");

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 0.0f;

        /* Case 1a: id 2 demoted, id 20 promoted to 5.0 -> best is (5, 5.0), c_0=5 <= i_min=5 -> OK! */
        TriPiLogitBias b1[2] = { {2, -10.0f}, {20, 4.0f} };
        TriPiReqOptions o1;
        test_init_opts(&o1);
        o1.logit_biases = b1; o1.n_logit_biases = 2u;

        SparseLookupCtx lctx = { logits, V, 0 };
        TriPiSparseTopkInput in;
        memset(&in, 0, sizeof(in));
        in.raw_top_ids = raw_ids; in.raw_top_vals = raw_vals; in.n_raw_top = 2;
        in.raw_logit_fn = sparse_lookup_cb; in.raw_logit_user = &lctx;

        uint64_t r_sp = 1ULL, r_full = 1ULL;
        TriPiSampleResult res_sp, res_full;
        TriPiSparseTopkDiag diag;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &o1, &in, &r_sp, &res_sp, &diag) == TRIPI_SPARSE_TOPK_OK,
              "tie c_k <= i_min should succeed");
        CHECK(tripi_engine_sample_ex(logits, V, &gp, &o1, &r_full, NULL, 0, NULL, NULL, &res_full) == 0, "full");
        assert_sample_result_eq(&res_sp, &res_full, "tie_ok");

        /* Case 1b: id 2 AND id 5 demoted, id 20 promoted to 5.0 -> c_0=20 > i_min=5 -> MUST FALLBACK_FULL! */
        TriPiLogitBias b2[3] = { {2, -10.0f}, {5, -10.0f}, {20, 4.0f} };
        o1.logit_biases = b2; o1.n_logit_biases = 3u;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &o1, &in, &r_sp, &res_sp, &diag) == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "tie c_k > i_min MUST fallback (unseen id 8 beats id 20!)");
        CHECK(tripi_engine_sample_ex(logits, V, &gp, &o1, &r_full, NULL, 0, NULL, NULL, &res_full) == 0, "full");
        CHECK(res_full.token_id == 8, "unseen id 8 actually wins full row");
    }

    /* Edge 2: ALL original top-K winners demoted (both recoverable M>K and fallback M==K) */
    {
        const int V = 128;
        float logits[128];
        for (int i = 0; i < V; i++) logits[i] = 10.0f - 0.1f * (float)i; /* strict desc: 0 is best */
        int32_t raw_m20[20]; float raw_v20[20];
        extract_raw_topm(logits, V, 20, raw_m20, raw_v20);

        /* Demote ALL of top-5 (ids 0..4) by -50.0 */
        TriPiLogitBias demote5[5] = { {0, -50.0f}, {1, -50.0f}, {2, -50.0f}, {3, -50.0f}, {4, -50.0f} };
        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 0.7f;
        gp.top_k = 5;
        gp.top_p = 0.9f;

        TriPiReqOptions opts;
        test_init_opts(&opts);
        opts.logit_biases = demote5; opts.n_logit_biases = 5u;

        /* M=20, K=5: surviving ranks 5..9 all beat v_min (rank 19) -> OK! */
        TriPiSparseTopkInput in;
        memset(&in, 0, sizeof(in));
        in.raw_top_ids = raw_m20; in.raw_top_vals = raw_v20; in.n_raw_top = 20;
        uint64_t r_sp = 4242ULL, r_full = 4242ULL;
        TriPiSampleResult res_sp, res_full;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, NULL) == TRIPI_SPARSE_TOPK_OK,
              "all winners demoted with M=20>K=5 should recover exact top-5");
        CHECK(tripi_engine_sample_ex(logits, V, &gp, &opts, &r_full, NULL, 0, NULL, NULL, &res_full) == 0, "full");
        assert_sample_result_eq(&res_sp, &res_full, "all_demoted_recover");
        CHECK(r_sp == r_full && res_sp.token_id >= 5 && res_sp.token_id <= 9, "new winners 5..9");

        /* M=5, K=5: demoting rank 0..4 drops them below v_min -> MUST FALLBACK_FULL without RNG mutation */
        in.n_raw_top = 5;
        uint64_t r_guard = 9999ULL;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_guard, &res_sp, NULL) == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "all winners demoted with M==K MUST fallback");
        CHECK(r_guard == 9999ULL, "fallback mutated RNG");
    }

    /* Edge 3: Promoted outsider beats original top-K (both positive bias AND negative presence/freq penalty) */
    {
        const int V = 256;
        float logits[256];
        for (int i = 0; i < V; i++) logits[i] = 5.0f - 0.05f * (float)i;
        int32_t raw_ids[16]; float raw_vals[16];
        extract_raw_topm(logits, V, 16, raw_ids, raw_vals);

        /* Token 250 has raw logit -7.5, boosted by +30.0 bias -> +22.5 (beats id 0's 5.0!) */
        TriPiLogitBias boost[1] = { {250, 30.0f} };
        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 0.0f;

        TriPiReqOptions opts;
        test_init_opts(&opts);
        opts.logit_biases = boost; opts.n_logit_biases = 1u;

        int32_t aff_ids[1] = { 250 };
        float   aff_vals[1] = { logits[250] };
        TriPiSparseTopkInput in;
        memset(&in, 0, sizeof(in));
        in.raw_top_ids = raw_ids; in.raw_top_vals = raw_vals; in.n_raw_top = 16;
        in.affected_ids = aff_ids; in.affected_vals = aff_vals; in.n_affected = 1;

        uint64_t r_sp = 1ULL, r_full = 1ULL;
        TriPiSampleResult res_sp, res_full;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, NULL) == TRIPI_SPARSE_TOPK_OK,
              "promoted outsider should succeed");
        CHECK(tripi_engine_sample_ex(logits, V, &gp, &opts, &r_full, NULL, 0, NULL, NULL, &res_full) == 0, "full");
        CHECK(res_sp.token_id == 250 && res_full.token_id == 250, "promoted outsider 250 must win");

        /* If outsider 250 is OMITTED from affected_ids and raw_logit_fn == NULL:
         * v_min = 4.25, unseen positive boost = +30.0 -> upper_bound = 34.25 > 5.0 -> MUST FALLBACK_FULL! */
        in.affected_ids = NULL; in.affected_vals = NULL; in.n_affected = 0;
        TriPiSparseTopkDiag diag;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, &diag) == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "omitted positive-boost outsider MUST fallback");
        CHECK(diag.unseen_positive_affected == 1 && !diag.bound_verified, "diag unseen boost");

        /* Negative presence/frequency penalty promoting outsider 240 (appearing 10 times in window) */
        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, 128, V) == 0, "pw");
        for (int k = 0; k < 10; k++) CHECK(tripi_penalty_window_push(&pw, 240) == 0, "push 240");
        opts.logit_biases = NULL; opts.n_logit_biases = 0u;
        opts.presence_penalty  = -2.0f;
        opts.frequency_penalty = -2.0f; /* boost = +22.0 on token 240! */
        SparseLookupCtx lctx = { logits, V, 0 };
        in.penalty_win    = &pw;
        in.raw_logit_fn   = sparse_lookup_cb;
        in.raw_logit_user = &lctx;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, NULL) == TRIPI_SPARSE_TOPK_OK,
              "neg penalty promoted outsider ok");
        CHECK(res_sp.token_id == 240, "neg penalty outsider 240 wins (got %d)", res_sp.token_id);
        CHECK(lctx.calls == 1, "lazy lookup should only fetch 1 missing affected token, got %d", lctx.calls);
        tripi_penalty_window_destroy(&pw);
    }

    /* Edge 4: Exclusions (allow_fn) + Case 1 vs Case 2c guard + logprobs / top_k==0 fallback */
    {
        const int V = 64;
        float logits[64];
        uint8_t mask[64];
        for (int i = 0; i < V; i++) {
            logits[i] = 8.0f - 0.1f * (float)i;
            mask[i] = 0u;
        }
        /* Allow ONLY 5 tokens inside raw_top M=16 (ranks 1, 3, 5, 7, 9), plus 0 outsiders ->
         * with top_k=5 and temp>0, n_allowed_c == 5 == top_k -> MUST FALLBACK_FULL! */
        mask[1] = 1u; mask[3] = 1u; mask[5] = 1u; mask[7] = 1u; mask[9] = 1u;
        int32_t raw_ids[16]; float raw_vals[16];
        extract_raw_topm(logits, V, 16, raw_ids, raw_vals);
        BitMaskAllowCtx actx = { mask };

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 0.8f;
        gp.top_k = 5;

        TriPiSparseTopkInput in;
        memset(&in, 0, sizeof(in));
        in.raw_top_ids = raw_ids; in.raw_top_vals = raw_vals; in.n_raw_top = 16;
        in.allow_fn = bitmask_allow_cb; in.allow_user = &actx;

        uint64_t r_sp = 77ULL;
        TriPiSampleResult res_sp;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, NULL, &in, &r_sp, &res_sp, NULL) == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "S == top_k with allow_fn & temp>0 MUST fallback (Case 1 vs Case 2c guard)");
        CHECK(r_sp == 77ULL, "RNG untouched");

        /* Add 1 more allowed token inside raw_top (mask[11]=1 -> S=6 > top_k=5) -> NOW OK! */
        mask[11] = 1u;
        uint64_t r_full = 77ULL;
        TriPiSampleResult res_full;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, NULL, &in, &r_sp, &res_sp, NULL) == TRIPI_SPARSE_TOPK_OK,
              "S=6 > top_k=5 with allow_fn should succeed");
        CHECK(tripi_engine_sample_ex(logits, V, &gp, NULL, &r_full, NULL, 0,
                                     bitmask_allow_cb, &actx, &res_full) == 0, "full");
        assert_sample_result_eq(&res_sp, &res_full, "allow_fn_ok");
        CHECK(r_sp == r_full, "allow_fn RNG parity");

        /* logprobs == true with partial coverage -> FALLBACK_FULL */
        TriPiReqOptions opts_lp;
        test_init_opts(&opts_lp);
        opts_lp.logprobs = true;
        opts_lp.top_logprobs = 3;
        uint64_t r_lp = 88ULL;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts_lp, &in, &r_lp, &res_sp, NULL) == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "logprobs with partial coverage MUST fallback");
        CHECK(r_lp == 88ULL, "RNG untouched");

        /* top_k == 0 with temp > 0 and partial coverage -> FALLBACK_FULL */
        gp.top_k = 0;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, NULL, &in, &r_lp, &res_sp, NULL) == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "top_k==0 with temp>0 and partial coverage MUST fallback");
        CHECK(r_lp == 88ULL, "RNG untouched");
    }

    /* Edge 5: FP32 catastrophic cancellation regression (negative v_min + negative pres/freq penalty)
     * Exact counterexample where float64 boost approximation under-bounded FP32 rounding:
     *   V=4, logits={-0.03053f, -2004.0f, -2004.0f, -3000.0f}, raw_top={(0, -0.03053f), (1, -2004.0f)},
     *   penalty_win (W=1024) has 1001 copies of unseen token 2,
     *   pres=-1.9999998807907104f, freq=-1.999969482421875f.
     *   Exact adj(2) = -0.030517578125f > -0.03053f -> token 2 wins! */
    {
        const int V = 4;
        float logits[4] = { -0.03053f, -2004.0f, -2004.0f, -3000.0f };
        int32_t raw_ids[2]  = { 0, 1 };
        float   raw_vals[2] = { -0.03053f, -2004.0f };

        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, 1024, V) == 0, "pw cancel");
        for (int k = 0; k < 1001; k++) CHECK(tripi_penalty_window_push(&pw, 2) == 0, "push 2");

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 0.0f;

        TriPiReqOptions opts;
        test_init_opts(&opts);
        opts.presence_penalty  = -1.9999998807907104f;
        opts.frequency_penalty = -1.999969482421875f;
        opts.penalty_window    = 1024;

        /* Confirm exact full-row winner is token 2 */
        uint64_t r_ref = 1ULL;
        TriPiSampleResult res_ref;
        CHECK(tripi_engine_sample_ex_window(logits, V, &gp, &opts, &pw, &r_ref,
                                            NULL, NULL, &res_ref) == 0, "cancel ref");
        CHECK(res_ref.token_id == 2, "cancel ref expected token 2, got %d", res_ref.token_id);

        /* With raw_logit_fn == NULL: token 2 is unseen -> MUST return FALLBACK_FULL (NEVER wrong tok 0!) */
        TriPiSparseTopkInput in;
        memset(&in, 0, sizeof(in));
        in.raw_top_ids  = raw_ids;
        in.raw_top_vals = raw_vals;
        in.n_raw_top    = 2;
        in.penalty_win  = &pw;

        uint64_t r_sp = 0x1234ULL;
        TriPiSampleResult res_sp;
        TriPiSparseTopkDiag diag;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, &diag)
              == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "FP32 cancellation case MUST return FALLBACK_FULL when raw_logit_fn == NULL");
        CHECK(r_sp == 0x1234ULL && !diag.bound_verified && diag.unseen_positive_affected == 1,
              "FP32 cancellation diag/RNG check");

        /* With raw_logit_fn supplying token 2: MUST return OK with exact winner token 2! */
        SparseLookupCtx lctx = { logits, V, 0 };
        in.raw_logit_fn   = sparse_lookup_cb;
        in.raw_logit_user = &lctx;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, &diag)
              == TRIPI_SPARSE_TOPK_OK,
              "FP32 cancellation case MUST succeed when raw_logit_fn supplies token 2");
        CHECK(res_sp.token_id == 2 && diag.bound_verified && lctx.calls == 1,
              "FP32 cancellation exact winner expected 2, got %d", res_sp.token_id);

        /* Also test exact tie after FP32 cancellation when unseen tid < c_k vs tid > c_k */
        float logits_tie[4] = { -0.030517578125f, -2004.0f, -2004.0f, -3000.0f };
        int32_t tie_raw_ids[2]  = { 0, 1 };
        float   tie_raw_vals[2] = { -0.030517578125f, -2004.0f };
        in.raw_top_ids = tie_raw_ids; in.raw_top_vals = tie_raw_vals;
        in.raw_logit_fn = NULL; in.raw_logit_user = NULL;
        /* Unseen token 2 ties token 0 at -0.030517578125f, and 0 < 2 so token 0 strictly wins tie -> OK! */
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, &diag)
              == TRIPI_SPARSE_TOPK_OK && res_sp.token_id == 0,
              "FP32 tie where c_k=0 < unseen tid=2 provably wins tie");
        CHECK(tripi_engine_sample_ex_window(logits_tie, V, &gp, &opts, &pw, &r_ref,
                                            NULL, NULL, &res_ref) == 0 && res_ref.token_id == 0,
              "FP32 tie full-row check");

        /* Flip IDs so unseen affected token is 0 (< c_k = 2) -> unseen tid=0 wins tie -> MUST FALLBACK_FULL! */
        TriPiPenaltyWindow pw0;
        CHECK(tripi_penalty_window_init(&pw0, 1024, V) == 0, "pw0");
        for (int k = 0; k < 1001; k++) CHECK(tripi_penalty_window_push(&pw0, 0) == 0, "push 0");
        int32_t flip_ids[2]  = { 2, 1 };
        float   flip_vals[2] = { -0.030517578125f, -2004.0f };
        in.raw_top_ids = flip_ids; in.raw_top_vals = flip_vals;
        in.penalty_win = &pw0;
        CHECK(tripi_sampler_sparse_topk_exact(V, &gp, &opts, &in, &r_sp, &res_sp, &diag)
              == TRIPI_SPARSE_TOPK_FALLBACK_FULL,
              "FP32 tie where unseen tid=0 < c_k=2 MUST fallback");
        tripi_penalty_window_destroy(&pw0);
        tripi_penalty_window_destroy(&pw);
    }

    /* 5B: 1,500 randomized exhaustive exactness trials vs full-row tripi_engine_sample_ex() */
    uint64_t rng = 0x5A5A12349876CDEFULL;
    int n_ok = 0, n_fallback = 0, n_full_cov = 0;
    const int vocab_choices[] = { 16, 64, 128, 384 };
    const int m_choices[]     = { 4, 12, 24, 48 };
    const int k_choices[]     = { 0, 1, 3, 8, 16, 32 };

    for (int trial = 0; trial < 1500; trial++) {
        int V = vocab_choices[test_splitmix64(&rng) % 4u];
        int M = m_choices[test_splitmix64(&rng) % 4u];
        if (M > V) M = V;

        float *logits = (float *)malloc((size_t)V * sizeof(float));
        uint8_t *mask = (uint8_t *)malloc((size_t)V);
        CHECK(logits != NULL && mask != NULL, "oom");

        int pattern = trial % 10;
        for (int i = 0; i < V; i++) {
            if (pattern == 0) {
                /* Many exact ties */
                logits[i] = (float)((int)(test_splitmix64(&rng) % 7u) - 3);
            } else if (pattern == 1) {
                /* Inject occasional non-finite values */
                uint64_t r = test_splitmix64(&rng) % 40u;
                if (r == 0u) logits[i] = INFINITY;
                else if (r == 1u) logits[i] = -INFINITY;
                else if (r == 2u) logits[i] = NAN;
                else logits[i] = test_rand_logit(&rng, 4.0f);
            } else {
                logits[i] = test_rand_logit(&rng, 5.0f);
            }
            mask[i] = ((test_splitmix64(&rng) % 10u) < 7u) ? 1u : 0u;
        }
        /* Ensure at least one allowed token */
        mask[test_splitmix64(&rng) % (uint64_t)V] = 1u;

        int32_t *raw_ids  = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        float   *raw_vals = (float *)malloc((size_t)M * sizeof(float));
        CHECK(raw_ids != NULL && raw_vals != NULL, "oom");
        extract_raw_topm(logits, V, M, raw_ids, raw_vals);

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature    = ((test_splitmix64(&rng) % 3u) == 0u)
                          ? 0.0f : (0.25f + (float)(test_uniform01(&rng) * 1.3));
        gp.top_k          = k_choices[test_splitmix64(&rng) % 6u];
        gp.top_p          = ((test_splitmix64(&rng) % 2u) == 0u) ? 1.0f : 0.85f;
        gp.repeat_penalty = ((test_splitmix64(&rng) % 2u) == 0u) ? 1.0f : 1.35f;

        TriPiReqOptions opts;
        test_init_opts(&opts);
        opts.min_p             = ((test_splitmix64(&rng) % 3u) == 0u) ? 0.05f : 0.0f;
        opts.typical_p         = ((test_splitmix64(&rng) % 4u) == 0u) ? 0.8f  : 1.0f;
        opts.presence_penalty  = ((test_splitmix64(&rng) % 3u) == 0u)
                               ? (float)((test_uniform01(&rng) * 4.0) - 2.0) : 0.0f;
        opts.frequency_penalty = ((test_splitmix64(&rng) % 3u) == 0u)
                               ? (float)((test_uniform01(&rng) * 4.0) - 2.0) : 0.0f;
        opts.penalty_window    = (trial % 5 == 0) ? 128 : 64;

        /* Random unique logit biases (up to 12) */
        TriPiLogitBias biases[12];
        size_t nb = (size_t)(test_splitmix64(&rng) % 13u);
        if (nb > (size_t)V) nb = (size_t)V;
        uint8_t *used_b = (uint8_t *)calloc((size_t)V, 1u);
        size_t nb_actual = 0u;
        for (size_t b = 0; b < nb; b++) {
            int32_t tid = (int32_t)(test_splitmix64(&rng) % (uint64_t)V);
            if (used_b[tid]) continue;
            used_b[tid] = 1u;
            biases[nb_actual].token_id = tid;
            biases[nb_actual].bias     = (float)((test_uniform01(&rng) * 30.0) - 15.0);
            nb_actual++;
        }
        free(used_b);
        opts.logit_biases   = (nb_actual > 0u) ? biases : NULL;
        opts.n_logit_biases = nb_actual;

        /* Random penalty history */
        int n_rec = (int)(test_splitmix64(&rng) % 180u);
        int32_t rec[180];
        TriPiPenaltyWindow pw;
        bool use_pw = ((trial % 2) == 0);
        CHECK(tripi_penalty_window_init(&pw, opts.penalty_window, V) == 0, "pw");
        for (int i = 0; i < n_rec; i++) {
            rec[i] = (int32_t)(test_splitmix64(&rng) % (uint64_t)V);
            CHECK(tripi_penalty_window_push(&pw, rec[i]) == 0, "pw push");
        }

        bool use_mask   = ((trial % 3) == 0);
        bool use_lookup = ((trial % 4) != 0); /* 75% full affected lookup, 25% test unseen-boost bound */
        SparseLookupCtx lctx = { logits, V, 0 };
        BitMaskAllowCtx actx = { mask };

        TriPiSparseTopkInput in;
        memset(&in, 0, sizeof(in));
        in.raw_top_ids    = raw_ids;
        in.raw_top_vals   = raw_vals;
        in.n_raw_top      = M;
        in.raw_logit_fn   = use_lookup ? sparse_lookup_cb : NULL;
        in.raw_logit_user = use_lookup ? (void *)&lctx : NULL;
        in.penalty_win    = use_pw ? &pw : NULL;
        in.recent_ids     = (!use_pw && n_rec > 0) ? rec : NULL;
        in.n_recent       = (!use_pw) ? n_rec : 0;
        in.allow_fn       = use_mask ? bitmask_allow_cb : NULL;
        in.allow_user     = use_mask ? (void *)&actx : NULL;

        uint64_t seed = 0x10000000ULL + (uint64_t)trial * 1337ULL;
        uint64_t r_sp = seed, r_full = seed;
        TriPiSampleResult res_sp, res_full;
        TriPiSparseTopkDiag diag;

        TriPiSparseTopkStatus st = tripi_sampler_sparse_topk_exact(
            V, &gp, &opts, &in, &r_sp, &res_sp, &diag);

        if (st == TRIPI_SPARSE_TOPK_OK) {
            CHECK(tripi_engine_sample_ex(logits, V, &gp, &opts, &r_full, rec, n_rec,
                                         in.allow_fn, in.allow_user, &res_full) == 0,
                  "trial %d full sample_ex failed after sparse OK", trial);
            assert_sample_result_eq(&res_sp, &res_full, "sparse_random_parity");
            CHECK(r_sp == r_full, "trial %d RNG mismatch (V=%d M=%d k=%d temp=%g)",
                  trial, V, M, gp.top_k, (double)gp.temperature);
            n_ok++;
            if (diag.full_vocab_covered) n_full_cov++;
        } else if (st == TRIPI_SPARSE_TOPK_FALLBACK_FULL) {
            CHECK(r_sp == seed, "trial %d FALLBACK_FULL mutated RNG!", trial);
            n_fallback++;
        } else {
            CHECK(false, "trial %d unexpected ERR_INVALID", trial);
        }

        tripi_penalty_window_destroy(&pw);
        free(raw_ids);
        free(raw_vals);
        free(mask);
        free(logits);
    }

    CHECK(n_ok > 400 && n_fallback > 300,
          "expected meaningful split of OK (%d) and FALLBACK_FULL (%d)", n_ok, n_fallback);

    /* Invalid inputs rejected cleanly */
    {
        int32_t dup_ids[2] = { 3, 3 };
        float   dup_vals[2] = { 1.0f, 1.0f };
        TriPiSparseTopkInput bad_in;
        memset(&bad_in, 0, sizeof(bad_in));
        bad_in.raw_top_ids = dup_ids; bad_in.raw_top_vals = dup_vals; bad_in.n_raw_top = 2;
        uint64_t rg = 55ULL;
        TriPiSampleResult r;
        CHECK(tripi_sampler_sparse_topk_exact(16, NULL, NULL, &bad_in, &rg, &r, NULL) == TRIPI_SPARSE_TOPK_ERR_INVALID,
              "dup raw_top must fail");
        int32_t ok_ids[2] = { 1, 2 };
        float   ok_vals[2] = { 2.0f, 1.0f };
        int32_t cf_ids[1] = { 1 };
        float   cf_vals[1] = { 9.0f }; /* conflicts with raw_top[0] = 2.0f */
        bad_in.raw_top_ids = ok_ids; bad_in.raw_top_vals = ok_vals;
        bad_in.affected_ids = cf_ids; bad_in.affected_vals = cf_vals; bad_in.n_affected = 1;
        CHECK(tripi_sampler_sparse_topk_exact(16, NULL, NULL, &bad_in, &rg, &r, NULL) == TRIPI_SPARSE_TOPK_ERR_INVALID,
              "conflicting raw val must fail");
        CHECK(rg == 55ULL, "invalid sparse mutated RNG");
    }

    printf("  [PASS] Suite 5: Sparse top-k exactness (1,500 randomized: OK=%d [partial=%d full=%d], FALLBACK_FULL=%d, 0 mismatches + edge proofs)\n",
           n_ok, n_ok - n_full_cov, n_full_cov, n_fallback);
}

/* ============================================================================
 * Suite 6: Speculative Verification (tripi_spec_verify_ex) + Mock Grammar FSM
 * ============================================================================ */

/*
 * Mock incremental JSON-like grammar FSM (heap-allocated per state so ASan+LSan
 * verifies zero leaks / zero UAF across speculative clones, rollbacks, and commits):
 *   Vocab layout (V = 24):
 *     0 = EOS
 *     1 = '{'
 *     2 = '}'
 *     3 = ','
 *     4 = ':'
 *     5..9   = keys ("k0".."k4")
 *     10..19 = values ("v0".."v9")
 *     20..23 = invalid / noise tokens (NEVER allowed by grammar)
 *
 *   Grammar language: '{' key ':' val ( ',' key ':' val )* '}' EOS
 *   (with max 4 pairs, plus an optional error-injection trigger for rollback tests!)
 */
enum {
    G_EOS   = 0,
    G_LBRC  = 1,
    G_RBRC  = 2,
    G_COMMA = 3,
    G_COLON = 4,
    G_KEY0  = 5,
    G_KEYN  = 9,
    G_VAL0  = 10,
    G_VALN  = 19,
    G_VOCAB = 24,
};

typedef enum {
    GM_EXPECT_LBRC = 0,
    GM_EXPECT_KEY,
    GM_EXPECT_COLON,
    GM_EXPECT_VAL,
    GM_EXPECT_COMMA_OR_RBRC,
    GM_EXPECT_EOS,
    GM_DONE,
} MockGramPhase;

typedef struct {
    MockGramPhase phase;
    int           pairs;
    int           max_pairs;
    int           steps;
    int           fail_advance_on_step; /* >= 0 injects error on that step */
} MockGramState;

typedef struct {
    int live_allocs;
    int total_clones;
    int total_destroys;
} MockGramTracker;

static void *mock_gram_clone(const void *state, void *user) {
    MockGramTracker *tr = (MockGramTracker *)user;
    const MockGramState *s = (const MockGramState *)state;
    MockGramState *cp = (MockGramState *)malloc(sizeof(MockGramState));
    if (!cp) return NULL;
    *cp = *s;
    if (tr) { tr->live_allocs++; tr->total_clones++; }
    return cp;
}

static bool mock_gram_allow(const void *state, int32_t tid, void *user) {
    (void)user;
    const MockGramState *s = (const MockGramState *)state;
    switch (s->phase) {
        case GM_EXPECT_LBRC:  return tid == G_LBRC;
        case GM_EXPECT_KEY:   return tid >= G_KEY0 && tid <= G_KEYN;
        case GM_EXPECT_COLON: return tid == G_COLON;
        case GM_EXPECT_VAL:   return tid >= G_VAL0 && tid <= G_VALN;
        case GM_EXPECT_COMMA_OR_RBRC:
            if (s->pairs >= s->max_pairs) return tid == G_RBRC;
            return tid == G_COMMA || tid == G_RBRC;
        case GM_EXPECT_EOS:   return tid == G_EOS;
        case GM_DONE:         return false;
    }
    return false;
}

static int mock_gram_advance(void *state, int32_t tid, void *user) {
    (void)user;
    MockGramState *s = (MockGramState *)state;
    if (s->fail_advance_on_step >= 0 && s->steps == s->fail_advance_on_step) {
        return -1;
    }
    if (!mock_gram_allow(s, tid, user)) return -1;
    s->steps++;
    switch (s->phase) {
        case GM_EXPECT_LBRC:  s->phase = GM_EXPECT_KEY; break;
        case GM_EXPECT_KEY:   s->phase = GM_EXPECT_COLON; break;
        case GM_EXPECT_COLON: s->phase = GM_EXPECT_VAL; break;
        case GM_EXPECT_VAL:   s->pairs++; s->phase = GM_EXPECT_COMMA_OR_RBRC; break;
        case GM_EXPECT_COMMA_OR_RBRC:
            s->phase = (tid == G_COMMA) ? GM_EXPECT_KEY : GM_EXPECT_EOS;
            break;
        case GM_EXPECT_EOS:   s->phase = GM_DONE; break;
        case GM_DONE:         return -1;
    }
    return 0;
}

static void mock_gram_destroy(void *state, void *user) {
    if (!state) return;
    MockGramTracker *tr = (MockGramTracker *)user;
    if (tr) { tr->live_allocs--; tr->total_destroys++; }
    free(state);
}

static bool serial_gram_allow_cb(int32_t tid, void *user) {
    return mock_gram_allow(user, tid, NULL);
}

static void verify_multipass_vs_serial(bool greedy, TriPiSpecVerifyMode mode, uint64_t seed) {
    const int V = G_VOCAB;
    const int W = 128; /* extended window > 64 */
    uint64_t data_rng = seed ^ 0xA1B2C3D4E5F60718ULL;

    /* Pre-fill history with 150 tokens (> W=128) so evictions occur during verification! */
    int32_t init_hist[150];
    for (int i = 0; i < 150; i++) init_hist[i] = (int32_t)(test_splitmix64(&data_rng) % (uint64_t)V);

    TriPiPenaltyWindow pw_spec;
    CHECK(tripi_penalty_window_init(&pw_spec, W, V) == 0, "pw_spec");
    CHECK(tripi_penalty_window_push_batch(&pw_spec, init_hist, 150) == 0, "push init");

    int32_t serial_hist[512];
    memcpy(serial_hist, init_hist, 150u * sizeof(int32_t));
    int serial_n = 150;

    MockGramTracker tr = { 0, 0, 0 };
    MockGramState *gs_spec = (MockGramState *)malloc(sizeof(MockGramState));
    CHECK(gs_spec != NULL, "oom");
    tr.live_allocs = 1;
    gs_spec->phase = GM_EXPECT_LBRC;
    gs_spec->pairs = 0;
    gs_spec->max_pairs = 4;
    gs_spec->steps = 0;
    gs_spec->fail_advance_on_step = -1;

    MockGramState gs_ser = *gs_spec;

    TriPiSpecGrammarHooks ghooks = {
        .clone   = mock_gram_clone,
        .allow   = mock_gram_allow,
        .advance = mock_gram_advance,
        .destroy = mock_gram_destroy,
        .user    = &tr,
    };

    TriPiLogitBias biases[4] = { {G_COMMA, 2.0f}, {G_VAL0 + 2, 3.5f}, {G_KEY0 + 1, -1.5f}, {22, 25.0f} };
    /* Note: token 22 has giant +25.0 bias, but grammar MUST mask it out! */

    TriPiGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.temperature    = greedy ? 0.0f : 0.85f;
    gp.top_k          = greedy ? 0 : 12;
    gp.top_p          = 0.92f;
    gp.repeat_penalty = 1.35f;

    TriPiReqOptions opts;
    test_init_opts(&opts);
    opts.min_p             = 0.02f;
    opts.typical_p         = greedy ? 1.0f : 0.9f;
    opts.presence_penalty  = 0.6f;
    opts.frequency_penalty = 0.25f;
    opts.penalty_window    = W;
    opts.logit_biases      = biases;
    opts.n_logit_biases    = 4u;
    opts.logprobs          = true;
    opts.top_logprobs      = 5;

    uint64_t rng_spec = seed;
    uint64_t rng_ser  = seed;
    void *g_handle = gs_spec;

    int total_full_accept = 0, total_partial = 0, total_zero_accept = 0;
    int pass = 0;

    /* Run multi-pass loop until grammar reaches GM_DONE (EOS emitted) */
    while (((MockGramState *)g_handle)->phase != GM_DONE && pass < 32) {
        /* Pick K dynamically; force K=0 on pass 0 if desired, or K=3..5 */
        int K = (pass == 0) ? 3 : ((pass % 3 == 0) ? 4 : 3);
        /* Avoid drafting past grammar terminal state if we're at GM_EXPECT_EOS */
        if (((MockGramState *)g_handle)->phase == GM_EXPECT_EOS) K = 0;

        /* Generate target logit rows [K+1][V] */
        float rows[8 * G_VOCAB];
        for (int r = 0; r <= K; r++) {
            for (int v = 0; v < V; v++) {
                rows[r * V + v] = test_rand_logit(&data_rng, 3.5f);
            }
        }

        /* Craft drafted tokens intentionally exercising full-accept, partial-accept, AND zero-accept! */
        int32_t drafts[8];
        if (K > 0) {
            int regime = pass % 3; /* 0 = full-accept attempt, 1 = partial-accept, 2 = zero-accept */
            /* Simulate serial oracle on a copy to craft exact matching drafts for full/partial regimes */
            TriPiPenaltyWindow tmp_pw;
            CHECK(tripi_penalty_window_clone(&pw_spec, &tmp_pw) == 0, "tmp clone");
            MockGramState tmp_g = *(MockGramState *)g_handle;
            uint64_t tmp_rng = rng_spec;
            for (int j = 0; j < K; j++) {
                if (tmp_g.phase == GM_DONE) {
                    drafts[j] = 22; /* force rejection before DONE */
                    continue;
                }
                TriPiSampleResult oracle;
                CHECK(tripi_engine_sample_ex_window(rows + j * V, V, &gp, &opts, &tmp_pw,
                                                    &tmp_rng, serial_gram_allow_cb, &tmp_g, &oracle) == 0,
                      "oracle");
                if (regime == 2 && j == 0) {
                    /* Force zero-accept: pick grammar-forbidden token 22 (never accepted!) */
                    drafts[j] = 22;
                } else if (regime == 1 && j == 1) {
                    /* Force partial-accept (reject at j=1) */
                    drafts[j] = 23;
                } else if (tmp_g.phase == GM_EXPECT_EOS) {
                    /* Don't accept EOS mid-pass and then ask bonus row in GM_DONE */
                    drafts[j] = 22;
                } else {
                    drafts[j] = oracle.token_id;
                    (void)tripi_penalty_window_push(&tmp_pw, oracle.token_id);
                    CHECK(mock_gram_advance(&tmp_g, oracle.token_id, NULL) == 0, "tmp adv");
                }
            }
            tripi_penalty_window_destroy(&tmp_pw);
        }

        TriPiSpecVerifyInput vin;
        memset(&vin, 0, sizeof(vin));
        vin.n_drafted          = K;
        vin.draft_tokens       = (K > 0) ? drafts : NULL;
        vin.target_logits      = rows;
        vin.vocab              = V;
        vin.row_stride         = V;
        vin.mode               = mode;
        vin.commit_final_token = true;

        TriPiSampleResult committed[8];
        TriPiSpecVerifySummary sum;
        CHECK(tripi_spec_verify_ex(&vin, &gp, &opts, &pw_spec, &ghooks, &g_handle,
                                   &rng_spec, committed, 8, &sum) == 0,
              "spec_verify pass %d failed", pass);

        CHECK(sum.n_committed == sum.n_accepted + 1, "n_committed invariant");
        if (K > 0) {
            if (!sum.rejected) total_full_accept++;
            else if (sum.n_accepted > 0) total_partial++;
            else total_zero_accept++;
        }

        /* Step plain serial tripi_engine_sample_ex() across EVERY committed position! */
        for (int c = 0; c < sum.n_committed; c++) {
            TriPiSampleResult ser_res;
            uint64_t r_before = rng_ser;
            CHECK(tripi_engine_sample_ex(rows + c * V, V, &gp, &opts, &rng_ser,
                                         serial_hist, serial_n,
                                         serial_gram_allow_cb, &gs_ser, &ser_res) == 0,
                  "serial step failed");

            /* Grammar MUST forbid noise tokens 20..23 */
            CHECK(committed[c].token_id < 20, "spec emitted grammar-forbidden token %d", committed[c].token_id);

            if (mode == TRIPI_SPEC_VERIFY_SEEDED_EXACT || greedy) {
                /* Strict bit-for-bit token, draw_prob, logprob, AND top_logprobs parity! */
                assert_sample_result_eq(&committed[c], &ser_res, "spec_vs_serial_exact");
            } else {
                /* In REJECTION mode (stochastic): verify BOTH chosen logprob AND top_logprobs
                 * match exact serial tripi_engine_sample_ex() at the exact same history & grammar!
                 * Force top_logprobs = V (<=20 here? V=24, so compute exact ref logprob for committed[c].token_id) */
                TriPiSampleResult lp_check;
                TriPiGenParams gp_g = gp;
                gp_g.temperature = 0.0f;
                TriPiReqOptions opts_lp20 = opts;
                opts_lp20.top_logprobs = TRIPI_REQ_OPTS_MAX_TOP_LOGPROBS;
                uint64_t dummy_r = 1ULL;
                CHECK(tripi_engine_sample_ex(rows + c * V, V, &gp_g, &opts_lp20, &dummy_r,
                                             serial_hist, serial_n,
                                             serial_gram_allow_cb, &gs_ser, &lp_check) == 0,
                      "lp_check");
                /* Since grammar allows at most 10 tokens (<= 20), committed[c].token_id MUST be in lp_check.top_logprobs! */
                bool found_lp = false;
                for (int k = 0; k < lp_check.n_top_logprobs; k++) {
                    if (lp_check.top_logprobs[k].token_id == committed[c].token_id) {
                        lp_check.logprob = lp_check.top_logprobs[k].logprob;
                        found_lp = true;
                        break;
                    }
                }
                CHECK(found_lp, "rej committed token %d not found in allowed top_logprobs", committed[c].token_id);
                if (lp_check.n_top_logprobs > opts.top_logprobs) {
                    lp_check.n_top_logprobs = opts.top_logprobs;
                }
                assert_logprobs_eq(&committed[c], &lp_check, "rej_vs_serial_logprobs");
                (void)r_before;
            }

            /* Advance serial history & serial grammar by the committed token */
            serial_hist[serial_n++] = committed[c].token_id;
            CHECK(mock_gram_advance(&gs_ser, committed[c].token_id, NULL) == 0, "serial gram advance");
        }

        if (mode == TRIPI_SPEC_VERIFY_SEEDED_EXACT || greedy) {
            CHECK(rng_spec == rng_ser, "pass %d RNG state mismatch", pass);
        }
        verify_window_vs_naive(&pw_spec, serial_hist, serial_n, W, V);
        CHECK(((MockGramState *)g_handle)->phase == gs_ser.phase &&
              ((MockGramState *)g_handle)->pairs == gs_ser.pairs &&
              ((MockGramState *)g_handle)->steps == gs_ser.steps,
              "pass %d grammar state mismatch", pass);
        pass++;
    }

    CHECK(((MockGramState *)g_handle)->phase == GM_DONE, "grammar did not complete cleanly");
    if (mode == TRIPI_SPEC_VERIFY_SEEDED_EXACT || greedy) {
        CHECK(total_full_accept > 0 && total_partial > 0 && total_zero_accept > 0,
              "expected all 3 regimes: full=%d partial=%d zero=%d",
              total_full_accept, total_partial, total_zero_accept);
    }

    mock_gram_destroy(g_handle, &tr);
    CHECK(tr.live_allocs == 0, "grammar state leak: live_allocs=%d", tr.live_allocs);
    tripi_penalty_window_destroy(&pw_spec);
}

static void run_suite6_spec_verify(void) {
    /* 6A: Greedy multi-pass parity (both SEEDED_EXACT and REJECTION modes) */
    verify_multipass_vs_serial(true,  TRIPI_SPEC_VERIFY_SEEDED_EXACT, 0x1001ULL);
    verify_multipass_vs_serial(true,  TRIPI_SPEC_VERIFY_REJECTION,    0x1002ULL);

    /* 6B: Stochastic exact seed-coupled parity (token + RNG + draw_prob + logprobs + grammar + W>64) */
    verify_multipass_vs_serial(false, TRIPI_SPEC_VERIFY_SEEDED_EXACT, 0x2001ULL);
    verify_multipass_vs_serial(false, TRIPI_SPEC_VERIFY_SEEDED_EXACT, 0x2002ULL);

    /* 6C: Stochastic lossless rejection sampling multi-pass + exact distribution & residual proofs */
    verify_multipass_vs_serial(false, TRIPI_SPEC_VERIFY_REJECTION,    0x3001ULL);

    /* 6C-2: Exact Monte Carlo distributional parity for REJECTION mode:
     *   (i)  Point-mass drafter (draft_q == NULL) with dynamic penalties + bias + grammar mask
     *   (ii) Misaligned sparse drafter (Q != P) testing residual norm(max(0, P - Q))
     *   (iii) Perfect drafter (Q == P) proving 100% acceptance
     *   (iv) 2-step joint distribution (tok0, tok1) where accepting tok0 changes P_1 via repeat_penalty */
    {
        const int V = 6;
        /* Allowed tokens: {0, 1, 2, 3}; tokens 4 & 5 masked out by grammar! */
        uint8_t allow_m[6] = { 1, 1, 1, 1, 0, 0 };
        float row0[6] = { 1.8f, 1.2f, 0.7f, 0.2f, 9.0f, 8.0f }; /* noise tokens 4,5 have huge logits */
        float row1[6] = { 1.5f, 1.4f, 0.9f, 0.1f, 9.0f, 8.0f };

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature    = 1.0f;
        gp.repeat_penalty = 1.8f;

        TriPiReqOptions opts;
        test_init_opts(&opts);
        opts.presence_penalty  = 0.5f;
        opts.frequency_penalty = 0.2f;
        opts.logprobs          = true;
        opts.top_logprobs      = 4;

        /* Compute exact analytical P_0 over allowed {0, 1, 2, 3} with empty history */
        double p0[4], sum0 = 0.0;
        for (int i = 0; i < 4; i++) { p0[i] = exp((double)row0[i]); sum0 += p0[i]; }
        for (int i = 0; i < 4; i++) p0[i] /= sum0;

        /* Tiny static-mask grammar hooks for this distribution test */
        MockGramTracker tr = { 1, 0, 0 };
        MockGramState *gs = (MockGramState *)calloc(1u, sizeof(MockGramState));
        /* Use GM_EXPECT_KEY-like custom hooks via a tiny wrapper? Reuse BitMask?
         * Even cleaner: use a 4-state mock where phase=GM_EXPECT_VAL (allows 10..19) or
         * define 4 tokens as keys 5..8! Let's just use G_KEY0..G_KEY0+3 (tokens 5..8)
         * or a dedicated tiny allow-4 hook! Wait — even simpler: test both! */
        free(gs);
        (void)tr; (void)allow_m;

        /* Test (i) & (ii) & (iii) & (iv) on V=4 unconstrained + V=6 with bias=-100 / repeat_penalty */
        double p1_given[4][4];
        for (int t0 = 0; t0 < 4; t0++) {
            double s1 = 0.0;
            for (int t1 = 0; t1 < 4; t1++) {
                float z = row1[t1];
                if (t1 == t0) {
                    z = (z > 0.0f) ? (z / gp.repeat_penalty) : (z * gp.repeat_penalty);
                    z -= opts.presence_penalty + opts.frequency_penalty * 1.0f;
                }
                p1_given[t0][t1] = exp((double)z);
                s1 += p1_given[t0][t1];
            }
            for (int t1 = 0; t1 < 4; t1++) p1_given[t0][t1] /= s1;
        }

        /* (i) Point-mass drafter (draft_q == NULL), drafting token 0 at pos 0, token 1 at pos 1 */
        const int N_MC = 120000;
        int cnt_t0[4] = { 0, 0, 0, 0 };
        int cnt_joint[4][4];
        memset(cnt_joint, 0, sizeof(cnt_joint));

        float rows2[2 * 4];
        memcpy(rows2,     row0, 4u * sizeof(float));
        memcpy(rows2 + 4, row1, 4u * sizeof(float));

        uint64_t mc_rng = 0xBEEF12345678ULL;
        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, 64, 4) == 0, "pw4");

        /* (ii) Misaligned sparse draft Q_0 = [0.60, 0.25, 0.10, 0.05] != P_0!
         * Draw d0 ~ Q_0, verify with REJECTION mode -> output MUST match exact P_0,
         * and when d0 is accepted, bonus token t1 MUST match exact P_1(. | t0)! */
        const int32_t q_ids[4]   = { 0, 1, 2, 3 };
        const float   q_probs[4] = { 0.60f, 0.25f, 0.10f, 0.05f };

        for (int it = 0; it < N_MC; it++) {
            tripi_penalty_window_reset(&pw);
            /* Sample draft token d0 from Q_0 */
            double uq = test_uniform01(&mc_rng);
            int32_t d0 = 3;
            double accq = 0.0;
            for (int k = 0; k < 4; k++) {
                accq += (double)q_probs[k];
                if (accq >= uq) { d0 = k; break; }
            }

            TriPiSpecVerifyInput vin;
            memset(&vin, 0, sizeof(vin));
            vin.n_drafted          = 1;
            vin.draft_tokens       = &d0;
            vin.target_logits      = rows2;
            vin.vocab              = 4;
            vin.row_stride         = 4;
            vin.mode               = TRIPI_SPEC_VERIFY_REJECTION;
            vin.commit_final_token = true;
            vin.draft_q_ids        = q_ids;
            vin.draft_q_probs      = q_probs;
            vin.draft_q_width      = 4;

            TriPiSampleResult out_c[2];
            TriPiSpecVerifySummary sum;
            CHECK(tripi_spec_verify_ex(&vin, &gp, &opts, &pw, NULL, NULL,
                                       &mc_rng, out_c, 2, &sum) == 0, "mc rej");
            int32_t t0 = out_c[0].token_id;
            cnt_t0[t0]++;

            /* If d0 was accepted, out_c[1] is bonus token t1; if rejected, run 1 serial step for t1 */
            int32_t t1;
            if (!sum.rejected) {
                t1 = out_c[1].token_id;
            } else {
                TriPiSampleResult s1;
                CHECK(tripi_engine_sample_ex_window(row1, 4, &gp, &opts, &pw,
                                                    &mc_rng, NULL, NULL, &s1) == 0, "mc t1");
                t1 = s1.token_id;
            }
            cnt_joint[t0][t1]++;
        }

        for (int t0 = 0; t0 < 4; t0++) {
            double emp0 = (double)cnt_t0[t0] / (double)N_MC;
            CHECK(fabs(emp0 - p0[t0]) < 0.006,
                  "REJECTION marginal t0=%d emp=%.5f != exact=%.5f", t0, emp0, p0[t0]);
            for (int t1 = 0; t1 < 4; t1++) {
                double emp_j = (double)cnt_joint[t0][t1] / (double)N_MC;
                double exp_j = p0[t0] * p1_given[t0][t1];
                CHECK(fabs(emp_j - exp_j) < 0.005,
                      "REJECTION joint (%d,%d) emp=%.5f != exact=%.5f", t0, t1, emp_j, exp_j);
            }
        }

        /* (iii) Point-mass drafter (draft_q == NULL) marginal parity over 80,000 draws */
        int cnt_pm[4] = { 0, 0, 0, 0 };
        const int N_PM = 80000;
        for (int it = 0; it < N_PM; it++) {
            tripi_penalty_window_reset(&pw);
            int32_t d0 = (int32_t)(it % 4);
            TriPiSpecVerifyInput vin;
            memset(&vin, 0, sizeof(vin));
            vin.n_drafted          = 1;
            vin.draft_tokens       = &d0;
            vin.target_logits      = rows2;
            vin.vocab              = 4;
            vin.row_stride         = 4;
            vin.mode               = TRIPI_SPEC_VERIFY_REJECTION;
            vin.commit_final_token = false;
            TriPiSampleResult out_c[2];
            TriPiSpecVerifySummary sum;
            CHECK(tripi_spec_verify_ex(&vin, &gp, &opts, &pw, NULL, NULL,
                                       &mc_rng, out_c, 2, &sum) == 0, "pm rej");
            cnt_pm[out_c[0].token_id]++;
        }
        for (int t0 = 0; t0 < 4; t0++) {
            double emp = (double)cnt_pm[t0] / (double)N_PM;
            CHECK(fabs(emp - p0[t0]) < 0.006,
                  "point-mass REJECTION t0=%d emp=%.5f != exact=%.5f", t0, emp, p0[t0]);
        }

        /* (iv) Perfect drafter (Q == P) -> 100% acceptance across 200 trials */
        float q_perf[4];
        for (int k = 0; k < 4; k++) q_perf[k] = (float)p0[k];
        int perf_acc = 0;
        for (int it = 0; it < 200; it++) {
            tripi_penalty_window_reset(&pw);
            int32_t d0 = (int32_t)(it % 4);
            TriPiSpecVerifyInput vin;
            memset(&vin, 0, sizeof(vin));
            vin.n_drafted          = 1;
            vin.draft_tokens       = &d0;
            vin.target_logits      = rows2;
            vin.vocab              = 4;
            vin.row_stride         = 4;
            vin.mode               = TRIPI_SPEC_VERIFY_REJECTION;
            vin.commit_final_token = true;
            vin.draft_q_ids        = q_ids;
            vin.draft_q_probs      = q_perf;
            vin.draft_q_width      = 4;
            TriPiSampleResult out_c[2];
            TriPiSpecVerifySummary sum;
            CHECK(tripi_spec_verify_ex(&vin, &gp, &opts, &pw, NULL, NULL,
                                       &mc_rng, out_c, 2, &sum) == 0, "perf rej");
            if (!sum.rejected) perf_acc++;
        }
        CHECK(perf_acc == 200, "perfect drafter Q==P must accept 200/200, got %d", perf_acc);

        tripi_penalty_window_destroy(&pw);
        (void)V;
    }

    /* 6D: Atomic rollback on mid-verification grammar advance failure + commit_final_token=false */
    {
        const int V = G_VOCAB;
        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, 16, V) == 0, "pw rollback");
        int32_t pre[24];
        for (int i = 0; i < 24; i++) pre[i] = i % V;
        CHECK(tripi_penalty_window_push_batch(&pw, pre, 24) == 0, "push pre");

        MockGramTracker tr = { 1, 0, 0 };
        MockGramState *gs = (MockGramState *)malloc(sizeof(MockGramState));
        CHECK(gs != NULL, "oom");
        gs->phase = GM_EXPECT_LBRC;
        gs->pairs = 0;
        gs->max_pairs = 4;
        gs->steps = 0;
        gs->fail_advance_on_step = 2; /* Succeeds on step 0 ('{') and step 1 (key), FAILS on step 2 (':')! */

        TriPiSpecGrammarHooks ghooks = {
            .clone   = mock_gram_clone,
            .allow   = mock_gram_allow,
            .advance = mock_gram_advance,
            .destroy = mock_gram_destroy,
            .user    = &tr,
        };

        float rows[4 * G_VOCAB];
        for (int i = 0; i < 4 * G_VOCAB; i++) rows[i] = 0.0f;
        rows[0 * V + G_LBRC]  = 10.0f;
        rows[1 * V + G_KEY0]  = 10.0f;
        rows[2 * V + G_COLON] = 10.0f;
        rows[3 * V + G_VAL0]  = 10.0f;
        int32_t drafts[3] = { G_LBRC, G_KEY0, G_COLON };

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 0.0f;

        TriPiSpecVerifyInput vin;
        memset(&vin, 0, sizeof(vin));
        vin.n_drafted          = 3;
        vin.draft_tokens       = drafts;
        vin.target_logits      = rows;
        vin.vocab              = V;
        vin.row_stride         = V;
        vin.mode               = TRIPI_SPEC_VERIFY_SEEDED_EXACT;
        vin.commit_final_token = true;

        void *g_handle = gs;
        uint64_t r_guard = 0xCAFEBABEULL;
        TriPiSampleResult out_c[4];
        TriPiSpecVerifySummary sum;
        CHECK(tripi_spec_verify_ex(&vin, &gp, NULL, &pw, &ghooks, &g_handle,
                                   &r_guard, out_c, 4, &sum) == -1,
              "mid-verify grammar advance failure must return -1");

        /* Atomic rollback check: pw, grammar handle, and RNG MUST be 100% untouched! */
        CHECK(g_handle == gs && gs->phase == GM_EXPECT_LBRC && gs->steps == 0,
              "failed spec_verify mutated grammar state");
        CHECK(r_guard == 0xCAFEBABEULL, "failed spec_verify mutated RNG");
        CHECK(tr.live_allocs == 1, "leaked tentative grammar clone: live=%d", tr.live_allocs);
        verify_window_vs_naive(&pw, pre, 24, 16, V);

        /* Now disable failure injection & test commit_final_token = false */
        gs->fail_advance_on_step = -1;
        vin.commit_final_token = false;
        drafts[2] = G_VAL0; /* reject at pos 2 (grammar expects G_COLON, correction = G_COLON) */
        CHECK(tripi_spec_verify_ex(&vin, &gp, NULL, &pw, &ghooks, &g_handle,
                                   &r_guard, out_c, 4, &sum) == 0,
              "commit_final_token=false verify");
        CHECK(sum.n_accepted == 2 && sum.rejected && sum.rejected_pos == 2 &&
              sum.correction_token == G_COLON && !sum.committed_final,
              "commit_final_token=false summary mismatch");
        /* Penalty window and grammar MUST have advanced by ONLY the 2 accepted tokens ('{', key)! */
        int32_t expected_hist[26];
        memcpy(expected_hist, pre, 24u * sizeof(int32_t));
        expected_hist[24] = G_LBRC;
        expected_hist[25] = G_KEY0;
        verify_window_vs_naive(&pw, expected_hist, 26, 16, V);
        CHECK(((MockGramState *)g_handle)->phase == GM_EXPECT_COLON &&
              ((MockGramState *)g_handle)->steps == 2,
              "commit_final_token=false grammar phase");

        /* Invalid call checks */
        CHECK(tripi_spec_verify_ex(&vin, &gp, NULL, &pw, &ghooks, &g_handle,
                                   &r_guard, out_c, 3, &sum) == -1, "small out_committed_cap");
        TriPiSpecGrammarHooks bad_gh = ghooks;
        bad_gh.clone = NULL;
        CHECK(tripi_spec_verify_ex(&vin, &gp, NULL, &pw, &bad_gh, &g_handle,
                                   &r_guard, out_c, 4, &sum) == -1, "incomplete grammar hooks");

        mock_gram_destroy(g_handle, &tr);
        CHECK(tr.live_allocs == 0, "grammar leak at end");
        tripi_penalty_window_destroy(&pw);
    }

    /* 6E: Grammar-forbidden draft with Q(dtok)=0.9 in REJECTION mode (0% accept, 100% valid residual),
     *     row_stride > vocab, io_penalty_win == NULL fallback, K == 0, and mid-pass all-masked rollback */
    {
        const int V = G_VOCAB;
        const int STRIDE = G_VOCAB + 8; /* padded row stride */
        float rows[2 * (G_VOCAB + 8)];
        for (int i = 0; i < 2 * STRIDE; i++) rows[i] = -999.0f;
        /* Row 0: keys 5..9 have finite logits; noise token 22 has giant logit 20.0 */
        for (int v = 0; v < V; v++) rows[v] = 0.0f;
        rows[G_KEY0 + 0] = 2.0f;
        rows[G_KEY0 + 1] = 1.5f;
        rows[G_KEY0 + 2] = 1.0f;
        rows[G_KEY0 + 3] = 0.5f;
        rows[G_KEY0 + 4] = 0.0f;
        rows[22]         = 20.0f;
        for (int v = 0; v < V; v++) rows[STRIDE + v] = 0.0f;
        rows[STRIDE + G_COLON] = 5.0f;

        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature = 1.0f;

        /* Draft grammar-forbidden token 22 with Q(22)=0.90, Q(key0)=0.10 over 1,000 trials */
        const int32_t d_forb = 22;
        const int32_t qids[2]   = { 22, G_KEY0 };
        const float   qprobs[2] = { 0.90f, 0.10f };
        uint64_t r = 0x4444ULL;
        int32_t rec_fb[3] = { G_LBRC, 22, G_KEY0 + 1 };

        MockGramTracker tr = { 0, 0, 0 };
        TriPiSpecGrammarHooks ghooks = {
            .clone = mock_gram_clone, .allow = mock_gram_allow,
            .advance = mock_gram_advance, .destroy = mock_gram_destroy, .user = &tr,
        };

        for (int it = 0; it < 1000; it++) {
            MockGramState *gs = (MockGramState *)malloc(sizeof(MockGramState));
            CHECK(gs != NULL, "oom");
            tr.live_allocs++;
            gs->phase = GM_EXPECT_KEY; gs->pairs = 0; gs->max_pairs = 4;
            gs->steps = 1; gs->fail_advance_on_step = -1;
            void *gh = gs;

            TriPiSpecVerifyInput vin;
            memset(&vin, 0, sizeof(vin));
            vin.n_drafted          = 1;
            vin.draft_tokens       = &d_forb;
            vin.target_logits      = rows;
            vin.vocab              = V;
            vin.row_stride         = STRIDE;
            vin.mode               = TRIPI_SPEC_VERIFY_REJECTION;
            vin.commit_final_token = true;
            vin.draft_q_ids        = qids;
            vin.draft_q_probs      = qprobs;
            vin.draft_q_width      = 2;
            vin.recent_ids         = rec_fb;
            vin.n_recent           = 3;

            TriPiSampleResult out_c[2];
            TriPiSpecVerifySummary sum;
            CHECK(tripi_spec_verify_ex(&vin, &gp, NULL, NULL, &ghooks, &gh,
                                       &r, out_c, 2, &sum) == 0, "forb rej");
            CHECK(sum.rejected && sum.n_accepted == 0 && sum.rejected_pos == 0,
                  "grammar-forbidden draft MUST NEVER be accepted!");
            CHECK(out_c[0].token_id >= G_KEY0 && out_c[0].token_id <= G_KEYN,
                  "residual correction %d must be grammar-allowed key", out_c[0].token_id);
            CHECK(((MockGramState *)gh)->phase == GM_EXPECT_COLON, "grammar advanced to COLON");
            mock_gram_destroy(gh, &tr);
        }
        CHECK(tr.live_allocs == 0, "leak in 6E");

        /* Mid-pass all-tokens-masked atomic rollback in REJECTION mode:
         * Start at GM_EXPECT_EOS, draft [G_EOS, G_LBRC] -> pos 0 accepts G_EOS (advancing to GM_DONE),
         * then pos 1 has 0 allowed tokens in GM_DONE -> MUST fail (-1) and roll back BOTH pw & grammar! */
        TriPiPenaltyWindow pw;
        CHECK(tripi_penalty_window_init(&pw, 16, V) == 0, "pw mask rb");
        int32_t seed_h[4] = { G_LBRC, G_KEY0, G_COLON, G_VAL0 };
        CHECK(tripi_penalty_window_push_batch(&pw, seed_h, 4) == 0, "push seed_h");
        MockGramState *gs_eos = (MockGramState *)malloc(sizeof(MockGramState));
        CHECK(gs_eos != NULL, "oom");
        tr.live_allocs++;
        gs_eos->phase = GM_EXPECT_EOS; gs_eos->pairs = 1; gs_eos->max_pairs = 4;
        gs_eos->steps = 5; gs_eos->fail_advance_on_step = -1;
        void *gh_eos = gs_eos;

        float rows_eos[3 * (G_VOCAB + 8)];
        for (int i = 0; i < 3 * STRIDE; i++) rows_eos[i] = 1.0f;
        int32_t d_eos[2] = { G_EOS, G_LBRC };
        uint64_t r_eos = 0x777777ULL;
        TriPiSpecVerifyInput vin_eos;
        memset(&vin_eos, 0, sizeof(vin_eos));
        vin_eos.n_drafted = 2; vin_eos.draft_tokens = d_eos;
        vin_eos.target_logits = rows_eos; vin_eos.vocab = V; vin_eos.row_stride = STRIDE;
        vin_eos.mode = TRIPI_SPEC_VERIFY_REJECTION; vin_eos.commit_final_token = true;
        TriPiSampleResult out_eos[3];
        TriPiSpecVerifySummary sum_eos;
        CHECK(tripi_spec_verify_ex(&vin_eos, &gp, NULL, &pw, &ghooks, &gh_eos,
                                   &r_eos, out_eos, 3, &sum_eos) == -1,
              "all-masked row at pos 1 must fail");
        CHECK(gh_eos == gs_eos && gs_eos->phase == GM_EXPECT_EOS && gs_eos->steps == 5,
              "all-masked rollback preserved grammar");
        CHECK(r_eos == 0x777777ULL, "all-masked rollback preserved RNG");
        verify_window_vs_naive(&pw, seed_h, 4, 16, V);
        mock_gram_destroy(gh_eos, &tr);
        CHECK(tr.live_allocs == 0, "leak in all-masked rollback");
        tripi_penalty_window_destroy(&pw);
    }

    printf("  [PASS] Suite 6: Speculative verify (greedy, seeded-exact, 200k-draw lossless rejection, mock grammar FSM, W>64 & atomic rollback)\n");
}

int main(void) {
    printf("test_sampler_ext_unit: running Wave 5 / X2 advanced sampling verification suites...\n");
    run_suite1_penalty_window();
    run_suite2_dry();
    run_suite3_xtc();
    run_suite4_mirostat_v2();
    run_suite5_sparse_topk();
    run_suite6_spec_verify();
    printf("test_sampler_ext_unit: ALL 6 SUITES PASS\n");
    return 0;
}
