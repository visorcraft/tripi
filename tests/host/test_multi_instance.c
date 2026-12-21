/*
 * test_multi_instance.c - R1 multi-instance same-family isolation, interleaving,
 *                         independent reset, destruction-order (A-then-B & B-then-A),
 *                         concurrent thread-safety, and R4b typed binding tests.
 */
#define _GNU_SOURCE
#include "tripi_backend_bind.h"
#include "tripi_engine_c.h"
#include "tripi_engine_priv.h"
#include "tripi_registry.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return -1; \
    } \
} while (0)

/* Per-instance isolated CPU backend state (simulates two same-family CPU engines) */
#define MI_H     8
#define MI_VOCAB 64

typedef struct {
    int32_t seed_bias;
    int32_t kv_hash;
    int32_t pos;
    int     resets;
    int     destroys;
    int     *destroy_order_log;
    int     *destroy_order_idx;
    int      id;
} MiInstance;

static void mi_destroy(void *ctx) {
    MiInstance *st = (MiInstance *)ctx;
    if (!st) return;
    st->destroys++;
    if (st->destroy_order_log && st->destroy_order_idx) {
        int idx = __atomic_fetch_add(st->destroy_order_idx, 1, __ATOMIC_SEQ_CST);
        st->destroy_order_log[idx] = st->id;
    }
}

static void mi_reset(void *ctx) {
    MiInstance *st = (MiInstance *)ctx;
    if (!st) return;
    st->kv_hash = st->seed_bias;
    st->pos     = 0;
    st->resets++;
}

static int mi_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                      int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    (void)embeds_opt;
    MiInstance *st = (MiInstance *)ctx;
    if (!st || !ids || n <= 0) return TRIPI_OPS_ERR_INVAL;
    if (pos0 == 0) st->kv_hash = st->seed_bias;
    int32_t h = st->kv_hash;
    for (int i = 0; i < n; i++) {
        h = (h * 11 + ids[i] + (pos0 + i + 1) * 3) % MI_VOCAB;
        if (h < 0) h += MI_VOCAB;
    }
    st->kv_hash = h;
    st->pos     = pos0 + n;
    if (out_h) {
        for (int j = 0; j < MI_H; j++) out_h[j] = (float)(h + j);
    }
    if (out_tok) *out_tok = do_head ? ((h + 5) % MI_VOCAB) : -1;
    return TRIPI_OPS_OK;
}

static int mi_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    MiInstance *st = (MiInstance *)ctx;
    if (!st) return TRIPI_OPS_ERR_INVAL;
    int32_t h = (st->kv_hash * 5 + tok + (pos + 1) * 7) % MI_VOCAB;
    if (h < 0) h += MI_VOCAB;
    st->kv_hash = h;
    st->pos     = pos + 1;
    if (out_h) {
        for (int j = 0; j < MI_H; j++) out_h[j] = (float)(h + j);
    }
    if (out_tok) *out_tok = (h + 3) % MI_VOCAB;
    return TRIPI_OPS_OK;
}

static bool match_mi_dense(const TriPiArchProbe *p) {
    return (p && p->arch && strcmp(p->arch, "mi-dense") == 0);
}

static const TriPiArchDescriptor g_mi_dense_desc = {
    .name              = "mi-dense",
    .family            = TRIPI_FAMILY_DENSE, /* Same built-in family! */
    .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_SYNTHETIC,
    .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
    .default_kv_type   = 0,
    .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
    .max_batch         = 1,
    .max_slots         = 1,
    .match             = match_mi_dense,
    .ops               = {
        .destroy = mi_destroy,
        .reset   = mi_reset,
        .prefill = mi_prefill,
        .step    = mi_step,
    },
};

static TriPiEngine *make_mi_engine(MiInstance *st, int id, int32_t bias,
                                   int *log, int *log_idx) {
    memset(st, 0, sizeof(*st));
    st->id                = id;
    st->seed_bias         = bias;
    st->kv_hash           = bias;
    st->destroy_order_log = log;
    st->destroy_order_idx = log_idx;

    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_DENSE;
    snprintf(info.arch, sizeof(info.arch), "mi-dense");
    info.H     = MI_H;
    info.vocab = MI_VOCAB;
    info.tmax  = 256;
    return tripi_engine_create_synthetic(&g_mi_dense_desc, st, &info, NULL);
}

static int run_solo_reference(int32_t bias, const int32_t *prompt, int n_prompt,
                              int n_steps, int32_t *out_toks) {
    MiInstance st;
    TriPiEngine *eng = make_mi_engine(&st, 0, bias, NULL, NULL);
    CHECK(eng != NULL, "solo engine create");
    int32_t tok = -1;
    CHECK(tripi_engine_prefill_ex(eng, prompt, n_prompt, 0, true, NULL, &tok) == 0, "solo prefill");
    out_toks[0] = tok;
    for (int s = 0; s < n_steps; s++) {
        int32_t nt = -1;
        CHECK(tripi_engine_step_ex(eng, tok, n_prompt + s, NULL, &nt) == 0, "solo step");
        out_toks[1 + s] = nt;
        tok = nt;
    }
    tripi_engine_destroy(eng);
    return 0;
}

typedef struct {
    TriPiEngine   *eng;
    const int32_t *prompt;
    int            n_prompt;
    int            n_steps;
    const int32_t *expected;
    int            iters;
    int            rc;
} ThreadArg;

static void *worker_thread_fn(void *arg) {
    ThreadArg *a = (ThreadArg *)arg;
    a->rc = 0;
    for (int it = 0; it < a->iters; it++) {
        tripi_engine_reset(a->eng);
        int32_t tok = -1;
        if (tripi_engine_prefill_ex(a->eng, a->prompt, a->n_prompt, 0, true, NULL, &tok) != 0 ||
            tok != a->expected[0]) {
            a->rc = -1;
            return NULL;
        }
        for (int s = 0; s < a->n_steps; s++) {
            int32_t nt = -1;
            if (tripi_engine_step_ex(a->eng, tok, a->n_prompt + s, NULL, &nt) != 0 ||
                nt != a->expected[1 + s]) {
                a->rc = -2;
                return NULL;
            }
            tok = nt;
        }
    }
    return NULL;
}

static int test_interleave_and_destroy_orders(void) {
    const int32_t promptA[3] = { 1, 4, 9 };
    const int32_t promptB[4] = { 7, 2, 13, 5 };
    int32_t refA[7], refB[7];
    CHECK(run_solo_reference(3, promptA, 3, 6, refA) == 0, "solo ref A");
    CHECK(run_solo_reference(17, promptB, 4, 6, refB) == 0, "solo ref B");

    /* Pass 1: destroy A then B; Pass 2: destroy B then A */
    for (int order = 0; order < 2; order++) {
        int dlog[2] = { -1, -1 };
        int didx = 0;
        MiInstance stA, stB;
        TriPiEngine *engA = make_mi_engine(&stA, 1, 3, dlog, &didx);
        TriPiEngine *engB = make_mi_engine(&stB, 2, 17, dlog, &didx);
        CHECK(engA != NULL && engB != NULL, "same-family simultaneous create (order=%d)", order);

        /* Interleaved prefill */
        int32_t tokA = -1, tokB = -1;
        CHECK(tripi_engine_prefill_ex(engA, promptA, 3, 0, true, NULL, &tokA) == 0 && tokA == refA[0],
              "interleaved prefill A");
        CHECK(tripi_engine_prefill_ex(engB, promptB, 4, 0, true, NULL, &tokB) == 0 && tokB == refB[0],
              "interleaved prefill B");

        /* Interleaved decode steps 0..2 */
        for (int s = 0; s < 3; s++) {
            int32_t nA = -1, nB = -1;
            CHECK(tripi_engine_step_ex(engA, tokA, 3 + s, NULL, &nA) == 0 && nA == refA[1 + s],
                  "interleaved step A[%d]", s);
            CHECK(tripi_engine_step_ex(engB, tokB, 4 + s, NULL, &nB) == 0 && nB == refB[1 + s],
                  "interleaved step B[%d]", s);
            tokA = nA;
            tokB = nB;
        }

        /* Reset A ONLY: B must continue steps 3..5 unaffected while A restarts from 0! */
        tripi_engine_reset(engA);
        CHECK(stA.resets == 1 && stB.resets == 0, "independent reset counts");
        CHECK(tripi_engine_prefill_ex(engA, promptA, 3, 0, true, NULL, &tokA) == 0 && tokA == refA[0],
              "re-prefill A after reset");
        for (int s = 0; s < 3; s++) {
            int32_t nA = -1, nB = -1;
            CHECK(tripi_engine_step_ex(engB, tokB, 4 + 3 + s, NULL, &nB) == 0 && nB == refB[1 + 3 + s],
                  "B unaffected after A reset [%d]", s);
            CHECK(tripi_engine_step_ex(engA, tokA, 3 + s, NULL, &nA) == 0 && nA == refA[1 + s],
                  "A fresh decode after reset [%d]", s);
            tokA = nA;
            tokB = nB;
        }

        /* Destroy in both orders */
        if (order == 0) {
            tripi_engine_destroy(engA);
            tripi_engine_destroy(engB);
            CHECK(dlog[0] == 1 && dlog[1] == 2, "destroy order A-then-B");
        } else {
            tripi_engine_destroy(engB);
            tripi_engine_destroy(engA);
            CHECK(dlog[0] == 2 && dlog[1] == 1, "destroy order B-then-A");
        }
        CHECK(stA.destroys == 1 && stB.destroys == 1, "both destroyed exactly once");
    }

    /* Concurrent threads running two same-family engines simultaneously (TSan check) */
    {
        MiInstance stA, stB;
        TriPiEngine *engA = make_mi_engine(&stA, 10, 3, NULL, NULL);
        TriPiEngine *engB = make_mi_engine(&stB, 20, 17, NULL, NULL);
        CHECK(engA != NULL && engB != NULL, "concurrent create");

        ThreadArg argA = { engA, promptA, 3, 6, refA, 200, 0 };
        ThreadArg argB = { engB, promptB, 4, 6, refB, 200, 0 };
        pthread_t tA, tB;
        CHECK(pthread_create(&tA, NULL, worker_thread_fn, &argA) == 0, "spawn tA");
        CHECK(pthread_create(&tB, NULL, worker_thread_fn, &argB) == 0, "spawn tB");
        pthread_join(tA, NULL);
        pthread_join(tB, NULL);
        CHECK(argA.rc == 0 && argB.rc == 0, "concurrent execution parity (rcA=%d rcB=%d)", argA.rc, argB.rc);

        tripi_engine_destroy(engB);
        tripi_engine_destroy(engA);
    }

    return 0;
}

static int test_r4b_typed_binding_absence(void) {
    TriPiCixOps    cix;
    TriPiVisionOps vis;
    TriPiVpuOps    vpu;
    TriPiRecallOps rec;
    char err[256];

    err[0] = '\0';
    CHECK(tripi_bind_cix_ops("/nonexistent/tripi_r4b_dir", &cix, err, sizeof(err)) != 0,
          "absent libtripi_cix.so must fail cleanly");
    CHECK(err[0] != '\0' && cix.dl == NULL && cix.init_pool == NULL, "cix error & zeroed ops");

    err[0] = '\0';
    CHECK(tripi_bind_vision_ops("/nonexistent/tripi_r4b_dir", &vis, err, sizeof(err)) != 0,
          "absent libtripi_vision.so must fail cleanly");
    CHECK(err[0] != '\0' && vis.dl == NULL && vis.encode == NULL, "vision error & zeroed ops");

    err[0] = '\0';
    CHECK(tripi_bind_vpu_ops("/nonexistent/tripi_r4b_dir", &vpu, err, sizeof(err)) != 0,
          "absent libtripi_vpu.so must fail cleanly");
    CHECK(err[0] != '\0' && vpu.dl == NULL && vpu.open == NULL, "vpu error & zeroed ops");

    err[0] = '\0';
    CHECK(tripi_bind_recall_ops("/nonexistent/tripi_r4b_dir", &rec, err, sizeof(err)) != 0,
          "absent libtripi_recall.so must fail cleanly");
    CHECK(err[0] != '\0' && rec.dl == NULL && rec.init == NULL, "recall error & zeroed ops");
    return 0;
}

typedef struct {
    TriPiEngine *eng;
    bool         high_accept;
    int          iters;
    int          rc;
} PriorThreadArg;

static void *prior_worker_fn(void *arg) {
    PriorThreadArg *a = (PriorThreadArg *)arg;
    a->rc = 0;
    const int cands[] = { 0, 1, 2, 3 };
    const TriPiSpecEconPriorKey key = {
        .strategy_kind = 1, .backend_flags = 0x1u, .has_stream = 0,
        .draft_vocab = MI_VOCAB, .dec_threads = 4, .lora_active = 0
    };
    for (int it = 0; it < a->iters; it++) {
        TriPiSpecEcon econ;
        tripi_spec_econ_init_widths(&econ, cands, 4, 2);

        pthread_mutex_lock(&a->eng->spec_prior_mu);
        bool seeded = tripi_spec_econ_seed_from_prior(&econ, &a->eng->spec_prior, &key);
        pthread_mutex_unlock(&a->eng->spec_prior_mu);

        if (it > 0 && !seeded) { a->rc = -1; return NULL; }
        if (it > 0) {
            int expected_k = a->high_accept ? 3 : 0;
            if (tripi_spec_econ_active_k(&econ) != expected_k) { a->rc = -2; return NULL; }
        }

        for (int step = 0; step < 20; step++) {
            TriPiSpecPassKind pk = TRIPI_SPEC_PASS_STEADY;
            int k = tripi_spec_econ_select_k_ex(&econ, &pk);
            double ms;
            int tok, acc;
            if (a->high_accept) {
                ms  = (k == 0) ? 10.0 : (12.0 + 2.0 * (double)k); /* k=3: 4/18=0.222 wins */
                tok = k + 1;
                acc = k;
            } else {
                ms  = (k == 0) ? 10.0 : (16.0 + 4.0 * (double)k); /* a=0: k=0 (0.100) wins */
                tok = 1;
                acc = 0;
            }
            tripi_spec_econ_note_width_pass_ex(&econ, k, ms, tok, acc, pk);
        }

        int final_k = tripi_spec_econ_active_k(&econ);
        if (final_k != (a->high_accept ? 3 : 0)) { a->rc = -3; return NULL; }

        pthread_mutex_lock(&a->eng->spec_prior_mu);
        tripi_spec_econ_commit_to_prior(&a->eng->spec_prior, &key, &econ);
        pthread_mutex_unlock(&a->eng->spec_prior_mu);
    }
    return NULL;
}

static int test_concurrent_spec_prior_isolation(void) {
    MiInstance stA, stB;
    TriPiEngine *engA = make_mi_engine(&stA, 30, 5, NULL, NULL);
    TriPiEngine *engB = make_mi_engine(&stB, 40, 19, NULL, NULL);
    CHECK(engA != NULL && engB != NULL, "prior isolation create");

    PriorThreadArg argA = { engA, true,  100, 0 };
    PriorThreadArg argB = { engB, false, 100, 0 };
    pthread_t tA, tB;
    CHECK(pthread_create(&tA, NULL, prior_worker_fn, &argA) == 0, "spawn prior tA");
    CHECK(pthread_create(&tB, NULL, prior_worker_fn, &argB) == 0, "spawn prior tB");
    pthread_join(tA, NULL);
    pthread_join(tB, NULL);
    CHECK(argA.rc == 0 && argB.rc == 0,
          "concurrent opposing spec priors isolated (rcA=%d rcB=%d)", argA.rc, argB.rc);
    CHECK(engA->spec_prior.valid && engA->spec_prior.requests_committed == 100, "engA prior committed");
    CHECK(engB->spec_prior.valid && engB->spec_prior.requests_committed == 100, "engB prior committed");
    CHECK(engA->spec_prior.prior_hits > engB->spec_prior.prior_hits + 1.0,
          "opposing priors must not cross-contaminate (A=%.2f B=%.2f)",
          engA->spec_prior.prior_hits, engB->spec_prior.prior_hits);

    tripi_engine_destroy(engB);
    tripi_engine_destroy(engA);
    return 0;
}

int main(void) {
    if (tripi_registry_register(&g_mi_dense_desc) != 0) {
        fprintf(stderr, "failed to register mi-dense\n");
        return 1;
    }
    int rc = test_interleave_and_destroy_orders();
    if (rc == 0) rc = test_concurrent_spec_prior_isolation();
    if (rc == 0) rc = test_r4b_typed_binding_absence();
    (void)tripi_registry_unregister("mi-dense");
    if (rc == 0) {
        printf("test_multi_instance: PASS (interleave + reset + A/B & B/A destroy + TSan + spec_prior + R4b bind)\n");
    } else {
        fprintf(stderr, "test_multi_instance: FAIL (%d)\n", rc);
    }
    return rc == 0 ? 0 : 1;
}
