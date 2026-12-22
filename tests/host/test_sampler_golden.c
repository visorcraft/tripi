/*
 * test_sampler_golden.c - Versioned, pointer-free golden baseline generator & verifier
 *                         for UNCHANGED csrc/tripi_sampler.c (Roadmap Task A4).
 *
 * Usage:
 *   Verify committed goldens + regeneration determinism (default):
 *     ./test_sampler_golden [path/to/sampler_goldens_v1.dat]
 *   Generate / refresh golden fixture file:
 *     ./test_sampler_golden --generate tests/host/fixtures/sampler_goldens_v1.dat
 *
 * Build & run with ASan + UBSan + LSan:
 *   gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
 *       -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       -Icsrc tests/host/test_sampler_golden.c csrc/tripi_sampler.c -lm \
 *       -o /tmp/test_sampler_golden && \
 *   ASAN_OPTIONS="detect_leaks=1:abort_on_error=1" UBSAN_OPTIONS="halt_on_error=1" \
 *       /tmp/test_sampler_golden
 */
#define _GNU_SOURCE

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_engine_c.h"

#define GOLDEN_FORMAT_VERSION 1
#define DEFAULT_GOLDEN_PATH   "tests/host/fixtures/sampler_goldens_v1.dat"
#define MAX_VECS              32
#define MAX_TOPK_VECS         16
#define MAX_RECS              24
#define MAX_CASES             1024

/* ---- Bit-exact float/u32 helpers (pointer-free serialization) ---- */

static inline uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint64_t lcg_next(uint64_t *st) {
    *st = (*st) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *st;
}

/* Platform libm expf fingerprint over fixed IEEE-754 inputs so cross-arch libm
 * differences are explicitly visible and distinguishable from logic regressions. */
static uint64_t compute_expf_probe(void) {
    static const uint32_t inputs[16] = {
        0x00000000u, /* +0.0f */
        0x80000000u, /* -0.0f */
        0xBF800000u, /* -1.0f */
        0xC0000000u, /* -2.0f */
        0xC0490FDBu, /* -pi */
        0xC1200000u, /* -10.0f */
        0xC2000000u, /* -32.0f */
        0xC2AEAC50u, /* -87.33655f */
        0xBE2AAAABu, /* -1/6 */
        0xBF317218u, /* -ln(2) */
        0xBE99999Au, /* -0.3f */
        0xBF333333u, /* -0.7f */
        0xC0933333u, /* -4.6f */
        0xBC23D70Au, /* -0.01f */
        0xC185999Au, /* -16.7f */
        0xC2480000u, /* -50.0f */
    };
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 16; i++) {
        float y = expf(u32_to_f32(inputs[i]));
        uint32_t yb = f32_to_u32(y);
        h ^= (uint64_t)yb;
        h *= 0x100000001b3ULL;
    }
    return h;
}

static const char *host_arch_name(void) {
#if defined(__aarch64__) || defined(__arm64__)
    return "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "other";
#endif
}

/* ---- Reference exact top-k extraction matching tripi_sampler.c strict order ---- */

static inline int ref_cand_worse(float va, int32_t ia, float vb, int32_t ib) {
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
}

typedef struct {
    int32_t id;
    float   val;
} RefPair;

static int cmp_ref_pair_desc(const void *pa, const void *pb) {
    const RefPair *a = (const RefPair *)pa;
    const RefPair *b = (const RefPair *)pb;
    if (ref_cand_worse(a->val, a->id, b->val, b->id)) return 1;
    if (ref_cand_worse(b->val, b->id, a->val, a->id)) return -1;
    return 0;
}

static int ref_extract_sorted_topk(
    const float *logits,
    int vocab,
    int k_req,
    float rp,
    const int32_t *recent,
    int n_recent,
    int32_t *out_ids,
    float *out_vals
) {
    if (!logits || vocab <= 0 || k_req <= 0) return 0;
    int k = (k_req < vocab) ? k_req : vocab;
    if (k > 256) k = 256;

    /* Unique sorted recent IDs from last min(n_recent, 64) */
    int32_t rec_sorted[64];
    int n_rec = 0;
    if (rp > 1.0001f && recent && n_recent > 0) {
        int look = (n_recent > 64) ? 64 : n_recent;
        int32_t tmp[64];
        for (int i = 0; i < look; i++) tmp[i] = recent[n_recent - look + i];
        for (int i = 1; i < look; i++) {
            int32_t x = tmp[i];
            int j = i - 1;
            while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
            tmp[j + 1] = x;
        }
        for (int i = 0; i < look; i++) {
            if (tmp[i] >= 0 && tmp[i] < vocab && (n_rec == 0 || tmp[i] != rec_sorted[n_rec - 1])) {
                rec_sorted[n_rec++] = tmp[i];
            }
        }
    }

    RefPair *all = (RefPair *)malloc((size_t)vocab * sizeof(RefPair));
    if (!all) return 0;
    int rp_cur = 0;
    for (int i = 0; i < vocab; i++) {
        float v = logits[i];
        if (rp_cur < n_rec && i == rec_sorted[rp_cur]) {
            v = (v > 0.0f) ? (v / rp) : (v * rp);
            rp_cur++;
        }
        all[i].id = i;
        all[i].val = v;
    }
    qsort(all, (size_t)vocab, sizeof(RefPair), cmp_ref_pair_desc);
    for (int i = 0; i < k; i++) {
        out_ids[i] = all[i].id;
        out_vals[i] = all[i].val;
    }
    free(all);
    return k;
}

/* ---- Golden Data Structures (pointer-free on disk) ---- */

typedef struct {
    char      name[64];
    int       vocab;
    uint32_t *bits;
} LogitVec;

typedef struct {
    char      name[64];
    int       n_top;
    int32_t  *ids;
    uint32_t *bits;
} TopkVec;

typedef struct {
    char     name[64];
    int      n_recent;
    int32_t *ids;
} RecentVec;

typedef enum {
    CASE_FULL   = 0, /* tripi_engine_sample */
    CASE_TOPK   = 1, /* tripi_engine_sample_topk */
    CASE_PARITY = 2, /* both tripi_engine_sample and extracted sorted top-k + sample_topk must match */
} CaseKind;

typedef struct {
    char     id[64];
    CaseKind kind;
    char     vec_name[64];
    char     rec_name[64]; /* "-" when none */
    int      vocab;
    bool     params_null;
    bool     rng_null;
    uint32_t temp_bits;
    int32_t  top_k;
    uint32_t top_p_bits;
    uint32_t rp_bits;
    uint64_t seed;
    uint64_t rng_in;
    int      uses_expf;
    /* Expected outputs */
    uint32_t canon_temp_bits;
    int32_t  canon_top_k;
    uint32_t canon_top_p_bits;
    uint32_t canon_rp_bits;
    int      canon_greedy;
    int      canon_stoch_verify;
    int32_t  out_tok;
    uint64_t rng_out;
} GoldenCase;

typedef struct {
    int        format_version;
    char       gen_arch[32];
    uint64_t   gen_expf_probe;
    LogitVec   vecs[MAX_VECS];
    int        n_vecs;
    TopkVec    tvecs[MAX_TOPK_VECS];
    int        n_tvecs;
    RecentVec  recs[MAX_RECS];
    int        n_recs;
    GoldenCase cases[MAX_CASES];
    int        n_cases;
} GoldenSuite;

static void suite_free(GoldenSuite *s) {
    if (!s) return;
    for (int i = 0; i < s->n_vecs; i++) free(s->vecs[i].bits);
    for (int i = 0; i < s->n_tvecs; i++) {
        free(s->tvecs[i].ids);
        free(s->tvecs[i].bits);
    }
    for (int i = 0; i < s->n_recs; i++) free(s->recs[i].ids);
    memset(s, 0, sizeof(*s));
}

static const LogitVec *find_vec(const GoldenSuite *s, const char *name) {
    for (int i = 0; i < s->n_vecs; i++) {
        if (strcmp(s->vecs[i].name, name) == 0) return &s->vecs[i];
    }
    return NULL;
}

static const TopkVec *find_tvec(const GoldenSuite *s, const char *name) {
    for (int i = 0; i < s->n_tvecs; i++) {
        if (strcmp(s->tvecs[i].name, name) == 0) return &s->tvecs[i];
    }
    return NULL;
}

static const RecentVec *find_rec(const GoldenSuite *s, const char *name) {
    if (!name || strcmp(name, "-") == 0) return NULL;
    for (int i = 0; i < s->n_recs; i++) {
        if (strcmp(s->recs[i].name, name) == 0) return &s->recs[i];
    }
    return NULL;
}

/* ---- Corpus Builder (deterministic, covers every A4 dimension) ---- */

static void add_vec(GoldenSuite *s, const char *name, int vocab, const uint32_t *bits) {
    if (s->n_vecs >= MAX_VECS) { fprintf(stderr, "MAX_VECS exceeded\n"); exit(2); }
    LogitVec *v = &s->vecs[s->n_vecs++];
    snprintf(v->name, sizeof(v->name), "%s", name);
    v->vocab = vocab;
    v->bits = (uint32_t *)malloc((size_t)vocab * sizeof(uint32_t));
    if (!v->bits) { fprintf(stderr, "oom vec\n"); exit(2); }
    memcpy(v->bits, bits, (size_t)vocab * sizeof(uint32_t));
}

static void add_tvec(GoldenSuite *s, const char *name, int n_top, const int32_t *ids, const uint32_t *bits) {
    if (s->n_tvecs >= MAX_TOPK_VECS) { fprintf(stderr, "MAX_TOPK_VECS exceeded\n"); exit(2); }
    TopkVec *tv = &s->tvecs[s->n_tvecs++];
    snprintf(tv->name, sizeof(tv->name), "%s", name);
    tv->n_top = n_top;
    tv->ids = (int32_t *)malloc((size_t)n_top * sizeof(int32_t));
    tv->bits = (uint32_t *)malloc((size_t)n_top * sizeof(uint32_t));
    if (!tv->ids || !tv->bits) { fprintf(stderr, "oom tvec\n"); exit(2); }
    memcpy(tv->ids, ids, (size_t)n_top * sizeof(int32_t));
    memcpy(tv->bits, bits, (size_t)n_top * sizeof(uint32_t));
}

static void add_rec(GoldenSuite *s, const char *name, int n_recent, const int32_t *ids) {
    if (s->n_recs >= MAX_RECS) { fprintf(stderr, "MAX_RECS exceeded\n"); exit(2); }
    RecentVec *r = &s->recs[s->n_recs++];
    snprintf(r->name, sizeof(r->name), "%s", name);
    r->n_recent = n_recent;
    r->ids = n_recent > 0 ? (int32_t *)malloc((size_t)n_recent * sizeof(int32_t)) : NULL;
    if (n_recent > 0 && !r->ids) { fprintf(stderr, "oom rec\n"); exit(2); }
    if (n_recent > 0) memcpy(r->ids, ids, (size_t)n_recent * sizeof(int32_t));
}

static bool case_uses_expf(const GoldenSuite *s, const GoldenCase *gc, const TriPiCanonSampler *cs) {
    if (cs->temperature <= 1e-6f) return false;
    if (gc->kind == CASE_TOPK) {
        const TopkVec *tv = find_tvec(s, gc->vec_name);
        if (!tv || tv->n_top <= 1) return false;
        if (!isfinite(u32_to_f32(tv->bits[0]))) return false;
        return true;
    }
    if (gc->vocab == 1) {
        const LogitVec *v = find_vec(s, gc->vec_name);
        if (!v || !isfinite(u32_to_f32(v->bits[0]))) return false;
        return true;
    }
    if (cs->top_k == 1) return false;
    /* Check if max non-NaN element is nonfinite */
    const LogitVec *v = find_vec(s, gc->vec_name);
    if (!v) return true;
    bool any_finite = false;
    bool has_pos_inf = false;
    for (int i = 0; i < v->vocab; i++) {
        float x = u32_to_f32(v->bits[i]);
        if (isinf(x) && x > 0.0f) has_pos_inf = true;
        if (isfinite(x)) any_finite = true;
    }
    if (has_pos_inf || !any_finite) return false;
    return true;
}

static void record_case(
    GoldenSuite *s,
    const char *id,
    CaseKind kind,
    const char *vec_name,
    const char *rec_name,
    int vocab,
    bool params_null,
    bool rng_null,
    float temp,
    int32_t top_k,
    float top_p,
    float rp,
    uint64_t seed,
    uint64_t rng_in
) {
    if (s->n_cases >= MAX_CASES) { fprintf(stderr, "MAX_CASES exceeded\n"); exit(2); }
    GoldenCase *gc = &s->cases[s->n_cases++];
    memset(gc, 0, sizeof(*gc));
    snprintf(gc->id, sizeof(gc->id), "%s", id);
    gc->kind        = kind;
    snprintf(gc->vec_name, sizeof(gc->vec_name), "%s", vec_name);
    snprintf(gc->rec_name, sizeof(gc->rec_name), "%s", (rec_name && rec_name[0]) ? rec_name : "-");
    gc->vocab       = vocab;
    gc->params_null = params_null;
    gc->rng_null    = rng_null;
    gc->temp_bits   = f32_to_u32(temp);
    gc->top_k       = top_k;
    gc->top_p_bits  = f32_to_u32(top_p);
    gc->rp_bits     = f32_to_u32(rp);
    gc->seed        = seed;
    gc->rng_in      = rng_in;

    TriPiGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.temperature    = temp;
    gp.top_k          = top_k;
    gp.top_p          = top_p;
    gp.repeat_penalty = rp;
    gp.seed           = seed;
    const TriPiGenParams *pgp = params_null ? NULL : &gp;

    TriPiCanonSampler cs;
    memset(&cs, 0, sizeof(cs));
    tripi_canonicalize_sampler(pgp, vocab, &cs);
    gc->canon_temp_bits    = f32_to_u32(cs.temperature);
    gc->canon_top_k        = cs.top_k;
    gc->canon_top_p_bits   = f32_to_u32(cs.top_p);
    gc->canon_rp_bits      = f32_to_u32(cs.repeat_penalty);
    gc->canon_greedy       = cs.greedy ? 1 : 0;
    gc->canon_stoch_verify = cs.stoch_verify_supported ? 1 : 0;
    gc->uses_expf          = case_uses_expf(s, gc, &cs) ? 1 : 0;

    uint64_t rng = rng_in;
    uint64_t *prng = rng_null ? NULL : &rng;

    if (kind == CASE_TOPK) {
        const TopkVec *tv = find_tvec(s, vec_name);
        if (!tv) { fprintf(stderr, "missing tvec %s\n", vec_name); exit(2); }
        float *vals = (float *)malloc((size_t)tv->n_top * sizeof(float));
        if (!vals) exit(2);
        for (int i = 0; i < tv->n_top; i++) vals[i] = u32_to_f32(tv->bits[i]);
        gc->out_tok = tripi_engine_sample_topk(tv->ids, vals, tv->n_top, vocab, pgp, prng);
        gc->rng_out = rng_null ? rng_in : rng;
        free(vals);
    } else {
        const LogitVec *v = find_vec(s, vec_name);
        if (!v || v->vocab != vocab) { fprintf(stderr, "missing/mismatch vec %s\n", vec_name); exit(2); }
        const RecentVec *rv = find_rec(s, rec_name);
        float *logits = (float *)malloc((size_t)vocab * sizeof(float));
        if (!logits) exit(2);
        for (int i = 0; i < vocab; i++) logits[i] = u32_to_f32(v->bits[i]);
        gc->out_tok = tripi_engine_sample(logits, vocab, pgp, prng,
                                          rv ? rv->ids : NULL, rv ? rv->n_recent : 0);
        gc->rng_out = rng_null ? rng_in : rng;

        if (kind == CASE_PARITY) {
            /* Assert decode-acceleration parity at generation time too */
            int32_t tids[256];
            float   tvals[256];
            int nt = ref_extract_sorted_topk(logits, vocab, cs.top_k, cs.repeat_penalty,
                                             rv ? rv->ids : NULL, rv ? rv->n_recent : 0,
                                             tids, tvals);
            uint64_t rng2 = rng_in;
            int32_t tok2 = tripi_engine_sample_topk(tids, tvals, nt, vocab, pgp, rng_null ? NULL : &rng2);
            if (tok2 != gc->out_tok || (!rng_null && rng2 != gc->rng_out)) {
                fprintf(stderr, "GENERATION PARITY FAIL on %s: full=(%d,0x%016" PRIx64 ") topk=(%d,0x%016" PRIx64 ")\n",
                        id, gc->out_tok, gc->rng_out, tok2, rng2);
                exit(1);
            }
        }
        free(logits);
    }
}

static void build_golden_suite(GoldenSuite *s) {
    memset(s, 0, sizeof(*s));
    s->format_version = GOLDEN_FORMAT_VERSION;
    snprintf(s->gen_arch, sizeof(s->gen_arch), "%s", host_arch_name());
    s->gen_expf_probe = compute_expf_probe();

    const uint32_t QNAN_BITS   = 0x7FC00000u;
    const uint32_t PINF_BITS   = 0x7F800000u;
    const uint32_t NINF_BITS   = 0xFF800000u;
    const uint32_t PZERO_BITS  = 0x00000000u;
    const uint32_t NZERO_BITS  = 0x80000000u;

    /* ---- 1. Vocab = 1 vectors ---- */
    {
        uint32_t b1[1] = { f32_to_u32(1.25f) };
        add_vec(s, "v1_finite", 1, b1);
        uint32_t b2[1] = { QNAN_BITS };
        add_vec(s, "v1_nan", 1, b2);
        uint32_t b3[1] = { NINF_BITS };
        add_vec(s, "v1_ninf", 1, b3);
    }

    /* ---- 2. Vocab = 2 vectors ---- */
    {
        uint32_t b1[2] = { f32_to_u32(-0.5f), f32_to_u32(1.75f) };
        add_vec(s, "v2_distinct", 2, b1);
        uint32_t b2[2] = { f32_to_u32(2.0f), f32_to_u32(2.0f) };
        add_vec(s, "v2_tie", 2, b2);
        uint32_t b3[2] = { NZERO_BITS, PZERO_BITS };
        add_vec(s, "v2_signed_zero_tie", 2, b3);
        uint32_t b4[2] = { QNAN_BITS, PINF_BITS };
        add_vec(s, "v2_nan_pinf", 2, b4);
    }

    /* ---- 3. Vocab = 7 vectors ---- */
    {
        uint32_t b1[7] = {
            f32_to_u32(-2.25f), f32_to_u32(1.50f), f32_to_u32(3.25f),
            f32_to_u32(0.0f),   f32_to_u32(3.25f), f32_to_u32(-0.75f), f32_to_u32(2.50f)
        };
        add_vec(s, "v7_ties_mixed", 7, b1);

        uint32_t b2[7] = {
            QNAN_BITS, f32_to_u32(-1.0f), QNAN_BITS,
            f32_to_u32(2.25f), NINF_BITS, f32_to_u32(2.25f), f32_to_u32(-5.0f)
        };
        add_vec(s, "v7_nan_ninf_ties", 7, b2);

        uint32_t b3[7] = {
            QNAN_BITS, QNAN_BITS, QNAN_BITS, QNAN_BITS, QNAN_BITS, QNAN_BITS, QNAN_BITS
        };
        add_vec(s, "v7_all_nan", 7, b3);

        uint32_t b4[7] = {
            f32_to_u32(1.0f), PINF_BITS, f32_to_u32(9.0f), PINF_BITS, QNAN_BITS, NINF_BITS, f32_to_u32(0.5f)
        };
        add_vec(s, "v7_pinf_tie", 7, b4);

        uint32_t b5[7] = {
            NINF_BITS, NINF_BITS, NINF_BITS, NINF_BITS, NINF_BITS, NINF_BITS, NINF_BITS
        };
        add_vec(s, "v7_all_ninf", 7, b5);

        uint32_t b6[7] = {
            f32_to_u32(-1.0f), f32_to_u32(-2.0f), f32_to_u32(-0.5f),
            f32_to_u32(-3.0f), f32_to_u32(-0.5f), f32_to_u32(-4.0f), f32_to_u32(-1.5f)
        };
        add_vec(s, "v7_all_neg", 7, b6);
    }

    /* ---- 4. Vocab = 257 vectors (just above 256 top-k internal cap!) ---- */
    {
        uint32_t b[257];
        uint64_t lcg = 0x13579BDF2468ACE0ULL;
        for (int i = 0; i < 257; i++) {
            float x = (float)((int64_t)(lcg_next(&lcg) >> 33) - (1LL << 30)) / (float)(1LL << 28);
            b[i] = f32_to_u32(x);
        }
        /* Inject exact ties across early, middle, and index 256 */
        b[11]  = f32_to_u32(3.75f);
        b[128] = f32_to_u32(3.75f);
        b[256] = f32_to_u32(3.75f);
        add_vec(s, "v257_peaked_ties", 257, b);

        /* Near-uniform across all 257 entries (tests Case B boundary past 256) */
        for (int i = 0; i < 257; i++) {
            float x = 1.0f - (float)i * 0.0005f;
            b[i] = f32_to_u32(x);
        }
        add_vec(s, "v257_flat", 257, b);

        /* Nonfinite mix at V=257 */
        lcg = 0xA5A5A5A55A5A5A5AULL;
        for (int i = 0; i < 257; i++) {
            float x = (float)((int64_t)(lcg_next(&lcg) >> 33) - (1LL << 30)) / (float)(1LL << 28);
            b[i] = f32_to_u32(x);
        }
        b[0]   = QNAN_BITS;
        b[5]   = NINF_BITS;
        b[200] = QNAN_BITS;
        b[256] = f32_to_u32(4.25f);
        add_vec(s, "v257_nonfinite_mix", 257, b);
    }

    /* ---- 5. Vocab = 4096 vectors ---- */
    {
        uint32_t *b = (uint32_t *)malloc(4096u * sizeof(uint32_t));
        if (!b) exit(2);

        uint64_t lcg = 0xCAFEBABE12345678ULL;
        for (int i = 0; i < 4096; i++) {
            float x = (float)((int64_t)(lcg_next(&lcg) >> 33) - (1LL << 30)) / (float)(1LL << 28);
            b[i] = f32_to_u32(x);
        }
        b[17]   = f32_to_u32(3.5f);
        b[42]   = f32_to_u32(3.5f);
        b[500]  = f32_to_u32(3.5f);
        b[4095] = f32_to_u32(3.5f);
        add_vec(s, "v4096_peaked_ties", 4096, b);

        /* Uniform/flat distribution: top-256 mass is ~256/4096 = 6.25% < top_p=0.95 -> exercises Case B fallback! */
        for (int i = 0; i < 4096; i++) {
            float x = 0.5f - (float)(i & 15) * 0.01f;
            b[i] = f32_to_u32(x);
        }
        add_vec(s, "v4096_flat_nucleus_fallback", 4096, b);

        /* Nonfinite mix at V=4096 */
        lcg = 0x0F1E2D3C4B5A6978ULL;
        for (int i = 0; i < 4096; i++) {
            float x = (float)((int64_t)(lcg_next(&lcg) >> 33) - (1LL << 30)) / (float)(1LL << 28);
            b[i] = f32_to_u32(x);
        }
        for (int i = 0; i < 4096; i += 511) b[i] = QNAN_BITS;
        b[300]  = NINF_BITS;
        b[3999] = f32_to_u32(5.5f);
        b[1234] = f32_to_u32(5.5f);
        add_vec(s, "v4096_nonfinite_ties", 4096, b);
        free(b);
    }

    /* ---- 6. Direct pre-sorted top-k vectors for tripi_engine_sample_topk ---- */
    {
        int32_t  ids1[1]  = { 19 };
        uint32_t val1[1]  = { f32_to_u32(2.75f) };
        add_tvec(s, "tk1_single", 1, ids1, val1);

        int32_t  ids5[5]  = { 3, 12, 19, 1, 8 };
        uint32_t val5[5]  = { f32_to_u32(3.0f), f32_to_u32(3.0f), f32_to_u32(2.0f), f32_to_u32(1.0f), f32_to_u32(-1.0f) };
        add_tvec(s, "tk5_ties", 5, ids5, val5);

        int32_t  ids5nf[5] = { 7, 2, 9, 4, 6 };
        uint32_t val5nf[5] = { f32_to_u32(2.5f), f32_to_u32(1.0f), NINF_BITS, QNAN_BITS, QNAN_BITS };
        add_tvec(s, "tk5_tail_nonfinite", 5, ids5nf, val5nf);

        int32_t  ids5nan0[5] = { 4, 5, 6, 7, 8 };
        uint32_t val5nan0[5] = { QNAN_BITS, QNAN_BITS, QNAN_BITS, QNAN_BITS, QNAN_BITS };
        add_tvec(s, "tk5_nan_head", 5, ids5nan0, val5nan0);

        int32_t  ids5pinf[5] = { 2, 5, 1, 3, 4 };
        uint32_t val5pinf[5] = { PINF_BITS, PINF_BITS, f32_to_u32(4.0f), f32_to_u32(1.0f), NINF_BITS };
        add_tvec(s, "tk5_pinf_head", 5, ids5pinf, val5pinf);

        int32_t  ids5ninf[5] = { 0, 1, 2, 3, 4 };
        uint32_t val5ninf[5] = { NINF_BITS, NINF_BITS, NINF_BITS, NINF_BITS, NINF_BITS };
        add_tvec(s, "tk5_ninf_head", 5, ids5ninf, val5ninf);

        /* n_top = 40 */
        int32_t  ids40[40];
        uint32_t val40[40];
        for (int i = 0; i < 40; i++) {
            ids40[i] = (i * 37 + 5) % 4096;
            val40[i] = f32_to_u32(4.0f - (float)i * 0.125f);
        }
        add_tvec(s, "tk40_ranked", 40, ids40, val40);

        /* n_top = 256 */
        int32_t  ids256[256];
        uint32_t val256[256];
        for (int i = 0; i < 256; i++) {
            ids256[i] = (i * 13 + 3) % 4096;
            val256[i] = f32_to_u32(3.0f - (float)i * 0.02f);
        }
        add_tvec(s, "tk256_ranked", 256, ids256, val256);

        /* n_top = 300 (> 256 internal clamp boundary!) */
        int32_t  ids300[300];
        uint32_t val300[300];
        for (int i = 0; i < 300; i++) {
            ids300[i] = (i * 11 + 1) % 4096;
            val300[i] = f32_to_u32(2.5f - (float)i * 0.01f);
        }
        add_tvec(s, "tk300_overcap", 300, ids300, val300);
    }

    /* ---- 7. Recent history vectors (0, 1, 5, 32, 64, 80 + duplicates + out-of-range) ---- */
    {
        add_rec(s, "rec_empty", 0, NULL);

        int32_t r1[1] = { 2 };
        add_rec(s, "rec_1_id2", 1, r1);

        int32_t r5[5] = { 2, -1, 4, 2, 999999 };
        add_rec(s, "rec_5_dups_oob", 5, r5);

        int32_t r32[32];
        for (int i = 0; i < 32; i++) r32[i] = (i * 19 + 7) % 4096;
        r32[3] = 17;
        r32[9] = 42;
        add_rec(s, "rec_32_mixed", 32, r32);

        int32_t r64[64];
        for (int i = 0; i < 64; i++) r64[i] = (i * 7 + 11) % 257;
        r64[0] = 11;
        r64[63] = 128;
        add_rec(s, "rec_64_exact_window", 64, r64);

        /* Length 80 (>64 window): IDs 17, 42, 2, 11 placed in indices 0..15 MUST be ignored;
         * IDs 500, 4, 256 placed in indices 16..79 MUST be penalized! */
        int32_t r80[80];
        for (int i = 0; i < 16; i++) r80[i] = (i == 0) ? 17 : ((i == 1) ? 42 : ((i == 2) ? 2 : 11));
        for (int i = 16; i < 80; i++) r80[i] = 100 + i;
        r80[16] = 500;
        r80[40] = 4;
        r80[79] = 256;
        add_rec(s, "rec_80_over_window", 80, r80);
    }

    /* ---- 8. Register comprehensive golden test cases ---- */
    int cidx = 0;
    char cname[64];

    /* 8A. Vocab = 1 edge cases (greedy, sampled, null params, null rng, nonfinite) */
    record_case(s, "v1_finite_greedy",      CASE_FULL, "v1_finite", "-", 1, false, false, 0.0f,  40, 0.95f, 1.0f, 42, 0x1001ULL);
    record_case(s, "v1_finite_sampled",     CASE_FULL, "v1_finite", "-", 1, false, false, 0.7f,   1, 0.95f, 1.0f, 42, 0x1002ULL);
    record_case(s, "v1_finite_null_params", CASE_FULL, "v1_finite", "-", 1, true,  false, 0.0f,   0, 1.0f,  1.0f, 0,  0x1003ULL);
    record_case(s, "v1_finite_null_rng",    CASE_FULL, "v1_finite", "-", 1, false, true,  0.8f,   0, 0.9f,  1.0f, 42, 0x1004ULL);
    record_case(s, "v1_nan_sampled",        CASE_FULL, "v1_nan",    "-", 1, false, false, 0.7f,   0, 0.95f, 1.0f, 42, 0x1005ULL);
    record_case(s, "v1_ninf_sampled",       CASE_FULL, "v1_ninf",   "-", 1, false, false, 0.7f,   0, 0.95f, 1.0f, 42, 0x1006ULL);

    /* 8B. Vocab = 2 edge cases (ties, signed zero, NaN/+Inf, k in {0,1,2,5}, RP) */
    record_case(s, "v2_distinct_greedy",    CASE_FULL,   "v2_distinct",        "-", 2, false, false, 0.0f,  0, 1.0f,  1.0f,  42, 0x2001ULL);
    record_case(s, "v2_distinct_k1_parity", CASE_PARITY, "v2_distinct",        "-", 2, false, false, 0.7f,  1, 0.95f, 1.0f,  42, 0x2002ULL);
    record_case(s, "v2_distinct_k2_ge_v",   CASE_FULL,   "v2_distinct",        "-", 2, false, false, 0.9f,  2, 0.95f, 1.0f,  42, 0x2003ULL);
    record_case(s, "v2_distinct_k5_gt_v",   CASE_FULL,   "v2_distinct",        "-", 2, false, false, 0.9f,  5, 0.5f,  1.0f,  42, 0x2004ULL);
    record_case(s, "v2_tie_greedy",         CASE_FULL,   "v2_tie",             "-", 2, false, false, 0.0f,  0, 1.0f,  1.0f,  42, 0x2005ULL);
    record_case(s, "v2_tie_sampled_seed1",  CASE_FULL,   "v2_tie",             "-", 2, false, false, 1.0f,  0, 1.0f,  1.0f,  42, 0x2006ULL);
    record_case(s, "v2_tie_sampled_seed2",  CASE_FULL,   "v2_tie",             "-", 2, false, false, 1.0f,  0, 1.0f,  1.0f,  42, 0x999999999999ULL);
    record_case(s, "v2_signed_zero_greedy", CASE_FULL,   "v2_signed_zero_tie", "-", 2, false, false, 0.0f,  0, 1.0f,  1.0f,  42, 0x2007ULL);
    record_case(s, "v2_nan_pinf_greedy",    CASE_FULL,   "v2_nan_pinf",        "-", 2, false, false, 0.0f,  0, 1.0f,  1.0f,  42, 0x2008ULL);
    record_case(s, "v2_nan_pinf_sampled",   CASE_FULL,   "v2_nan_pinf",        "-", 2, false, false, 0.8f,  0, 0.95f, 1.0f,  42, 0x2009ULL);

    /* 8C. Vocab = 7 edge cases: ties, nonfinite, negative RP, temperature/rp/top_p canonicalization boundaries */
    {
        const float temps[] = { -1.0f, 0.0f, 1e-7f, 1e-5f, 0.2f, 0.7f, 1.5f, 5.0f };
        for (size_t i = 0; i < sizeof(temps) / sizeof(temps[0]); i++) {
            snprintf(cname, sizeof(cname), "v7_temp_sweep_%zu", i);
            record_case(s, cname, CASE_FULL, "v7_ties_mixed", "rec_5_dups_oob", 7,
                        false, false, temps[i], 5, 0.95f, 1.15f, 100u + i, 0x3000ULL + (uint64_t)i * 131ULL);
        }
        const int32_t ks[] = { -5, 0, 1, 5, 7, 40, 256, 300 };
        for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); i++) {
            snprintf(cname, sizeof(cname), "v7_k_sweep_%zu", i);
            CaseKind ck = (ks[i] > 0 && ks[i] < 7) ? CASE_PARITY : CASE_FULL;
            record_case(s, cname, ck, "v7_ties_mixed", "rec_1_id2", 7,
                        false, false, 0.8f, ks[i], 0.9f, 1.25f, 200u + i, 0x3100ULL + (uint64_t)i * 257ULL);
        }
        const float topps[] = { -0.5f, 0.0f, 0.01f, 0.5f, 0.9f, 0.95f, 0.9999f, 1.0f, 1.5f };
        for (size_t i = 0; i < sizeof(topps) / sizeof(topps[0]); i++) {
            snprintf(cname, sizeof(cname), "v7_topp_sweep_%zu", i);
            record_case(s, cname, CASE_PARITY, "v7_ties_mixed", "rec_empty", 7,
                        false, false, 0.9f, 5, topps[i], 1.0f, 300u + i, 0x3200ULL + (uint64_t)i * 409ULL);
        }
        const float rps[] = { 0.5f, 1.0f, 1.00005f, 1.05f, 1.15f, 1.5f, 2.0f };
        for (size_t i = 0; i < sizeof(rps) / sizeof(rps[0]); i++) {
            snprintf(cname, sizeof(cname), "v7_rp_pos_greedy_%zu", i);
            record_case(s, cname, CASE_FULL, "v7_ties_mixed", "rec_1_id2", 7,
                        false, false, 0.0f, 0, 1.0f, rps[i], 400u + i, 0x3300ULL + (uint64_t)i);
            snprintf(cname, sizeof(cname), "v7_rp_neg_greedy_%zu", i);
            record_case(s, cname, CASE_FULL, "v7_all_neg", "rec_5_dups_oob", 7,
                        false, false, 0.0f, 0, 1.0f, rps[i], 450u + i, 0x3350ULL + (uint64_t)i);
        }
        /* Nonfinite vectors at V=7 */
        const char *nf_vecs[] = { "v7_nan_ninf_ties", "v7_all_nan", "v7_pinf_tie", "v7_all_ninf" };
        for (size_t i = 0; i < sizeof(nf_vecs) / sizeof(nf_vecs[0]); i++) {
            snprintf(cname, sizeof(cname), "v7_nf_greedy_%s", nf_vecs[i]);
            record_case(s, cname, CASE_FULL, nf_vecs[i], "rec_5_dups_oob", 7,
                        false, false, 0.0f, 0, 1.0f, 1.2f, 500u + i, 0x3400ULL + (uint64_t)i);
            snprintf(cname, sizeof(cname), "v7_nf_sampled_full_%s", nf_vecs[i]);
            record_case(s, cname, CASE_FULL, nf_vecs[i], "rec_5_dups_oob", 7,
                        false, false, 0.7f, 0, 0.95f, 1.2f, 510u + i, 0x3410ULL + (uint64_t)i * 97ULL);
            snprintf(cname, sizeof(cname), "v7_nf_sampled_k5_parity_%s", nf_vecs[i]);
            record_case(s, cname, CASE_PARITY, nf_vecs[i], "rec_5_dups_oob", 7,
                        false, false, 0.7f, 5, 0.95f, 1.2f, 520u + i, 0x3420ULL + (uint64_t)i * 97ULL);
        }
        /* History > 64 window test at V=7: id 2 is in earliest 16 (ignored), id 4 is in last 64 (penalized) */
        record_case(s, "v7_rec80_window_greedy",  CASE_FULL, "v7_ties_mixed", "rec_80_over_window", 7,
                    false, false, 0.0f, 0, 1.0f, 1.5f, 530, 0x3430ULL);
        record_case(s, "v7_rec80_window_sampled", CASE_FULL, "v7_ties_mixed", "rec_80_over_window", 7,
                    false, false, 0.8f, 5, 0.9f, 1.5f, 531, 0x3431ULL);
    }

    /* 8D. Vocab = 257 (critical boundary around top-k=256!) */
    {
        const int32_t ks[] = { 0, 1, 5, 40, 256, 257, 300 };
        const float temps[] = { 0.0f, 0.7f, 1.2f };
        const char *recs[] = { "rec_empty", "rec_64_exact_window", "rec_80_over_window" };
        for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
            for (size_t ti = 0; ti < sizeof(temps) / sizeof(temps[0]); ti++) {
                const char *rname = recs[(ki + ti) % 3];
                float rp = ((ki + ti) % 2 == 0) ? 1.0f : 1.3f;
                float tp = (ki % 2 == 0) ? 0.9f : 1.0f;
                CaseKind ck = (ks[ki] > 0 && ks[ki] <= 256) ? CASE_PARITY : CASE_FULL;
                snprintf(cname, sizeof(cname), "v257_peaked_k%d_t%zu", ks[ki], ti);
                record_case(s, cname, ck, "v257_peaked_ties", rname, 257,
                            false, false, temps[ti], ks[ki], tp, rp, 600u + (uint64_t)cidx,
                            0x4000ULL + (uint64_t)cidx * 0x9E3779B9ULL);
                cidx++;
            }
        }
        /* Flat V=257 with top_k=0/300 & top_p=0.9999 -> tests 257th token beyond 256 top[] */
        record_case(s, "v257_flat_k0_topp9999",   CASE_FULL, "v257_flat", "rec_empty", 257,
                    false, false, 1.0f, 0,   0.9999f, 1.0f, 701, 0x4501ULL);
        record_case(s, "v257_flat_k300_topp9999", CASE_FULL, "v257_flat", "rec_empty", 257,
                    false, false, 1.0f, 300, 0.9999f, 1.0f, 702, 0x4502ULL);
        record_case(s, "v257_nonfinite_k40_par",  CASE_PARITY, "v257_nonfinite_mix", "rec_64_exact_window", 257,
                    false, false, 0.7f, 40,  0.95f,   1.2f, 703, 0x4503ULL);
        record_case(s, "v257_nonfinite_k0_full",  CASE_FULL, "v257_nonfinite_mix", "rec_64_exact_window", 257,
                    false, false, 0.7f, 0,   0.95f,   1.2f, 704, 0x4504ULL);
    }

    /* 8E. Vocab = 4096: full decode-acceleration parity matrix + Case B nucleus-beyond-256 + k=300/4096/5000 */
    {
        const float temps[] = { 0.0f, 0.3f, 0.7f, 1.2f };
        const int32_t par_ks[] = { 1, 5, 40, 256 };
        const float topps[] = { 0.5f, 0.95f, 1.0f };
        const float rps[] = { 1.0f, 1.15f, 1.5f };

        /* W9.1 decode-acceleration parity sweep across ties + recent history */
        for (size_t ti = 0; ti < sizeof(temps) / sizeof(temps[0]); ti++) {
            for (size_t ki = 0; ki < sizeof(par_ks) / sizeof(par_ks[0]); ki++) {
                float tp = topps[(ti + ki) % 3];
                float rp = rps[(ti * 2 + ki) % 3];
                const char *rn = (ki % 2 == 0) ? "rec_32_mixed" : "rec_80_over_window";
                snprintf(cname, sizeof(cname), "v4096_w91_par_t%zu_k%d", ti, par_ks[ki]);
                record_case(s, cname, CASE_PARITY, "v4096_peaked_ties", rn, 4096,
                            false, false, temps[ti], par_ks[ki], tp, rp, 800u + (uint64_t)cidx,
                            0x5000ULL + (uint64_t)cidx * 0xBF58476DULL);
                cidx++;
            }
        }

        /* Full-vocab & k >= 256 / k >= vocab cases at V=4096 */
        const int32_t big_ks[] = { 0, 300, 4096, 5000 };
        for (size_t ki = 0; ki < sizeof(big_ks) / sizeof(big_ks[0]); ki++) {
            snprintf(cname, sizeof(cname), "v4096_peaked_k%d_topp95", big_ks[ki]);
            record_case(s, cname, CASE_FULL, "v4096_peaked_ties", "rec_32_mixed", 4096,
                        false, false, 0.8f, big_ks[ki], 0.95f, 1.15f, 900u + ki,
                        0x6000ULL + (uint64_t)ki * 0x12345ULL);

            snprintf(cname, sizeof(cname), "v4096_flat_caseb_fb_k%d", big_ks[ki]);
            record_case(s, cname, CASE_FULL, "v4096_flat_nucleus_fallback", "rec_empty", 4096,
                        false, false, 1.0f, big_ks[ki], 0.95f, 1.0f, 920u + ki,
                        0x6100ULL + (uint64_t)ki * 0x54321ULL);
        }

        /* Nonfinite ties + NULL rng at V=4096 */
        record_case(s, "v4096_nf_greedy",        CASE_FULL,   "v4096_nonfinite_ties", "rec_80_over_window", 4096,
                    false, false, 0.0f, 0,   1.0f,  1.2f, 950, 0x6201ULL);
        record_case(s, "v4096_nf_k40_parity",    CASE_PARITY, "v4096_nonfinite_ties", "rec_80_over_window", 4096,
                    false, false, 0.7f, 40,  0.95f, 1.2f, 951, 0x6202ULL);
        record_case(s, "v4096_nf_k0_full",       CASE_FULL,   "v4096_nonfinite_ties", "rec_80_over_window", 4096,
                    false, false, 0.7f, 0,   0.95f, 1.2f, 952, 0x6203ULL);
        record_case(s, "v4096_peaked_null_rng",  CASE_FULL,   "v4096_peaked_ties",    "rec_32_mixed",       4096,
                    false, true,  0.7f, 40,  0.95f, 1.0f, 953, 0x6204ULL);
        record_case(s, "v4096_peaked_null_p",    CASE_FULL,   "v4096_peaked_ties",    "rec_32_mixed",       4096,
                    true,  false, 0.0f, 0,   1.0f,  1.0f, 0,   0x6205ULL);
    }

    /* 8F. Direct supplied sorted top-k cases (tripi_engine_sample_topk) */
    {
        record_case(s, "topk_n1_greedy",         CASE_TOPK, "tk1_single",         "-", 4096, false, false, 0.0f,  1,   1.0f,  1.0f, 1001, 0x7001ULL);
        record_case(s, "topk_n1_sampled_rngpar", CASE_TOPK, "tk1_single",         "-", 4096, false, false, 0.7f,  1,   0.95f, 1.0f, 1002, 0x7002ULL);
        record_case(s, "topk_n5_ties_greedy",    CASE_TOPK, "tk5_ties",           "-", 4096, false, false, 0.0f,  5,   1.0f,  1.0f, 1003, 0x7003ULL);
        record_case(s, "topk_n5_ties_t07_p05",   CASE_TOPK, "tk5_ties",           "-", 4096, false, false, 0.7f,  5,   0.5f,  1.0f, 1004, 0x7004ULL);
        record_case(s, "topk_n5_ties_t12_p10",   CASE_TOPK, "tk5_ties",           "-", 4096, false, false, 1.2f,  5,   1.0f,  1.0f, 1005, 0x7005ULL);
        record_case(s, "topk_n5_tail_nf",        CASE_TOPK, "tk5_tail_nonfinite", "-", 4096, false, false, 0.8f,  5,   0.95f, 1.0f, 1006, 0x7006ULL);
        record_case(s, "topk_n5_nan_head",       CASE_TOPK, "tk5_nan_head",       "-", 4096, false, false, 0.8f,  5,   0.95f, 1.0f, 1007, 0x7007ULL);
        record_case(s, "topk_n5_pinf_head",      CASE_TOPK, "tk5_pinf_head",      "-", 4096, false, false, 0.8f,  5,   0.95f, 1.0f, 1008, 0x7008ULL);
        record_case(s, "topk_n5_ninf_head",      CASE_TOPK, "tk5_ninf_head",      "-", 4096, false, false, 0.8f,  5,   0.95f, 1.0f, 1009, 0x7009ULL);
        record_case(s, "topk_n40_t07_p09",       CASE_TOPK, "tk40_ranked",        "-", 4096, false, false, 0.7f,  40,  0.9f,  1.0f, 1010, 0x7010ULL);
        record_case(s, "topk_n40_null_rng",      CASE_TOPK, "tk40_ranked",        "-", 4096, false, true,  0.7f,  40,  0.9f,  1.0f, 1011, 0x7011ULL);
        record_case(s, "topk_n256_t09_p08",      CASE_TOPK, "tk256_ranked",       "-", 4096, false, false, 0.9f,  256, 0.8f,  1.0f, 1012, 0x7012ULL);
        record_case(s, "topk_n300_clamp256",     CASE_TOPK, "tk300_overcap",      "-", 4096, false, false, 1.0f,  300, 0.95f, 1.0f, 1013, 0x7013ULL);
        record_case(s, "topk_n5_null_params",    CASE_TOPK, "tk5_ties",           "-", 4096, true,  false, 0.0f,  0,   1.0f,  1.0f, 0,    0x7014ULL);
    }
}

/* ---- Deterministic Pointer-Free Serializer ---- */

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_reserve(StrBuf *sb, size_t extra) {
    if (sb->len + extra + 1u <= sb->cap) return;
    size_t nc = sb->cap ? sb->cap * 2u : 65536u;
    while (nc < sb->len + extra + 1u) nc *= 2u;
    char *nb = (char *)realloc(sb->buf, nc);
    if (!nb) { fprintf(stderr, "oom sb\n"); exit(2); }
    sb->buf = nb;
    sb->cap = nc;
}

static void sb_puts(StrBuf *sb, const char *s) {
    size_t n = strlen(s);
    sb_reserve(sb, n);
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

static void serialize_suite(const GoldenSuite *s, StrBuf *sb) {
    char line[512];
    snprintf(line, sizeof(line),
             "# TriPi Sampler Golden Baseline (Task A4) - pointer-free, exact IEEE-754 u32 bits\n"
             "FORMAT_VERSION %d\n"
             "SOURCE csrc/tripi_sampler.c\n"
             "GEN_ARCH %s\n"
             "GEN_EXPF_PROBE 0x%016" PRIx64 "\n"
             "COUNTS %d %d %d %d\n",
             s->format_version, s->gen_arch, s->gen_expf_probe,
             s->n_vecs, s->n_tvecs, s->n_recs, s->n_cases);
    sb_puts(sb, line);

    for (int i = 0; i < s->n_vecs; i++) {
        const LogitVec *v = &s->vecs[i];
        snprintf(line, sizeof(line), "VEC %s %d", v->name, v->vocab);
        sb_puts(sb, line);
        for (int j = 0; j < v->vocab; j++) {
            snprintf(line, sizeof(line), " %08x", v->bits[j]);
            sb_puts(sb, line);
        }
        sb_puts(sb, "\n");
    }

    for (int i = 0; i < s->n_tvecs; i++) {
        const TopkVec *tv = &s->tvecs[i];
        snprintf(line, sizeof(line), "TOPK_VEC %s %d", tv->name, tv->n_top);
        sb_puts(sb, line);
        for (int j = 0; j < tv->n_top; j++) {
            snprintf(line, sizeof(line), " %" PRId32 ":%08x", tv->ids[j], tv->bits[j]);
            sb_puts(sb, line);
        }
        sb_puts(sb, "\n");
    }

    for (int i = 0; i < s->n_recs; i++) {
        const RecentVec *r = &s->recs[i];
        snprintf(line, sizeof(line), "REC %s %d", r->name, r->n_recent);
        sb_puts(sb, line);
        for (int j = 0; j < r->n_recent; j++) {
            snprintf(line, sizeof(line), " %" PRId32, r->ids[j]);
            sb_puts(sb, line);
        }
        sb_puts(sb, "\n");
    }

    for (int i = 0; i < s->n_cases; i++) {
        const GoldenCase *gc = &s->cases[i];
        const char *kstr = (gc->kind == CASE_FULL) ? "FULL" :
                           (gc->kind == CASE_TOPK) ? "TOPK" : "PARITY";
        snprintf(line, sizeof(line),
                 "CASE %s %s %s %s %d %d %d %08x %" PRId32 " %08x %08x %016" PRIx64 " %016" PRIx64 " %d"
                 " => %08x %" PRId32 " %08x %08x %d %d %" PRId32 " %016" PRIx64 "\n",
                 gc->id, kstr, gc->vec_name, gc->rec_name, gc->vocab,
                 gc->params_null ? 1 : 0, gc->rng_null ? 1 : 0,
                 gc->temp_bits, gc->top_k, gc->top_p_bits, gc->rp_bits,
                 gc->seed, gc->rng_in, gc->uses_expf,
                 gc->canon_temp_bits, gc->canon_top_k, gc->canon_top_p_bits, gc->canon_rp_bits,
                 gc->canon_greedy, gc->canon_stoch_verify, gc->out_tok, gc->rng_out);
        sb_puts(sb, line);
    }
}

/* ---- Parser ---- */

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static bool parse_suite_text(const char *text, GoldenSuite *s) {
    memset(s, 0, sizeof(*s));
    const char *p = text;
    int exp_v = -1, exp_tv = -1, exp_r = -1, exp_c = -1;

    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t llen = nl ? (size_t)(nl - p) : strlen(p);
        if (llen > 0 && p[llen - 1] == '\r') llen--;
        const char *next_p = nl ? (nl + 1) : (p + strlen(p));
        if (llen == 0 || p[0] == '#') { p = next_p; continue; }

        char *line = (char *)malloc(llen + 1u);
        if (!line) return false;
        memcpy(line, p, llen);
        line[llen] = '\0';

        if (strncmp(line, "FORMAT_VERSION ", 15) == 0) {
            s->format_version = atoi(line + 15);
        } else if (strncmp(line, "SOURCE ", 7) == 0) {
            /* informational */
        } else if (strncmp(line, "GEN_ARCH ", 9) == 0) {
            snprintf(s->gen_arch, sizeof(s->gen_arch), "%s", line + 9);
        } else if (strncmp(line, "GEN_EXPF_PROBE ", 15) == 0) {
            s->gen_expf_probe = strtoull(line + 15, NULL, 16);
        } else if (strncmp(line, "COUNTS ", 7) == 0) {
            if (sscanf(line + 7, "%d %d %d %d", &exp_v, &exp_tv, &exp_r, &exp_c) != 4) {
                free(line); return false;
            }
        } else if (strncmp(line, "VEC ", 4) == 0) {
            char *tok = NULL, *save = NULL;
            tok = strtok_r(line + 4, " ", &save);
            if (!tok || s->n_vecs >= MAX_VECS) { free(line); return false; }
            LogitVec *v = &s->vecs[s->n_vecs++];
            snprintf(v->name, sizeof(v->name), "%s", tok);
            tok = strtok_r(NULL, " ", &save);
            if (!tok) { free(line); return false; }
            v->vocab = atoi(tok);
            if (v->vocab <= 0) { free(line); return false; }
            v->bits = (uint32_t *)malloc((size_t)v->vocab * sizeof(uint32_t));
            if (!v->bits) { free(line); return false; }
            for (int i = 0; i < v->vocab; i++) {
                tok = strtok_r(NULL, " ", &save);
                if (!tok) { free(line); return false; }
                v->bits[i] = (uint32_t)strtoul(tok, NULL, 16);
            }
        } else if (strncmp(line, "TOPK_VEC ", 9) == 0) {
            char *tok = NULL, *save = NULL;
            tok = strtok_r(line + 9, " ", &save);
            if (!tok || s->n_tvecs >= MAX_TOPK_VECS) { free(line); return false; }
            TopkVec *tv = &s->tvecs[s->n_tvecs++];
            snprintf(tv->name, sizeof(tv->name), "%s", tok);
            tok = strtok_r(NULL, " ", &save);
            if (!tok) { free(line); return false; }
            tv->n_top = atoi(tok);
            if (tv->n_top <= 0) { free(line); return false; }
            tv->ids = (int32_t *)malloc((size_t)tv->n_top * sizeof(int32_t));
            tv->bits = (uint32_t *)malloc((size_t)tv->n_top * sizeof(uint32_t));
            if (!tv->ids || !tv->bits) { free(line); return false; }
            for (int i = 0; i < tv->n_top; i++) {
                tok = strtok_r(NULL, " ", &save);
                if (!tok) { free(line); return false; }
                char *col = strchr(tok, ':');
                if (!col) { free(line); return false; }
                *col = '\0';
                tv->ids[i] = (int32_t)strtol(tok, NULL, 10);
                tv->bits[i] = (uint32_t)strtoul(col + 1, NULL, 16);
            }
        } else if (strncmp(line, "REC ", 4) == 0) {
            char *tok = NULL, *save = NULL;
            tok = strtok_r(line + 4, " ", &save);
            if (!tok || s->n_recs >= MAX_RECS) { free(line); return false; }
            RecentVec *r = &s->recs[s->n_recs++];
            snprintf(r->name, sizeof(r->name), "%s", tok);
            tok = strtok_r(NULL, " ", &save);
            if (!tok) { free(line); return false; }
            r->n_recent = atoi(tok);
            if (r->n_recent < 0) { free(line); return false; }
            if (r->n_recent > 0) {
                r->ids = (int32_t *)malloc((size_t)r->n_recent * sizeof(int32_t));
                if (!r->ids) { free(line); return false; }
                for (int i = 0; i < r->n_recent; i++) {
                    tok = strtok_r(NULL, " ", &save);
                    if (!tok) { free(line); return false; }
                    r->ids[i] = (int32_t)strtol(tok, NULL, 10);
                }
            }
        } else if (strncmp(line, "CASE ", 5) == 0) {
            if (s->n_cases >= MAX_CASES) { free(line); return false; }
            GoldenCase *gc = &s->cases[s->n_cases++];
            char kstr[16];
            int pnull = 0, rnull = 0;
            int nscan = sscanf(
                line + 5,
                "%63s %15s %63s %63s %d %d %d %x %" SCNd32 " %x %x %" SCNx64 " %" SCNx64 " %d"
                " => %x %" SCNd32 " %x %x %d %d %" SCNd32 " %" SCNx64,
                gc->id, kstr, gc->vec_name, gc->rec_name, &gc->vocab,
                &pnull, &rnull,
                &gc->temp_bits, &gc->top_k, &gc->top_p_bits, &gc->rp_bits,
                &gc->seed, &gc->rng_in, &gc->uses_expf,
                &gc->canon_temp_bits, &gc->canon_top_k, &gc->canon_top_p_bits, &gc->canon_rp_bits,
                &gc->canon_greedy, &gc->canon_stoch_verify, &gc->out_tok, &gc->rng_out
            );
            if (nscan != 22) {
                fprintf(stderr, "parse error in CASE line (nscan=%d): %s\n", nscan, line);
                free(line);
                return false;
            }
            gc->params_null = (pnull != 0);
            gc->rng_null    = (rnull != 0);
            if (strcmp(kstr, "FULL") == 0) gc->kind = CASE_FULL;
            else if (strcmp(kstr, "TOPK") == 0) gc->kind = CASE_TOPK;
            else if (strcmp(kstr, "PARITY") == 0) gc->kind = CASE_PARITY;
            else { free(line); return false; }
        } else {
            fprintf(stderr, "unknown directive in golden file: %.40s\n", line);
            free(line);
            return false;
        }
        free(line);
        p = next_p;
    }

    if (s->format_version != GOLDEN_FORMAT_VERSION) {
        fprintf(stderr, "unsupported golden format version: %d (expected %d)\n",
                s->format_version, GOLDEN_FORMAT_VERSION);
        return false;
    }
    if (s->n_vecs != exp_v || s->n_tvecs != exp_tv || s->n_recs != exp_r || s->n_cases != exp_c) {
        fprintf(stderr, "golden count mismatch: got (%d,%d,%d,%d) expected (%d,%d,%d,%d)\n",
                s->n_vecs, s->n_tvecs, s->n_recs, s->n_cases, exp_v, exp_tv, exp_r, exp_c);
        return false;
    }
    return true;
}

/* ---- Verifier ---- */

static int verify_suite(const GoldenSuite *s) {
    uint64_t cur_probe = compute_expf_probe();
    bool libm_exact = (cur_probe == s->gen_expf_probe);
    printf("[sampler-golden] format=v%d gen_arch=%s cur_arch=%s expf_probe=%s (0x%016" PRIx64 " vs 0x%016" PRIx64 ")\n",
           s->format_version, s->gen_arch, host_arch_name(),
           libm_exact ? "exact_match" : "platform_libm_differs",
           cur_probe, s->gen_expf_probe);

    int n_fail = 0;
    int n_full = 0, n_topk = 0, n_parity = 0;
    int n_non_expf = 0, n_expf = 0;

    for (int i = 0; i < s->n_cases; i++) {
        const GoldenCase *gc = &s->cases[i];
        TriPiGenParams gp;
        memset(&gp, 0, sizeof(gp));
        gp.temperature    = u32_to_f32(gc->temp_bits);
        gp.top_k          = gc->top_k;
        gp.top_p          = u32_to_f32(gc->top_p_bits);
        gp.repeat_penalty = u32_to_f32(gc->rp_bits);
        gp.seed           = gc->seed;
        const TriPiGenParams *pgp = gc->params_null ? NULL : &gp;

        TriPiCanonSampler cs;
        memset(&cs, 0, sizeof(cs));
        tripi_canonicalize_sampler(pgp, gc->vocab, &cs);

        if (f32_to_u32(cs.temperature) != gc->canon_temp_bits ||
            cs.top_k != gc->canon_top_k ||
            f32_to_u32(cs.top_p) != gc->canon_top_p_bits ||
            f32_to_u32(cs.repeat_penalty) != gc->canon_rp_bits ||
            (cs.greedy ? 1 : 0) != gc->canon_greedy ||
            (cs.stoch_verify_supported ? 1 : 0) != gc->canon_stoch_verify) {
            fprintf(stderr, "FAIL [CANON] %s: canon mismatch\n", gc->id);
            n_fail++;
            continue;
        }

        if (gc->uses_expf) n_expf++; else n_non_expf++;

        uint64_t rng = gc->rng_in;
        uint64_t *prng = gc->rng_null ? NULL : &rng;
        int32_t got_tok = -1;
        uint64_t got_rng = gc->rng_in;

        if (gc->kind == CASE_TOPK) {
            n_topk++;
            const TopkVec *tv = find_tvec(s, gc->vec_name);
            if (!tv) { fprintf(stderr, "FAIL %s: missing tvec %s\n", gc->id, gc->vec_name); n_fail++; continue; }
            float *vals = (float *)malloc((size_t)tv->n_top * sizeof(float));
            if (!vals) return 1;
            for (int j = 0; j < tv->n_top; j++) vals[j] = u32_to_f32(tv->bits[j]);
            got_tok = tripi_engine_sample_topk(tv->ids, vals, tv->n_top, gc->vocab, pgp, prng);
            got_rng = gc->rng_null ? gc->rng_in : rng;
            free(vals);
        } else {
            if (gc->kind == CASE_FULL) n_full++; else n_parity++;
            const LogitVec *v = find_vec(s, gc->vec_name);
            if (!v || v->vocab != gc->vocab) {
                fprintf(stderr, "FAIL %s: missing/mismatch vec %s\n", gc->id, gc->vec_name);
                n_fail++; continue;
            }
            const RecentVec *rv = find_rec(s, gc->rec_name);
            float *logits = (float *)malloc((size_t)gc->vocab * sizeof(float));
            if (!logits) return 1;
            for (int j = 0; j < gc->vocab; j++) logits[j] = u32_to_f32(v->bits[j]);
            got_tok = tripi_engine_sample(logits, gc->vocab, pgp, prng,
                                          rv ? rv->ids : NULL, rv ? rv->n_recent : 0);
            got_rng = gc->rng_null ? gc->rng_in : rng;

            if (gc->kind == CASE_PARITY) {
                int32_t tids[256];
                float   tvals[256];
                int nt = ref_extract_sorted_topk(logits, gc->vocab, cs.top_k, cs.repeat_penalty,
                                                 rv ? rv->ids : NULL, rv ? rv->n_recent : 0,
                                                 tids, tvals);
                uint64_t rng2 = gc->rng_in;
                int32_t tok2 = tripi_engine_sample_topk(tids, tvals, nt, gc->vocab, pgp,
                                                        gc->rng_null ? NULL : &rng2);
                if (tok2 != got_tok || (!gc->rng_null && rng2 != got_rng)) {
                    fprintf(stderr, "FAIL [PARITY] %s: full=(%d,0x%016" PRIx64 ") topk=(%d,0x%016" PRIx64 ")\n",
                            gc->id, got_tok, got_rng, tok2, rng2);
                    n_fail++;
                    free(logits);
                    continue;
                }
            }
            free(logits);
        }

        if (got_rng != gc->rng_out) {
            fprintf(stderr, "FAIL [RNG] %s: got 0x%016" PRIx64 " expected 0x%016" PRIx64 "\n",
                    gc->id, got_rng, gc->rng_out);
            n_fail++;
            continue;
        }
        if (got_tok != gc->out_tok) {
            const char *kind_tag = (!gc->uses_expf || libm_exact) ? "BEHAVIOR_DIFF" : "PLATFORM_MATH_DIFF";
            fprintf(stderr, "FAIL [%s] %s: got tok=%" PRId32 " expected %" PRId32 " (uses_expf=%d, libm_exact=%d)\n",
                    kind_tag, gc->id, got_tok, gc->out_tok, gc->uses_expf, libm_exact ? 1 : 0);
            n_fail++;
            continue;
        }
    }

    /* Extra defensive check: invalid inputs (NULL logits / vocab<=0 / NULL top_ids / n_top<=0) */
    {
        uint64_t r = 0x12345678ULL;
        float dummy[1] = { 1.0f };
        int32_t did[1] = { 0 };
        if (tripi_engine_sample(NULL, 10, NULL, &r, NULL, 0) != 0 || r != 0x12345678ULL) n_fail++;
        if (tripi_engine_sample(dummy, 0, NULL, &r, NULL, 0) != 0 || r != 0x12345678ULL) n_fail++;
        if (tripi_engine_sample_topk(NULL, dummy, 1, 10, NULL, &r) != 0 || r != 0x12345678ULL) n_fail++;
        if (tripi_engine_sample_topk(did, NULL, 1, 10, NULL, &r) != 0 || r != 0x12345678ULL) n_fail++;
        if (tripi_engine_sample_topk(did, dummy, 0, 10, NULL, &r) != 0 || r != 0x12345678ULL) n_fail++;
    }

    printf("[sampler-golden] verified %d cases (FULL=%d TOPK=%d PARITY=%d | non_expf=%d expf=%d) failures=%d\n",
           s->n_cases, n_full, n_topk, n_parity, n_non_expf, n_expf, n_fail);
    return (n_fail == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--generate") == 0) {
        const char *out_path = (argc >= 3) ? argv[2] : DEFAULT_GOLDEN_PATH;
        GoldenSuite s;
        build_golden_suite(&s);
        StrBuf sb = { NULL, 0, 0 };
        serialize_suite(&s, &sb);
        FILE *f = fopen(out_path, "wb");
        if (!f) {
            fprintf(stderr, "error: cannot open %s for writing: %s\n", out_path, strerror(errno));
            free(sb.buf);
            suite_free(&s);
            return 1;
        }
        if (fwrite(sb.buf, 1, sb.len, f) != sb.len || fclose(f) != 0) {
            fprintf(stderr, "error: failed writing %s\n", out_path);
            free(sb.buf);
            suite_free(&s);
            return 1;
        }
        printf("[sampler-golden] generated %s (%zu bytes, %d vecs, %d tvecs, %d recs, %d cases)\n",
               out_path, sb.len, s.n_vecs, s.n_tvecs, s.n_recs, s.n_cases);
        free(sb.buf);
        suite_free(&s);
        return 0;
    }

    const char *path = (argc >= 2) ? argv[1] : DEFAULT_GOLDEN_PATH;
    size_t flen = 0;
    char *file_text = read_entire_file(path, &flen);
    if (!file_text) {
        fprintf(stderr, "error: failed to read golden fixture '%s': %s\n", path, strerror(errno));
        return 1;
    }

    /* 1. Replay every golden record from disk against csrc/tripi_sampler.c */
    GoldenSuite loaded;
    if (!parse_suite_text(file_text, &loaded)) {
        fprintf(stderr, "error: failed to parse golden fixture '%s'\n", path);
        free(file_text);
        suite_free(&loaded);
        return 1;
    }
    int vrc = verify_suite(&loaded);

    /* 2. Verify regeneration reproduces identical token IDs, RNG states, and fixture bytes */
    GoldenSuite regen;
    build_golden_suite(&regen);
    int regen_rc = 0;
    if (regen.n_cases != loaded.n_cases) {
        fprintf(stderr, "FAIL [REGEN] case count mismatch: regen=%d loaded=%d\n", regen.n_cases, loaded.n_cases);
        regen_rc = 1;
    } else {
        for (int i = 0; i < regen.n_cases; i++) {
            const GoldenCase *a = &regen.cases[i];
            const GoldenCase *b = &loaded.cases[i];
            if (strcmp(a->id, b->id) != 0 || a->out_tok != b->out_tok || a->rng_out != b->rng_out) {
                fprintf(stderr, "FAIL [REGEN] mismatch at case %d (%s vs %s): tok=(%d,%d) rng=(0x%016" PRIx64 ",0x%016" PRIx64 ")\n",
                        i, a->id, b->id, a->out_tok, b->out_tok, a->rng_out, b->rng_out);
                regen_rc = 1;
                break;
            }
        }
    }
    if (regen_rc == 0 && strcmp(regen.gen_arch, loaded.gen_arch) == 0 && regen.gen_expf_probe == loaded.gen_expf_probe) {
        StrBuf sb = { NULL, 0, 0 };
        serialize_suite(&regen, &sb);
        if (sb.len != flen || memcmp(sb.buf, file_text, flen) != 0) {
            fprintf(stderr, "FAIL [REGEN] regenerated fixture differs byte-for-byte from '%s' (regen=%zu disk=%zu)\n",
                    path, sb.len, flen);
            regen_rc = 1;
        } else {
            printf("[sampler-golden] regeneration check PASS (byte-identical %zu bytes, %d cases)\n",
                   flen, regen.n_cases);
        }
        free(sb.buf);
    } else if (regen_rc == 0) {
        printf("[sampler-golden] regeneration token+RNG parity PASS across arch (%s -> %s)\n",
               loaded.gen_arch, regen.gen_arch);
    }

    suite_free(&regen);
    suite_free(&loaded);
    free(file_text);

    if (vrc != 0 || regen_rc != 0) return 1;
    printf("ALL PASS (test_sampler_golden)\n");
    return 0;
}
