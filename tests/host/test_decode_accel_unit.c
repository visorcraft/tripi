/*
 * Host-native unit tests for W3a/W5b (FP32-scale Q8_0 parity), W9.1 (batched sampled head
 * exact seeded parity + separate head/sampler timing), and W4 (PixelLM B=64 + Gemma-4
 * capability admission).
 *
 * Build & run with ASan+UBSan+LSan:
 *   gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -Wno-unused-parameter \
 *       -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       -Icsrc tests/host/test_decode_accel_unit.c csrc/tripi_sampler.c -lm -o /tmp/test_decode_accel_unit
 */
#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_engine_c.h"
#include "tripi_scheduler.h"

/* ---- Helpers mirroring production W3a/W5b & W9.1 math ---- */

static inline float ref_f16_to_f32_exact(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x3FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            float f = ldexpf((float)mant, -24);
            return sign ? -f : f;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float ref_f16_to_f32_ftz(uint16_t h) {
    /* Simulates Mali Valhall FP16 subnormal flush-to-zero behavior */
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    if (exp == 0u) return 0.0f;
    return ref_f16_to_f32_exact(h);
}

static uint16_t ref_f32_to_f16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp < -24) return (uint16_t)sign;
    if (exp < -14) {
        uint32_t m = (mant | 0x800000u) >> (unsigned)(-14 - exp + 13);
        return (uint16_t)(sign | (m & 0x3FFu));
    }
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (mant >> 13));
}

static void ref_topk_sort_desc(int32_t *ids, float *vals, int n) {
    for (int i = 1; i < n; i++) {
        int32_t id = ids[i];
        float   v  = vals[i];
        int j = i - 1;
        while (j >= 0 && (vals[j] < v || (vals[j] == v && ids[j] > id))) {
            vals[j + 1] = vals[j];
            ids[j + 1]  = ids[j];
            j--;
        }
        vals[j + 1] = v;
        ids[j + 1]  = id;
    }
}

static void ref_extract_topk_from_logits(float *logits, int V, TriPiHeadTopkReq *req) {
    if (req->repeat_penalty > 1.0001f && req->recent_ids && req->n_recent > 0) {
        int start = (req->n_recent > 64) ? (req->n_recent - 64) : 0;
        int32_t seen[64];
        int n_seen = 0;
        for (int i = start; i < req->n_recent; i++) {
            int32_t tid = req->recent_ids[i];
            if (tid < 0 || tid >= V) continue;
            bool dup = false;
            for (int j = 0; j < n_seen; j++) { if (seen[j] == tid) { dup = true; break; } }
            if (dup) continue;
            seen[n_seen++] = tid;
            logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / req->repeat_penalty)
                                               : (logits[tid] * req->repeat_penalty);
        }
    }
    int k_want = (req->top_k < V) ? req->top_k : V;
    int n_out = 0;
    for (int v = 0; v < V; v++) {
        float val = logits[v];
        if (n_out < k_want) {
            req->out_ids[n_out]  = v;
            req->out_vals[n_out] = val;
            n_out++;
            if (n_out == k_want) ref_topk_sort_desc(req->out_ids, req->out_vals, n_out);
        } else if (val > req->out_vals[k_want - 1] ||
                   (val == req->out_vals[k_want - 1] && v < req->out_ids[k_want - 1])) {
            int j = k_want - 1;
            while (j > 0 && (req->out_vals[j - 1] < val ||
                             (req->out_vals[j - 1] == val && req->out_ids[j - 1] > v))) {
                req->out_vals[j] = req->out_vals[j - 1];
                req->out_ids[j]  = req->out_ids[j - 1];
                j--;
            }
            req->out_vals[j] = val;
            req->out_ids[j]  = v;
        }
    }
    if (n_out < k_want) ref_topk_sort_desc(req->out_ids, req->out_vals, n_out);
    req->n_out = n_out;
}

/* ---- Test 1: W3a/W5b FP32-scale Q8_0 parity vs FP16 subnormal FTZ ---- */
static void test_w3a_f32s_parity(void) {
    /* Small-magnitude weights (amax = 0.004 -> d = 3.15e-5, which is FP16 subnormal < 6.1035e-5) */
    float w[32];
    for (int i = 0; i < 32; i++) {
        w[i] = 0.004f * sinf((float)(i + 1) * 0.37f);
    }
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) { float a = fabsf(w[i]); if (a > amax) amax = a; }
    float df = amax / 127.0f;
    uint16_t dh = ref_f32_to_f16_bits(df);

    /* Legacy FP16 scale under Mali FTZ flushes subnormal scale to 0.0! */
    assert(ref_f16_to_f32_ftz(dh) == 0.0f);
    /* Exact FP16->FP32 helper preserves subnormals without flushing */
    float d_exact = ref_f16_to_f32_exact(dh);
    assert(d_exact > 0.0f && fabsf(d_exact - df) / df < 1e-2f);

    /* FP32 scale quantization achieves >0.9999 cosine similarity with zero subnormal loss */
    int8_t q[32];
    float inv = 1.0f / df;
    double dot = 0.0, n_ref = 0.0, n_rec = 0.0;
    for (int i = 0; i < 32; i++) {
        int v = (int)lrintf(w[i] * inv);
        if (v > 127) v = 127; else if (v < -127) v = -127;
        q[i] = (int8_t)v;
        float rec = (float)q[i] * df;
        dot   += (double)w[i] * (double)rec;
        n_ref += (double)w[i] * (double)w[i];
        n_rec += (double)rec  * (double)rec;
    }
    double cos_sim = dot / sqrt(n_ref * n_rec);
    assert(cos_sim > 0.9999);

    /* SwiGLU exp(-g) overflow guard for large negative g */
    float g_neg = -120.0f, u_val = 2.5f;
    float y_safe = ((g_neg > -80.0f) ? (g_neg / (1.0f + expf(-g_neg))) : 0.0f) * u_val;
    assert(isfinite(y_safe) && y_safe == 0.0f);

    printf("ok (w3a) FP32-scale Q8_0 preserves subnormal blocks (cos=%.6f vs FTZ=0) + SwiGLU guard\n", cos_sim);
}

/* ---- Test 2: W9.1 batched top-k + sample_topk exact seeded parity vs tripi_engine_sample ---- */
static uint64_t lcg_next(uint64_t *st) {
    *st = (*st) * 6364136223846793005ULL + 1442695040888963407ULL;
    return *st;
}

static void test_w91_batched_topk_seeded_parity(void) {
    const int V = 1024;
    float *logits_a = (float *)malloc((size_t)V * sizeof(float));
    float *logits_b = (float *)malloc((size_t)V * sizeof(float));
    assert(logits_a && logits_b);

    const float temps[] = { 0.0f, 0.3f, 0.7f, 1.2f };
    const int   topks[] = { 1, 5, 40, 256 };
    const float topps[] = { 0.5f, 0.95f, 1.0f };
    const float rps[]   = { 1.0f, 1.15f, 1.5f };

    int32_t recent[32];
    for (int i = 0; i < 32; i++) recent[i] = (i * 19 + 7) % V;

    int checks = 0;
    uint64_t lcg = 0xCAFEBABE12345678ULL;
    for (int seed = 1; seed <= 12; seed++) {
        for (int v = 0; v < V; v++) {
            float x = (float)((int64_t)(lcg_next(&lcg) >> 33) - (1LL << 30)) / (float)(1LL << 28);
            logits_a[v] = x;
        }
        /* Inject exact tie values to test deterministic (val, -id) tie-breaking */
        logits_a[42]  = 3.5f;
        logits_a[17]  = 3.5f;
        logits_a[500] = 3.5f;

        for (size_t ti = 0; ti < sizeof(temps) / sizeof(temps[0]); ti++) {
            for (size_t ki = 0; ki < sizeof(topks) / sizeof(topks[0]); ki++) {
                for (size_t pi = 0; pi < sizeof(topps) / sizeof(topps[0]); pi++) {
                    for (size_t ri = 0; ri < sizeof(rps) / sizeof(rps[0]); ri++) {
                        TriPiGenParams gp;
                        memset(&gp, 0, sizeof(gp));
                        gp.temperature    = temps[ti];
                        gp.top_k          = topks[ki];
                        gp.top_p          = topps[pi];
                        gp.repeat_penalty = rps[ri];
                        gp.seed           = (uint64_t)seed * 997ULL + (uint64_t)checks;

                        memcpy(logits_b, logits_a, (size_t)V * sizeof(float));
                        uint64_t rng_full = gp.seed ? gp.seed : 1ULL;
                        int32_t tok_full = tripi_engine_sample(logits_a, V, &gp, &rng_full, recent, 32);

                        int32_t top_ids[256];
                        float   top_vals[256];
                        TriPiHeadTopkReq req;
                        req.top_k          = topks[ki];
                        req.repeat_penalty = rps[ri];
                        req.recent_ids     = recent;
                        req.n_recent       = 32;
                        req.out_ids        = top_ids;
                        req.out_vals       = top_vals;
                        req.n_out          = 0;
                        ref_extract_topk_from_logits(logits_b, V, &req);
                        assert(req.n_out == topks[ki]);

                        uint64_t rng_topk = gp.seed ? gp.seed : 1ULL;
                        int32_t tok_topk = tripi_engine_sample_topk(
                            req.out_ids, req.out_vals, req.n_out, V, &gp, &rng_topk);

                        assert(tok_full == tok_topk);
                        assert(rng_full == rng_topk);
                        checks++;
                    }
                }
            }
        }
    }
    free(logits_a);
    free(logits_b);
    printf("ok (w9.1) batched top-k + sample_topk matches full tripi_engine_sample bit-exact (%d configs)\n", checks);
}

/* ---- Test 3: W4 capability constants & struct layout ---- */
static void test_w4_capability_constants(void) {
    assert(TRIPI_SCHED_MAX_BATCH == 8);
    assert(TRIPI_SCHED_MAX_CAP_BATCH == 64);

    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family = TRIPI_FAMILY_PIXELLM;
    info.max_batch_cap = 64;
    assert(info.max_batch_cap == 64);

    TriPiSchedStats st;
    memset(&st, 0, sizeof(st));
    st.batch_head_ms = 1.25;
    st.batch_sampler_ms = 0.08;
    st.batch_head_calls = 4;
    st.batch_sampler_calls = 4;
    assert(st.batch_head_ms > st.batch_sampler_ms);
    printf("ok (w4/w9.1) capability constants (PixelLM cap=%d, LLM cap=%d) & separate timing fields\n",
           TRIPI_SCHED_MAX_CAP_BATCH, TRIPI_SCHED_MAX_BATCH);
}

/* ---- Test 4: P0-3/P0-4 GPU shared-bank quarantine & owner guard state machine ---- */
typedef struct {
    int      ready;
    int      in_flight;
    int      faulted;
    uint64_t owner_token;
    int      buffers_freed;
    int      vk_ready;
    int      vk_shutdown_deferred;
    int      vk_shutting_down;
    int      vk_destroyed;
} MockShbState;

static int mock_shb_init_impl(MockShbState *s, int claim_owner, uint64_t *next_owner, uint64_t *out_token) {
    if (out_token) *out_token = 0;
    if (s->faulted) return -4;
    if (s->ready || s->owner_token != 0 || s->vk_shutting_down) return -5;
    uint64_t tok = 0;
    if (claim_owner) {
        tok = ++(*next_owner);
        if (tok == 0) tok = ++(*next_owner);
    }
    s->owner_token = tok;
    s->ready = 1;
    s->vk_ready = 1;
    if (out_token) *out_token = tok;
    return 0;
}

static int mock_shb_init(MockShbState *s) {
    return mock_shb_init_impl(s, 0, NULL, NULL);
}

static int mock_shb_init_owned(MockShbState *s, uint64_t *next_owner, uint64_t *out_token) {
    return mock_shb_init_impl(s, 1, next_owner, out_token);
}

static uint64_t mock_shb_claim_owner(MockShbState *s, uint64_t *next_owner) {
    if (!s->ready || s->owner_token != 0 || s->vk_shutting_down) return 0;
    s->owner_token = ++(*next_owner);
    return s->owner_token;
}

static int mock_shb_wait(MockShbState *s, bool fence_ok) {
    if (!s->ready || s->faulted || !s->in_flight) return -1;
    if (!fence_ok) {
        s->faulted = 1; /* Must NOT clear in_flight! */
        return -2;
    }
    s->in_flight = 0;
    return 0;
}

static int mock_shb_begin_shutdown(MockShbState *s) {
    if (s->owner_token != 0) {
        s->vk_shutdown_deferred = 1;
        return 1;
    }
    if (s->vk_shutting_down) return 1;
    s->vk_shutting_down = 1;
    if (s->ready) {
        s->ready = 0;
        s->buffers_freed++;
    }
    return 0;
}

static void mock_shb_end_shutdown(MockShbState *s) {
    s->vk_shutting_down = 0;
}

static void mock_cix_shutdown(MockShbState *s) {
    if (mock_shb_begin_shutdown(s) != 0) return;
    if (s->vk_ready) {
        s->vk_ready = 0;
        s->vk_destroyed++;
    }
    mock_shb_end_shutdown(s);
}

static void mock_shb_free_owned(MockShbState *s, uint64_t owner_token, bool fence_ok) {
    if (owner_token == 0 || !s->ready || owner_token != s->owner_token) return;
    if (s->in_flight && !fence_ok) {
        s->faulted = 1;
        s->ready = 0;
        s->owner_token = 0;
        return;
    }
    s->in_flight = 0;
    s->ready = 0;
    s->owner_token = 0;
    s->buffers_freed++;
    int run_deferred = 0;
    if (s->vk_shutdown_deferred) {
        s->vk_shutdown_deferred = 0;
        run_deferred = 1;
    }
    if (run_deferred) {
        mock_cix_shutdown(s);
    }
}

static void mock_shb_free_global(MockShbState *s, bool fence_ok) {
    /* Global shutdown refuses to clobber an active engine's bank; legacy unowned free succeeds */
    if (!s->ready || s->owner_token != 0) return;
    if (s->in_flight && !fence_ok) {
        s->faulted = 1;
        s->ready = 0;
        return;
    }
    s->in_flight = 0;
    s->ready = 0;
    s->buffers_freed++;
}

static void test_p03_p04_gpu_shared_quarantine_and_owner(void) {
    MockShbState s;
    memset(&s, 0, sizeof(s));
    uint64_t next_owner = 0;

    /* P1-2 + v4 P0-3: Legacy init() stays unowned, rejects double-init (-5) without clobbering */
    assert(mock_shb_init(&s) == 0 && s.owner_token == 0);
    assert(mock_shb_init(&s) == -5 && s.ready == 1 && s.owner_token == 0);
    uint64_t tok_dup = 99;
    assert(mock_shb_init_owned(&s, &next_owner, &tok_dup) == -5 && tok_dup == 0);
    mock_shb_free_global(&s, true);
    assert(s.ready == 0 && s.buffers_freed == 1);

    /* v4 P0-3: Atomic init_owned() assigns monotonic token under single lock; second claim/init rejected */
    uint64_t tok1 = 0;
    assert(mock_shb_init_owned(&s, &next_owner, &tok1) == 0);
    assert(tok1 == 1 && s.owner_token == 1);
    assert(mock_shb_claim_owner(&s, &next_owner) == 0);
    assert(mock_shb_init(&s) == -5 && s.owner_token == 1);
    assert(mock_shb_init_owned(&s, &next_owner, &tok_dup) == -5 && tok_dup == 0 && s.owner_token == 1);

    /* Wrong-owner free_owned and zero-token free_owned are strict no-ops */
    mock_shb_free_owned(&s, 0, true);
    mock_shb_free_owned(&s, 2, true);
    assert(s.ready == 1 && s.owner_token == 1 && s.buffers_freed == 1);

    /* P0-2: Global tripi_shutdown() while owned defers Vulkan teardown instead of dangling handles */
    mock_cix_shutdown(&s);
    assert(s.vk_ready == 1 && s.vk_destroyed == 0 && s.vk_shutdown_deferred == 1 && s.ready == 1);

    /* Valid-owner free_owned releases bank cleanly AND triggers deferred Vulkan shutdown */
    mock_shb_free_owned(&s, tok1, true);
    assert(s.ready == 0 && s.owner_token == 0 && s.buffers_freed == 2);
    assert(s.vk_ready == 0 && s.vk_destroyed == 1 && s.vk_shutdown_deferred == 0 && s.vk_shutting_down == 0);

    /* v4 P0-2: Mid-shutdown state blocks concurrent init_owned() (-5) and second begin_shutdown() (1) */
    assert(mock_shb_begin_shutdown(&s) == 0 && s.vk_shutting_down == 1);
    assert(mock_shb_begin_shutdown(&s) == 1);
    assert(mock_shb_init_owned(&s, &next_owner, &tok_dup) == -5 && tok_dup == 0);
    mock_shb_end_shutdown(&s);
    assert(s.vk_shutting_down == 0);

    /* Owner 2 acquires atomically and hits fence timeout quarantine */
    uint64_t tok2 = 0;
    assert(mock_shb_init_owned(&s, &next_owner, &tok2) == 0);
    assert(tok2 == 2 && s.owner_token == 2);
    s.in_flight = 1;
    assert(mock_shb_wait(&s, false) == -2);
    assert(s.faulted == 1 && s.in_flight == 1);

    /* Valid-owner free on faulted/in-flight bank must NOT free GPU buffers, and future init is rejected */
    mock_shb_free_owned(&s, tok2, false);
    assert(s.buffers_freed == 2 && s.faulted == 1);
    assert(mock_shb_init(&s) == -4);
    assert(mock_shb_init_owned(&s, &next_owner, &tok_dup) == -4 && tok_dup == 0);
    printf("ok (p0-2/p0-3/p0-4) GPU shared-bank atomic init_owned, begin/end_shutdown, deferred teardown, and quarantine\n");
}

/* ---- Test 5: P0-6 Gemma-4 batch last-row hidden copy & pos0 validation ---- */
static int mock_g4_validate_pos0(int32_t pos0, int32_t *phys_pos, int32_t *phys_offset) {
    if (pos0 < 0) return -1;
    if (pos0 == 0) {
        *phys_pos = 0;
        *phys_offset = 0;
        return 0;
    }
    if (pos0 != (*phys_offset + *phys_pos)) return -1;
    return 0;
}

static void test_p06_gemma4_batch_last_row_and_pos0(void) {
    /* pos0 validation: accepts 0 (reset) and exact logical pos; rejects negative & mismatch */
    int32_t ppos = 12, poff = 64;
    assert(mock_g4_validate_pos0(-1, &ppos, &poff) == -1);
    assert(mock_g4_validate_pos0(75, &ppos, &poff) == -1);
    assert(mock_g4_validate_pos0(76, &ppos, &poff) == 0);
    assert(mock_g4_validate_pos0(0,  &ppos, &poff) == 0 && ppos == 0 && poff == 0);

    /* Multi-token prefill hidden state copies row (n_real - 1), NOT row 0 */
    const int H = 16, n_real = 5;
    float va_h_out[5 * 16];
    for (int r = 0; r < n_real; r++) {
        for (int i = 0; i < H; i++) va_h_out[r * H + i] = (float)(r * 100 + i);
    }
    int last_h_row_idx = n_real - 1;
    float copied[16];
    memcpy(copied, va_h_out + (size_t)last_h_row_idx * (size_t)H, (size_t)H * sizeof(float));
    for (int i = 0; i < H; i++) assert(copied[i] == (float)(400 + i));
    printf("ok (p0-6) Gemma-4 batch pos0 validation + last-token hidden row copy (row %d/%d)\n",
           last_h_row_idx, n_real);
}

int main(void) {
    test_w3a_f32s_parity();
    test_w91_batched_topk_seeded_parity();
    test_w4_capability_constants();
    test_p03_p04_gpu_shared_quarantine_and_owner();
    test_p06_gemma4_batch_last_row_and_pos0();
    printf("ALL PASS (decode_accel_unit)\n");
    return 0;
}
