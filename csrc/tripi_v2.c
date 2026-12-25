// TriPi CIX P1 Engine - Multi-Architecture v2 Silicon-Native Runtime
// Targets Armv9.2 Cortex-A720 (USMMLA / SMMLA / SDOT / FP16) + Hybrid NPU/GPU split hooks.
// Supports:
//   - Dense GQA Transformers (ERNIE-4.5-0.3B, Llama, Qwen2/3 Dense)
//   - Standard MoE Transformers (Qwen3-30B-A3B Q4_K_M, SmallThinker-21B-A3B Q3_K_S)
#define _GNU_SOURCE
#include "tripi_v2.h"
#include "tripi_v2_test_hooks.h"
#include "tripi_v2_internal.h"
#include "tripi_v2_attn.h"
#include "tripi_arm_bfmmla.h"
#include "tripi_cpu_topo.h"
#include "tripi_executor.h"
#include "tripi_quant.inc"
#include "tripi_spec_moe_mask.h"
#include "tripi_moe_prune.h"
#include "tripi_kv_page.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define V2_MAX_THREADS 8
#define V2_MAX_M_TILE  8
#define V2_MAX_K       20480

static inline double v2_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static inline size_t v2_align64(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static inline void *v2_aligned_alloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    if (nbytes > SIZE_MAX - 63u) return NULL;
    size_t sz = ((nbytes + 63u) & ~(size_t)63u);
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

static inline void *v2_aligned_calloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    if (nbytes > SIZE_MAX - 63u) return NULL;
    size_t sz = ((nbytes + 63u) & ~(size_t)63u);
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
}

// ============================================================================
// Persistent 8-Thread Spin-Barrier Pool backed by R8 Shared CPU Executor
// Caller thread (tid=0, cpu0 @ 2.6 GHz) participates directly alongside 7 workers!
// ============================================================================
typedef struct {
    _Atomic int          initialized;
    _Atomic int          nt;                // currently active threads (1..n_spawned)
    _Atomic int          n_spawned;         // total threads created (1..V2_MAX_THREADS)
    int                  cpu_ids[V2_MAX_THREADS];
    TriPiExecutor       *ex;
    TriPiExecutorAdapter exec_adapter;

    /* R1: active per-instance backend context pointers propagated to workers */
    void                *active_abuf;
    void                *active_dense;
    void                *active_moe;
    void                *active_moe_slots;
    void                *active_moe_mtp;
    void                *active_q4;
    void                *active_q4_slots;
    void                *active_go;
    void                *active_e3;
} V2Pool;

static V2Pool P;
static pthread_mutex_t g_v2_dispatch_mu = PTHREAD_MUTEX_INITIALIZER;

/* R1: Forward declarations for per-instance context propagation into worker threads */
static void v2_tls_capture_to_pool(void);
static void v2_tls_restore_from_pool(void);

static _Thread_local int       g_v2_tls_has_orig_cpus = 0;
static _Thread_local cpu_set_t g_v2_tls_orig_cpus;

static void v2_pin_cpu(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void v2_pin_caller_save(int cpu) {
    if (cpu < 0) return;
    if (!g_v2_tls_has_orig_cpus) {
        cpu_set_t cur;
        CPU_ZERO(&cur);
        if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0) {
            g_v2_tls_orig_cpus = cur;
            g_v2_tls_has_orig_cpus = 1;
        }
    }
    v2_pin_cpu(cpu);
}

static _Thread_local int v2_in_parallel = 0;

typedef struct {
    V2TaskFn fn;
    void    *ctx;
} V2ExecTrampolineCtx;

static void v2_exec_trampoline(int tid, int nt, void *arg) {
    V2ExecTrampolineCtx *tc = (V2ExecTrampolineCtx *)arg;
    v2_in_parallel = 1;
    if (tid > 0) v2_tls_restore_from_pool();
    tc->fn(tid, nt, tc->ctx);
    v2_in_parallel = 0;
}

static _Atomic uint64_t g_v2_par_calls = 0;

static inline int v2_par_stats_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_PAR_STATS");
        v = (e && e[0] != '0') ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

int v2_pool_active_nt(void) {
    if (v2_in_parallel) return 1;
    int inited = atomic_load_explicit(&P.initialized, memory_order_acquire);
    int nt     = atomic_load_explicit(&P.nt, memory_order_acquire);
    return (inited && nt > 1) ? nt : 1;
}

/* Dispatch fn across the active pool and return the exact thread width nt used. */
static int v2_parallel_nt(V2TaskFn fn, void *ctx) {
    if (v2_in_parallel) {
        fn(0, 1, ctx);
        return 1;
    }
    pthread_mutex_lock(&g_v2_dispatch_mu);
    int inited = atomic_load_explicit(&P.initialized, memory_order_acquire);
    int nt     = atomic_load_explicit(&P.nt, memory_order_acquire);
    if (!inited || nt <= 1 || !P.ex) {
        pthread_mutex_unlock(&g_v2_dispatch_mu);
        fn(0, 1, ctx);
        return 1;
    }
    atomic_fetch_add_explicit(&g_v2_par_calls, 1u, memory_order_relaxed);
    v2_tls_capture_to_pool();
    V2ExecTrampolineCtx tctx = { fn, ctx };
    P.exec_adapter.parallel_fn(P.exec_adapter.ex, v2_exec_trampoline, &tctx);
    pthread_mutex_unlock(&g_v2_dispatch_mu);
    return nt;
}

void v2_parallel(V2TaskFn fn, void *ctx) {
    (void)v2_parallel_nt(fn, ctx);
}

static inline void v2_split_range(int tid, int nt, int total, int align, int *lo, int *hi) {
    if (total <= 0) {
        *lo = 0;
        *hi = 0;
        return;
    }
    if (nt <= 1 || !P.ex) {
        *lo = 0;
        *hi = total;
        return;
    }
    P.exec_adapter.split_fn(P.exec_adapter.ex, tid, nt, total, align, lo, hi);
}

int tripi_v2_init_pool(int n_threads, const int *cpu_ids) {
    if (atomic_load_explicit(&P.initialized, memory_order_acquire)) tripi_v2_shutdown();
    if (n_threads < 1) n_threads = 1;
    if (n_threads > V2_MAX_THREADS) n_threads = V2_MAX_THREADS;

    int local_cpus[V2_MAX_THREADS];
    int default_cpus[8] = {0, 9, 10, 11, 5, 6, 7, 8};
    if (tripi_cpu_topo()->valid) {
        default_cpus[0] = tripi_cpu_topo()->host;
        for (int i = 0; i < 7; i++) default_cpus[i + 1] = tripi_cpu_topo()->workers[i];
    }
    for (int i = 0; i < n_threads; i++) {
        local_cpus[i] = cpu_ids ? cpu_ids[i] : default_cpus[i];
    }

    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = n_threads;
    cfg.cpu_ids    = local_cpus;
    cfg.spin_limit = 600000;
    cfg.pin_caller = false;

    TriPiExecutor *ex = tripi_executor_create(&cfg);
    if (!ex) {
        return -1;
    }

    pthread_mutex_lock(&g_v2_dispatch_mu);
    for (int i = 0; i < V2_MAX_THREADS; i++) P.cpu_ids[i] = (i < n_threads) ? local_cpus[i] : 0;
    P.ex = ex;
    tripi_executor_make_adapter(P.ex, &P.exec_adapter);
    P.active_abuf      = NULL;
    P.active_dense     = NULL;
    P.active_moe       = NULL;
    P.active_moe_slots = NULL;
    P.active_moe_mtp   = NULL;
    P.active_q4        = NULL;
    P.active_q4_slots  = NULL;
    P.active_go        = NULL;
    P.active_e3        = NULL;
    atomic_store_explicit(&P.nt, n_threads, memory_order_release);
    atomic_store_explicit(&P.n_spawned, n_threads, memory_order_release);
    atomic_store_explicit(&P.initialized, 1, memory_order_release);
    pthread_mutex_unlock(&g_v2_dispatch_mu);

    v2_pin_caller_save(local_cpus[0]);
    return 0;
}

int tripi_v2_set_active_threads(int n_active) {
    if (v2_in_parallel) return atomic_load_explicit(&P.nt, memory_order_acquire);
    pthread_mutex_lock(&g_v2_dispatch_mu);
    if (!atomic_load_explicit(&P.initialized, memory_order_acquire) || !P.ex) {
        pthread_mutex_unlock(&g_v2_dispatch_mu);
        return -1;
    }
    int act = tripi_executor_set_active_threads(P.ex, n_active);
    if (act > 0) atomic_store_explicit(&P.nt, act, memory_order_release);
    int ret = atomic_load_explicit(&P.nt, memory_order_acquire);
    pthread_mutex_unlock(&g_v2_dispatch_mu);
    return ret;
}

int tripi_v2_get_active_threads(void) {
    return atomic_load_explicit(&P.initialized, memory_order_acquire)
         ? atomic_load_explicit(&P.nt, memory_order_acquire) : 0;
}

int tripi_v2_get_spawned_threads(void) {
    return atomic_load_explicit(&P.initialized, memory_order_acquire)
         ? atomic_load_explicit(&P.n_spawned, memory_order_acquire) : 0;
}

void tripi_v2_pin_caller(void) {
    pthread_mutex_lock(&g_v2_dispatch_mu);
    int cpu = atomic_load_explicit(&P.initialized, memory_order_acquire) ? P.cpu_ids[0] : -1;
    pthread_mutex_unlock(&g_v2_dispatch_mu);
    if (cpu >= 0) v2_pin_caller_save(cpu);
}

void tripi_v2_restore_caller_affinity(void) {
    if (g_v2_tls_has_orig_cpus) {
        cpu_set_t set = g_v2_tls_orig_cpus;
        g_v2_tls_has_orig_cpus = 0;
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        return;
    }
    pthread_mutex_lock(&g_v2_dispatch_mu);
    if (P.ex) {
        (void)tripi_executor_restore_caller_affinity(P.ex);
    }
    pthread_mutex_unlock(&g_v2_dispatch_mu);
}

void tripi_v2_shutdown(void) {
    pthread_mutex_lock(&g_v2_dispatch_mu);
    if (!atomic_load_explicit(&P.initialized, memory_order_acquire)) {
        pthread_mutex_unlock(&g_v2_dispatch_mu);
        return;
    }
    TriPiExecutor *ex = P.ex;
    P.ex = NULL;
    P.active_abuf      = NULL;
    P.active_dense     = NULL;
    P.active_moe       = NULL;
    P.active_moe_slots = NULL;
    P.active_moe_mtp   = NULL;
    P.active_q4        = NULL;
    P.active_q4_slots  = NULL;
    P.active_go        = NULL;
    P.active_e3        = NULL;
    atomic_store_explicit(&P.initialized, 0, memory_order_release);
    atomic_store_explicit(&P.nt, 0, memory_order_release);
    atomic_store_explicit(&P.n_spawned, 0, memory_order_release);
    memset(&P.exec_adapter, 0, sizeof(P.exec_adapter));
    pthread_mutex_unlock(&g_v2_dispatch_mu);
    if (ex) {
        tripi_executor_destroy(ex);
    }
    if (g_v2_tls_has_orig_cpus) {
        cpu_set_t set = g_v2_tls_orig_cpus;
        g_v2_tls_has_orig_cpus = 0;
        (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
}

// ============================================================================
// 0-Spill ARMv9.2 USMMLA (Q4_g32) & SMMLA (Q8_i8mm4) Row-Major GEMM (M = 1..8)
// ============================================================================
typedef struct {
    int8_t  xq_i8mm[48 * 9216]                __attribute__((aligned(64))); // Supports 3x M16 L2-blocked PQ2_0 up to K=9216 (442 KiB)!
    float   xs_vec [8 * (V2_MAX_K / 32) * 4]  __attribute__((aligned(64))); // {s0,s0,s1,s1} for SMMLA (up to M=16!)
    float   xs_us  [8 * (V2_MAX_K / 32) * 4]  __attribute__((aligned(64))); // {s0,s1,s0,s1} for USMMLA (up to M=16!)
    float   xsum_us[8 * (V2_MAX_K / 32) * 4]  __attribute__((aligned(64))); // {sum0*s0,sum1*s1,sum0*s0,sum1*s1} (up to M=16!)
    int32_t xsum_i32[8 * (V2_MAX_K / 64) * 4] __attribute__((aligned(64))); // {sum0,sum1,sum0,sum1} for PQ2_0/Q2_0 USMMLA (M<=16!)
    int8_t  tern_x_m1[V2_MAX_K]               __attribute__((aligned(64))); // Pre-deinterleaved M=1 Q8_K for PQ2_0/Q2_0!
    int32_t tern_xsum_m1[V2_MAX_K / 64]       __attribute__((aligned(64))); // Precomputed M=1 128/64-elem bsums for PQ2_0/Q2_0!
    TriPiIq1mCorr1 iq1m_corr[V2_MAX_K / 256];                               // Precomputed M=1 delta-bias table for IQ1M_FAST!
    uint16_t x_bf16[4 * (V2_MAX_K / 4) * 8]   __attribute__((aligned(64))); // [mpair, K/4, 8] BF16 pairs for BFMMLA!
    TriPiQ8KBlock q8k[16 * (V2_MAX_K / 256)];
    TriPiQ80Block q80[V2_MAX_M_TILE][V2_MAX_K / 32];
    const float  *x_f32;
} V2ActBuf;

static V2ActBuf g_default_ABUF;
static _Thread_local V2ActBuf *g_cur_ABUF = &g_default_ABUF;
#define A_BUF (*g_cur_ABUF)

static inline int v2_fmt_uses_iq_smmla(int fmt, int K) {
    return tripi_fmt_has_iq_smmla(fmt) && ((K & 255) == 0);
}

static inline int v2_fmt_uses_m16_q8k_smmla(int fmt, int K) {
    return ((K & 255) == 0) &&
           (fmt == TRIPI_FMT_IQ1M_FAST || fmt == TRIPI_GGML_Q2_K || tripi_fmt_has_iq_smmla(fmt));
}

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
static void v2_pack_bf16_pairs_rows(const float *x_f32, int M, int K, int tid, int nt) {
    const int mpairs = (M + 1) / 2;
    const int nk4 = K / 4;
    for (int mp = tid; mp < mpairs; mp += nt) {
        const float *x0 = x_f32 + (size_t)(mp * 2) * K;
        const float *x1 = (mp * 2 + 1 < M) ? (x_f32 + (size_t)(mp * 2 + 1) * K) : NULL;
        bfloat16_t *out = (bfloat16_t *)(A_BUF.x_bf16 + (size_t)mp * (size_t)nk4 * 8);
        for (int g = 0; g < nk4; g++) {
            float32x4_t v0 = vld1q_f32(x0 + g * 4);
            float32x4_t v1 = x1 ? vld1q_f32(x1 + g * 4) : vdupq_n_f32(0.0f);
            vst1q_bf16(out + (size_t)g * 8, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), v1));
        }
    }
}
#endif

static void v2_quant_i8mm_rows(const float *x_f32, int M, int K, int need_us, int tid, int nt) {
    const int nb = K / 32;
    const int mpairs = (M + 1) / 2;
    for (int mp = tid; mp < mpairs; mp += nt) {
        const int m0 = mp * 2, m1 = m0 + 1;
        const float *x0 = x_f32 + (size_t)m0 * K;
        const float *x1 = (m1 < M) ? (x_f32 + (size_t)m1 * K) : NULL;
        for (int b = 0; b < nb; b++) {
            const float *p0 = x0 + b * 32;
            float32x4_t v0 = vabsq_f32(vld1q_f32(p0)), v1 = vabsq_f32(vld1q_f32(p0 + 4));
            float32x4_t v2 = vabsq_f32(vld1q_f32(p0 + 8)), v3 = vabsq_f32(vld1q_f32(p0 + 12));
            float32x4_t v4 = vabsq_f32(vld1q_f32(p0 + 16)), v5 = vabsq_f32(vld1q_f32(p0 + 20));
            float32x4_t v6 = vabsq_f32(vld1q_f32(p0 + 24)), v7 = vabsq_f32(vld1q_f32(p0 + 28));
            float am0 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)),
                                             vmaxq_f32(vmaxq_f32(v4, v5), vmaxq_f32(v6, v7))));
            float s0 = am0 / 127.0f;
            float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
            int8_t r0[32] __attribute__((aligned(16)));
            int8_t r1[32] __attribute__((aligned(16)));
            {
                float32x4_t vid = vdupq_n_f32(id0);
                for (int j = 0; j < 2; j++) {
                    const float *xj = p0 + j * 16;
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid))));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid))));
                    vst1q_s8(r0 + j * 16, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                }
            }
            float s1 = 0.0f;
            if (x1) {
                const float *p1 = x1 + b * 32;
                float32x4_t u0 = vabsq_f32(vld1q_f32(p1)), u1 = vabsq_f32(vld1q_f32(p1 + 4));
                float32x4_t u2 = vabsq_f32(vld1q_f32(p1 + 8)), u3 = vabsq_f32(vld1q_f32(p1 + 12));
                float32x4_t u4 = vabsq_f32(vld1q_f32(p1 + 16)), u5 = vabsq_f32(vld1q_f32(p1 + 20));
                float32x4_t u6 = vabsq_f32(vld1q_f32(p1 + 24)), u7 = vabsq_f32(vld1q_f32(p1 + 28));
                float am1 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(u0, u1), vmaxq_f32(u2, u3)),
                                                 vmaxq_f32(vmaxq_f32(u4, u5), vmaxq_f32(u6, u7))));
                s1 = am1 / 127.0f;
                float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                float32x4_t vid = vdupq_n_f32(id1);
                for (int j = 0; j < 2; j++) {
                    const float *xj = p1 + j * 16;
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid))));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid))));
                    vst1q_s8(r1 + j * 16, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                }
            } else {
                memset(r1, 0, 32);
            }
            int8_t *dst = A_BUF.xq_i8mm + ((size_t)mp * nb + b) * 64;
            for (int c = 0; c < 4; c++) {
                vst1_s8(dst + c * 16 + 0, vld1_s8(r0 + c * 8));
                vst1_s8(dst + c * 16 + 8, vld1_s8(r1 + c * 8));
            }
            float *xv = A_BUF.xs_vec + ((size_t)mp * nb + b) * 4;
            xv[0] = s0; xv[1] = s0; xv[2] = s1; xv[3] = s1;
            if (need_us) {
                float *xu = A_BUF.xs_us + ((size_t)mp * nb + b) * 4;
                xu[0] = s0; xu[1] = s1; xu[2] = s0; xu[3] = s1;
                int32_t sum0 = vaddlvq_s8(vld1q_s8(r0)) + vaddlvq_s8(vld1q_s8(r0 + 16));
                int32_t sum1 = vaddlvq_s8(vld1q_s8(r1)) + vaddlvq_s8(vld1q_s8(r1 + 16));
                float *xsm = A_BUF.xsum_us + ((size_t)mp * nb + b) * 4;
                xsm[0] = (float)sum0 * s0; xsm[1] = (float)sum1 * s1;
                xsm[2] = xsm[0];           xsm[3] = xsm[1];
            }
        }
    }
}

static inline __attribute__((always_inline)) void v2_gemm_q4g32_T(
    const uint8_t *w_base, int N, int K, int M, float *y, int y_stride, int q0, int q1, const int MPAIRS
) {
    const int nb = K / 32, n_b2 = nb / 2;
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = q0; q < q1; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 160;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160;
            __builtin_prefetch(p + 320, 0, 0);
            float16x8_t va16 = vld1q_f16((const __fp16 *)(p + 128));
            float16x8_t vb16 = vld1q_f16((const __fp16 *)(p + 144));
            float32x4_t aa = vcvt_f32_f16(vget_low_f16(va16));
            float32x4_t ab = vcvt_f32_f16(vget_high_f16(va16));
            float32x4_t ba = vcvt_f32_f16(vget_low_f16(vb16));
            float32x4_t bb = vcvt_f32_f16(vget_high_f16(vb16));

            for (int sub = 0; sub < 2; sub++) {
                __asm__ volatile("" : "+r"(sub));
                const int bi = b2 * 2 + sub;
                const uint8_t *ps = p + sub * 64;
                float32x4_t as = (sub == 0) ? aa : ab;
                float32x4_t bs = (sub == 0) ? ba : bb;
                float32x4_t a_lo = vzip1q_f32(as, as), a_hi = vzip2q_f32(as, as);
                float32x4_t b_lo = vzip1q_f32(bs, bs), b_hi = vzip2q_f32(bs, bs);

                uint8x16_t p0_01 = vld1q_u8(ps + 0),  p0_23 = vld1q_u8(ps + 16);
                uint8x16_t p1_01 = vld1q_u8(ps + 32), p1_23 = vld1q_u8(ps + 48);
                uint8x16_t u0 = vandq_u8(p0_01, vmask), u1 = vshrq_n_u8(p0_01, 4);
                uint8x16_t u2 = vandq_u8(p0_23, vmask), u3 = vshrq_n_u8(p0_23, 4);
                uint8x16_t v0 = vandq_u8(p1_01, vmask), v1 = vshrq_n_u8(p1_01, 4);
                uint8x16_t v2 = vandq_u8(p1_23, vmask), v3 = vshrq_n_u8(p1_23, 4);

                for (int mp = 0; mp < MPAIRS; mp++) {
                    const int8_t *x = A_BUF.xq_i8mm + ((size_t)mp * nb + bi) * 64;
                    int8x16_t x0 = vld1q_s8(x + 0),  x1 = vld1q_s8(x + 16);
                    int8x16_t x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t d0 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), u0, x0), u1, x1), u2, x2), u3, x3);
                    int32x4_t d1 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), v0, x0), v1, x1), v2, x2), v3, x3);
                    float32x4_t xs  = vld1q_f32(A_BUF.xs_us   + ((size_t)mp * nb + bi) * 4);
                    float32x4_t xsm = vld1q_f32(A_BUF.xsum_us + ((size_t)mp * nb + bi) * 4);
                    float32x4_t f0 = vfmaq_f32(vmulq_f32(b_lo, xsm), vcvtq_f32_s32(d0), vmulq_f32(a_lo, xs));
                    float32x4_t f1 = vfmaq_f32(vmulq_f32(b_hi, xsm), vcvtq_f32_s32(d1), vmulq_f32(a_hi, xs));
                    if (mp == 0)      { vf0_0 = vaddq_f32(vf0_0, f0); vf1_0 = vaddq_f32(vf1_0, f1); }
                    else if (mp == 1) { vf0_1 = vaddq_f32(vf0_1, f0); vf1_1 = vaddq_f32(vf1_1, f1); }
                    else if (mp == 2) { vf0_2 = vaddq_f32(vf0_2, f0); vf1_2 = vaddq_f32(vf1_2, f1); }
                    else              { vf0_3 = vaddq_f32(vf0_3, f0); vf1_3 = vaddq_f32(vf1_3, f1); }
                }
            }
        }
        // vusmmla lane layout: vf0 = {r0.m0, r0.m1, r1.m0, r1.m1}, vf1 = {r2.m0, r2.m1, r3.m0, r3.m1}
        vst1q_f32(y + (size_t)0 * y_stride + r, vuzp1q_f32(vf0_0, vf1_0));
        if (M > 1) vst1q_f32(y + (size_t)1 * y_stride + r, vuzp2q_f32(vf0_0, vf1_0));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * y_stride + r, vuzp1q_f32(vf0_1, vf1_1));
            if (M > 3) vst1q_f32(y + (size_t)3 * y_stride + r, vuzp2q_f32(vf0_1, vf1_1));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * y_stride + r, vuzp1q_f32(vf0_2, vf1_2));
            if (M > 5) vst1q_f32(y + (size_t)5 * y_stride + r, vuzp2q_f32(vf0_2, vf1_2));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * y_stride + r, vuzp1q_f32(vf0_3, vf1_3));
            if (M > 7) vst1q_f32(y + (size_t)7 * y_stride + r, vuzp2q_f32(vf0_3, vf1_3));
        }
    }
    (void)N;
}

static inline __attribute__((always_inline)) void v2_gemm_q8i8mm4_T(
    const uint8_t *w_base, int N, int K, int M, float *y, int y_stride, int q0, int q1, const int MPAIRS
) {
    const int nb = K / 32, n_b2 = nb / 2;
    for (int q = q0; q < q1; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 272;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272;
            __builtin_prefetch(p + 544, 0, 0);
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t sa = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t sb = vcvt_f32_f16(vget_high_f16(vs16));
            for (int sub = 0; sub < 2; sub++) {
                __asm__ volatile("" : "+r"(sub));
                const int bi = b2 * 2 + sub;
                float32x4_t sc = (sub == 0) ? sa : sb;
                float32x4_t s0 = vcombine_f32(vget_low_f32(sc),  vget_low_f32(sc));
                float32x4_t s1 = vcombine_f32(vget_high_f32(sc), vget_high_f32(sc));
                const int8_t *w0 = (const int8_t *)(p + sub * 128);
                const int8_t *w1 = w0 + 64;
                int8x16_t u0 = vld1q_s8(w0 + 0), u1 = vld1q_s8(w0 + 16), u2 = vld1q_s8(w0 + 32), u3 = vld1q_s8(w0 + 48);
                int8x16_t v0 = vld1q_s8(w1 + 0), v1 = vld1q_s8(w1 + 16), v2 = vld1q_s8(w1 + 32), v3 = vld1q_s8(w1 + 48);
                for (int mp = 0; mp < MPAIRS; mp++) {
                    const int8_t *x = A_BUF.xq_i8mm + ((size_t)mp * nb + bi) * 64;
                    int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3);
                    int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3);
                    float32x4_t xs = vld1q_f32(A_BUF.xs_vec + ((size_t)mp * nb + bi) * 4);
                    if (mp == 0)      { vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else if (mp == 1) { vf0_1 = vfmaq_f32(vf0_1, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_1 = vfmaq_f32(vf1_1, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else if (mp == 2) { vf0_2 = vfmaq_f32(vf0_2, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_2 = vfmaq_f32(vf1_2, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else              { vf0_3 = vfmaq_f32(vf0_3, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_3 = vfmaq_f32(vf1_3, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                }
            }
        }
        vst1q_f32(y + (size_t)0 * y_stride + r, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        if (M > 1) vst1q_f32(y + (size_t)1 * y_stride + r, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * y_stride + r, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
            if (M > 3) vst1q_f32(y + (size_t)3 * y_stride + r, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * y_stride + r, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
            if (M > 5) vst1q_f32(y + (size_t)5 * y_stride + r, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * y_stride + r, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
            if (M > 7) vst1q_f32(y + (size_t)7 * y_stride + r, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
        }
    }
    (void)N;
}

static __attribute__((noinline)) void v2_g32_m1(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q4g32_T(w, N, K, M, y, ys, q0, q1, 1); }
static __attribute__((noinline)) void v2_g32_m2(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q4g32_T(w, N, K, M, y, ys, q0, q1, 2); }
static __attribute__((noinline)) void v2_g32_m3(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q4g32_T(w, N, K, M, y, ys, q0, q1, 3); }
static __attribute__((noinline)) void v2_g32_m4(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q4g32_T(w, N, K, M, y, ys, q0, q1, 4); }
static __attribute__((noinline)) void v2_q8_m1(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q8i8mm4_T(w, N, K, M, y, ys, q0, q1, 1); }
static __attribute__((noinline)) void v2_q8_m2(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q8i8mm4_T(w, N, K, M, y, ys, q0, q1, 2); }
static __attribute__((noinline)) void v2_q8_m3(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q8i8mm4_T(w, N, K, M, y, ys, q0, q1, 3); }
static __attribute__((noinline)) void v2_q8_m4(const uint8_t *w, int N, int K, int M, float *y, int ys, int q0, int q1) { v2_gemm_q8i8mm4_T(w, N, K, M, y, ys, q0, q1, 4); }

// ============================================================================
// Unified Multi-Format Row-Range Linear Kernel (M = 1..8)
// ============================================================================
static void v2_matvec_rows_s(const uint8_t *w, int fmt, int N, int K, float *y, int r0, int r1, size_t rb_override) {
    if (r0 >= r1) return;
    if (fmt == TRIPI_FMT_Q4_G32) {
        v2_g32_m1(w, N, K, 1, y, N, r0 / 4, r1 / 4);
        return;
    }
    if (fmt == TRIPI_FMT_Q8_I8MM4) {
        v2_q8_m1(w, N, K, 1, y, N, r0 / 4, r1 / 4);
        return;
    }
    const size_t rb = rb_override ? rb_override : tripi_ggml_row_bytes(fmt, K);
    if (fmt == TRIPI_GGML_Q4_K) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q4k_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                    w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                    A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q4k_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_Q5_K) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q5k_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                    w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                    A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q5k_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_Q6_K) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q6k_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                    w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                    A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q6k_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ2_XXS) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq2xxs_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                       w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                       A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq2xxs_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ3_XXS) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq3xxs_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                       w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                       A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq3xxs_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ3_S) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq3s_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                     w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                     A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq3s_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ2_S) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq2s_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                     w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                     A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq2s_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ2_XS) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq2xs_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                      w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                      A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq2xs_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ1_M) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq1m_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                     w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                     A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq1m_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_Q8_0) {
        const int nb = K / 32;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q8_0_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                 w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                 A_BUF.q80[0], nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q8_0_1row(w + (size_t)r * rb, A_BUF.q80[0], nb);
    } else if (fmt == TRIPI_FMT_Q3K_FAST) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q3kf_q8k_4rows(w + (size_t)r * rb, A_BUF.q8k, nb, y + r);
        }
    } else if (fmt == TRIPI_FMT_IQ1M_FAST) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq1mf_q8k_4rows(w + (size_t)r * rb, A_BUF.q8k, A_BUF.iq1m_corr, nb, y + r);
        }
    } else if (fmt == TRIPI_GGML_Q3_K) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q3k_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                    w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                    A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q3k_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ4_XS) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq4xs_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                      w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                      A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq4xs_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_PQ2_0) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_pq2_0_q8k_4rows_pre(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                          w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                          A_BUF.q8k, A_BUF.tern_x_m1, A_BUF.tern_xsum_m1, nb, y + r);
        }
        for (; r < r1; r++) {
            y[r] = tripi_dot_pq2_0_q8k_1row_pre(w + (size_t)r * rb, A_BUF.q8k,
                                                A_BUF.tern_x_m1, A_BUF.tern_xsum_m1, nb);
        }
    } else if (fmt == TRIPI_GGML_Q2_0 && (K & 255) == 0) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q2_0_q8k_4rows_pre(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                         w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                         A_BUF.q8k, A_BUF.tern_x_m1, A_BUF.tern_xsum_m1, nb, y + r);
        }
        for (; r < r1; r++) {
            y[r] = tripi_dot_q2_0_q8k_1row_pre(w + (size_t)r * rb, A_BUF.q8k,
                                               A_BUF.tern_x_m1, A_BUF.tern_xsum_m1, nb);
        }
    } else if (fmt == TRIPI_GGML_Q2_0) {
        const int nb64 = K / 64;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q2_0_q80_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                     w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                     A_BUF.q80[0], nb64, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q2_0_q80_1row(w + (size_t)r * rb, A_BUF.q80[0], nb64);
    } else if (fmt == TRIPI_GGML_Q4_0 && (K & 255) == 0) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q4_0_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                     w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                     A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q4_0_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_Q4_0) {
        const int nb = K / 32;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q4_0_q80_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                     w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                     A_BUF.q80[0], nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q4_0_q80_1row(w + (size_t)r * rb, A_BUF.q80[0], nb);
    } else if (fmt == TRIPI_GGML_Q5_0) {
        const int nb = K / 32;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q5_0_q80_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                     w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                     A_BUF.q80[0], nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q5_0_q80_1row(w + (size_t)r * rb, A_BUF.q80[0], nb);
    } else if (fmt == TRIPI_GGML_MXFP4) {
        const int nb = K / 32;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_mxfp4_q80_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                      w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                      A_BUF.q80[0], nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_mxfp4_q80_1row(w + (size_t)r * rb, A_BUF.q80[0], nb);
    } else if (fmt == TRIPI_GGML_Q2_K) {
        const int nb = K / 256;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_q2k_q8k_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                    w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                    A_BUF.q8k, nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_q2k_q8k_1row(w + (size_t)r * rb, A_BUF.q8k, nb);
    } else if (fmt == TRIPI_GGML_IQ4_NL) {
        const int nb = K / 32;
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_iq4nl_4rows(w + (size_t)r * rb, w + (size_t)(r + 1) * rb,
                                  w + (size_t)(r + 2) * rb, w + (size_t)(r + 3) * rb,
                                  A_BUF.q80[0], nb, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_iq4nl_1row(w + (size_t)r * rb, A_BUF.q80[0], nb);
    } else if (fmt == TRIPI_GGML_BF16) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_bf16_f32_4rows((const uint16_t *)(w + (size_t)r * rb),
                                     (const uint16_t *)(w + (size_t)(r + 1) * rb),
                                     (const uint16_t *)(w + (size_t)(r + 2) * rb),
                                     (const uint16_t *)(w + (size_t)(r + 3) * rb),
                                     A_BUF.x_f32, K, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_bf16_f32_1row((const uint16_t *)(w + (size_t)r * rb), A_BUF.x_f32, K);
    } else if (fmt == TRIPI_GGML_F16) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_f16_f32_4rows((const __fp16 *)(w + (size_t)r * rb),
                                    (const __fp16 *)(w + (size_t)(r + 1) * rb),
                                    (const __fp16 *)(w + (size_t)(r + 2) * rb),
                                    (const __fp16 *)(w + (size_t)(r + 3) * rb),
                                    A_BUF.x_f32, K, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_f16_f32_1row((const __fp16 *)(w + (size_t)r * rb), A_BUF.x_f32, K);
    } else if (fmt == TRIPI_GGML_F32) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            tripi_dot_f32_4rows((const float *)(w + (size_t)r * rb),
                                (const float *)(w + (size_t)(r + 1) * rb),
                                (const float *)(w + (size_t)(r + 2) * rb),
                                (const float *)(w + (size_t)(r + 3) * rb),
                                A_BUF.x_f32, K, y + r);
        }
        for (; r < r1; r++) y[r] = tripi_dot_f32_1row((const float *)(w + (size_t)r * rb), A_BUF.x_f32, K);
    }
}

static inline void v2_matvec_rows(const uint8_t *w, int fmt, int N, int K, float *y, int r0, int r1) {
    v2_matvec_rows_s(w, fmt, N, K, y, r0, r1, 0);
}

static inline void v2_q4k_usmmla_2rows_m8(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[8], float out1[8]
);

static inline void v2_q4k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
);

static inline void v2_q5k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
);

static inline __attribute__((always_inline)) void v2_q8_0_smmla_4rows_T(
    const uint8_t * restrict w_base, size_t rb, int K, int M,
    float * restrict y, int y_stride, int r0, int r1, const int MPAIRS
) {
    const int nb32 = K / 32;
    for (int r = r0; r + 4 <= r1; r += 4) {
        const uint8_t *w0 = w_base + (size_t)(r + 0) * rb;
        const uint8_t *w1 = w_base + (size_t)(r + 1) * rb;
        const uint8_t *w2 = w_base + (size_t)(r + 2) * rb;
        const uint8_t *w3 = w_base + (size_t)(r + 3) * rb;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b = 0; b < nb32; b++) {
            const size_t off = (size_t)b * 34;
            const uint8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
            __builtin_prefetch(wb0 + 272, 0, 1);
            __builtin_prefetch(wb1 + 272, 0, 1);
            __builtin_prefetch(wb2 + 272, 0, 1);
            __builtin_prefetch(wb3 + 272, 0, 1);
            uint16_t hd0, hd1, hd2, hd3;
            memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
            memcpy(&hd2, wb2, 2); memcpy(&hd3, wb3, 2);
            float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
            float32x2_t d23 = vset_lane_f32(tripi_fp16_to_f32(hd3), vdup_n_f32(tripi_fp16_to_f32(hd2)), 1);
            float32x4_t s0 = vcombine_f32(d01, d01);
            float32x4_t s1 = vcombine_f32(d23, d23);
            int8x16_t a0 = vld1q_s8((const int8_t *)(wb0 + 2)), a1 = vld1q_s8((const int8_t *)(wb0 + 18));
            int8x16_t b0 = vld1q_s8((const int8_t *)(wb1 + 2)), b1 = vld1q_s8((const int8_t *)(wb1 + 18));
            int8x16_t u0 = vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0));
            int8x16_t u1 = vcombine_s8(vget_high_s8(a0), vget_high_s8(b0));
            int8x16_t u2 = vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1));
            int8x16_t u3 = vcombine_s8(vget_high_s8(a1), vget_high_s8(b1));
            int8x16_t c0 = vld1q_s8((const int8_t *)(wb2 + 2)), c1 = vld1q_s8((const int8_t *)(wb2 + 18));
            int8x16_t e0 = vld1q_s8((const int8_t *)(wb3 + 2)), e1 = vld1q_s8((const int8_t *)(wb3 + 18));
            int8x16_t v0 = vcombine_s8(vget_low_s8(c0),  vget_low_s8(e0));
            int8x16_t v1 = vcombine_s8(vget_high_s8(c0), vget_high_s8(e0));
            int8x16_t v2 = vcombine_s8(vget_low_s8(c1),  vget_low_s8(e1));
            int8x16_t v3 = vcombine_s8(vget_high_s8(c1), vget_high_s8(e1));
            for (int mp = 0; mp < MPAIRS; mp++) {
                const int8_t *x = A_BUF.xq_i8mm + ((size_t)mp * nb32 + b) * 64;
                int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                int32x4_t p0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3);
                int32x4_t p1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3);
                float32x4_t xs = vld1q_f32(A_BUF.xs_vec + ((size_t)mp * nb32 + b) * 4);
                if (mp == 0)      { vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(p0), vmulq_f32(xs, s0)); vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(p1), vmulq_f32(xs, s1)); }
                else if (mp == 1) { vf0_1 = vfmaq_f32(vf0_1, vcvtq_f32_s32(p0), vmulq_f32(xs, s0)); vf1_1 = vfmaq_f32(vf1_1, vcvtq_f32_s32(p1), vmulq_f32(xs, s1)); }
                else if (mp == 2) { vf0_2 = vfmaq_f32(vf0_2, vcvtq_f32_s32(p0), vmulq_f32(xs, s0)); vf1_2 = vfmaq_f32(vf1_2, vcvtq_f32_s32(p1), vmulq_f32(xs, s1)); }
                else              { vf0_3 = vfmaq_f32(vf0_3, vcvtq_f32_s32(p0), vmulq_f32(xs, s0)); vf1_3 = vfmaq_f32(vf1_3, vcvtq_f32_s32(p1), vmulq_f32(xs, s1)); }
            }
        }
        vst1q_f32(y + (size_t)0 * y_stride + r, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        if (M > 1) vst1q_f32(y + (size_t)1 * y_stride + r, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        if (MPAIRS >= 2) {
            if (M > 2) vst1q_f32(y + (size_t)2 * y_stride + r, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
            if (M > 3) vst1q_f32(y + (size_t)3 * y_stride + r, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        }
        if (MPAIRS >= 3) {
            if (M > 4) vst1q_f32(y + (size_t)4 * y_stride + r, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
            if (M > 5) vst1q_f32(y + (size_t)5 * y_stride + r, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
        }
        if (MPAIRS >= 4) {
            if (M > 6) vst1q_f32(y + (size_t)6 * y_stride + r, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
            if (M > 7) vst1q_f32(y + (size_t)7 * y_stride + r, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
        }
    }
}

static __attribute__((noinline)) void v2_q8_0_m1(const uint8_t *w, size_t rb, int K, int M, float *y, int ys, int r0, int r1) { v2_q8_0_smmla_4rows_T(w, rb, K, M, y, ys, r0, r1, 1); }
static __attribute__((noinline)) void v2_q8_0_m2(const uint8_t *w, size_t rb, int K, int M, float *y, int ys, int r0, int r1) { v2_q8_0_smmla_4rows_T(w, rb, K, M, y, ys, r0, r1, 2); }
static __attribute__((noinline)) void v2_q8_0_m3(const uint8_t *w, size_t rb, int K, int M, float *y, int ys, int r0, int r1) { v2_q8_0_smmla_4rows_T(w, rb, K, M, y, ys, r0, r1, 3); }
static __attribute__((noinline)) void v2_q8_0_m4(const uint8_t *w, size_t rb, int K, int M, float *y, int ys, int r0, int r1) { v2_q8_0_smmla_4rows_T(w, rb, K, M, y, ys, r0, r1, 4); }

static inline void v2_q8_0_smmla_2rows_m8(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    int K, int M,
    const int8_t * restrict xq, const float * restrict xs,
    float out0[8], float out1[8]
) {
    const int nb32 = K / 32;
    const int mpairs = (M + 1) / 2;
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    for (int b = 0; b < nb32; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 34;
        const uint8_t *wb1 = w1 + (size_t)b * 34;
        uint16_t hd0, hd1;
        memcpy(&hd0, wb0, 2); memcpy(&hd1, wb1, 2);
        float32x2_t d01 = vset_lane_f32(tripi_fp16_to_f32(hd1), vdup_n_f32(tripi_fp16_to_f32(hd0)), 1);
        float32x4_t sw = vcombine_f32(d01, d01);
        int8x16_t a0 = vld1q_s8((const int8_t *)(wb0 + 2)), a1 = vld1q_s8((const int8_t *)(wb0 + 18));
        int8x16_t b0 = vld1q_s8((const int8_t *)(wb1 + 2)), b1 = vld1q_s8((const int8_t *)(wb1 + 18));
        int8x16_t u0 = vcombine_s8(vget_low_s8(a0),  vget_low_s8(b0));
        int8x16_t u1 = vcombine_s8(vget_high_s8(a0), vget_high_s8(b0));
        int8x16_t u2 = vcombine_s8(vget_low_s8(a1),  vget_low_s8(b1));
        int8x16_t u3 = vcombine_s8(vget_high_s8(a1), vget_high_s8(b1));
        for (int mp = 0; mp < mpairs; mp++) {
            const int8_t *xp = xq + ((size_t)mp * nb32 + b) * 64;
            int32x4_t dp = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(
                vdupq_n_s32(0), vld1q_s8(xp), u0), vld1q_s8(xp + 16), u1), vld1q_s8(xp + 32), u2), vld1q_s8(xp + 48), u3);
            float32x4_t sc = vmulq_f32(vld1q_f32(xs + ((size_t)mp * nb32 + b) * 4), sw);
            if (mp == 0)      vf0 = vfmaq_f32(vf0, vcvtq_f32_s32(dp), sc);
            else if (mp == 1) vf1 = vfmaq_f32(vf1, vcvtq_f32_s32(dp), sc);
            else if (mp == 2) vf2 = vfmaq_f32(vf2, vcvtq_f32_s32(dp), sc);
            else              vf3 = vfmaq_f32(vf3, vcvtq_f32_s32(dp), sc);
        }
    }
    float tmp[4];
    vst1q_f32(tmp, vf0); out0[0] = tmp[0]; out1[0] = tmp[1]; out0[1] = tmp[2]; out1[1] = tmp[3];
    if (mpairs >= 2) { vst1q_f32(tmp, vf1); out0[2] = tmp[0]; out1[2] = tmp[1]; out0[3] = tmp[2]; out1[3] = tmp[3]; }
    if (mpairs >= 3) { vst1q_f32(tmp, vf2); out0[4] = tmp[0]; out1[4] = tmp[1]; out0[5] = tmp[2]; out1[5] = tmp[3]; }
    if (mpairs >= 4) { vst1q_f32(tmp, vf3); out0[6] = tmp[0]; out1[6] = tmp[1]; out0[7] = tmp[2]; out1[7] = tmp[3]; }
}

static void v2_matmul_rows_s(const uint8_t *w, int fmt, int N, int K, int M, float *y, int y_stride, int r0, int r1, size_t rb_override) {
    if (r0 >= r1) return;
    if (M == 1) {
        v2_matvec_rows_s(w, fmt, N, K, y, r0, r1, rb_override);
        return;
    }
    const int mp = (M + 1) / 2;
    if (fmt == TRIPI_FMT_Q4_G32) {
        if (mp == 4)      v2_g32_m4(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        else if (mp == 2) v2_g32_m2(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        else if (mp == 1) v2_g32_m1(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        else              v2_g32_m3(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        return;
    }
    if (fmt == TRIPI_FMT_Q8_I8MM4) {
        if (mp == 4)      v2_q8_m4(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        else if (mp == 2) v2_q8_m2(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        else if (mp == 1) v2_q8_m1(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        else              v2_q8_m3(w, N, K, M, y, y_stride, r0 / 4, r1 / 4);
        return;
    }
    const size_t rb = rb_override ? rb_override : tripi_ggml_row_bytes(fmt, K);
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    if (fmt == TRIPI_GGML_Q4_K) {
        // Zero-copy on-the-fly ARMv9.2 USMMLA (vusmmlaq_s32) 2-row x M<=16 (halves weight passes!)
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            v2_q4k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, K, M,
                                    A_BUF.xq_i8mm, A_BUF.xs_us, A_BUF.xsum_us, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * y_stride + r]     = o0[t];
                y[(size_t)t * y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            v2_q4k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, K, M,
                                    A_BUF.xq_i8mm, A_BUF.xs_us, A_BUF.xsum_us, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_Q5_K) {
        // Zero-copy on-the-fly ARMv9.2 USMMLA (vusmmlaq_s32) Q5_K 2-row x M<=16!
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            v2_q5k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, K, M,
                                    A_BUF.xq_i8mm, A_BUF.xs_us, A_BUF.xsum_us, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * y_stride + r]     = o0[t];
                y[(size_t)t * y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            v2_q5k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, K, M,
                                    A_BUF.xq_i8mm, A_BUF.xs_us, A_BUF.xsum_us, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_PQ2_0) {
        // Zero-vzip, zero-vsub ARMv9.2 USMMLA (vusmmlaq_s32) 2-row x M<=16 Ternary PQ2_0!
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            tripi_pq2_0_usmmla_2rows_m16(
                w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb256, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, A_BUF.xsum_i32, o0, o1
            );
            for (int t = 0; t < M; t++) {
                y[(size_t)t * y_stride + r]     = o0[t];
                y[(size_t)t * y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            tripi_pq2_0_usmmla_2rows_m16(
                w + (size_t)r * rb, w + (size_t)r * rb, nb256, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, A_BUF.xsum_i32, o0, o1
            );
            for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_Q2_0 && (K & 255) == 0) {
        // Zero-vzip, zero-vsub ARMv9.2 USMMLA (vusmmlaq_s32) 2-row x M<=16 Ternary Q2_0!
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            tripi_q2_0_usmmla_2rows_m16(
                w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb256, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, A_BUF.xsum_i32, o0, o1
            );
            for (int t = 0; t < M; t++) {
                y[(size_t)t * y_stride + r]     = o0[t];
                y[(size_t)t * y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            tripi_q2_0_usmmla_2rows_m16(
                w + (size_t)r * rb, w + (size_t)r * rb, nb256, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, A_BUF.xsum_i32, o0, o1
            );
            for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_Q2_0) {
        const int nb64 = K / 64;
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            for (int r = r0; r < r1; r++) {
                float out8[8];
                tripi_gemm_q2_0_q80_m8(w + (size_t)r * rb, A_BUF.q80[m0], V2_MAX_K / 32, nb64, mc, out8);
                for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
            }
        }
    } else if (fmt == TRIPI_GGML_Q4_0 && (K & 255) != 0) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            for (int r = r0; r < r1; r++) {
                float out8[8];
                tripi_gemm_q4_0_q80_m8(w + (size_t)r * rb, A_BUF.q80[m0], V2_MAX_K / 32, nb32, mc, out8);
                for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
            }
        }
    } else if (fmt == TRIPI_GGML_Q5_0) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            for (int r = r0; r < r1; r++) {
                float out8[8];
                tripi_gemm_q5_0_m8(w + (size_t)r * rb, A_BUF.q80[m0], V2_MAX_K / 32, nb32, mc, out8);
                for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
            }
        }
    } else if (fmt == TRIPI_GGML_MXFP4) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            for (int r = r0; r < r1; r++) {
                float out8[8];
                tripi_gemm_mxfp4_m8(w + (size_t)r * rb, A_BUF.q80[m0], V2_MAX_K / 32, nb32, mc, out8);
                for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
            }
        }
    } else if (fmt == TRIPI_GGML_Q2_K) {
        if ((K & 255) == 0) {
            int r = r0;
            for (; r + 2 <= r1; r += 2) {
                float o0[16], o1[16];
                tripi_q2k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb256, M,
                                           A_BUF.xq_i8mm, A_BUF.xs_vec, A_BUF.q8k, V2_MAX_K / 256, o0, o1);
                for (int t = 0; t < M; t++) {
                    y[(size_t)t * y_stride + r]     = o0[t];
                    y[(size_t)t * y_stride + r + 1] = o1[t];
                }
            }
            if (r < r1) {
                float o0[16], o1[16];
                tripi_q2k_usmmla_2rows_m16(w + (size_t)r * rb, w + (size_t)r * rb, nb256, M,
                                           A_BUF.xq_i8mm, A_BUF.xs_vec, A_BUF.q8k, V2_MAX_K / 256, o0, o1);
                for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
            }
        } else {
            for (int m0 = 0; m0 < M; m0 += 8) {
                int mc = (M - m0 < 8) ? (M - m0) : 8;
                for (int r = r0; r < r1; r++) {
                    float out8[8];
                    tripi_gemm_q2k_m8(w + (size_t)r * rb, A_BUF.q8k + (size_t)m0 * (V2_MAX_K / 256), V2_MAX_K / 256, nb256, mc, out8);
                    for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
                }
            }
        }
    } else if (fmt == TRIPI_FMT_Q3K_FAST) {
        // 4-row interleaved Q3K_FAST SMMLA M<=16 (0 scale unpack, 0 fp16 cvt, 2x fewer xq loads!)
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            float o0[16], o1[16], o2[16], o3[16];
            tripi_q3kf_smmla_4rows_m16(w + (size_t)r * rb, nb256, M, A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1, o2, o3);
            for (int t = 0; t < M; t++) {
                float *yt = y + (size_t)t * y_stride + r;
                yt[0] = o0[t]; yt[1] = o1[t]; yt[2] = o2[t]; yt[3] = o3[t];
            }
        }
    } else if (fmt == TRIPI_FMT_IQ1M_FAST) {
        // 4-row interleaved lossless IQ1M_FAST SMMLA M<=16 (zero 32KB LUT eviction, bit-exact!)
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            float o0[16], o1[16], o2[16], o3[16];
            tripi_iq1mf_smmla_4rows_m16(w + (size_t)r * rb, nb256, M, A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1, o2, o3);
            for (int t = 0; t < M; t++) {
                float *yt = y + (size_t)t * y_stride + r;
                yt[0] = o0[t]; yt[1] = o1[t]; yt[2] = o2[t]; yt[3] = o3[t];
            }
        }
    } else if (v2_fmt_uses_iq_smmla(fmt, K)) {
        // Zero-copy on-the-fly ARMv9.2 SMMLA (vmmlaq_s32) 2-row x M<=16 (IQ3_S/IQ3_XXS/IQ2_*/IQ1_M/IQ4_XS/Q3_K/Q6_K - bit-exact vs SDOT!)
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            tripi_iq_smmla_2rows_dispatch(
                w + (size_t)r * rb, w + (size_t)(r + 1) * rb, fmt, nb256, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1
            );
            for (int t = 0; t < M; t++) {
                y[(size_t)t * y_stride + r]     = o0[t];
                y[(size_t)t * y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            tripi_iq_smmla_2rows_dispatch(
                w + (size_t)r * rb, w + (size_t)r * rb, fmt, nb256, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1
            );
            for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_IQ4_NL) {
        // Zero-copy on-the-fly ARMv9.2 SMMLA (vmmlaq_s32) 2-row x M<=16!
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            float o0[16], o1[16];
            tripi_iq4nl_smmla_2rows_m16(
                w + (size_t)r * rb, w + (size_t)(r + 1) * rb, nb32, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1
            );
            for (int t = 0; t < M; t++) {
                y[(size_t)t * y_stride + r]     = o0[t];
                y[(size_t)t * y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[16], o1[16];
            tripi_iq4nl_smmla_2rows_m16(
                w + (size_t)r * rb, w + (size_t)r * rb, nb32, M,
                A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1
            );
            for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
        }
    } else if (fmt == TRIPI_GGML_BF16) {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
        if ((K & 3) == 0 && M <= V2_MAX_M_TILE) {
            const int nk4 = K / 4;
            const bfloat16_t *xp = (const bfloat16_t *)A_BUF.x_bf16;
            int r = r0;
            for (; r + 4 <= r1; r += 4) {
                float o0[8], o1[8], o2[8], o3[8];
                tripi_bfmmla_4rows_m8(
                    (const bfloat16_t *)(w + (size_t)(r + 0) * rb),
                    (const bfloat16_t *)(w + (size_t)(r + 1) * rb),
                    (const bfloat16_t *)(w + (size_t)(r + 2) * rb),
                    (const bfloat16_t *)(w + (size_t)(r + 3) * rb),
                    xp, nk4, mp, o0, o1, o2, o3
                );
                for (int t = 0; t < M; t++) {
                    float *yt = y + (size_t)t * y_stride + r;
                    yt[0] = o0[t]; yt[1] = o1[t]; yt[2] = o2[t]; yt[3] = o3[t];
                }
            }
            for (; r < r1; r++) {
                float out8[8];
                tripi_gemm_bf16_m8((const uint16_t *)(w + (size_t)r * rb), A_BUF.x_f32, K, K, M, out8);
                for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = out8[t];
            }
        } else
#endif
        {
            for (int m0 = 0; m0 < M; m0 += 8) {
                int mc = (M - m0 < 8) ? (M - m0) : 8;
                for (int r = r0; r < r1; r++) {
                    float out8[8];
                    tripi_gemm_bf16_m8((const uint16_t *)(w + (size_t)r * rb), A_BUF.x_f32 + (size_t)m0 * K, K, K, mc, out8);
                    for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
                }
            }
        }
    } else if (fmt == TRIPI_GGML_F16) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            for (int r = r0; r < r1; r++) {
                float out8[8];
                tripi_gemm_f16_m8((const __fp16 *)(w + (size_t)r * rb), A_BUF.x_f32 + (size_t)m0 * K, K, K, mc, out8);
                for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
            }
        }
    } else if (fmt == TRIPI_GGML_F32) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            for (int r = r0; r < r1; r++) {
                float out8[8];
                tripi_gemm_f32_m8((const float *)(w + (size_t)r * rb), A_BUF.x_f32 + (size_t)m0 * K, K, K, mc, out8);
                for (int t = 0; t < mc; t++) y[(size_t)(m0 + t) * y_stride + r] = out8[t];
            }
        }
    } else if (fmt == TRIPI_GGML_Q8_0) {
        // Zero-copy on-the-fly ARMv9.2 SMMLA (vmmlaq_s32) 4-row x M<=8!
        int r4_end = r0 + ((r1 - r0) & ~3);
        if (r4_end > r0) {
            if (mp == 4)      v2_q8_0_m4(w, rb, K, M, y, y_stride, r0, r4_end);
            else if (mp == 2) v2_q8_0_m2(w, rb, K, M, y, y_stride, r0, r4_end);
            else if (mp == 1) v2_q8_0_m1(w, rb, K, M, y, y_stride, r0, r4_end);
            else              v2_q8_0_m3(w, rb, K, M, y, y_stride, r0, r4_end);
        }
        int r = r4_end;
        for (; r + 2 <= r1; r += 2) {
            float o0[8], o1[8];
            v2_q8_0_smmla_2rows_m8(w + (size_t)r * rb, w + (size_t)(r + 1) * rb, K, M,
                                   A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1);
            for (int t = 0; t < M; t++) {
                y[(size_t)t * y_stride + r]     = o0[t];
                y[(size_t)t * y_stride + r + 1] = o1[t];
            }
        }
        if (r < r1) {
            float o0[8], o1[8];
            v2_q8_0_smmla_2rows_m8(w + (size_t)r * rb, w + (size_t)r * rb, K, M,
                                   A_BUF.xq_i8mm, A_BUF.xs_vec, o0, o1);
            for (int t = 0; t < M; t++) y[(size_t)t * y_stride + r] = o0[t];
        }
    } else {
        for (int t = 0; t < M; t++) {
            float *yt = y + (size_t)t * y_stride;
            for (int r = r0; r < r1; r++) yt[r] = tripi_dot_q8_0_1row(w + (size_t)r * rb, A_BUF.q80[t], nb32);
        }
    }
}

static inline void v2_matmul_rows(const uint8_t *w, int fmt, int N, int K, int M, float *y, int y_stride, int r0, int r1) {
    v2_matmul_rows_s(w, fmt, N, K, M, y, y_stride, r0, r1, 0);
}

typedef struct {
    const uint8_t *w;
    const float   *x;
    float         *y;
    int            fmt, N, K, M, y_stride;
    int            r_off;
    size_t         row_stride;
} V2LinCtx;

typedef struct {
    const float *x;
    int M, K, fmt;
} V2QuantCtx;

static void v2_quant_task(int tid, int nt, void *p) {
    V2QuantCtx *c = (V2QuantCtx *)p;
    if (c->fmt == TRIPI_FMT_Q4_G32 || c->fmt == TRIPI_FMT_Q8_I8MM4) {
        v2_quant_i8mm_rows(c->x, c->M, c->K, (c->fmt == TRIPI_FMT_Q4_G32), tid, nt);
    } else if (c->fmt == TRIPI_GGML_PQ2_0 || (c->fmt == TRIPI_GGML_Q2_0 && (c->K & 255) == 0)) {
        // Balanced K-block worker-parallel Q8_K quant + USMMLA pack (99.4% 7-core balance + grouped MP8 layout!)
        const int mpairs = (c->M + 1) / 2;
        const int nb = c->K / 256;
        const int is_pq2 = (c->fmt == TRIPI_GGML_PQ2_0);
        const int grouped8 = (is_pq2 && mpairs == 8);
        const int jobs = mpairs * nb;
        const int j0 = (jobs * tid) / nt;
        const int j1 = (jobs * (tid + 1)) / nt;
        TriPiQ8KBlock q0 __attribute__((aligned(64)));
        TriPiQ8KBlock q1 __attribute__((aligned(64)));
        for (int j = j0; j < j1; j++) {
            const int b  = grouped8 ? (j / mpairs) : (j % nb);
            const int mp = grouped8 ? (j % mpairs) : (j / nb);
            const int m0 = mp * 2, m1 = m0 + 1;
            const float *x0 = c->x + (size_t)m0 * c->K + (size_t)b * 256;
            tripi_quant_row_q8_k(x0, 256, &q0);
            const TriPiQ8KBlock *b1 = NULL;
            if (m1 < c->M) {
                tripi_quant_row_q8_k(c->x + (size_t)m1 * c->K + (size_t)b * 256, 256, &q1);
                b1 = &q1;
            }
            if (grouped8) {
                const size_t base = (size_t)b * 8;
                tripi_pack_q8k_tern_usmmla_pair(
                    &q0, b1, 1, mp, 1, 8,
                    A_BUF.xq_i8mm + base * 512,
                    A_BUF.xs_vec + base * 4,
                    A_BUF.xsum_i32 + base * 8
                );
            } else {
                const size_t off = (size_t)mp * nb + b;
                tripi_pack_q8k_tern_usmmla_pair(
                    &q0, b1, 1, 0, is_pq2, 1,
                    A_BUF.xq_i8mm + off * 512,
                    A_BUF.xs_vec + off * 4,
                    A_BUF.xsum_i32 + off * (is_pq2 ? 8 : 16)
                );
            }
        }
    } else if (c->fmt == TRIPI_GGML_Q4_K || c->fmt == TRIPI_GGML_Q5_K || c->fmt == TRIPI_GGML_Q6_K ||
               c->fmt == TRIPI_GGML_Q2_K || c->fmt == TRIPI_GGML_Q3_K || c->fmt == TRIPI_FMT_Q3K_FAST ||
               c->fmt == TRIPI_GGML_IQ2_XXS || c->fmt == TRIPI_GGML_IQ2_XS ||
               c->fmt == TRIPI_GGML_IQ3_XXS || c->fmt == TRIPI_GGML_IQ3_S || c->fmt == TRIPI_GGML_IQ2_S ||
               c->fmt == TRIPI_GGML_IQ4_XS || c->fmt == TRIPI_GGML_IQ1_M || c->fmt == TRIPI_FMT_IQ1M_FAST ||
               (c->fmt == TRIPI_GGML_Q4_0 && (c->K & 255) == 0)) {
        for (int t = tid; t < c->M; t += nt) tripi_quant_row_q8_k(c->x + (size_t)t * c->K, c->K, A_BUF.q8k + (size_t)t * (V2_MAX_K / 256));
    } else if (c->fmt == TRIPI_GGML_BF16) {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
        if ((c->K & 3) == 0 && c->M > 1) v2_pack_bf16_pairs_rows(c->x, c->M, c->K, tid, nt);
#endif
    } else if (c->fmt == TRIPI_GGML_F32 || c->fmt == TRIPI_GGML_F16) {
        /* Uses A_BUF.x_f32 directly */
    } else {
        for (int t = tid; t < c->M; t += nt) tripi_quant_row_q8_0(c->x + (size_t)t * c->K, c->K, A_BUF.q80[t]);
    }
}

// ============================================================================
// Zero-Copy On-The-Fly ARMv9.2 USMMLA (vusmmlaq_s32) Q4_K 2-Row x M<=8 GEMM!
// ZERO extra RAM: unpacks 2 raw Q4_K rows into uint8x16_t 2x8 tiles in registers
// and runs vusmmlaq_s32 (32 MACs/insn!) across up to 8 tokens (4 pairs)!
// ============================================================================
static inline void v2_quant_q4k_usmmla_acts(
    const float *x_rows, int M, int K,
    int8_t * restrict xq_out, float * restrict xs_out, float * restrict xsum_out
) {
    const int nb = K / 32;
    const int mpairs = (M + 1) / 2;
    for (int mp = 0; mp < mpairs; mp++) {
        const int m0 = mp * 2, m1 = m0 + 1;
        const float *x0 = x_rows + (size_t)m0 * K;
        const float *x1 = (m1 < M) ? (x_rows + (size_t)m1 * K) : NULL;
        for (int b = 0; b < nb; b++) {
            const float *p0 = x0 + b * 32;
            float32x4_t v0 = vabsq_f32(vld1q_f32(p0)),      v1 = vabsq_f32(vld1q_f32(p0 + 4));
            float32x4_t v2 = vabsq_f32(vld1q_f32(p0 + 8)),  v3 = vabsq_f32(vld1q_f32(p0 + 12));
            float32x4_t v4 = vabsq_f32(vld1q_f32(p0 + 16)), v5 = vabsq_f32(vld1q_f32(p0 + 20));
            float32x4_t v6 = vabsq_f32(vld1q_f32(p0 + 24)), v7 = vabsq_f32(vld1q_f32(p0 + 28));
            float am0 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)),
                                             vmaxq_f32(vmaxq_f32(v4, v5), vmaxq_f32(v6, v7))));
            float s0 = am0 / 127.0f;
            float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
            int8_t r0[32] __attribute__((aligned(16)));
            int8_t r1[32] __attribute__((aligned(16)));
            {
                float32x4_t vid = vdupq_n_f32(id0);
                for (int j = 0; j < 2; j++) {
                    const float *xj = p0 + j * 16;
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid))));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid))));
                    vst1q_s8(r0 + j * 16, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                }
            }
            float s1 = 0.0f;
            if (x1) {
                const float *p1 = x1 + b * 32;
                float32x4_t u0 = vabsq_f32(vld1q_f32(p1)),      u1 = vabsq_f32(vld1q_f32(p1 + 4));
                float32x4_t u2 = vabsq_f32(vld1q_f32(p1 + 8)),  u3 = vabsq_f32(vld1q_f32(p1 + 12));
                float32x4_t u4 = vabsq_f32(vld1q_f32(p1 + 16)), u5 = vabsq_f32(vld1q_f32(p1 + 20));
                float32x4_t u6 = vabsq_f32(vld1q_f32(p1 + 24)), u7 = vabsq_f32(vld1q_f32(p1 + 28));
                float am1 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(u0, u1), vmaxq_f32(u2, u3)),
                                                 vmaxq_f32(vmaxq_f32(u4, u5), vmaxq_f32(u6, u7))));
                s1 = am1 / 127.0f;
                float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                float32x4_t vid = vdupq_n_f32(id1);
                for (int j = 0; j < 2; j++) {
                    const float *xj = p1 + j * 16;
                    int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 4), vid))));
                    int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 8), vid))),
                                                vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xj + 12), vid))));
                    vst1q_s8(r1 + j * 16, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
                }
            } else {
                memset(r1, 0, 32);
            }
            int8_t *dst = xq_out + ((size_t)mp * nb + b) * 64;
            for (int c = 0; c < 4; c++) {
                vst1_s8(dst + c * 16 + 0, vld1_s8(r0 + c * 8));
                vst1_s8(dst + c * 16 + 8, vld1_s8(r1 + c * 8));
            }
            float *xu = xs_out + ((size_t)mp * nb + b) * 4;
            xu[0] = s0; xu[1] = s1; xu[2] = s0; xu[3] = s1;
            int32_t sum0 = vaddlvq_s8(vld1q_s8(r0)) + vaddlvq_s8(vld1q_s8(r0 + 16));
            int32_t sum1 = vaddlvq_s8(vld1q_s8(r1)) + vaddlvq_s8(vld1q_s8(r1 + 16));
            float *xsm = xsum_out + ((size_t)mp * nb + b) * 4;
            xsm[0] = (float)sum0 * s0; xsm[1] = (float)sum1 * s1;
            xsm[2] = xsm[0];           xsm[3] = xsm[1];
        }
    }
}

static inline void v2_q4k_usmmla_2rows_m8(
    const uint8_t * restrict w0, const uint8_t * restrict w1,
    int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[8], float out1[8]
) {
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    const int mpairs = (M + 1) / 2;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    // Single-pass M<=8 (4 pairs x 2 rows = 4 FP32 accumulators -> 17/32 NEON regs, 0 spills, 1x weight DRAM read!)
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);

    for (int b = 0; b < nb256; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 144;
        const uint8_t *wb1 = w1 + (size_t)b * 144;
        __builtin_prefetch(wb0 + 432, 0, 1);
        __builtin_prefetch(wb1 + 432, 0, 1);
        uint16_t hd0, hdm0, hd1, hdm1;
        memcpy(&hd0, wb0, 2); memcpy(&hdm0, wb0 + 2, 2);
        memcpy(&hd1, wb1, 2); memcpy(&hdm1, wb1 + 2, 2);
        const float d0 = tripi_fp16_to_f32(hd0), dm0 = -tripi_fp16_to_f32(hdm0);
        const float d1 = tripi_fp16_to_f32(hd1), dm1 = -tripi_fp16_to_f32(hdm1);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0);
        tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);

        for (int g = 0; g < 4; g++) {
            uint8x16_t a0 = vld1q_u8(wb0 + 16 + g * 32);
            uint8x16_t a1 = vld1q_u8(wb0 + 16 + g * 32 + 16);
            uint8x16_t b0 = vld1q_u8(wb1 + 16 + g * 32);
            uint8x16_t b1 = vld1q_u8(wb1 + 16 + g * 32 + 16);

            #define RUN_SUB32(BI, U0, U1, U2, U3, SIDX) do { \
                float32x4_t va_ = vcombine_f32(vdup_n_f32(d0 * sc0[(SIDX)]), vdup_n_f32(d1 * sc1[(SIDX)])); \
                float32x4_t vb_ = vcombine_f32(vdup_n_f32(dm0 * mn0[(SIDX)]), vdup_n_f32(dm1 * mn1[(SIDX)])); \
                for (int mp = 0; mp < mpairs; mp++) { \
                    const int8_t *xp_ = xq + ((size_t)mp * nb32 + (BI)) * 64; \
                    int32x4_t dp_ = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32( \
                        vdupq_n_s32(0), (U0), vld1q_s8(xp_)), (U1), vld1q_s8(xp_ + 16)), (U2), vld1q_s8(xp_ + 32)), (U3), vld1q_s8(xp_ + 48)); \
                    float32x4_t r_ = vfmaq_f32(vmulq_f32(vb_, vld1q_f32(xsum + ((size_t)mp * nb32 + (BI)) * 4)), \
                                               vcvtq_f32_s32(dp_), vmulq_f32(va_, vld1q_f32(xs + ((size_t)mp * nb32 + (BI)) * 4))); \
                    if (mp == 0)      vf0 = vaddq_f32(vf0, r_); \
                    else if (mp == 1) vf1 = vaddq_f32(vf1, r_); \
                    else if (mp == 2) vf2 = vaddq_f32(vf2, r_); \
                    else              vf3 = vaddq_f32(vf3, r_); \
                } \
            } while (0)

            {
                uint8x16_t la0 = vandq_u8(a0, mask), la1 = vandq_u8(a1, mask);
                uint8x16_t lb0 = vandq_u8(b0, mask), lb1 = vandq_u8(b1, mask);
                RUN_SUB32(b * 8 + 2 * g,
                          vcombine_u8(vget_low_u8(la0), vget_low_u8(lb0)),
                          vcombine_u8(vget_high_u8(la0), vget_high_u8(lb0)),
                          vcombine_u8(vget_low_u8(la1), vget_low_u8(lb1)),
                          vcombine_u8(vget_high_u8(la1), vget_high_u8(lb1)),
                          2 * g);
            }
            {
                uint8x16_t ha0 = vshrq_n_u8(a0, 4), ha1 = vshrq_n_u8(a1, 4);
                uint8x16_t hb0 = vshrq_n_u8(b0, 4), hb1 = vshrq_n_u8(b1, 4);
                RUN_SUB32(b * 8 + 2 * g + 1,
                          vcombine_u8(vget_low_u8(ha0), vget_low_u8(hb0)),
                          vcombine_u8(vget_high_u8(ha0), vget_high_u8(hb0)),
                          vcombine_u8(vget_low_u8(ha1), vget_low_u8(hb1)),
                          vcombine_u8(vget_high_u8(ha1), vget_high_u8(hb1)),
                          2 * g + 1);
            }
            #undef RUN_SUB32
        }
    }
    float tmp[4];
    vst1q_f32(tmp, vf0); out0[0] = tmp[0]; out0[1] = tmp[1]; out1[0] = tmp[2]; out1[1] = tmp[3];
    if (mpairs >= 2) { vst1q_f32(tmp, vf1); out0[2] = tmp[0]; out0[3] = tmp[1]; out1[2] = tmp[2]; out1[3] = tmp[3]; }
    if (mpairs >= 3) { vst1q_f32(tmp, vf2); out0[4] = tmp[0]; out0[5] = tmp[1]; out1[4] = tmp[2]; out1[5] = tmp[3]; }
    if (mpairs >= 4) { vst1q_f32(tmp, vf3); out0[6] = tmp[0]; out0[7] = tmp[1]; out1[6] = tmp[2]; out1[7] = tmp[3]; }
}

// Compile-time specialized 0-spill Q4_K / Q5_K USMMLA up to M=16 (8 pairs -> halves weight passes at M=48!)
static inline __attribute__((always_inline)) void v2_q4k_usmmla_2rows_T(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16], const int MPAIRS
) {
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    float32x4_t vf4 = vdupq_n_f32(0), vf5 = vdupq_n_f32(0), vf6 = vdupq_n_f32(0), vf7 = vdupq_n_f32(0);

    for (int b = 0; b < nb256; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 144;
        const uint8_t *wb1 = w1 + (size_t)b * 144;
        __builtin_prefetch(wb0 + 432, 0, 1);
        __builtin_prefetch(wb1 + 432, 0, 1);
        uint16_t hd0, hdm0, hd1, hdm1;
        memcpy(&hd0, wb0, 2); memcpy(&hdm0, wb0 + 2, 2);
        memcpy(&hd1, wb1, 2); memcpy(&hdm1, wb1 + 2, 2);
        const float d0 = tripi_fp16_to_f32(hd0), dm0 = -tripi_fp16_to_f32(hdm0);
        const float d1 = tripi_fp16_to_f32(hd1), dm1 = -tripi_fp16_to_f32(hdm1);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0);
        tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);

        for (int g = 0; g < 4; g++) {
            uint8x16_t a0 = vld1q_u8(wb0 + 16 + g * 32);
            uint8x16_t a1 = vld1q_u8(wb0 + 16 + g * 32 + 16);
            uint8x16_t b0 = vld1q_u8(wb1 + 16 + g * 32);
            uint8x16_t b1 = vld1q_u8(wb1 + 16 + g * 32 + 16);

            #define RUN_SUB32_MP(MP, VF, BI, U0, U1, U2, U3, VA, VB) do { \
                const int8_t *xp_ = xq + ((size_t)(MP) * nb32 + (BI)) * 64; \
                int32x4_t dp_ = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32( \
                    vdupq_n_s32(0), (U0), vld1q_s8(xp_)), (U1), vld1q_s8(xp_ + 16)), (U2), vld1q_s8(xp_ + 32)), (U3), vld1q_s8(xp_ + 48)); \
                float32x4_t r_ = vfmaq_f32(vmulq_f32((VB), vld1q_f32(xsum + ((size_t)(MP) * nb32 + (BI)) * 4)), \
                                           vcvtq_f32_s32(dp_), vmulq_f32((VA), vld1q_f32(xs + ((size_t)(MP) * nb32 + (BI)) * 4))); \
                (VF) = vaddq_f32((VF), r_); \
            } while (0)
            #define RUN_SUB32_M16(BI, U0, U1, U2, U3, SIDX) do { \
                float32x4_t va_ = vcombine_f32(vdup_n_f32(d0 * sc0[(SIDX)]), vdup_n_f32(d1 * sc1[(SIDX)])); \
                float32x4_t vb_ = vcombine_f32(vdup_n_f32(dm0 * mn0[(SIDX)]), vdup_n_f32(dm1 * mn1[(SIDX)])); \
                RUN_SUB32_MP(0, vf0, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 2) RUN_SUB32_MP(1, vf1, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 3) RUN_SUB32_MP(2, vf2, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 4) RUN_SUB32_MP(3, vf3, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 5) RUN_SUB32_MP(4, vf4, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 6) RUN_SUB32_MP(5, vf5, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 7) RUN_SUB32_MP(6, vf6, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 8) RUN_SUB32_MP(7, vf7, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
            } while (0)

            {
                uint8x16_t la0 = vandq_u8(a0, mask), la1 = vandq_u8(a1, mask);
                uint8x16_t lb0 = vandq_u8(b0, mask), lb1 = vandq_u8(b1, mask);
                uint8x16_t u0 = vcombine_u8(vget_low_u8(la0),  vget_low_u8(lb0));
                uint8x16_t u1 = vcombine_u8(vget_high_u8(la0), vget_high_u8(lb0));
                uint8x16_t u2 = vcombine_u8(vget_low_u8(la1),  vget_low_u8(lb1));
                uint8x16_t u3 = vcombine_u8(vget_high_u8(la1), vget_high_u8(lb1));
                RUN_SUB32_M16(b * 8 + 2 * g, u0, u1, u2, u3, 2 * g);
            }
            {
                uint8x16_t ha0 = vshrq_n_u8(a0, 4), ha1 = vshrq_n_u8(a1, 4);
                uint8x16_t hb0 = vshrq_n_u8(b0, 4), hb1 = vshrq_n_u8(b1, 4);
                uint8x16_t u0 = vcombine_u8(vget_low_u8(ha0),  vget_low_u8(hb0));
                uint8x16_t u1 = vcombine_u8(vget_high_u8(ha0), vget_high_u8(hb0));
                uint8x16_t u2 = vcombine_u8(vget_low_u8(ha1),  vget_low_u8(hb1));
                uint8x16_t u3 = vcombine_u8(vget_high_u8(ha1), vget_high_u8(hb1));
                RUN_SUB32_M16(b * 8 + 2 * g + 1, u0, u1, u2, u3, 2 * g + 1);
            }
            #undef RUN_SUB32_M16
            #undef RUN_SUB32_MP
        }
    }
    float tmp[4];
    #define Q4K_ST(MP, VF) do { vst1q_f32(tmp, (VF)); out0[(MP)*2]=tmp[0]; out0[(MP)*2+1]=tmp[1]; out1[(MP)*2]=tmp[2]; out1[(MP)*2+1]=tmp[3]; } while (0)
    Q4K_ST(0, vf0);
    if (MPAIRS >= 2) Q4K_ST(1, vf1);
    if (MPAIRS >= 3) Q4K_ST(2, vf2);
    if (MPAIRS >= 4) Q4K_ST(3, vf3);
    if (MPAIRS >= 5) Q4K_ST(4, vf4);
    if (MPAIRS >= 6) Q4K_ST(5, vf5);
    if (MPAIRS >= 7) Q4K_ST(6, vf6);
    if (MPAIRS >= 8) Q4K_ST(7, vf7);
    #undef Q4K_ST
}

static __attribute__((noinline)) void v2_q4k_usmmla_mp1(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 1); }
static __attribute__((noinline)) void v2_q4k_usmmla_mp2(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 2); }
static __attribute__((noinline)) void v2_q4k_usmmla_mp3(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 3); }
static __attribute__((noinline)) void v2_q4k_usmmla_mp4(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 4); }
static __attribute__((noinline)) void v2_q4k_usmmla_mp8(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 8); }

static inline void v2_q4k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
) {
    const int mp = (M + 1) / 2;
    if (mp == 8) { v2_q4k_usmmla_mp8(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 4) { v2_q4k_usmmla_mp4(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 3) { v2_q4k_usmmla_mp3(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 2) { v2_q4k_usmmla_mp2(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 1) { v2_q4k_usmmla_mp1(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 5) { v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 5); return; }
    if (mp == 6) { v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 6); return; }
    v2_q4k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 7);
}

static inline __attribute__((always_inline)) void v2_q5k_usmmla_2rows_T(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16], const int MPAIRS
) {
    const int nb256 = K / 256;
    const int nb32  = K / 32;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8x16_t v16  = vdupq_n_u8(16);
    float32x4_t vf0 = vdupq_n_f32(0), vf1 = vdupq_n_f32(0), vf2 = vdupq_n_f32(0), vf3 = vdupq_n_f32(0);
    float32x4_t vf4 = vdupq_n_f32(0), vf5 = vdupq_n_f32(0), vf6 = vdupq_n_f32(0), vf7 = vdupq_n_f32(0);

    for (int b = 0; b < nb256; b++) {
        const uint8_t *wb0 = w0 + (size_t)b * 176;
        const uint8_t *wb1 = w1 + (size_t)b * 176;
        __builtin_prefetch(wb0 + 528, 0, 1);
        __builtin_prefetch(wb1 + 528, 0, 1);
        uint16_t hd0, hdm0, hd1, hdm1;
        memcpy(&hd0, wb0, 2); memcpy(&hdm0, wb0 + 2, 2);
        memcpy(&hd1, wb1, 2); memcpy(&hdm1, wb1 + 2, 2);
        const float d0 = tripi_fp16_to_f32(hd0), dm0 = -tripi_fp16_to_f32(hdm0);
        const float d1 = tripi_fp16_to_f32(hd1), dm1 = -tripi_fp16_to_f32(hdm1);
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        tripi_q4k_unpack_sc(wb0 + 4, sc0, mn0);
        tripi_q4k_unpack_sc(wb1 + 4, sc1, mn1);
        uint8x16_t h0_0 = vld1q_u8(wb0 + 16), h1_0 = vld1q_u8(wb0 + 32);
        uint8x16_t h0_1 = vld1q_u8(wb1 + 16), h1_1 = vld1q_u8(wb1 + 32);
        uint8_t u1 = 1, u2 = 2;

        for (int g = 0; g < 4; g++) {
            uint8x16_t a0 = vld1q_u8(wb0 + 48 + g * 32);
            uint8x16_t a1 = vld1q_u8(wb0 + 48 + g * 32 + 16);
            uint8x16_t b0 = vld1q_u8(wb1 + 48 + g * 32);
            uint8x16_t b1 = vld1q_u8(wb1 + 48 + g * 32 + 16);
            uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);

            #define RUN_Q5_MP(MP, VF, BI, U0, U1, U2, U3, VA, VB) do { \
                const int8_t *xp_ = xq + ((size_t)(MP) * nb32 + (BI)) * 64; \
                int32x4_t dp_ = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32( \
                    vdupq_n_s32(0), (U0), vld1q_s8(xp_)), (U1), vld1q_s8(xp_ + 16)), (U2), vld1q_s8(xp_ + 32)), (U3), vld1q_s8(xp_ + 48)); \
                float32x4_t r_ = vfmaq_f32(vmulq_f32((VB), vld1q_f32(xsum + ((size_t)(MP) * nb32 + (BI)) * 4)), \
                                           vcvtq_f32_s32(dp_), vmulq_f32((VA), vld1q_f32(xs + ((size_t)(MP) * nb32 + (BI)) * 4))); \
                (VF) = vaddq_f32((VF), r_); \
            } while (0)
            #define RUN_Q5_M16(BI, U0, U1, U2, U3, SIDX) do { \
                float32x4_t va_ = vcombine_f32(vdup_n_f32(d0 * sc0[(SIDX)]), vdup_n_f32(d1 * sc1[(SIDX)])); \
                float32x4_t vb_ = vcombine_f32(vdup_n_f32(dm0 * mn0[(SIDX)]), vdup_n_f32(dm1 * mn1[(SIDX)])); \
                RUN_Q5_MP(0, vf0, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 2) RUN_Q5_MP(1, vf1, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 3) RUN_Q5_MP(2, vf2, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 4) RUN_Q5_MP(3, vf3, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 5) RUN_Q5_MP(4, vf4, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 6) RUN_Q5_MP(5, vf5, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 7) RUN_Q5_MP(6, vf6, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
                if (MPAIRS >= 8) RUN_Q5_MP(7, vf7, (BI), (U0), (U1), (U2), (U3), va_, vb_); \
            } while (0)

            {
                uint8x16_t la0 = vorrq_u8(vandq_u8(a0, mask), vandq_u8(vtstq_u8(h0_0, vu1), v16));
                uint8x16_t la1 = vorrq_u8(vandq_u8(a1, mask), vandq_u8(vtstq_u8(h1_0, vu1), v16));
                uint8x16_t lb0 = vorrq_u8(vandq_u8(b0, mask), vandq_u8(vtstq_u8(h0_1, vu1), v16));
                uint8x16_t lb1 = vorrq_u8(vandq_u8(b1, mask), vandq_u8(vtstq_u8(h1_1, vu1), v16));
                uint8x16_t w_0 = vcombine_u8(vget_low_u8(la0),  vget_low_u8(lb0));
                uint8x16_t w_1 = vcombine_u8(vget_high_u8(la0), vget_high_u8(lb0));
                uint8x16_t w_2 = vcombine_u8(vget_low_u8(la1),  vget_low_u8(lb1));
                uint8x16_t w_3 = vcombine_u8(vget_high_u8(la1), vget_high_u8(lb1));
                RUN_Q5_M16(b * 8 + 2 * g, w_0, w_1, w_2, w_3, 2 * g);
            }
            {
                uint8x16_t ha0 = vorrq_u8(vshrq_n_u8(a0, 4), vandq_u8(vtstq_u8(h0_0, vu2), v16));
                uint8x16_t ha1 = vorrq_u8(vshrq_n_u8(a1, 4), vandq_u8(vtstq_u8(h1_0, vu2), v16));
                uint8x16_t hb0 = vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vtstq_u8(h0_1, vu2), v16));
                uint8x16_t hb1 = vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vtstq_u8(h1_1, vu2), v16));
                uint8x16_t w_0 = vcombine_u8(vget_low_u8(ha0),  vget_low_u8(hb0));
                uint8x16_t w_1 = vcombine_u8(vget_high_u8(ha0), vget_high_u8(hb0));
                uint8x16_t w_2 = vcombine_u8(vget_low_u8(ha1),  vget_low_u8(hb1));
                uint8x16_t w_3 = vcombine_u8(vget_high_u8(ha1), vget_high_u8(hb1));
                RUN_Q5_M16(b * 8 + 2 * g + 1, w_0, w_1, w_2, w_3, 2 * g + 1);
            }
            #undef RUN_Q5_M16
            #undef RUN_Q5_MP
            u1 <<= 2; u2 <<= 2;
        }
    }
    float tmp[4];
    #define Q5K_ST(MP, VF) do { vst1q_f32(tmp, (VF)); out0[(MP)*2]=tmp[0]; out0[(MP)*2+1]=tmp[1]; out1[(MP)*2]=tmp[2]; out1[(MP)*2+1]=tmp[3]; } while (0)
    Q5K_ST(0, vf0);
    if (MPAIRS >= 2) Q5K_ST(1, vf1);
    if (MPAIRS >= 3) Q5K_ST(2, vf2);
    if (MPAIRS >= 4) Q5K_ST(3, vf3);
    if (MPAIRS >= 5) Q5K_ST(4, vf4);
    if (MPAIRS >= 6) Q5K_ST(5, vf5);
    if (MPAIRS >= 7) Q5K_ST(6, vf6);
    if (MPAIRS >= 8) Q5K_ST(7, vf7);
    #undef Q5K_ST
}

static __attribute__((noinline)) void v2_q5k_usmmla_mp1(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 1); }
static __attribute__((noinline)) void v2_q5k_usmmla_mp2(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 2); }
static __attribute__((noinline)) void v2_q5k_usmmla_mp3(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 3); }
static __attribute__((noinline)) void v2_q5k_usmmla_mp4(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 4); }
static __attribute__((noinline)) void v2_q5k_usmmla_mp8(const uint8_t *w0, const uint8_t *w1, int K, const int8_t *xq, const float *xs, const float *xsum, float o0[16], float o1[16]) { v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, o0, o1, 8); }

static inline void v2_q5k_usmmla_2rows_m16(
    const uint8_t * restrict w0, const uint8_t * restrict w1, int K, int M,
    const int8_t * restrict xq, const float * restrict xs, const float * restrict xsum,
    float out0[16], float out1[16]
) {
    const int mp = (M + 1) / 2;
    if (mp == 8) { v2_q5k_usmmla_mp8(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 4) { v2_q5k_usmmla_mp4(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 3) { v2_q5k_usmmla_mp3(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 2) { v2_q5k_usmmla_mp2(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 1) { v2_q5k_usmmla_mp1(w0, w1, K, xq, xs, xsum, out0, out1); return; }
    if (mp == 5) { v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 5); return; }
    if (mp == 6) { v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 6); return; }
    v2_q5k_usmmla_2rows_T(w0, w1, K, xq, xs, xsum, out0, out1, 7);
}

static void v2_quant_act_for_fmt(const float *x, int M, int K, int fmt) {
    A_BUF.x_f32 = x;
    if (fmt == TRIPI_GGML_F32 || fmt == TRIPI_GGML_F16) return;
    if (fmt == TRIPI_GGML_BF16) {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
        if (M > 1 && (K & 3) == 0) {
            if (M * K > 16384 && P.nt > 1) {
                V2QuantCtx qc = { x, M, K, TRIPI_GGML_BF16 };
                v2_parallel(v2_quant_task, &qc);
            } else {
                v2_pack_bf16_pairs_rows(x, M, K, 0, 1);
            }
        }
#endif
        return;
    }
    if (M <= 1) {
        if (fmt == TRIPI_FMT_Q4_G32 || fmt == TRIPI_FMT_Q8_I8MM4) {
            v2_quant_i8mm_rows(x, 1, K, (fmt == TRIPI_FMT_Q4_G32), 0, 1);
        } else if (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_Q6_K ||
                   fmt == TRIPI_GGML_Q2_K || fmt == TRIPI_GGML_Q3_K || fmt == TRIPI_FMT_Q3K_FAST ||
                   fmt == TRIPI_GGML_IQ2_XXS || fmt == TRIPI_GGML_IQ2_XS ||
                   fmt == TRIPI_GGML_IQ3_XXS || fmt == TRIPI_GGML_IQ3_S || fmt == TRIPI_GGML_IQ2_S ||
                   fmt == TRIPI_GGML_IQ4_XS || fmt == TRIPI_GGML_IQ1_M || fmt == TRIPI_FMT_IQ1M_FAST ||
                   fmt == TRIPI_GGML_PQ2_0 ||
                   ((fmt == TRIPI_GGML_Q2_0 || fmt == TRIPI_GGML_Q4_0) && (K & 255) == 0)) {
            tripi_quant_row_q8_k(x, K, A_BUF.q8k);
            if (fmt == TRIPI_GGML_PQ2_0 || fmt == TRIPI_GGML_Q2_0) {
                tripi_prep_q8k_tern_m1(A_BUF.q8k, K / 256, fmt == TRIPI_GGML_PQ2_0,
                                       A_BUF.tern_x_m1, A_BUF.tern_xsum_m1);
            } else if (fmt == TRIPI_FMT_IQ1M_FAST) {
                tripi_prep_iq1m_corr1(A_BUF.q8k, K / 256, A_BUF.iq1m_corr);
            }
        } else {
            tripi_quant_row_q8_0(x, K, A_BUF.q80[0]);
        }
        return;
    }
    // For M > 1 Q4_K / Q5_K, quantize i8mm (USMMLA, up to M=16!); for M > 1 Q8_0 / IQ4_NL, quantize i8mm (SMMLA)!
    if (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K) {
        V2QuantCtx qc = { x, M, K, TRIPI_FMT_Q4_G32 };
        v2_parallel(v2_quant_task, &qc);
        return;
    }
    if (fmt == TRIPI_GGML_Q8_0 || fmt == TRIPI_GGML_IQ4_NL) {
        V2QuantCtx qc = { x, M, K, TRIPI_FMT_Q8_I8MM4 };
        v2_parallel(v2_quant_task, &qc);
        return;
    }
    V2QuantCtx qc = { x, M, K, fmt };
    v2_parallel(v2_quant_task, &qc);
    if (fmt != TRIPI_GGML_PQ2_0 && fmt != TRIPI_GGML_Q2_0 && v2_fmt_uses_m16_q8k_smmla(fmt, K)) {
        if (fmt == TRIPI_FMT_IQ1M_FAST) {
            tripi_pack_q8k_smmla_bmaj_m16(A_BUF.q8k, V2_MAX_K / 256, K / 256, M, A_BUF.xq_i8mm, A_BUF.xs_vec);
        } else {
            tripi_pack_q8k_smmla_m16(A_BUF.q8k, V2_MAX_K / 256, K / 256, M, A_BUF.xq_i8mm, A_BUF.xs_vec);
        }
    }
}

typedef struct {
    const uint8_t *w1, *w2;
    float         *y1, *y2;
    int            fmt, N1, N2, K, M, ys1, ys2;
} V2LinDualCtx;

static void v2_lin_dual_task(int tid, int nt, void *p) {
    V2LinDualCtx *c = (V2LinDualCtx *)p;
    int r0, r1;
    (void)nt;
    v2_split_range(tid, nt, c->N1, 4, &r0, &r1);
    if (r0 < r1) v2_matmul_rows_s(c->w1, c->fmt, c->N1, c->K, c->M, c->y1, c->ys1, r0, r1, 0);
    v2_split_range(tid, nt, c->N2, 4, &r0, &r1);
    if (r0 < r1) v2_matmul_rows_s(c->w2, c->fmt, c->N2, c->K, c->M, c->y2, c->ys2, r0, r1, 0);
}

typedef struct {
    const uint8_t *w[4];
    float         *y[4];
    int            N[4];
    int            ys[4];
    size_t         rs[4];
    int            n_mat, fmt, K, M;
} V2LinMultiCtx;

static void v2_lin_multi_task(int tid, int nt, void *p) {
    V2LinMultiCtx *c = (V2LinMultiCtx *)p;
    (void)nt;
    for (int i = 0; i < c->n_mat; i++) {
        int r0, r1;
        v2_split_range(tid, nt, c->N[i], 4, &r0, &r1);
        if (r0 < r1) v2_matmul_rows_s(c->w[i], c->fmt, c->N[i], c->K, c->M, c->y[i], c->ys[i], r0, r1, c->rs[i]);
    }
}

static void v2_lin_task(int tid, int nt, void *p) {
    V2LinCtx *c = (V2LinCtx *)p;
    int r0, r1;
    v2_split_range(tid, nt, c->N, 4, &r0, &r1);
    (void)nt;
    v2_matmul_rows_s(c->w, c->fmt, c->N, c->K, c->M, c->y, c->y_stride, r0, r1, c->row_stride);
}

static inline int v2_pq48_block_rows(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_PQ48_BLOCK");
        int parsed = e ? atoi(e) : 64;
        v = (parsed > 0 && (parsed & 1) == 0) ? parsed : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

typedef struct {
    const float *x;
    int K;
} V2PQ48PackCtx;

static void v2_pq48_pack_task(int tid, int nt, void *p) {
    const V2PQ48PackCtx *c = (const V2PQ48PackCtx *)p;
    const int K = c->K;
    const int nb = K / 256;
    const int jobs = 24 * nb;
    const int lo = (jobs * tid) / nt;
    const int hi = (jobs * (tid + 1)) / nt;
    TriPiQ8KBlock q0 __attribute__((aligned(64)));
    TriPiQ8KBlock q1 __attribute__((aligned(64)));
    for (int j = lo; j < hi; j++) {
        const int tile = j / (8 * nb);
        const int b    = (j / 8) % nb;
        const int mp   = j % 8;
        const int pair = tile * 8 + mp;
        const float *x = c->x + (size_t)(2 * pair) * K + (size_t)b * 256;
        tripi_quant_row_q8_k(x,     256, &q0);
        tripi_quant_row_q8_k(x + K, 256, &q1);
        const size_t base = (size_t)(tile * nb + b) * 8;
        tripi_pack_q8k_tern_usmmla_pair(
            &q0, &q1, 1, mp, 1, 8,
            A_BUF.xq_i8mm + base * 512,
            A_BUF.xs_vec + base * 4,
            A_BUF.xsum_i32 + base * 8
        );
    }
}

typedef struct {
    const uint8_t *w[2];
    float         *y[2];
    int            N, K, stride, matrices, rblk;
    size_t         rb;
} V2PQ48Ctx;

static void v2_pq48_rows_task(int tid, int nt, void *p) {
    const V2PQ48Ctx *c = (const V2PQ48Ctx *)p;
    const int nb = c->K / 256;
    const size_t tile_blocks = (size_t)8 * nb;
    const int rblk = c->rblk;
    int lo, hi;
    v2_split_range(tid, nt, c->N, 16, &lo, &hi);
    for (int r0 = lo; r0 < hi; r0 += rblk) {
        const int r1 = (r0 + rblk < hi) ? (r0 + rblk) : hi;
        for (int a = 0; a < c->matrices; a++) {
            for (int m = 0; m < 3; m++) {
                const size_t off = (size_t)m * tile_blocks;
                const int8_t  *xq = A_BUF.xq_i8mm  + off * 512;
                const float   *xd = A_BUF.xs_vec   + off * 4;
                const int32_t *xs = A_BUF.xsum_i32 + off * 8;
                float *y = c->y[a] + (size_t)m * 16 * c->stride;
                for (int r = r0; r < r1; r += 2) {
                    float o0[16], o1[16];
                    const uint8_t *w = c->w[a] + (size_t)r * c->rb;
                    tripi_pq2_0_usmmla_2rows_mp8(w, w + c->rb, nb, xq, xd, xs, o0, o1);
                    for (int t = 0; t < 16; t++) {
                        y[(size_t)t * c->stride + r]     = o0[t];
                        y[(size_t)t * c->stride + r + 1] = o1[t];
                    }
                }
            }
        }
    }
}

static inline void v2_pq48_run(const float *x, V2PQ48Ctx *c) {
    V2PQ48PackCtx pc = { x, c->K };
    v2_parallel(v2_pq48_pack_task, &pc);
    v2_parallel(v2_pq48_rows_task, c);
}

static void v2_linear_batch_s(const uint8_t *w, int fmt, int N, int K, int M, const float *x, float *y, int y_stride, size_t row_stride) {
    const int rblk = v2_pq48_block_rows();
    if (rblk > 0 && M == 48 && fmt == TRIPI_GGML_PQ2_0 && K <= 9216 && (K % 256) == 0 && (N % 16) == 0) {
        const size_t rb = row_stride ? row_stride : tripi_ggml_row_bytes(fmt, K);
        V2PQ48Ctx pc = { { w, NULL }, { y, NULL }, N, K, y_stride, 1, rblk, rb };
        v2_pq48_run(x, &pc);
        return;
    }
    // CRITICAL: Q4_g32 uses 0-spill M=4 tile; Q4_K/Q5_K USMMLA & IQ/IQ4_NL/PQ2_0/Q2_0(K%256==0) use M=16 tile; Q8/BF16/Q5_0/MXFP4/Q2_K use M=8!
    const int use_m16 = (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_IQ4_NL ||
                         v2_fmt_uses_m16_q8k_smmla(fmt, K));
    const int tile = (fmt == TRIPI_FMT_Q4_G32) ? 4 : (use_m16 ? 16 : V2_MAX_M_TILE);
    for (int m0 = 0; m0 < M; m0 += tile) {
        int mc = (M - m0 < tile) ? (M - m0) : tile;
        v2_quant_act_for_fmt(x + (size_t)m0 * K, mc, K, fmt);
        V2LinCtx c = { w, NULL, y + (size_t)m0 * y_stride, fmt, N, K, mc, y_stride, 0, row_stride };
        v2_parallel(v2_lin_task, &c);
    }
}

static inline void v2_linear_batch(const uint8_t *w, int fmt, int N, int K, int M, const float *x, float *y, int y_stride) {
    v2_linear_batch_s(w, fmt, N, K, M, x, y, y_stride, 0);
}

/* ============================================================================
 * Shared Modular Runtime LoRA Execution Helper (Dense, MoE/GDN, Qwen4, gpt-oss)
 * ============================================================================ */
#define V2_LORA_CHUNK_M 64

typedef struct {
    int             active;
    int             nl;
    uint32_t        active_mask;
    int             has_ffn;
    int             max_rank;
    int             max_out;
    float           scale_mult;
    TriPiLoraLayer *layers; /* [nl] copied descriptors */
    float          *mid;    /* [V2_LORA_CHUNK_M * max_rank] */
    float          *out;    /* [V2_LORA_CHUNK_M * max_out] */
    void          **owned_bufs;
    int             n_owned;
    int             cap_owned;
} V2LoraRuntime;

static void v2_lora_rt_free(V2LoraRuntime *rt) {
    if (!rt) return;
    if (rt->owned_bufs) {
        for (int i = 0; i < rt->n_owned; i++) free(rt->owned_bufs[i]);
        free(rt->owned_bufs);
    }
    free(rt->layers);
    free(rt->mid);
    free(rt->out);
    memset(rt, 0, sizeof(*rt));
}

static int v2_lora_rt_track(V2LoraRuntime *rt, void *p) {
    if (!p) return -1;
    if (rt->n_owned >= rt->cap_owned) {
        int nc = (rt->cap_owned > 0) ? (rt->cap_owned * 2) : 64;
        void **nb = (void **)realloc(rt->owned_bufs, (size_t)nc * sizeof(void *));
        if (!nb) { free(p); return -1; }
        rt->owned_bufs = nb;
        rt->cap_owned = nc;
    }
    rt->owned_bufs[rt->n_owned++] = p;
    return 0;
}

static inline uint16_t v2_f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static void v2_lora_reorder_rows_f32(const float *src, float *dst,
                                     int rows, int cols, int row_off,
                                     int nk, int n_vpk, int hd) {
    if (row_off > 0) memcpy(dst, src, (size_t)row_off * (size_t)cols * sizeof(float));
    int nv = nk * n_vpk;
    for (int v_sub = 0; v_sub < n_vpk; v_sub++) {
        for (int k_h = 0; k_h < nk; k_h++) {
            int new_h = v_sub * nk + k_h;
            int old_h = k_h * n_vpk + v_sub;
            memcpy(dst + (size_t)(row_off + new_h * hd) * (size_t)cols,
                   src + (size_t)(row_off + old_h * hd) * (size_t)cols,
                   (size_t)hd * (size_t)cols * sizeof(float));
        }
    }
    int tail = row_off + nv * hd;
    if (tail < rows) {
        memcpy(dst + (size_t)tail * (size_t)cols,
               src + (size_t)tail * (size_t)cols,
               (size_t)(rows - tail) * (size_t)cols * sizeof(float));
    }
}

static void v2_lora_reorder_cols_f32(const float *src, float *dst,
                                     int rows, int cols,
                                     int nk, int n_vpk, int hd) {
    for (int r = 0; r < rows; r++) {
        const float *sr = src + (size_t)r * (size_t)cols;
        float       *dr = dst + (size_t)r * (size_t)cols;
        for (int v_sub = 0; v_sub < n_vpk; v_sub++) {
            for (int k_h = 0; k_h < nk; k_h++) {
                int new_h = v_sub * nk + k_h;
                int old_h = k_h * n_vpk + v_sub;
                memcpy(dr + (size_t)new_h * (size_t)hd,
                       sr + (size_t)old_h * (size_t)hd,
                       (size_t)hd * sizeof(float));
            }
        }
    }
}

static int v2_lora_rt_init_ex(V2LoraRuntime *rt, const TriPiLoraSpec *spec, int model_nl,
                              const uint8_t *is_gdn_layer, int gdn_nk, int gdn_nv, int gdn_dk, int gdn_dv) {
    v2_lora_rt_free(rt);
    if (!spec || spec->nl <= 0 || !spec->layers) return 0;
    if (spec->nl > model_nl) return -1;

    int max_r = 0, max_o = 0, has_ffn = 0, active_cnt = 0;
    uint32_t mask = 0;
    for (int l = 0; l < spec->nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            if (!lm->a || !lm->b) return -1;
            if (lm->fmt != TRIPI_GGML_F32 && lm->fmt != TRIPI_GGML_BF16) return -1;
            if (lm->rank > V2_MAX_K || lm->in_dim <= 0 || lm->in_dim > V2_MAX_K ||
                lm->out_dim <= 0 || lm->out_dim > V2_MAX_K) return -1;
            if (lm->rank > max_r) max_r = lm->rank;
            if (lm->out_dim > max_o) max_o = lm->out_dim;
            mask |= (1u << (unsigned)s);
            if (s == TRIPI_LORA_FFN_GATE || s == TRIPI_LORA_FFN_UP ||
                s == TRIPI_LORA_FFN_GATE_UP || s == TRIPI_LORA_FFN_DOWN ||
                s == TRIPI_LORA_SHEXP_GATE || s == TRIPI_LORA_SHEXP_UP ||
                s == TRIPI_LORA_SHEXP_DOWN) {
                has_ffn = 1;
            }
            active_cnt++;
        }
    }
    if (active_cnt == 0) return 0;

    rt->layers = (TriPiLoraLayer *)calloc((size_t)spec->nl, sizeof(TriPiLoraLayer));
    rt->mid    = (float *)v2_aligned_alloc((size_t)V2_LORA_CHUNK_M * (size_t)max_r * sizeof(float));
    rt->out    = (float *)v2_aligned_alloc((size_t)V2_LORA_CHUNK_M * (size_t)max_o * sizeof(float));
    if (!rt->layers || !rt->mid || !rt->out) {
        v2_lora_rt_free(rt);
        return -1;
    }
    memcpy(rt->layers, spec->layers, (size_t)spec->nl * sizeof(TriPiLoraLayer));

    const int do_v_reorder = (spec->source_is_peft && is_gdn_layer &&
                              gdn_nk > 0 && gdn_nv > gdn_nk && (gdn_nv % gdn_nk) == 0);
    const int n_vpk = do_v_reorder ? (gdn_nv / gdn_nk) : 1;
    int use_bf16 = 0;
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    use_bf16 = (getenv("TRIPI_LORA_F32") == NULL);
#endif

    for (int l = 0; l < spec->nl; l++) {
        const int gdn_l = (do_v_reorder && is_gdn_layer[l]);
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            TriPiLoraMatrix *lm = &rt->layers[l].slot[s];
            if (lm->rank <= 0 || lm->fmt != TRIPI_GGML_F32) continue;

            const float *src_a = (const float *)lm->a;
            const float *src_b = (const float *)lm->b;
            float *tmp_a = NULL;
            float *tmp_b = NULL;
            const size_t na = (size_t)lm->rank * (size_t)lm->in_dim;
            const size_t nb = (size_t)lm->out_dim * (size_t)lm->rank;

            if (gdn_l) {
                if (s == TRIPI_LORA_Q && lm->out_dim == 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv) {
                    tmp_b = (float *)v2_aligned_alloc(nb * sizeof(float));
                    if (!tmp_b) { v2_lora_rt_free(rt); return -1; }
                    v2_lora_reorder_rows_f32(src_b, tmp_b, lm->out_dim, lm->rank,
                                             2 * gdn_nk * gdn_dk, gdn_nk, n_vpk, gdn_dv);
                    src_b = tmp_b;
                } else if ((s == TRIPI_LORA_K || s == TRIPI_LORA_ATTN_GATE) && lm->out_dim == gdn_nv * gdn_dv) {
                    tmp_b = (float *)v2_aligned_alloc(nb * sizeof(float));
                    if (!tmp_b) { v2_lora_rt_free(rt); return -1; }
                    v2_lora_reorder_rows_f32(src_b, tmp_b, lm->out_dim, lm->rank,
                                             0, gdn_nk, n_vpk, gdn_dv);
                    src_b = tmp_b;
                } else if ((s == TRIPI_LORA_ALPHA || s == TRIPI_LORA_BETA) && lm->out_dim == gdn_nv) {
                    tmp_b = (float *)v2_aligned_alloc(nb * sizeof(float));
                    if (!tmp_b) { v2_lora_rt_free(rt); return -1; }
                    v2_lora_reorder_rows_f32(src_b, tmp_b, lm->out_dim, lm->rank,
                                             0, gdn_nk, n_vpk, 1);
                    src_b = tmp_b;
                } else if (s == TRIPI_LORA_O && lm->in_dim == gdn_nv * gdn_dv) {
                    tmp_a = (float *)v2_aligned_alloc(na * sizeof(float));
                    if (!tmp_a) { v2_lora_rt_free(rt); return -1; }
                    v2_lora_reorder_cols_f32(src_a, tmp_a, lm->rank, lm->in_dim,
                                             gdn_nk, n_vpk, gdn_dv);
                    src_a = tmp_a;
                }
            }

            if (use_bf16 && (lm->in_dim & 3) == 0 && (lm->rank & 3) == 0) {
                uint16_t *ba = (uint16_t *)v2_aligned_alloc(na * sizeof(uint16_t));
                uint16_t *bb = (uint16_t *)v2_aligned_alloc(nb * sizeof(uint16_t));
                if (!ba || !bb) {
                    free(ba); free(bb); free(tmp_a); free(tmp_b);
                    v2_lora_rt_free(rt);
                    return -1;
                }
                for (size_t i = 0; i < na; i++) ba[i] = v2_f32_to_bf16_rne(src_a[i]);
                for (size_t i = 0; i < nb; i++) bb[i] = v2_f32_to_bf16_rne(src_b[i]);
                free(tmp_a);
                free(tmp_b);
                if (v2_lora_rt_track(rt, ba) != 0) {
                    free(bb);
                    v2_lora_rt_free(rt);
                    return -1;
                }
                if (v2_lora_rt_track(rt, bb) != 0) {
                    v2_lora_rt_free(rt);
                    return -1;
                }
                lm->a   = (const uint8_t *)ba;
                lm->b   = (const uint8_t *)bb;
                lm->fmt = TRIPI_GGML_BF16;
            } else {
                if (tmp_a) {
                    if (v2_lora_rt_track(rt, tmp_a) != 0) { free(tmp_b); v2_lora_rt_free(rt); return -1; }
                    lm->a = (const uint8_t *)tmp_a;
                }
                if (tmp_b) {
                    if (v2_lora_rt_track(rt, tmp_b) != 0) { v2_lora_rt_free(rt); return -1; }
                    lm->b = (const uint8_t *)tmp_b;
                }
            }
        }
    }

    rt->nl          = spec->nl;
    rt->active_mask = mask;
    rt->has_ffn     = has_ffn;
    rt->max_rank    = max_r;
    rt->max_out     = max_o;
    rt->scale_mult  = 1.0f;
    rt->active      = 1;
    return 0;
}

static int v2_lora_rt_set_scale(V2LoraRuntime *rt, float scale_mult) {
    if (!rt || !rt->active) return -1;
    if (!isfinite(scale_mult) || scale_mult < 0.0f || scale_mult > 16.0f) return -1;
    rt->scale_mult = scale_mult;
    return 0;
}

static int v2_lora_rt_init(V2LoraRuntime *rt, const TriPiLoraSpec *spec, int model_nl) {
    return v2_lora_rt_init_ex(rt, spec, model_nl, NULL, 0, 0, 0, 0);
}

static inline int v2_lora_rt_has(const V2LoraRuntime *rt, int layer, int slot_idx) {
    if (!rt->active || layer < 0 || layer >= rt->nl || !rt->layers) return 0;
    return (rt->layers[layer].slot[slot_idx].rank > 0);
}

static inline void v2_lora_add_vec_f32(float *dst, const float *src, int N) {
    int i = 0;
    for (; i + 8 <= N; i += 8) {
        vst1q_f32(dst + i,     vaddq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= N; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < N; i++) dst[i] += src[i];
}

static inline void v2_lora_add_vec_scaled_f32(float *dst, const float *src, int N, float scale) {
    if (scale == 0.0f) return;
    if (scale == 1.0f) {
        v2_lora_add_vec_f32(dst, src, N);
        return;
    }
    int i = 0;
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 8 <= N; i += 8) {
        vst1q_f32(dst + i,     vfmaq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i),     vs));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), vs));
    }
    for (; i + 4 <= N; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vs));
    }
    for (; i < N; i++) dst[i] += src[i] * scale;
}

static inline void v2_lora_rt_apply_off(
    const V2LoraRuntime *rt, int layer, int slot_idx,
    const float *x, int K, int n, float *dst, int dst_stride, int dst_col_off
) {
    if (!rt->active || layer < 0 || layer >= rt->nl || !rt->layers) return;
    const float sm = rt->scale_mult;
    if (!isfinite(sm) || sm == 0.0f) return;
    const TriPiLoraMatrix *lm = &rt->layers[layer].slot[slot_idx];
    if (lm->rank <= 0 || !lm->a || !lm->b || lm->in_dim != K) return;
    if (dst_col_off < 0 || dst_col_off + lm->out_dim > dst_stride) return;
    const int r = lm->rank, N = lm->out_dim, fmt = lm->fmt;
    for (int t0 = 0; t0 < n; t0 += V2_LORA_CHUNK_M) {
        const int tc = (n - t0 < V2_LORA_CHUNK_M) ? (n - t0) : V2_LORA_CHUNK_M;
        v2_linear_batch(lm->a, fmt, r, K, tc, x + (size_t)t0 * K, rt->mid, r);
        v2_linear_batch(lm->b, fmt, N, r, tc, rt->mid, rt->out, N);
        for (int t = 0; t < tc; t++) {
            v2_lora_add_vec_scaled_f32(dst + (size_t)(t0 + t) * dst_stride + dst_col_off,
                                       rt->out + (size_t)t * N, N, sm);
        }
    }
}

static inline void v2_lora_rt_apply(
    const V2LoraRuntime *rt, int layer, int slot_idx,
    const float *x, int K, int n, float *dst, int dst_stride
) {
    v2_lora_rt_apply_off(rt, layer, slot_idx, x, K, n, dst, dst_stride, 0);
}

static inline void v2_lora_rt_apply_split3(
    const V2LoraRuntime *rt, int layer, int slot_idx,
    const float *x, int K, int n,
    float *d0, int n0, int s0, float *d1, int n1, int s1, float *d2, int n2, int s2
) {
    if (!rt->active || layer < 0 || layer >= rt->nl || !rt->layers) return;
    const float sm = rt->scale_mult;
    if (!isfinite(sm) || sm == 0.0f) return;
    const TriPiLoraMatrix *lm = &rt->layers[layer].slot[slot_idx];
    if (lm->rank <= 0 || !lm->a || !lm->b || lm->in_dim != K || lm->out_dim != n0 + n1 + n2) return;
    const int r = lm->rank, N = lm->out_dim, fmt = lm->fmt;
    for (int t0 = 0; t0 < n; t0 += V2_LORA_CHUNK_M) {
        const int tc = (n - t0 < V2_LORA_CHUNK_M) ? (n - t0) : V2_LORA_CHUNK_M;
        v2_linear_batch(lm->a, fmt, r, K, tc, x + (size_t)t0 * K, rt->mid, r);
        v2_linear_batch(lm->b, fmt, N, r, tc, rt->mid, rt->out, N);
        for (int t = 0; t < tc; t++) {
            const float *lt = rt->out + (size_t)t * N;
            v2_lora_add_vec_scaled_f32(d0 + (size_t)(t0 + t) * s0, lt,           n0, sm);
            v2_lora_add_vec_scaled_f32(d1 + (size_t)(t0 + t) * s1, lt + n0,      n1, sm);
            v2_lora_add_vec_scaled_f32(d2 + (size_t)(t0 + t) * s2, lt + n0 + n1, n2, sm);
        }
    }
}

static inline void v2_lora_rt_apply_split2(
    const V2LoraRuntime *rt, int layer, int slot_idx,
    const float *x, int K, int n,
    float *d0, int n0, int s0, float *d1, int n1, int s1
) {
    if (!rt->active || layer < 0 || layer >= rt->nl || !rt->layers) return;
    const float sm = rt->scale_mult;
    if (!isfinite(sm) || sm == 0.0f) return;
    const TriPiLoraMatrix *lm = &rt->layers[layer].slot[slot_idx];
    if (lm->rank <= 0 || !lm->a || !lm->b || lm->in_dim != K || lm->out_dim != n0 + n1) return;
    const int r = lm->rank, N = lm->out_dim, fmt = lm->fmt;
    for (int t0 = 0; t0 < n; t0 += V2_LORA_CHUNK_M) {
        const int tc = (n - t0 < V2_LORA_CHUNK_M) ? (n - t0) : V2_LORA_CHUNK_M;
        v2_linear_batch(lm->a, fmt, r, K, tc, x + (size_t)t0 * K, rt->mid, r);
        v2_linear_batch(lm->b, fmt, N, r, tc, rt->mid, rt->out, N);
        for (int t = 0; t < tc; t++) {
            const float *lt = rt->out + (size_t)t * N;
            v2_lora_add_vec_scaled_f32(d0 + (size_t)(t0 + t) * s0, lt,      n0, sm);
            v2_lora_add_vec_scaled_f32(d1 + (size_t)(t0 + t) * s1, lt + n0, n1, sm);
        }
    }
}

static void v2_linear_multi_batch(
    int n_mat, const uint8_t *const *w, float *const *y, const int *N, const int *ys,
    int fmt, int K, int M, const float *x
) {
    if (n_mat <= 0) return;
    if (n_mat == 1 || (v2_pq48_block_rows() > 0 && M == 48 && fmt == TRIPI_GGML_PQ2_0)) {
        for (int i = 0; i < n_mat; i++) {
            v2_linear_batch(w[i], fmt, N[i], K, M, x, y[i], ys[i]);
        }
        return;
    }
    const int use_m16 = (fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || fmt == TRIPI_GGML_IQ4_NL ||
                         v2_fmt_uses_m16_q8k_smmla(fmt, K));
    const int tile = (fmt == TRIPI_FMT_Q4_G32) ? 4 : (use_m16 ? 16 : V2_MAX_M_TILE);
    for (int m0 = 0; m0 < M; m0 += tile) {
        int mc = (M - m0 < tile) ? (M - m0) : tile;
        v2_quant_act_for_fmt(x + (size_t)m0 * K, mc, K, fmt);
        V2LinMultiCtx c;
        c.n_mat = n_mat;
        c.fmt   = fmt;
        c.K     = K;
        c.M     = mc;
        for (int i = 0; i < n_mat; i++) {
            c.w[i]  = w[i];
            c.y[i]  = y[i] + (size_t)m0 * ys[i];
            c.N[i]  = N[i];
            c.ys[i] = ys[i];
            c.rs[i] = 0;
        }
        v2_parallel(v2_lin_multi_task, &c);
    }
}

// Fast vectorized NEON expf approximation (~2e-7 rel err, 10x faster than scalar libm expf!)
typedef struct {
    const float *gu;
    const float *gate;
    const float *up;
    float       *dst;
    int          n, FF, fused;
} V2SwiGluCtx;

static void v2_swiglu_task(int tid, int nt, void *p) {
    V2SwiGluCtx *c = (V2SwiGluCtx *)p;
    const int FF = c->FF;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int t = tid; t < c->n; t += nt) {
        const float *gt = c->fused ? (c->gu + (size_t)t * (2 * FF)) : (c->gate + (size_t)t * FF);
        const float *ut = c->fused ? (gt + FF)                       : (c->up   + (size_t)t * FF);
        float *dst = c->dst + (size_t)t * FF;
        for (int i = 0; i < FF; i += 4) {
            float32x4_t g = vld1q_f32(gt + i);
            float32x4_t u = vld1q_f32(ut + i);
            float32x4_t sig = vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
            vst1q_f32(dst + i, vmulq_f32(sig, u));
        }
    }
}

typedef struct {
    const uint8_t *wg, *wu;
    float         *yg, *yu;
    int            fmt, N, K, M, y_stride;
} V2LinSwiGluCtx;

static void v2_lin_swiglu_task(int tid, int nt, void *p) {
    V2LinSwiGluCtx *c = (V2LinSwiGluCtx *)p;
    int r0, r1;
    v2_split_range(tid, nt, c->N, 4, &r0, &r1);
    if (r0 >= r1) return;
    v2_matmul_rows_s(c->wg, c->fmt, c->N, c->K, c->M, c->yg, c->y_stride, r0, r1, 0);
    v2_matmul_rows_s(c->wu, c->fmt, c->N, c->K, c->M, c->yu, c->y_stride, r0, r1, 0);
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int t = 0; t < c->M; t++) {
        float *gt = c->yg + (size_t)t * c->y_stride;
        const float *ut = c->yu + (size_t)t * c->y_stride;
        int i = r0;
        for (; i + 4 <= r1; i += 4) {
            float32x4_t g = vld1q_f32(gt + i);
            float32x4_t u = vld1q_f32(ut + i);
            float32x4_t sig = vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
            vst1q_f32(gt + i, vmulq_f32(sig, u));
        }
        for (; i < r1; i++) {
            float g = gt[i];
            gt[i] = (g / (1.0f + expf(-g))) * ut[i];
        }
    }
}

static inline int v2_pq48_fuse_sw_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_PQ48_FUSE_SW");
        v = (e && e[0] == '0') ? 0 : 1;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

typedef struct {
    const float *gate;
    const float *up;
    const float *signs;
    int          K;
    int          do_hdmd;
} V2PQ48SwHdmdPackCtx;

static void v2_pq48_swiglu_hdmd_pack_task(int tid, int nt, void *p) {
    const V2PQ48SwHdmdPackCtx *c = (const V2PQ48SwHdmdPackCtx *)p;
    const int K = c->K;
    const int nb = K / 256;
    const int nh = K / 1024;
    const int jobs = 24 * nh;
    const int lo = (jobs * tid) / nt;
    const int hi = (jobs * (tid + 1)) / nt;
    const float32x4_t one = vdupq_n_f32(1.0f);
    float b0[1024] __attribute__((aligned(64)));
    float b1[1024] __attribute__((aligned(64)));
    TriPiQ8KBlock q0 __attribute__((aligned(64)));
    TriPiQ8KBlock q1 __attribute__((aligned(64)));
    for (int j = lo; j < hi; j++) {
        const int pair = j / nh;
        const int hb   = j % nh;
        const int tile = pair / 8;
        const int mp   = pair % 8;
        const int col0 = hb * 1024;
        const float *g0 = c->gate + (size_t)(2 * pair) * K + col0;
        const float *u0 = c->up   + (size_t)(2 * pair) * K + col0;
        const float *g1 = g0 + K;
        const float *u1 = u0 + K;
        if (c->signs) {
            const float *sg = c->signs + col0;
            for (int i = 0; i < 1024; i += 4) {
                float32x4_t vs = vld1q_f32(sg + i);
                float32x4_t vg0 = vld1q_f32(g0 + i), vu0 = vld1q_f32(u0 + i);
                float32x4_t s0 = vdivq_f32(vg0, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg0))));
                vst1q_f32(b0 + i, vmulq_f32(vmulq_f32(s0, vu0), vs));
                float32x4_t vg1 = vld1q_f32(g1 + i), vu1 = vld1q_f32(u1 + i);
                float32x4_t s1 = vdivq_f32(vg1, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg1))));
                vst1q_f32(b1 + i, vmulq_f32(vmulq_f32(s1, vu1), vs));
            }
        } else {
            for (int i = 0; i < 1024; i += 4) {
                float32x4_t vg0 = vld1q_f32(g0 + i), vu0 = vld1q_f32(u0 + i);
                float32x4_t s0 = vdivq_f32(vg0, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg0))));
                vst1q_f32(b0 + i, vmulq_f32(s0, vu0));
                float32x4_t vg1 = vld1q_f32(g1 + i), vu1 = vld1q_f32(u1 + i);
                float32x4_t s1 = vdivq_f32(vg1, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg1))));
                vst1q_f32(b1 + i, vmulq_f32(s1, vu1));
            }
        }
        if (c->do_hdmd) {
            tripi_fwht_f32_inplace(b0, 1024, 1024);
            tripi_fwht_f32_inplace(b1, 1024, 1024);
        }
        for (int sb = 0; sb < 4; sb++) {
            const int b = hb * 4 + sb;
            tripi_quant_row_q8_k(b0 + sb * 256, 256, &q0);
            tripi_quant_row_q8_k(b1 + sb * 256, 256, &q1);
            const size_t base = (size_t)(tile * nb + b) * 8;
            tripi_pack_q8k_tern_usmmla_pair(
                &q0, &q1, 1, mp, 1, 8,
                A_BUF.xq_i8mm + base * 512,
                A_BUF.xs_vec + base * 4,
                A_BUF.xsum_i32 + base * 8
            );
        }
    }
}

uint32_t tripi_v2_abi_version(void) {
    return TRIPI_V2_ABI_VERSION;
}

void tripi_v2_bf16_linear(const uint16_t *w_bf16, int N, int K, int M, const float *x, float *y) {
    if (!w_bf16 || !x || !y || N <= 0 || K <= 0 || M <= 0) return;
    v2_linear_batch((const uint8_t *)w_bf16, TRIPI_GGML_BF16, N, K, M, x, y, N);
}

typedef struct {
    const uint8_t *w;
    int            fmt, N, K, r0, r1;
    float          best_v[V2_MAX_THREADS];
    float          best_v2[V2_MAX_THREADS];
    int32_t        best_i[V2_MAX_THREADS];
    float         *logits_opt;
} V2HeadCtx;

static inline int v2_fmt_is_packed4(int fmt) {
    return (fmt == TRIPI_FMT_Q4_G32 || fmt == TRIPI_FMT_Q8_I8MM4 ||
            fmt == TRIPI_FMT_Q3K_FAST || fmt == TRIPI_FMT_IQ1M_FAST);
}

static inline size_t v2_packed4_quad_bytes(int fmt, int K) {
    if (fmt == TRIPI_FMT_Q4_G32)    return (size_t)(K / 64) * 160u;
    if (fmt == TRIPI_FMT_Q8_I8MM4)  return (size_t)(K / 64) * 272u;
    if (fmt == TRIPI_FMT_Q3K_FAST)  return (size_t)(K / 256) * 464u;
    if (fmt == TRIPI_FMT_IQ1M_FAST) return (size_t)(K / 256) * 304u;
    return 0;
}

static void v2_head_argmax_task(int tid, int nt, void *p) {
    V2HeadCtx *c = (V2HeadCtx *)p;
    const int is_p4 = v2_fmt_is_packed4(c->fmt);
    int g0 = c->r0, g1 = c->r1;
    if (is_p4) {
        g0 = c->r0 & ~3;
        g1 = (c->r1 + 3) & ~3;
        int n_cap = c->N & ~3;
        if (g1 > n_cap) g1 = n_cap;
    }
    const int span = (g1 > g0) ? (g1 - g0) : 0;
    int lo_rel, hi_rel;
    v2_split_range(tid, nt, span, 4, &lo_rel, &hi_rel);
    const int lo = g0 + lo_rel, hi = g0 + hi_rel;
    (void)nt;
    float bv = -1e30f, bv2 = -1e30f;
    int32_t bi = c->r0;
    if (lo < hi) {
        if (c->logits_opt && !is_p4) {
            v2_matvec_rows(c->w, c->fmt, c->N, c->K, c->logits_opt, lo, hi);
            for (int r = lo; r < hi; r += 256) {
                int r2 = (r + 256 < hi) ? (r + 256) : hi;
                const float *p_row = c->logits_opt + r;
                int len = r2 - r;
                if (len >= 16) {
                    float32x4_t m0 = vld1q_f32(p_row),      m1 = vld1q_f32(p_row + 4),
                                m2 = vld1q_f32(p_row + 8),  m3 = vld1q_f32(p_row + 12);
                    int i = 16;
                    for (; i + 16 <= len; i += 16) {
                        m0 = vmaxq_f32(m0, vld1q_f32(p_row + i));
                        m1 = vmaxq_f32(m1, vld1q_f32(p_row + i + 4));
                        m2 = vmaxq_f32(m2, vld1q_f32(p_row + i + 8));
                        m3 = vmaxq_f32(m3, vld1q_f32(p_row + i + 12));
                    }
                    float cmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                    for (; i < len; i++) if (p_row[i] > cmax) cmax = p_row[i];
                    if (cmax <= bv2) continue;
                }
                for (int j = 0; j < len; j++) {
                    float v = p_row[j];
                    if (v > bv) { bv2 = bv; bv = v; bi = r + j; }
                    else if (v > bv2) { bv2 = v; }
                }
            }
        } else {
            float chunk[256] __attribute__((aligned(64)));
            const size_t q_bytes = is_p4 ? v2_packed4_quad_bytes(c->fmt, c->K) : 0;
            const size_t rb      = is_p4 ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
            for (int r = lo; r < hi; r += 256) {
                int r2 = (r + 256 < hi) ? (r + 256) : hi;
                int len = r2 - r;
                if (is_p4) {
                    v2_matvec_rows(c->w + (size_t)(r / 4) * q_bytes, c->fmt, len, c->K, chunk, 0, len);
                } else {
                    v2_matvec_rows(c->w + (size_t)r * rb, c->fmt, len, c->K, chunk, 0, len);
                }
                int j0 = (r < c->r0) ? (c->r0 - r) : 0;
                int j1 = (r2 > c->r1) ? (c->r1 - r) : len;
                if (j0 >= j1) continue;
                if (c->logits_opt) {
                    memcpy(c->logits_opt + r + j0, chunk + j0, (size_t)(j1 - j0) * sizeof(float));
                }
                int vlen = j1 - j0;
                const float *vp = chunk + j0;
                if (vlen >= 16) {
                    float32x4_t m0 = vld1q_f32(vp),      m1 = vld1q_f32(vp + 4),
                                m2 = vld1q_f32(vp + 8),  m3 = vld1q_f32(vp + 12);
                    int i = 16;
                    for (; i + 16 <= vlen; i += 16) {
                        m0 = vmaxq_f32(m0, vld1q_f32(vp + i));
                        m1 = vmaxq_f32(m1, vld1q_f32(vp + i + 4));
                        m2 = vmaxq_f32(m2, vld1q_f32(vp + i + 8));
                        m3 = vmaxq_f32(m3, vld1q_f32(vp + i + 12));
                    }
                    float cmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                    for (; i < vlen; i++) if (vp[i] > cmax) cmax = vp[i];
                    if (cmax <= bv2) continue;
                }
                for (int j = j0; j < j1; j++) {
                    float v = chunk[j];
                    if (v > bv) { bv2 = bv; bv = v; bi = r + j; }
                    else if (v > bv2) { bv2 = v; }
                }
            }
        }
    }
    c->best_v[tid]  = bv;
    c->best_v2[tid] = bv2;
    c->best_i[tid]  = bi;
}

static int32_t v2_run_head_slice_ex(const uint8_t *w, int fmt, int vocab, int K, const float *h_normed,
                                    int r0, int r1, float *out_val, float *out_margin, float *out_logits_opt) {
    if (r0 < 0) r0 = 0;
    if (r1 <= 0 || r1 > vocab) r1 = vocab;
    v2_quant_act_for_fmt(h_normed, 1, K, fmt);
    V2HeadCtx c;
    c.w = w; c.fmt = fmt; c.N = vocab; c.K = K; c.r0 = r0; c.r1 = r1; c.logits_opt = out_logits_opt;
    const int n_thr = v2_parallel_nt(v2_head_argmax_task, &c);
    float bv = -1e30f, bv2 = -1e30f;
    int32_t bi = r0;
    for (int t = 0; t < n_thr; t++) {
        float v1 = c.best_v[t], v2 = c.best_v2[t];
        if (v1 > bv) {
            bv2 = (bv > v2) ? bv : v2;
            bv = v1; bi = c.best_i[t];
        } else if (v1 > bv2) {
            bv2 = v1;
        }
    }
    if (out_val) *out_val = bv;
    if (out_margin) *out_margin = (bv2 > -1e29f) ? (bv - bv2) : 20.0f;
    return bi;
}

static int32_t v2_run_head_slice(const uint8_t *w, int fmt, int vocab, int K, const float *h_normed,
                                 int r0, int r1, float *out_val, float *out_logits_opt) {
    return v2_run_head_slice_ex(w, fmt, vocab, K, h_normed, r0, r1, out_val, NULL, out_logits_opt);
}

typedef struct {
    const uint8_t *w;
    int            fmt, vocab, r_start, r_count, K, M_tok;
    float          best_v[V2_MAX_THREADS][16];
    int32_t        best_i[V2_MAX_THREADS][16];
} V2HeadBatchCtx;

static void v2_head_batch_argmax_task(int tid, int nt, void *p) {
    V2HeadBatchCtx *c = (V2HeadBatchCtx *)p;
    const int is_packed = v2_fmt_is_packed4(c->fmt);
    const int r_end = c->r_start + c->r_count;
    int g0 = c->r_start, g1 = r_end;
    if (is_packed) {
        g0 = c->r_start & ~3;
        g1 = (r_end + 3) & ~3;
        int n_cap = c->vocab & ~3;
        if (g1 > n_cap) g1 = n_cap;
    }
    const int span = (g1 > g0) ? (g1 - g0) : 0;
    int lo_rel, hi_rel;
    v2_split_range(tid, nt, span, 4, &lo_rel, &hi_rel);
    if (tid == nt - 1) hi_rel = span;
    const int lo = g0 + lo_rel, hi = g0 + hi_rel;
    const int M_tok = c->M_tok;
    float bv[16];
    int32_t bi[16];
    for (int m = 0; m < M_tok; m++) { bv[m] = -1e30f; bi[m] = c->r_start; }
    if (lo < hi) {
        float chunk[16 * 64];
        const size_t q_bytes = is_packed ? v2_packed4_quad_bytes(c->fmt, c->K) : 0;
        const size_t rb = is_packed ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
        for (int r = lo; r < hi; r += 64) {
            int r2 = (r + 64 < hi) ? (r + 64) : hi;
            int nr = r2 - r;
            const uint8_t *wp = is_packed ? (c->w + (size_t)(r / 4) * q_bytes) : (c->w + (size_t)r * rb);
            v2_matmul_rows(wp, c->fmt, nr, c->K, M_tok, chunk, nr, 0, nr);
            int i0 = (r < c->r_start) ? (c->r_start - r) : 0;
            int i1 = (r2 > r_end) ? (r_end - r) : nr;
            for (int m = 0; m < M_tok; m++) {
                const float *cm = chunk + (size_t)m * nr;
                for (int i = i0; i < i1; i++) {
                    if (cm[i] > bv[m]) { bv[m] = cm[i]; bi[m] = r + i; }
                }
            }
        }
    }
    for (int m = 0; m < M_tok; m++) {
        c->best_v[tid][m] = bv[m];
        c->best_i[tid][m] = bi[m];
    }
}

static void v2_run_head_batch_argmax_slice(const uint8_t *w, int fmt, int vocab, int K,
                                           const float *h_all, int M_tok,
                                           int r0, int r1, float *out_vals, int32_t *out_ids) {
    if (r0 < 0) r0 = 0;
    if (r1 > vocab) r1 = vocab;
    if (r0 >= r1) {
        for (int m = 0; m < M_tok; m++) {
            if (out_vals) out_vals[m] = -1e30f;
            if (out_ids)  out_ids[m] = -1;
        }
        return;
    }
    const int tile_max = (fmt == TRIPI_FMT_Q4_G32) ? 4 :
                         ((fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || v2_fmt_uses_m16_q8k_smmla(fmt, K)) ? 16 : 8);
    int done = 0;
    while (done < M_tok) {
        int mc = (M_tok - done < tile_max) ? (M_tok - done) : tile_max;
        if (mc == 1) {
            float bv = -1e30f;
            int32_t bi = v2_run_head_slice(w, fmt, vocab, K, h_all + (size_t)done * K, r0, r1, &bv, NULL);
            if (out_vals) out_vals[done] = bv;
            if (out_ids)  out_ids[done]  = bi;
        } else {
            v2_quant_act_for_fmt(h_all + (size_t)done * K, mc, K, fmt);
            V2HeadBatchCtx c;
            c.w = w; c.fmt = fmt; c.vocab = vocab; c.r_start = r0; c.r_count = r1 - r0; c.K = K; c.M_tok = mc;
            const int n_thr = v2_parallel_nt(v2_head_batch_argmax_task, &c);
            for (int m = 0; m < mc; m++) {
                float bv = -1e30f;
                int32_t bi = r0;
                for (int t = 0; t < n_thr; t++) {
                    if (c.best_v[t][m] > bv) { bv = c.best_v[t][m]; bi = c.best_i[t][m]; }
                }
                if (out_vals) out_vals[done + m] = bv;
                if (out_ids)  out_ids[done + m]  = bi;
            }
        }
        done += mc;
    }
}

typedef struct {
    const uint8_t *w;
    int            fmt, vocab, K, M_tok;
    __fp16        *out_f16;
} V2HeadBatchLogitsCtx;

static void v2_head_batch_logits_f16_task(int tid, int nt, void *p) {
    V2HeadBatchLogitsCtx *c = (V2HeadBatchLogitsCtx *)p;
    int lo, hi;
    v2_split_range(tid, nt, c->vocab, 4, &lo, &hi);
    if (tid == nt - 1) hi = c->vocab;
    if (lo >= hi) return;
    const int M_tok = c->M_tok, V = c->vocab;
    const int is_packed = v2_fmt_is_packed4(c->fmt);
    const size_t q_bytes = is_packed ? v2_packed4_quad_bytes(c->fmt, c->K) : 0;
    const size_t rb = is_packed ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
    float chunk[16 * 64];
    for (int r = lo; r < hi; r += 64) {
        int r2 = (r + 64 < hi) ? (r + 64) : hi;
        int nr = r2 - r;
        const uint8_t *wp = is_packed ? (c->w + (size_t)(r / 4) * q_bytes) : (c->w + (size_t)r * rb);
        v2_matmul_rows(wp, c->fmt, nr, c->K, M_tok, chunk, nr, 0, nr);
        for (int m = 0; m < M_tok; m++) {
            v2_f32_to_f16_vec(chunk + (size_t)m * nr, c->out_f16 + (size_t)m * V + r, nr);
        }
    }
}

static void v2_run_head_batch_logits_f16(const uint8_t *w, int fmt, int vocab, int K,
                                         const float *h_all, int M_tok, uint16_t *out_logits_f16) {
    const int tile_max = (fmt == TRIPI_FMT_Q4_G32) ? 4 :
                         ((fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || v2_fmt_uses_m16_q8k_smmla(fmt, K)) ? 16 : 8);
    int done = 0;
    while (done < M_tok) {
        int mc = (M_tok - done < tile_max) ? (M_tok - done) : tile_max;
        v2_quant_act_for_fmt(h_all + (size_t)done * K, mc, K, fmt);
        V2HeadBatchLogitsCtx c = { w, fmt, vocab, K, mc, (__fp16 *)(out_logits_f16 + (size_t)done * vocab) };
        v2_parallel(v2_head_batch_logits_f16_task, &c);
        done += mc;
    }
}

static void v2_run_head_batch_argmax(const uint8_t *w, int fmt, int vocab, int K,
                                     const float *h_all, int M_tok, int32_t *out_argmax) {
    v2_run_head_batch_argmax_slice(w, fmt, vocab, K, h_all, M_tok, 0, vocab, NULL, out_argmax);
}

#define V2_TOPK_MAX 32

typedef struct {
    const uint8_t *w;
    int            fmt, vocab, K, M_tok, topk, mask_id;
    float          top_v[V2_MAX_THREADS][16][V2_TOPK_MAX];
    int32_t        top_i[V2_MAX_THREADS][16][V2_TOPK_MAX];
    double         lse_max[V2_MAX_THREADS][16];
    double         lse_sum[V2_MAX_THREADS][16];
} V2HeadBatchTopkCtx;

static inline void v2_topk_insert_desc(float *tv, int32_t *ti, int topk, float val, int32_t id) {
    if (val < tv[topk - 1]) return;
    if (val == tv[topk - 1] && ti[topk - 1] >= 0 && id >= ti[topk - 1]) return;
    int p = topk - 1;
    while (p > 0) {
        if (val > tv[p - 1] || (val == tv[p - 1] && (ti[p - 1] < 0 || id < ti[p - 1]))) {
            tv[p] = tv[p - 1];
            ti[p] = ti[p - 1];
            p--;
        } else {
            break;
        }
    }
    tv[p] = val;
    ti[p] = id;
}

static void v2_head_batch_topk_task(int tid, int nt, void *p) {
    V2HeadBatchTopkCtx *c = (V2HeadBatchTopkCtx *)p;
    int lo, hi;
    v2_split_range(tid, nt, c->vocab, 4, &lo, &hi);
    if (tid == nt - 1) hi = c->vocab;
    const int M_tok = c->M_tok, topk = c->topk, mask_id = c->mask_id;
    float tv[16][V2_TOPK_MAX];
    int32_t ti[16][V2_TOPK_MAX];
    double lmax[16], lsum[16];
    for (int m = 0; m < M_tok; m++) {
        lmax[m] = -1e30;
        lsum[m] = 0.0;
        for (int k = 0; k < topk; k++) { tv[m][k] = -1e30f; ti[m][k] = -1; }
    }
    if (lo < hi) {
        float chunk[16 * 64] __attribute__((aligned(64)));
        const int is_packed = (c->fmt == TRIPI_FMT_Q4_G32 || c->fmt == TRIPI_FMT_Q8_I8MM4);
        const size_t q_bytes = (c->fmt == TRIPI_FMT_Q4_G32) ? (size_t)(c->K / 64) * 160 : (size_t)(c->K / 64) * 272;
        const size_t rb = is_packed ? 0 : tripi_ggml_row_bytes(c->fmt, c->K);
        const float32x4_t vzero = vdupq_n_f32(0.0f);
        const float32x4_t vneg_lim = vdupq_n_f32(-1e29f);
        for (int r = lo; r < hi; r += 64) {
            int r2 = (r + 64 < hi) ? (r + 64) : hi;
            int nr = r2 - r;
            const uint8_t *wp = is_packed ? (c->w + (size_t)(r / 4) * q_bytes) : (c->w + (size_t)r * rb);
            v2_matmul_rows(wp, c->fmt, nr, c->K, M_tok, chunk, nr, 0, nr);
            for (int m = 0; m < M_tok; m++) {
                float *cm = chunk + (size_t)m * nr;
                if (mask_id >= r && mask_id < r2) cm[mask_id - r] = -1e30f;
                float cmax = -1e30f;
                int i = 0;
                if (nr >= 16) {
                    float32x4_t m0 = vdupq_n_f32(-1e30f), m1 = m0, m2 = m0, m3 = m0;
                    for (; i + 16 <= nr; i += 16) {
                        m0 = vmaxq_f32(m0, vld1q_f32(cm + i));
                        m1 = vmaxq_f32(m1, vld1q_f32(cm + i + 4));
                        m2 = vmaxq_f32(m2, vld1q_f32(cm + i + 8));
                        m3 = vmaxq_f32(m3, vld1q_f32(cm + i + 12));
                    }
                    cmax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                }
                for (; i < nr; i++) if (cm[i] > cmax) cmax = cm[i];
                if (cmax > -1e29f) {
                    if ((double)cmax > lmax[m]) {
                        if (lsum[m] > 0.0) lsum[m] *= exp(lmax[m] - (double)cmax);
                        lmax[m] = (double)cmax;
                    }
                    float32x4_t vmx = vdupq_n_f32((float)lmax[m]);
                    float32x4_t vsum = vzero;
                    int j = 0;
                    for (; j + 4 <= nr; j += 4) {
                        float32x4_t vv = vld1q_f32(cm + j);
                        uint32x4_t vm = vcgtq_f32(vv, vneg_lim);
                        vsum = vaddq_f32(vsum, vbslq_f32(vm, v2_fast_exp_f32x4(vsubq_f32(vv, vmx)), vzero));
                    }
                    double csum = (double)vaddvq_f32(vsum);
                    for (; j < nr; j++) {
                        if (cm[j] > -1e29f) csum += exp((double)cm[j] - lmax[m]);
                    }
                    lsum[m] += csum;
                    if (cmax >= tv[m][topk - 1]) {
                        for (int j2 = 0; j2 < nr; j2++) {
                            if (cm[j2] > -1e29f && cm[j2] >= tv[m][topk - 1]) {
                                v2_topk_insert_desc(tv[m], ti[m], topk, cm[j2], r + j2);
                            }
                        }
                    }
                }
            }
        }
    }
    for (int m = 0; m < M_tok; m++) {
        c->lse_max[tid][m] = lmax[m];
        c->lse_sum[tid][m] = lsum[m];
        for (int k = 0; k < topk; k++) {
            c->top_v[tid][m][k] = tv[m][k];
            c->top_i[tid][m][k] = ti[m][k];
        }
    }
}

static void v2_run_head_batch_topk(
    const uint8_t *w, int fmt, int vocab, int K,
    const float *h_all, int M_tok, int topk, int mask_id,
    int32_t *out_ids, float *out_logp, float *out_lse_opt
) {
    if (M_tok <= 0 || topk <= 0) return;
    if (topk > V2_TOPK_MAX) topk = V2_TOPK_MAX;
    if (topk > vocab) topk = vocab;
    const int tile_max = (fmt == TRIPI_FMT_Q4_G32) ? 4 :
                         ((fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || v2_fmt_uses_m16_q8k_smmla(fmt, K)) ? 16 : 8);
    int done = 0;
    while (done < M_tok) {
        int mc = (M_tok - done < tile_max) ? (M_tok - done) : tile_max;
        v2_quant_act_for_fmt(h_all + (size_t)done * K, mc, K, fmt);
        V2HeadBatchTopkCtx c;
        c.w = w; c.fmt = fmt; c.vocab = vocab; c.K = K; c.M_tok = mc; c.topk = topk; c.mask_id = mask_id;
        const int n_thr = v2_parallel_nt(v2_head_batch_topk_task, &c);
        for (int m = 0; m < mc; m++) {
            double gmax = -1e30;
            for (int t = 0; t < n_thr; t++) {
                if (c.lse_sum[t][m] > 0.0 && c.lse_max[t][m] > gmax) gmax = c.lse_max[t][m];
            }
            double gsum = 0.0;
            for (int t = 0; t < n_thr; t++) {
                if (c.lse_sum[t][m] > 0.0) gsum += c.lse_sum[t][m] * exp(c.lse_max[t][m] - gmax);
            }
            double lse = (gsum > 0.0) ? (gmax + log(gsum)) : 0.0;
            if (out_lse_opt) out_lse_opt[done + m] = (float)lse;
            float gv[V2_TOPK_MAX];
            int32_t gi[V2_TOPK_MAX];
            for (int k = 0; k < topk; k++) { gv[k] = -1e30f; gi[k] = -1; }
            for (int t = 0; t < n_thr; t++) {
                for (int k = 0; k < topk; k++) {
                    if (c.top_i[t][m][k] >= 0) {
                        v2_topk_insert_desc(gv, gi, topk, c.top_v[t][m][k], c.top_i[t][m][k]);
                    }
                }
            }
            int32_t *oi = out_ids  + (size_t)(done + m) * topk;
            float   *op = out_logp + (size_t)(done + m) * topk;
            for (int k = 0; k < topk; k++) {
                oi[k] = gi[k];
                op[k] = (gi[k] >= 0) ? (float)((double)gv[k] - lse) : -1e30f;
            }
        }
        done += mc;
    }
}

// ============================================================================
// Vectorized 8-Core NEON Batched Stochastic Speculative Verify (oMLX PR #6203 C/NEON Analog)
// ============================================================================
#define V2_STOCH_MAX_SUP 256

typedef struct {
    int     n_sup;
    int     exact;
    float   row_max;
    float   inv_sum_exp;
    float   z_cut;       // exact nucleus logit cutoff when !exact && top_p < 1.0
    float   nuc_inv;     // 1.0 / sum_{z >= z_cut} p(z) when !exact
    int32_t ids[V2_STOCH_MAX_SUP];
    float   probs[V2_STOCH_MAX_SUP];
} V2StochRowSup;

typedef struct {
    int            is_f16;
    const void    *logits;
    int            V, K_stride, total_rows;
    const int32_t *row_req;
    const int32_t *row_pos;
    const float   *temps;
    const int32_t *top_ks;
    const float   *top_ps;
    V2StochRowSup *sups;
    _Atomic int    next_row;
} V2StochPrepCtx;

static inline int v2_cand_worse(float va, int32_t ia, float vb, int32_t ib) {
    int na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia > ib;
    return (va < vb) || (va == vb && ia > ib);
}

static inline void v2_minheap_down(float *vals, int32_t *ids, int k, int idx) {
    while (1) {
        int l = 2 * idx + 1, r = l + 1, sm = idx;
        if (l < k && v2_cand_worse(vals[l], ids[l], vals[sm], ids[sm])) sm = l;
        if (r < k && v2_cand_worse(vals[r], ids[r], vals[sm], ids[sm])) sm = r;
        if (sm == idx) break;
        float tv = vals[idx]; vals[idx] = vals[sm]; vals[sm] = tv;
        int32_t ti = ids[idx]; ids[idx] = ids[sm]; ids[sm] = ti;
        idx = sm;
    }
}

static inline float v2_xorshift_f32(uint64_t *st) {
    uint64_t x = *st;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

static inline float v2_row_logit(int is_f16, const void *logits, int row_idx, int V, int tok) {
    if (is_f16) return (float)(((const __fp16 *)logits)[(size_t)row_idx * V + tok]);
    return ((const float *)logits)[(size_t)row_idx * V + tok];
}

// Exact full-vocab nucleus cutoff when top-256 mass < top_p (guarantees zero silent truncation!)
static void v2_find_exact_nucleus_cut(
    int is_f16, const void *logits, int row_idx, int V,
    float rmax, float inv_t, float inv_sum_exp, float top_p,
    float hi_init, float *out_zcut, float *out_nuc_inv
) {
    if (top_p <= 0.0f || top_p >= 1.0f) {
        *out_zcut = -1e30f;
        *out_nuc_inv = 1.0f;
        return;
    }
    float lo = rmax - 40.0f / inv_t;
    float hi = hi_init; // 256th largest logit (mass >= hi is already < top_p!)
    float best_cut = lo, best_mass = 1.0f;
    for (int it = 0; it < 20; it++) {
        float mid = 0.5f * (lo + hi);
        double mass = 0.0;
        if (is_f16) {
            const __fp16 *row = ((const __fp16 *)logits) + (size_t)row_idx * V;
            const __fp16 m16 = (__fp16)mid;
            for (int i = 0; i < V; i++) {
                if (row[i] >= m16) mass += (double)expf(((float)row[i] - rmax) * inv_t) * (double)inv_sum_exp;
            }
        } else {
            const float *row = ((const float *)logits) + (size_t)row_idx * V;
            for (int i = 0; i < V; i++) {
                if (row[i] >= mid) mass += (double)expf((row[i] - rmax) * inv_t) * (double)inv_sum_exp;
            }
        }
        if (mass >= (double)top_p) {
            best_cut = mid;
            best_mass = (float)mass;
            lo = mid;
        } else {
            hi = mid;
        }
    }
    *out_zcut = best_cut;
    *out_nuc_inv = (best_mass > 1e-12f) ? (1.0f / best_mass) : 1.0f;
}

static void v2_stoch_prep_task(int tid, int nt, void *p) {
    V2StochPrepCtx *c = (V2StochPrepCtx *)p;
    const int V = c->V;
    (void)tid; (void)nt;
    float   h_vals[V2_STOCH_MAX_SUP];
    int32_t h_ids[V2_STOCH_MAX_SUP];

    while (1) {
        int r = atomic_fetch_add_explicit(&c->next_row, 1, memory_order_relaxed);
        if (r >= c->total_rows) break;
        const int b = c->row_req[r];
        const int k_pos = c->row_pos[r];
        const int row_idx = b * c->K_stride + k_pos;
        const float temp = (c->temps[b] > 1e-5f) ? c->temps[b] : 1e-5f;
        const float inv_t = 1.0f / temp;
        const int tk_in = c->top_ks[b];
        const float top_p = c->top_ps[b];
        const int is_topk = (tk_in > 0 && tk_in <= V2_STOCH_MAX_SUP);
        const int K = is_topk ? tk_in : V2_STOCH_MAX_SUP;
        const int k_eff = (K < V) ? K : V;

        // 1. Single-pass 16-wide NEON threshold-filtered Top-K extraction (99.97% skip rate!)
        if (c->is_f16) {
            const __fp16 *row = ((const __fp16 *)c->logits) + (size_t)row_idx * V;
            for (int i = 0; i < k_eff; i++) { h_vals[i] = (float)row[i]; h_ids[i] = i; }
            for (int i = k_eff / 2 - 1; i >= 0; i--) v2_minheap_down(h_vals, h_ids, k_eff, i);
            float thresh = h_vals[0];
            __fp16 thresh16 = (__fp16)thresh;
            int i = k_eff;
            for (; i + 16 <= V; i += 16) {
                float16x8_t v0 = vld1q_f16(row + i);
                float16x8_t v1 = vld1q_f16(row + i + 8);
                __fp16 bmax = vmaxvq_f16(vmaxq_f16(v0, v1));
                if (bmax <= thresh16) continue;
                for (int j = 0; j < 16; j++) {
                    float val = (float)row[i + j];
                    if (v2_cand_worse(h_vals[0], h_ids[0], val, i + j)) {
                        h_vals[0] = val; h_ids[0] = i + j;
                        v2_minheap_down(h_vals, h_ids, k_eff, 0);
                        thresh = h_vals[0]; thresh16 = (__fp16)thresh;
                    }
                }
            }
            for (; i < V; i++) {
                float val = (float)row[i];
                if (v2_cand_worse(h_vals[0], h_ids[0], val, i)) {
                    h_vals[0] = val; h_ids[0] = i;
                    v2_minheap_down(h_vals, h_ids, k_eff, 0);
                    thresh = h_vals[0];
                }
            }
        } else {
            const float *row = ((const float *)c->logits) + (size_t)row_idx * V;
            for (int i = 0; i < k_eff; i++) { h_vals[i] = row[i]; h_ids[i] = i; }
            for (int i = k_eff / 2 - 1; i >= 0; i--) v2_minheap_down(h_vals, h_ids, k_eff, i);
            float thresh = h_vals[0];
            int i = k_eff;
            for (; i + 16 <= V; i += 16) {
                float32x4_t m0 = vmaxq_f32(vld1q_f32(row + i),      vld1q_f32(row + i + 4));
                float32x4_t m1 = vmaxq_f32(vld1q_f32(row + i + 8),  vld1q_f32(row + i + 12));
                if (vmaxvq_f32(vmaxq_f32(m0, m1)) <= thresh) continue;
                for (int j = 0; j < 16; j++) {
                    float val = row[i + j];
                    if (v2_cand_worse(h_vals[0], h_ids[0], val, i + j)) {
                        h_vals[0] = val; h_ids[0] = i + j;
                        v2_minheap_down(h_vals, h_ids, k_eff, 0);
                        thresh = h_vals[0];
                    }
                }
            }
            for (; i < V; i++) {
                float val = row[i];
                if (v2_cand_worse(h_vals[0], h_ids[0], val, i)) {
                    h_vals[0] = val; h_ids[0] = i;
                    v2_minheap_down(h_vals, h_ids, k_eff, 0);
                    thresh = h_vals[0];
                }
            }
        }

        // 2. Sort top k_eff descending via heap extraction (O(k log k)!)
        for (int end = k_eff - 1; end > 0; end--) {
            float tv = h_vals[0]; h_vals[0] = h_vals[end]; h_vals[end] = tv;
            int32_t ti = h_ids[0]; h_ids[0] = h_ids[end]; h_ids[end] = ti;
            v2_minheap_down(h_vals, h_ids, end, 0);
        }

        V2StochRowSup *sup = &c->sups[r];
        const float rmax = h_vals[0];
        sup->row_max = rmax;
        sup->z_cut = -1e30f;
        sup->nuc_inv = 1.0f;

        if (!isfinite(rmax)) {
            sup->ids[0] = h_ids[0];
            sup->probs[0] = 1.0f;
            sup->n_sup = 1;
            sup->exact = 1;
            sup->inv_sum_exp = 1.0f;
            continue;
        }

        if (is_topk) {
            // Exact top-k (+ optional top-p) softmax directly on K <= 256 logits (zero vocab-wide exp!)
            float sum = 0.0f;
            for (int i = 0; i < k_eff; i++) {
                float e = isnan(h_vals[i]) ? 0.0f : expf((h_vals[i] - rmax) * inv_t);
                if (!isfinite(e)) e = 0.0f;
                sup->ids[i] = h_ids[i];
                sup->probs[i] = e;
                sum += e;
            }
            if (!(sum > 0.0f) || !isfinite(sum)) {
                sup->ids[0] = h_ids[0];
                sup->probs[0] = 1.0f;
                sup->n_sup = 1;
                sup->exact = 1;
                sup->inv_sum_exp = 1.0f;
                continue;
            }
            float inv = 1.0f / sum;
            for (int i = 0; i < k_eff; i++) sup->probs[i] *= inv;

            int keep = k_eff;
            if (top_p > 0.0f && top_p < 1.0f) {
                float cum = 0.0f;
                keep = 0;
                for (int i = 0; i < k_eff; i++) {
                    cum += sup->probs[i];
                    keep = i + 1;
                    if (cum >= top_p) break;
                }
                float rinv = 1.0f / (cum > 0.0f ? cum : 1.0f);
                for (int i = 0; i < keep; i++) sup->probs[i] *= rinv;
            }
            sup->n_sup = keep;
            sup->exact = 1;
            sup->inv_sum_exp = inv;
        } else {
            // Wide top-p only: vectorized 16-wide NEON vocab sum_exp + exact nucleus check on top-256!
            float32x4_t vrm = vdupq_n_f32(rmax);
            float32x4_t vit = vdupq_n_f32(inv_t);
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            int i = 0;
            float tot = 0.0f;
            if (c->is_f16) {
                const __fp16 *row = ((const __fp16 *)c->logits) + (size_t)row_idx * V;
                for (; i + 16 <= V; i += 16) {
                    float16x8_t h0 = vld1q_f16(row + i);
                    float16x8_t h1 = vld1q_f16(row + i + 8);
                    acc0 = vaddq_f32(acc0, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_low_f16(h0)),  vrm), vit)));
                    acc1 = vaddq_f32(acc1, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_high_f16(h0)), vrm), vit)));
                    acc2 = vaddq_f32(acc2, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_low_f16(h1)),  vrm), vit)));
                    acc3 = vaddq_f32(acc3, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vcvt_f32_f16(vget_high_f16(h1)), vrm), vit)));
                }
                tot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                for (; i < V; i++) tot += expf(((float)row[i] - rmax) * inv_t);
                if (!(tot > 0.0f) || !isfinite(tot)) {
                    tot = 0.0f;
                    for (int j = 0; j < V; j++) {
                        float fv = (float)row[j];
                        if (!isnan(fv)) {
                            float e = expf((fv - rmax) * inv_t);
                            if (isfinite(e)) tot += e;
                        }
                    }
                }
            } else {
                const float *row = ((const float *)c->logits) + (size_t)row_idx * V;
                for (; i + 16 <= V; i += 16) {
                    acc0 = vaddq_f32(acc0, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i),      vrm), vit)));
                    acc1 = vaddq_f32(acc1, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i + 4),  vrm), vit)));
                    acc2 = vaddq_f32(acc2, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i + 8),  vrm), vit)));
                    acc3 = vaddq_f32(acc3, v2_fast_exp_f32x4(vmulq_f32(vsubq_f32(vld1q_f32(row + i + 12), vrm), vit)));
                }
                tot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                for (; i < V; i++) tot += expf((row[i] - rmax) * inv_t);
                if (!(tot > 0.0f) || !isfinite(tot)) {
                    tot = 0.0f;
                    for (int j = 0; j < V; j++) {
                        float fv = row[j];
                        if (!isnan(fv)) {
                            float e = expf((fv - rmax) * inv_t);
                            if (isfinite(e)) tot += e;
                        }
                    }
                }
            }
            if (!(tot > 0.0f) || !isfinite(tot)) {
                sup->ids[0] = h_ids[0];
                sup->probs[0] = 1.0f;
                sup->n_sup = 1;
                sup->exact = 1;
                sup->inv_sum_exp = 1.0f;
                continue;
            }
            sup->inv_sum_exp = 1.0f / tot;
            float cum = 0.0f;
            int keep = 0;
            const float tp = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
            for (int k = 0; k < k_eff; k++) {
                float e = isnan(h_vals[k]) ? 0.0f : expf((h_vals[k] - rmax) * inv_t);
                if (!isfinite(e)) e = 0.0f;
                float p = e * sup->inv_sum_exp;
                sup->ids[k] = h_ids[k];
                sup->probs[k] = p;
                cum += p;
                keep = k + 1;
                if (tp < 1.0f && cum >= tp) break;
            }
            if ((tp < 1.0f && cum >= tp) || k_eff == V) {
                sup->exact = 1;
                float rinv = 1.0f / (cum > 0.0f ? cum : 1.0f);
                for (int k = 0; k < keep; k++) sup->probs[k] *= rinv;
                sup->n_sup = keep;
            } else {
                // Exact full-vocab fallback: compute exact nucleus cutoff z_cut (never silently truncate!)
                sup->exact = 0;
                sup->n_sup = k_eff;
                v2_find_exact_nucleus_cut(c->is_f16, c->logits, row_idx, V, rmax, inv_t,
                                          sup->inv_sum_exp, tp, h_vals[k_eff - 1], &sup->z_cut, &sup->nuc_inv);
            }
        }
    }
}

static float v2_lookup_q(int32_t tok, int32_t draft_tok, const int32_t *q_ids, const float *q_probs, int Q_width) {
    if (!q_ids || !q_probs || Q_width <= 0) return (tok == draft_tok) ? 1.0f : 0.0f;
    float qv = 0.0f;
    for (int m = 0; m < Q_width; m++) {
        if (q_ids[m] == tok) qv += q_probs[m];
    }
    return qv;
}

static int32_t v2_sample_full_vocab_exact(
    int is_f16, const void *logits, int row_idx, int V,
    const V2StochRowSup *sup, float inv_t,
    int subtract_q, int32_t draft_tok, const int32_t *q_ids, const float *q_probs, int Q_width,
    uint64_t *rng_st
) {
    double rsum = 0.0;
    for (int v = 0; v < V; v++) {
        float z = v2_row_logit(is_f16, logits, row_idx, V, v);
        if (isnan(z) || z < sup->z_cut) continue;
        float pv = expf((z - sup->row_max) * inv_t) * sup->inv_sum_exp * sup->nuc_inv;
        if (!isfinite(pv)) continue;
        if (subtract_q) {
            pv -= v2_lookup_q(v, draft_tok, q_ids, q_probs, Q_width);
            if (pv < 0.0f) pv = 0.0f;
        }
        rsum += (double)pv;
    }
    if (!(rsum > 1e-12) || !isfinite(rsum)) return sup->ids[0];
    double target = (double)v2_xorshift_f32(rng_st) * rsum;
    double acc = 0.0;
    int32_t last_ok = sup->ids[0];
    for (int v = 0; v < V; v++) {
        float z = v2_row_logit(is_f16, logits, row_idx, V, v);
        if (isnan(z) || z < sup->z_cut) continue;
        float pv = expf((z - sup->row_max) * inv_t) * sup->inv_sum_exp * sup->nuc_inv;
        if (!isfinite(pv)) continue;
        if (subtract_q) {
            pv -= v2_lookup_q(v, draft_tok, q_ids, q_probs, Q_width);
            if (pv < 0.0f) pv = 0.0f;
        }
        if (pv > 0.0f) {
            last_ok = v;
            acc += (double)pv;
            if (acc >= target) return v;
        }
    }
    return last_ok;
}

static int v2_verify_stochastic_batch_impl(
    int is_f16, int B, int V, int K_stride, int K_max, int Q_width,
    const void *logits,
    const int32_t *k_draft, const int32_t *draft_toks,
    const int32_t *draft_q_ids_opt, const float *draft_q_probs_opt,
    const float *temps, const int32_t *top_ks, const float *top_ps,
    uint64_t *rng_states, int32_t *out_n_accepted, int32_t *out_bonus_tok
) {
    if (B <= 0 || V <= 0 || K_stride <= 0 || K_max < 0 || !logits || !k_draft || !draft_toks ||
        !temps || !top_ks || !top_ps || !rng_states || !out_n_accepted || !out_bonus_tok) {
        return -1;
    }
    if ((draft_q_ids_opt != NULL) != (draft_q_probs_opt != NULL)) return -2;
    int total_rows = 0;
    for (int b = 0; b < B; b++) {
        if (k_draft[b] < 0 || k_draft[b] > K_max || k_draft[b] >= K_stride) return -3;
        if (top_ks[b] < 0 || top_ks[b] > V2_STOCH_MAX_SUP) return -4;
        total_rows += (k_draft[b] + 1);
    }
    int32_t row_req_s[64], row_pos_s[64], req_off_s[17];
    V2StochRowSup sups_s[64];
    int use_heap = (total_rows > 64 || B > 16);
    int32_t *row_req = use_heap ? (int32_t *)malloc((size_t)total_rows * sizeof(int32_t)) : row_req_s;
    int32_t *row_pos = use_heap ? (int32_t *)malloc((size_t)total_rows * sizeof(int32_t)) : row_pos_s;
    int32_t *req_off = use_heap ? (int32_t *)malloc((size_t)(B + 1) * sizeof(int32_t))    : req_off_s;
    V2StochRowSup *sups = use_heap ? (V2StochRowSup *)malloc((size_t)total_rows * sizeof(V2StochRowSup)) : sups_s;
    if (!row_req || !row_pos || !req_off || !sups) {
        if (use_heap) { free(row_req); free(row_pos); free(req_off); free(sups); }
        return -5;
    }
    int cur = 0;
    for (int b = 0; b < B; b++) {
        req_off[b] = cur;
        for (int j = 0; j <= k_draft[b]; j++) {
            row_req[cur] = b; row_pos[cur] = j; cur++;
        }
    }
    req_off[B] = cur;

    V2StochPrepCtx pc;
    pc.is_f16 = is_f16; pc.logits = logits; pc.V = V; pc.K_stride = K_stride; pc.total_rows = total_rows;
    pc.row_req = row_req; pc.row_pos = row_pos; pc.temps = temps; pc.top_ks = top_ks; pc.top_ps = top_ps;
    pc.sups = sups;
    atomic_store(&pc.next_row, 0);
    if (total_rows >= 2 && P.nt > 1) v2_parallel(v2_stoch_prep_task, &pc);
    else v2_stoch_prep_task(0, 1, &pc);

    // Exact lossless speculative accept/reject + exact residual norm(max(0, P - Q)) resample per request b
    for (int b = 0; b < B; b++) {
        const int kd = k_draft[b];
        const int base_r = req_off[b];
        const float temp = (temps[b] > 1e-5f) ? temps[b] : 1e-5f;
        const float inv_t = 1.0f / temp;
        const int32_t *dtoks = draft_toks + (size_t)b * K_max;
        int n_acc = 0;
        int32_t bonus = sups[base_r].ids[0];
        int rejected = 0;
        for (int j = 0; j < kd; j++) {
            const V2StochRowSup *sup = &sups[base_r + j];
            const int row_idx = b * K_stride + j;
            const int32_t x = dtoks[j];
            const int32_t *q_ids = (draft_q_ids_opt && Q_width > 0) ? (draft_q_ids_opt + ((size_t)b * K_max + j) * Q_width) : NULL;
            const float   *q_prb = (draft_q_probs_opt && Q_width > 0) ? (draft_q_probs_opt + ((size_t)b * K_max + j) * Q_width) : NULL;
            const float qx = v2_lookup_q(x, x, q_ids, q_prb, Q_width);

            float px = 0.0f;
            if (sup->exact) {
                for (int k = 0; k < sup->n_sup; k++) {
                    if (sup->ids[k] == x) { px = sup->probs[k]; break; }
                }
            } else if (x >= 0 && x < V) {
                float zx = v2_row_logit(is_f16, logits, row_idx, V, x);
                if (zx >= sup->z_cut) px = expf((zx - sup->row_max) * inv_t) * sup->inv_sum_exp * sup->nuc_inv;
            }

            const float u = v2_xorshift_f32(&rng_states[b]);
            if (px > 0.0f && (qx <= 0.0f || px >= qx || u * qx < px)) {
                n_acc++;
            } else {
                if (sup->exact) {
                    float rsum = 0.0f;
                    float rprob[V2_STOCH_MAX_SUP];
                    for (int k = 0; k < sup->n_sup; k++) {
                        float rp = sup->probs[k] - v2_lookup_q(sup->ids[k], x, q_ids, q_prb, Q_width);
                        if (rp < 0.0f) rp = 0.0f;
                        rprob[k] = rp;
                        rsum += rp;
                    }
                    const float u2 = v2_xorshift_f32(&rng_states[b]);
                    if (rsum > 1e-12f) {
                        float target = u2 * rsum, acc = 0.0f;
                        bonus = sup->ids[sup->n_sup - 1];
                        for (int k = 0; k < sup->n_sup; k++) {
                            acc += rprob[k];
                            if (acc >= target) { bonus = sup->ids[k]; break; }
                        }
                    } else {
                        bonus = sup->ids[0];
                    }
                } else {
                    bonus = v2_sample_full_vocab_exact(is_f16, logits, row_idx, V, sup, inv_t,
                                                       1, x, q_ids, q_prb, Q_width, &rng_states[b]);
                }
                rejected = 1;
                break;
            }
        }
        if (!rejected) {
            const V2StochRowSup *sup = &sups[base_r + kd];
            const int row_idx = b * K_stride + kd;
            if (sup->exact) {
                const float u2 = v2_xorshift_f32(&rng_states[b]);
                float acc = 0.0f;
                bonus = sup->ids[sup->n_sup - 1];
                for (int k = 0; k < sup->n_sup; k++) {
                    acc += sup->probs[k];
                    if (acc >= u2) { bonus = sup->ids[k]; break; }
                }
            } else {
                bonus = v2_sample_full_vocab_exact(is_f16, logits, row_idx, V, sup, inv_t,
                                                   0, -1, NULL, NULL, 0, &rng_states[b]);
            }
        }
        out_n_accepted[b] = n_acc;
        out_bonus_tok[b] = bonus;
    }
    if (use_heap) { free(row_req); free(row_pos); free(req_off); free(sups); }
    return 0;
}

int tripi_v2_verify_stochastic_batch_f16(
    int B, int V, int K_stride, int K_max, int Q_width,
    const uint16_t *logits_f16,
    const int32_t *k_draft, const int32_t *draft_toks,
    const int32_t *draft_q_ids_opt, const float *draft_q_probs_opt,
    const float *temps, const int32_t *top_ks, const float *top_ps,
    uint64_t *rng_states, int32_t *out_n_accepted, int32_t *out_bonus_tok
) {
    return v2_verify_stochastic_batch_impl(1, B, V, K_stride, K_max, Q_width, logits_f16, k_draft, draft_toks,
                                           draft_q_ids_opt, draft_q_probs_opt, temps, top_ks, top_ps,
                                           rng_states, out_n_accepted, out_bonus_tok);
}

int tripi_v2_verify_stochastic_batch_f32(
    int B, int V, int K_stride, int K_max, int Q_width,
    const float *logits_f32,
    const int32_t *k_draft, const int32_t *draft_toks,
    const int32_t *draft_q_ids_opt, const float *draft_q_probs_opt,
    const float *temps, const int32_t *top_ks, const float *top_ps,
    uint64_t *rng_states, int32_t *out_n_accepted, int32_t *out_bonus_tok
) {
    return v2_verify_stochastic_batch_impl(0, B, V, K_stride, K_max, Q_width, logits_f32, k_draft, draft_toks,
                                           draft_q_ids_opt, draft_q_probs_opt, temps, top_ks, top_ps,
                                           rng_states, out_n_accepted, out_bonus_tok);
}

// ============================================================================
// Standalone Quant Verification & Microbenchmark Entrypoints
// ============================================================================
double tripi_v2_test_matvec(const uint8_t *w, int w_fmt, int N, int K, const float *x, float *y, int reps) {
    double t0 = v2_now_ms();
    for (int i = 0; i < reps; i++) {
        v2_linear_batch(w, w_fmt, N, K, 1, x, y, N);
    }
    return (v2_now_ms() - t0) / (double)reps;
}

double tripi_v2_test_matmul(const uint8_t *w, int w_fmt, int N, int K, int M, const float *x, float *y, int reps) {
    double t0 = v2_now_ms();
    for (int i = 0; i < reps; i++) {
        v2_linear_batch(w, w_fmt, N, K, M, x, y, N);
    }
    return (v2_now_ms() - t0) / (double)reps;
}

// ============================================================================
// ARCHITECTURE 1: Dense GQA Engine (ERNIE-4.5-0.3B, Llama, Qwen2/3 Dense)
// ============================================================================
typedef struct {
    int            active;
    TriPiDenseSpec spec;
    TriPiDenseLayer *layers;
    __fp16        **k_cache;
    __fp16        **v_cache;
    float          *rope_cos;
    float          *rope_sin;
    // Scratch buffers sized for max_prefill_chunk = 512
    int             max_pf;
    float          *x_buf;     // [max_pf, H]
    float          *h_buf;     // [max_pf, H]
    float          *q_buf;     // [max_pf, NH*HD]
    float          *k_buf;     // [max_pf, NKV*HD]
    float          *v_buf;     // [max_pf, NKV*HD]
    float          *qkv_buf;   // [max_pf, (NH + 2*NKV)*HD]
    float          *attn_buf;  // [max_pf, NH*HD]
    float          *o_buf;     // [max_pf, H]
    float          *gu_buf;    // [max_pf, 2*FF]
    float          *gate_buf;  // [max_pf, FF]
    float          *up_buf;    // [max_pf, FF]
    float          *h_last_buf;// [H]
    V2LoraRuntime   lora;
} V2Dense;

struct TriPiV2DenseCtx {
    V2Dense  dense;
    V2ActBuf act_buf;
};

static struct TriPiV2DenseCtx g_default_dense_ctx;
static _Thread_local struct TriPiV2DenseCtx *g_cur_dense_ctx = &g_default_dense_ctx;
#define D (g_cur_dense_ctx->dense)

TriPiV2DenseCtx *tripi_v2_dense_ctx_create(void) {
    return (TriPiV2DenseCtx *)v2_aligned_calloc(sizeof(TriPiV2DenseCtx));
}

TriPiV2DenseCtx *tripi_v2_dense_ctx_bind(TriPiV2DenseCtx *ctx) {
    TriPiV2DenseCtx *prev = (g_cur_dense_ctx == &g_default_dense_ctx) ? NULL : g_cur_dense_ctx;
    g_cur_dense_ctx = ctx ? ctx : &g_default_dense_ctx;
    g_cur_ABUF      = &g_cur_dense_ctx->act_buf;
    return prev;
}

void tripi_v2_dense_ctx_destroy(TriPiV2DenseCtx *ctx) {
    if (!ctx) return;
    V2ActBuf *prev_abuf = g_cur_ABUF;
    TriPiV2DenseCtx *prev = tripi_v2_dense_ctx_bind(ctx);
    tripi_v2_dense_free();
    tripi_v2_dense_ctx_bind(prev == ctx ? NULL : prev);
    if (prev_abuf && prev_abuf != &ctx->act_buf) {
        g_cur_ABUF = prev_abuf;
    }
    free(ctx);
}

static void v2_dense_free_partial(void) {
    for (int l = 0; l < D.spec.nl; l++) {
        if (D.k_cache) free(D.k_cache[l]);
        if (D.v_cache) free(D.v_cache[l]);
    }
    free(D.k_cache); free(D.v_cache);
    free(D.rope_cos); free(D.rope_sin);
    free(D.x_buf); free(D.h_buf); free(D.q_buf); free(D.k_buf); free(D.v_buf);
    free(D.qkv_buf); free(D.attn_buf); free(D.o_buf); free(D.gu_buf); free(D.gate_buf); free(D.up_buf);
    free(D.h_last_buf);
    v2_lora_rt_free(&D.lora);
    free(D.layers);
    memset(&D, 0, sizeof(D));
}

/* v2_tls_capture_to_pool / v2_tls_restore_from_pool defined at bottom of tripi_v2.c */

int tripi_v2_dense_init(const TriPiDenseSpec *spec) {
    if (!spec || !spec->layers) return -1;
    if (spec->nl <= 0 || spec->H <= 0 || spec->H > V2_MAX_K || (spec->H & 3) != 0) return -1;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0) return -1;
    if (spec->HD <= 0 || (spec->HD & 7) != 0 || spec->NH > V2_MAX_K / spec->HD) return -1;
    if (spec->FF <= 0 || spec->FF > V2_MAX_K || spec->tmax <= 0 || spec->vocab <= 0) return -1;
    tripi_v2_dense_free();
    D.spec = *spec;
    D.layers = (TriPiDenseLayer *)malloc((size_t)spec->nl * sizeof(TriPiDenseLayer));
    if (!D.layers) goto fail;
    memcpy(D.layers, spec->layers, (size_t)spec->nl * sizeof(TriPiDenseLayer));
    D.spec.layers = D.layers;

    const int nl = spec->nl, H = spec->H, NH = spec->NH, NKV = spec->NKV, HD = spec->HD, FF = spec->FF, tmax = spec->tmax;
    D.max_pf = 512;
    D.k_cache = (__fp16 **)calloc((size_t)nl, sizeof(__fp16 *));
    D.v_cache = (__fp16 **)calloc((size_t)nl, sizeof(__fp16 *));
    if (!D.k_cache || !D.v_cache) goto fail;
    if ((size_t)tmax > SIZE_MAX / ((size_t)NKV * (size_t)HD * sizeof(__fp16))) goto fail;
    const size_t kv_elems = (size_t)tmax * (size_t)NKV * (size_t)HD;
    for (int l = 0; l < nl; l++) {
        D.k_cache[l] = (__fp16 *)v2_aligned_alloc(kv_elems * sizeof(__fp16));
        D.v_cache[l] = (__fp16 *)v2_aligned_alloc(kv_elems * sizeof(__fp16));
        if (!D.k_cache[l] || !D.v_cache[l]) goto fail;
    }
    D.rope_cos = (float *)v2_aligned_alloc((size_t)tmax * (size_t)(HD / 2) * sizeof(float));
    D.rope_sin = (float *)v2_aligned_alloc((size_t)tmax * (size_t)(HD / 2) * sizeof(float));
    if (!D.rope_cos || !D.rope_sin) goto fail;
    v2_build_rope_table(tmax, HD, spec->rope_theta, D.rope_cos, D.rope_sin);

    D.x_buf      = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)H * sizeof(float));
    D.h_buf      = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)H * sizeof(float));
    D.q_buf      = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    D.k_buf      = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    D.v_buf      = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    D.qkv_buf    = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)(NH + 2 * NKV) * (size_t)HD * sizeof(float));
    D.attn_buf   = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    D.o_buf      = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)H * sizeof(float));
    D.gu_buf     = (float *)v2_aligned_alloc((size_t)D.max_pf * 2u * (size_t)FF * sizeof(float));
    D.gate_buf   = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)FF * sizeof(float));
    D.up_buf     = (float *)v2_aligned_alloc((size_t)D.max_pf * (size_t)FF * sizeof(float));
    D.h_last_buf = (float *)v2_aligned_alloc((size_t)H * sizeof(float));
    if (!D.x_buf || !D.h_buf || !D.q_buf || !D.k_buf || !D.v_buf || !D.qkv_buf ||
        !D.attn_buf || !D.o_buf || !D.gu_buf || !D.gate_buf || !D.up_buf || !D.h_last_buf) {
        goto fail;
    }
    D.active = 1;
    return 0;

fail:
    v2_dense_free_partial();
    return -1;
}

void tripi_v2_dense_free(void) {
    if (!D.active) return;
    v2_dense_free_partial();
}

int tripi_v2_dense_set_lora(const TriPiLoraSpec *spec) {
    if (!D.active) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) { v2_lora_rt_free(&D.lora); return 0; }
    if (spec->nl > D.spec.nl) return -1;
    const TriPiDenseSpec *ds = &D.spec;
    const int q_dim = ds->NH * ds->HD, kv_dim = ds->NKV * ds->HD, qkv_dim = q_dim + 2 * kv_dim;
    for (int l = 0; l < spec->nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            int exp_in = 0, exp_out = 0;
            switch (s) {
                case TRIPI_LORA_Q:           exp_in = ds->H;  exp_out = q_dim;      break;
                case TRIPI_LORA_K:           exp_in = ds->H;  exp_out = kv_dim;     break;
                case TRIPI_LORA_V:           exp_in = ds->H;  exp_out = kv_dim;     break;
                case TRIPI_LORA_QKV:         exp_in = ds->H;  exp_out = qkv_dim;    break;
                case TRIPI_LORA_O:           exp_in = q_dim;  exp_out = ds->H;      break;
                case TRIPI_LORA_FFN_GATE:    exp_in = ds->H;  exp_out = ds->FF;     break;
                case TRIPI_LORA_FFN_UP:      exp_in = ds->H;  exp_out = ds->FF;     break;
                case TRIPI_LORA_FFN_GATE_UP: exp_in = ds->H;  exp_out = 2 * ds->FF; break;
                case TRIPI_LORA_FFN_DOWN:    exp_in = ds->FF; exp_out = ds->H;      break;
                default: return -1;
            }
            if (lm->in_dim != exp_in || lm->out_dim != exp_out) return -1;
        }
    }
    return v2_lora_rt_init(&D.lora, spec, D.spec.nl);
}

int tripi_v2_dense_set_lora_scale(float scale_mult) {
    if (!D.active) return -1;
    return v2_lora_rt_set_scale(&D.lora, scale_mult);
}

void tripi_v2_dense_reset_kv(void) {}

typedef struct {
    const TriPiDenseLayer *L;
    int l, n, pos0, q_dim, kv_dim, qkv_dim, fused_qkv;
} V2DensePrepCtx;

static void v2_dense_qkv_prep_task(int tid, int nt, void *p) {
    V2DensePrepCtx *c = (V2DensePrepCtx *)p;
    const TriPiDenseSpec *s = &D.spec;
    const TriPiDenseLayer *L = c->L;
    const int NH = s->NH, NKV = s->NKV, HD = s->HD;
    for (int t = tid; t < c->n; t += nt) {
        float *qt, *kt, *vt;
        if (c->fused_qkv) {
            float *base = D.qkv_buf + (size_t)t * c->qkv_dim;
            qt = base;
            kt = base + c->q_dim;
            vt = base + c->q_dim + c->kv_dim;
        } else {
            qt = D.q_buf + (size_t)t * c->q_dim;
            kt = D.k_buf + (size_t)t * c->kv_dim;
            vt = D.v_buf + (size_t)t * c->kv_dim;
        }
        if (L->q_norm) for (int h = 0; h < NH;  h++) v2_rmsnorm(qt + h * HD, L->q_norm, HD, s->eps, qt + h * HD);
        if (L->k_norm) for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + h * HD, L->k_norm, HD, s->eps, kt + h * HD);
        v2_rope_apply(qt, NH,  HD, c->pos0 + t, s->rope_type, D.rope_cos, D.rope_sin);
        v2_rope_apply(kt, NKV, HD, c->pos0 + t, s->rope_type, D.rope_cos, D.rope_sin);
        v2_f32_to_f16_vec(kt, D.k_cache[c->l] + (size_t)(c->pos0 + t) * c->kv_dim, c->kv_dim);
        v2_f32_to_f16_vec(vt, D.v_cache[c->l] + (size_t)(c->pos0 + t) * c->kv_dim, c->kv_dim);
    }
}

typedef struct {
    const float *x, *w;
    float *out;
    int n, H;
    float eps;
} V2DenseNormCtx;

static void v2_dense_rmsnorm_task(int tid, int nt, void *p) {
    V2DenseNormCtx *c = (V2DenseNormCtx *)p;
    for (int t = tid; t < c->n; t += nt) {
        v2_rmsnorm(c->x + (size_t)t * c->H, c->w, c->H, c->eps, c->out + (size_t)t * c->H);
    }
}

static void v2_dense_forward_chunk_ex(const int32_t *ids, const float *embeds_opt, int n, int pos0) {
    const TriPiDenseSpec *s = &D.spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD, FF = s->FF;
    const int q_dim = NH * HD, kv_dim = NKV * HD, qkv_dim = q_dim + 2 * kv_dim;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    static _Atomic int m1_native_cached = -1;
    int m1_native = atomic_load_explicit(&m1_native_cached, memory_order_relaxed);
    if (m1_native < 0) {
        const char *e = getenv("TRIPI_DENSE_M1_NATIVE");
        m1_native = (e && atoi(e) != 0) ? 1 : 0;
        atomic_store_explicit(&m1_native_cached, m1_native, memory_order_relaxed);
    }
    const int allow_pf = (n > 1 || !m1_native);

    if (embeds_opt) {
        memcpy(D.x_buf, embeds_opt, (size_t)n * H * sizeof(float));
    } else {
        for (int t = 0; t < n; t++) {
            tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, D.x_buf + (size_t)t * H);
        }
    }

    for (int l = 0; l < s->nl; l++) {
        const TriPiDenseLayer *L = &D.layers[l];
        if (n >= 32) {
            V2DenseNormCtx nc = { D.x_buf, L->attn_norm, D.h_buf, n, H, s->eps };
            v2_parallel(v2_dense_rmsnorm_task, &nc);
        } else {
            for (int t = 0; t < n; t++) {
                v2_rmsnorm(D.x_buf + (size_t)t * H, L->attn_norm, H, s->eps, D.h_buf + (size_t)t * H);
            }
        }
        // Zero-copy fused QKV: keep Q, K, V in-place inside D.qkv_buf with q_stride=qkv_dim (eliminates 3 memcpys!)
        const int use_fused_qkv = (L->wqkv_pf != NULL && allow_pf);
        if (use_fused_qkv) {
            v2_linear_batch(L->wqkv_pf, L->tqkv_pf, qkv_dim, H, n, D.h_buf, D.qkv_buf, qkv_dim);
            v2_lora_rt_apply_off(&D.lora, l, TRIPI_LORA_QKV, D.h_buf, H, n, D.qkv_buf, qkv_dim, 0);
            v2_lora_rt_apply_off(&D.lora, l, TRIPI_LORA_Q,   D.h_buf, H, n, D.qkv_buf, qkv_dim, 0);
            v2_lora_rt_apply_off(&D.lora, l, TRIPI_LORA_K,   D.h_buf, H, n, D.qkv_buf, qkv_dim, q_dim);
            v2_lora_rt_apply_off(&D.lora, l, TRIPI_LORA_V,   D.h_buf, H, n, D.qkv_buf, qkv_dim, q_dim + kv_dim);
        } else {
            v2_linear_batch(L->wq, L->tq, q_dim,  H, n, D.h_buf, D.q_buf, q_dim);
            v2_linear_batch(L->wk, L->tk, kv_dim, H, n, D.h_buf, D.k_buf, kv_dim);
            v2_linear_batch(L->wv, L->tv, kv_dim, H, n, D.h_buf, D.v_buf, kv_dim);
            v2_lora_rt_apply(&D.lora, l, TRIPI_LORA_Q, D.h_buf, H, n, D.q_buf, q_dim);
            v2_lora_rt_apply(&D.lora, l, TRIPI_LORA_K, D.h_buf, H, n, D.k_buf, kv_dim);
            v2_lora_rt_apply(&D.lora, l, TRIPI_LORA_V, D.h_buf, H, n, D.v_buf, kv_dim);
            v2_lora_rt_apply_split3(&D.lora, l, TRIPI_LORA_QKV, D.h_buf, H, n,
                                    D.q_buf, q_dim, q_dim, D.k_buf, kv_dim, kv_dim, D.v_buf, kv_dim, kv_dim);
        }
        // Optional q/k norm + NEON RoPE + FP16 KV write (parallelized for prefill n>=32)
        V2DensePrepCtx pc = { L, l, n, pos0, q_dim, kv_dim, qkv_dim, use_fused_qkv };
        if (n >= 32) v2_parallel(v2_dense_qkv_prep_task, &pc);
        else         v2_dense_qkv_prep_task(0, 1, &pc);

        // GQA Attention (reads Q directly from D.qkv_buf with stride qkv_dim when fused!)
        V2AttnCtx ac = {
            use_fused_qkv ? D.qkv_buf : D.q_buf, D.k_cache[l], D.v_cache[l], D.attn_buf,
            NH, NKV, HD, n, pos0, 0, 1.0f / sqrtf((float)HD), 0,
            use_fused_qkv ? qkv_dim : 0, 0, NULL, 0, 0, 0, 0
        };
        v2_run_attn(&ac);
        // Output projection + residual
        if (L->wo_pf && allow_pf) v2_linear_batch(L->wo_pf, L->to_pf, H, q_dim, n, D.attn_buf, D.o_buf, H);
        else                      v2_linear_batch(L->wo,    L->to,    H, q_dim, n, D.attn_buf, D.o_buf, H);
        v2_lora_rt_apply(&D.lora, l, TRIPI_LORA_O, D.attn_buf, q_dim, n, D.o_buf, H);
        for (int i = 0; i < n * H; i += 4) {
            vst1q_f32(D.x_buf + i, vaddq_f32(vld1q_f32(D.x_buf + i), vld1q_f32(D.o_buf + i)));
        }
        // FFN RMSNorm + SwiGLU
        if (n >= 32) {
            V2DenseNormCtx nc = { D.x_buf, L->ffn_norm, D.h_buf, n, H, s->eps };
            v2_parallel(v2_dense_rmsnorm_task, &nc);
        } else {
            for (int t = 0; t < n; t++) {
                v2_rmsnorm(D.x_buf + (size_t)t * H, L->ffn_norm, H, s->eps, D.h_buf + (size_t)t * H);
            }
        }
        if (L->wgu_pf && allow_pf) {
            v2_linear_batch(L->wgu_pf, L->tgu_pf, 2 * FF, H, n, D.h_buf, D.gu_buf, 2 * FF);
            v2_lora_rt_apply_off(&D.lora, l, TRIPI_LORA_FFN_GATE_UP, D.h_buf, H, n, D.gu_buf, 2 * FF, 0);
            v2_lora_rt_apply_off(&D.lora, l, TRIPI_LORA_FFN_GATE,    D.h_buf, H, n, D.gu_buf, 2 * FF, 0);
            v2_lora_rt_apply_off(&D.lora, l, TRIPI_LORA_FFN_UP,      D.h_buf, H, n, D.gu_buf, 2 * FF, FF);
            V2SwiGluCtx sc = { D.gu_buf, NULL, NULL, D.gate_buf, n, FF, 1 };
            if (n == 1) v2_swiglu_task(0, 1, &sc);
            else        v2_parallel(v2_swiglu_task, &sc);
        } else {
            v2_linear_batch(L->wgate, L->tgate, FF, H, n, D.h_buf, D.gate_buf, FF);
            v2_linear_batch(L->wup,   L->tup,   FF, H, n, D.h_buf, D.up_buf,   FF);
            v2_lora_rt_apply(&D.lora, l, TRIPI_LORA_FFN_GATE, D.h_buf, H, n, D.gate_buf, FF);
            v2_lora_rt_apply(&D.lora, l, TRIPI_LORA_FFN_UP,   D.h_buf, H, n, D.up_buf,   FF);
            v2_lora_rt_apply_split2(&D.lora, l, TRIPI_LORA_FFN_GATE_UP, D.h_buf, H, n,
                                    D.gate_buf, FF, FF, D.up_buf, FF, FF);
            V2SwiGluCtx sc = { NULL, D.gate_buf, D.up_buf, D.gate_buf, n, FF, 0 };
            if (n == 1) v2_swiglu_task(0, 1, &sc);
            else        v2_parallel(v2_swiglu_task, &sc);
        }
        if (L->wdown_pf && n > 1) v2_linear_batch(L->wdown_pf, L->tdown_pf, H, FF, n, D.gate_buf, D.o_buf, H);
        else                      v2_linear_batch(L->wdown,    L->tdown,    H, FF, n, D.gate_buf, D.o_buf, H);
        v2_lora_rt_apply(&D.lora, l, TRIPI_LORA_FFN_DOWN, D.gate_buf, FF, n, D.o_buf, H);
        for (int i = 0; i < n * H; i += 4) {
            vst1q_f32(D.x_buf + i, vaddq_f32(vld1q_f32(D.x_buf + i), vld1q_f32(D.o_buf + i)));
        }
    }
}

static inline void v2_dense_forward_chunk(const int32_t *ids, int n, int pos0) {
    v2_dense_forward_chunk_ex(ids, NULL, n, pos0);
}

int32_t tripi_v2_dense_prefill_embeds(const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_opt, int do_head) {
    const TriPiDenseSpec *s = &D.spec;
    int done = 0;
    int last_n = 0;
    while (done < n) {
        int cur = (n - done < D.max_pf) ? (n - done) : D.max_pf;
        v2_dense_forward_chunk_ex(ids ? (ids + done) : NULL, embeds ? (embeds + (size_t)done * s->H) : NULL, cur, pos0 + done);
        done += cur;
        last_n = cur;
    }
    float *h_last = D.h_last_buf;
    v2_rmsnorm(D.x_buf + (size_t)(last_n - 1) * s->H, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    return v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_last, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v2_dense_prefill(const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head) {
    return tripi_v2_dense_prefill_embeds(ids, NULL, n, pos0, out_h_opt, do_head);
}

int32_t tripi_v2_dense_step(int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val) {
    const TriPiDenseSpec *s = &D.spec;
    v2_dense_forward_chunk(&tok, 1, pos);
    float *h_last = D.h_last_buf;
    v2_rmsnorm(D.x_buf, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (head_r1 < 0) return -1;
    return v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_last, head_r0, head_r1, out_best_val, NULL);
}

void tripi_v2_dense_body_step(int32_t tok, int pos, float *out_x_raw, float *out_h_norm) {
    const TriPiDenseSpec *s = &D.spec;
    v2_dense_forward_chunk(&tok, 1, pos);
    if (out_x_raw) memcpy(out_x_raw, D.x_buf, (size_t)s->H * sizeof(float));
    if (out_h_norm) v2_rmsnorm(D.x_buf, s->out_norm, s->H, s->eps, out_h_norm);
}

void tripi_v2_dense_head_slice(const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id) {
    const TriPiDenseSpec *s = &D.spec;
    *out_id = v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_normed, r0, r1, out_val, NULL);
}

void tripi_v2_dense_logits(const float *h_normed, float *out_logits) {
    const TriPiDenseSpec *s = &D.spec;
    v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_normed, 0, s->vocab, NULL, out_logits);
}

// ============================================================================
// Dynamically sized 64B-aligned per-thread heap scratch for batched MoE tasks
// (shared by V2Moe and TriPiQ4State; eliminates multi-MiB worker stack frames
//  and >4096 / >1024 stack buffer overflows while keeping hot loops zero-alloc!)
// ============================================================================
typedef struct {
    void   *slab;
    size_t  per_thr_bytes;
    int     cap_H;
    int     cap_FF;
    int     x8_stride;   /* (cap_H  + 255) / 256 */
    int     m8_stride;   /* (cap_FF + 255) / 256 */
    int     x80_stride;  /* (cap_H  + 31)  / 32  */
    int     m80_stride;  /* (cap_FF + 31)  / 32  */
    size_t  off_x8;
    size_t  off_m8;
    size_t  off_x80;
    size_t  off_m80;
    size_t  off_x_f32;
    size_t  off_xq_h;
    size_t  off_xs_h;
    size_t  off_xm_h;
    size_t  off_xq_f;
    size_t  off_xs_f;
    size_t  off_xm_f;
    size_t  off_gate_b;
    size_t  off_up_b;
    size_t  off_mid8;
    size_t  off_dn_b;
} V2MoeBatchScratch;

static void v2_moe_batch_scratch_free(V2MoeBatchScratch *bs) {
    if (!bs) return;
    free(bs->slab);
    memset(bs, 0, sizeof(*bs));
}

static int v2_moe_batch_scratch_ensure(V2MoeBatchScratch *bs, int H, int FF) {
    if (!bs || H <= 0 || FF <= 0) return -1;
    if (bs->slab && bs->cap_H >= H && bs->cap_FF >= FF) return 0;
    int cap_H  = (bs->cap_H  > H)  ? bs->cap_H  : H;
    int cap_FF = (bs->cap_FF > FF) ? bs->cap_FF : FF;
    if (cap_H  < 256) cap_H  = 256;
    if (cap_FF < 256) cap_FF = 256;
    int x8_st  = (cap_H  + 255) / 256;
    int m8_st  = (cap_FF + 255) / 256;
    int x80_st = (cap_H  + 31)  / 32;
    int m80_st = (cap_FF + 31)  / 32;
    size_t h_blk = ((size_t)x8_st * 8u > (size_t)x80_st) ? ((size_t)x8_st * 8u) : (size_t)x80_st;
    size_t f_blk = ((size_t)m8_st * 8u > (size_t)m80_st) ? ((size_t)m8_st * 8u) : (size_t)m80_st;

    V2MoeBatchScratch ns;
    memset(&ns, 0, sizeof(ns));
    ns.cap_H      = cap_H;
    ns.cap_FF     = cap_FF;
    ns.x8_stride  = x8_st;
    ns.m8_stride  = m8_st;
    ns.x80_stride = x80_st;
    ns.m80_stride = m80_st;

    size_t off = 0;
    ns.off_x8     = off; off = v2_align64(off + 16u * (size_t)x8_st  * sizeof(TriPiQ8KBlock));
    ns.off_m8     = off; off = v2_align64(off + 16u * (size_t)m8_st  * sizeof(TriPiQ8KBlock));
    ns.off_x80    = off; off = v2_align64(off + 16u * (size_t)x80_st * sizeof(TriPiQ80Block));
    ns.off_m80    = off; off = v2_align64(off + 16u * (size_t)m80_st * sizeof(TriPiQ80Block));
    ns.off_x_f32  = off; off = v2_align64(off + 16u * (size_t)cap_H  * sizeof(float));
    ns.off_xq_h   = off; off = v2_align64(off + 8u  * h_blk * 64u    * sizeof(int8_t));
    ns.off_xs_h   = off; off = v2_align64(off + 8u  * h_blk * 4u     * sizeof(float));
    ns.off_xm_h   = off; off = v2_align64(off + 8u  * h_blk * 4u     * sizeof(float));
    ns.off_xq_f   = off; off = v2_align64(off + 8u  * f_blk * 64u    * sizeof(int8_t));
    ns.off_xs_f   = off; off = v2_align64(off + 8u  * f_blk * 4u     * sizeof(float));
    ns.off_xm_f   = off; off = v2_align64(off + 8u  * f_blk * 4u     * sizeof(float));
    ns.off_gate_b = off; off = v2_align64(off + 16u * (size_t)cap_FF * sizeof(float));
    ns.off_up_b   = off; off = v2_align64(off + 16u * (size_t)cap_FF * sizeof(float));
    ns.off_mid8   = off; off = v2_align64(off + 16u * (size_t)cap_FF * sizeof(float));
    ns.off_dn_b   = off; off = v2_align64(off + 8u  * (size_t)cap_H  * sizeof(float));
    ns.per_thr_bytes = off;
    if (ns.per_thr_bytes == 0 || ns.per_thr_bytes > SIZE_MAX / (size_t)V2_MAX_THREADS) return -1;
    ns.slab = v2_aligned_alloc(ns.per_thr_bytes * (size_t)V2_MAX_THREADS);
    if (!ns.slab) return -1;
    free(bs->slab);
    *bs = ns;
    return 0;
}

// ============================================================================
// ARCHITECTURE 2: Standard MoE Engine (Qwen3-30B-A3B Q4_K_M & SmallThinker-21B)
// Lock-Free Work-Stealing Expert Decode + Token-Grouped Batched MoE Prefill
// ============================================================================
typedef struct {
    int            active;
    TriPiMoeSpec   spec;
    TriPiMoeLayer *layers;
    uint8_t       **k_cache;
    uint8_t       **v_cache;
    int             kv_type;       // 0 = FP16, 1 = Q8_0
    int             kv_phys_cap;   // allocated physical rows for non-SWA full-attn layers
    int             kv_ring_cap;   // 0 = linear, >0 = bounded ring capacity (kv_phys_cap)
    int             kv_ring_sinks; // permanent sink anchors preserved in [0..kv_ring_sinks)
    float         **conv_state; // [nl][(dconv-1) * C] ShortConv or GDN conv history
    float         **gdn_state;  // [nl][NV * DK * DV] Gated DeltaNet recurrent state (Qwen3.5)
    float          *conv_in;    // [max_pf, 3 * H]
    float          *conv_mid;   // [max_pf, H]
    float          *gdn_qkv;    // [max_pf, 2*NK*DK + NV*DV]
    float          *gdn_z;      // [max_pf, max(NV*DV, NH*HD)]
    float          *gdn_alpha;  // [max_pf, NV]
    float          *gdn_beta;   // [max_pf, NV]
    float          *gdn_out;    // [max_pf, NV*DV]
    float          *qg_buf;     // [max_pf, 2*NH*HD] (Qwen3.5 gated Q)
    float          *dense_gate; // [max_pf, max_dense_ff]
    float          *dense_up;   // [max_pf, max_dense_ff]
    float          *rope_cos;
    float          *rope_sin;
    float          *rope_cos_swa;
    float          *rope_sin_swa;

    int             max_pf;
    float          *x_buf;     // [max_pf, H]
    float          *h_buf;     // [max_pf, H]
    float          *q_buf;     // [max_pf, NH*HD]
    float          *k_buf;     // [max_pf, NKV*HD]
    float          *v_buf;     // [max_pf, NKV*HD]
    float          *attn_buf;  // [max_pf, NH*HD]
    float          *o_buf;     // [max_pf, H]
    float          *moe_out;   // [max_pf, H]
    float          *router_in; // [max_pf, H] (for pre_attn_router)
    float          *router_logits; // [max_pf, NE]
    uint16_t      **router_bf16;   // [nl] lossless BF16 router weights when low16==0!

#define V2_SM_MAX_SLOTS 256
#define V2_SM_MAX_PAIRS 192

    // Pre-allocated quantized input cache for token-grouped MoE prefill [max_pf, H/256]
    TriPiQ8KBlock  *m_q8k;
    TriPiQ80Block  *m_q80;
    // Per-expert deterministic output buffer for M=1 lock-free MoE [max(V2_MAX_THREADS, TOPK), H]
    float          *thr_acc;
    // Pre-allocated batch MoE, NPU prep, & fine-grained Small-M (M=2..8) scratch (zero hot-path malloc!)
    float          *moe_thr_out;
    int32_t        *moe_exp_tok;
    float          *moe_exp_wt;
    int32_t        *npu_etok;
    int32_t        *npu_ek;
    float          *npu_ewt;
    int32_t        *batch_top_ids;
    float          *batch_top_wts;
    size_t          top_buf_cap;
    int             sm_max_ff;
    int             max_dense_ff;
    float          *sm_mid_f32;
    float          *sm_slot_out;
    TriPiQ8KBlock  *sm_mid_q8k;
    TriPiQ80Block  *sm_mid_q80;
    int8_t         *sm_xq_h;
    float          *sm_xs_h;
    float          *sm_xm_h;
    int8_t         *sm_xq_f;
    float          *sm_xs_f;
    float          *sm_xm_f;
    V2MoeBatchScratch batch_scratch;
    float          *tmp_h_buf;     // [H] scalar scratch (output norm / prefetch norm)
    float          *tmp_h2_buf;    // [H] scalar scratch (Hadamard rotated head row)

    // Track 2A / Watch Your Norms / SoloSpec / Bounded-KV / Aux / Rollback state
    int             topk_override;
    int             wyn_mode;             // 0=off, 1=token_alpha (Eq. 4), 2=global_alpha (Eq. 3)
    float           global_alpha;
    int             shared_block_routing; // 0=off, 1=block-shared union routing across M>1 tokens
    int             skip_stride;          // 0=all layers, >=2=skip MoE FFN when (l % skip_stride)==1
    int             kv_window;            // 0=full, >0=bounded window for GQA layers
    int             kv_sinks;             // permanent sink anchors for bounded GQA
    TriPiMoeProf    prof;
    int32_t         aux_layers[16];
    int             n_aux;
    float          *aux_buf;              // [max_pf, n_aux * H] (lazily allocated)
    float         **conv_snap;            // snapshot for lossless speculative rollback
    float         **gdn_snap;
    int             gdn_spec_active;      // 1 when gdn_state is immutable committed & verify writes gdn_snap
    int             gdn_spec_written;     // 1 once verify wrote speculative state into gdn_snap
    int             in_verify;            // 1 while inside verify_batch (CPU or hetero)
    int             next_verify_keep_rows;// caller-requested keep_rows for next verify_batch (0 = full, <0 = exact replay)
    int             spec_keep_rows;       // active keep_rows inside verify_batch (0 = full)
    int             spec_exact_replay;    // 1 during exact replay verify pass (keeps approx pruning disabled)
    int             spec_capture;         // 1 during verify_batch (M<=spec_cap) to record recurrent inputs
    int             spec_cap;             // allocated rows in spec_conv_in / spec_gdn_* (16, 32, or 64)
    float         **spec_conv_in;         // [nl][spec_cap * (gdn_c or 3*H)]
    float         **spec_gdn_qkv;         // [nl][spec_cap * gdn_c] post-conv/L2norm Q,K,V
    TriPiGpuShexpSubmitFn  gpu_sh_submit;
    TriPiGpuShexpWaitAddFn gpu_sh_wait_add;
    int             gpu_sh_min_m;
    int             gpu_sh_max_m;
    float         **spec_gdn_alpha;       // [nl][spec_cap * NV]
    float         **spec_gdn_beta;        // [nl][spec_cap * NV]

    // Exact PrismML Hadamard activation rotation state (0 = disabled -> zero overhead!)
    int             hdmd_block_size;
    int             hdmd_gdn_v_grouped;
    uint32_t        hdmd_global_mask;
    uint32_t       *hdmd_layer_masks;
    int             hdmd_n_signs;
    int32_t         hdmd_sign_w[16];
    float          *hdmd_sign_p[16];
    float          *hdmd_buf;             // [max_pf * max_hdmd_k] scratch

    // SoloSpec per-layer LoRA (o_proj / linear_attn.out_proj) + custom attn/RoPE/GDN-tree state
    int             ss_lora_active;
    int             ss_lora_nl;
    int             ss_lora_rank;
    int             ss_lora_wo_k;
    int             ss_lora_fmt;
    float           ss_lora_scale;
    const uint8_t **ss_lora_a;            // [nl] borrowed weight ptrs [rank, wo_k]
    const uint8_t **ss_lora_b;            // [nl] borrowed weight ptrs [H, rank]
    int             ss_lora_row0;         // active row range [row0, row1)
    int             ss_lora_row1;
    float          *ss_lora_mid;          // [V2_SPEC_MAX_M * rank] scratch
    float          *ss_lora_out;          // [V2_SPEC_MAX_M * H] scratch
    int             ss_attn_mode;         // 0 = causal, 1 = all-visible block, 2 = custom block_mask
    int             ss_n_rows;            // M (<= V2_SPEC_MAX_M)
    int             ss_has_pos_ids;
    int             ss_has_gdn_parents;
    uint8_t         ss_block_mask[64 * 64];
    int32_t         ss_pos_ids[64];
    int32_t         ss_gdn_parents[64];

    // LoopRes recurrent-depth routing state (nl_mem = nl + (R - 1) * (loop_end - loop_start))
    int              nl_mem;
    int              last_chunk_n;
    int              loopres_active;
    TriPiLoopResSpec loopres_spec;
    int              loopres_num_sb;
    int              loopres_num_sites;
    int              loopres_num_pass_slots;
    int              loopres_num_key_ids;
    int              loopres_num_rel_slots;
    int              loopres_num_bank;
    int              loopres_bank_cap;
    float          **loopres_bank_v;       // [num_bank][bank_cap * H]
    float          **loopres_bank_kn;      // [num_bank][bank_cap * H]
    int32_t         *loopres_bank_n;       // [num_bank] stored row count per slot
    float           *loopres_q_buf;        // [bank_cap * H]
    float           *loopres_hc_norm;      // [bank_cap * H]
    float           *loopres_q_mid;        // [bank_cap * max(1, query_rank)]

    // LFM3 7-tap ShortConv + SWA ring + Zaya1.5 CCA & nonlinear EDA router state
    int              shortconv_k_state;    // L_cache - 1 (2 for LFM2, 6 for LFM3)
    int              swa_ring_cap;         // swa_window + max_pf when tmax > swa_window + max_pf, else 0
    int              cca_qk_dim;           // (NH + NKV) * HD (1280 for Zaya1.5)
    int              cca_v_half;           // (NKV * HD) / 2 (128 for Zaya1.5)
    int              cca_state_floats;     // 2 * cca_qk_dim + cca_v_half
    float           *cca_qk_raw;           // [max_pf, cca_qk_dim]
    float           *cca_dw_out;           // [(max_pf + 1) * cca_qk_dim]
    float           *cca_grp_out;          // [max_pf * cca_qk_dim]
    uint16_t       **cca_grp_f16;          // [nl] FP16 packed cca_conv_grp_w
    float           *zaya_router_state;    // [max_pf * router_hidden] cross-layer EDA state
    float           *zaya_router_tmp1;     // [max_pf * router_hidden]
    float           *zaya_router_tmp2;     // [max_pf * router_hidden]
    int              zaya_canvas_start;    // single_forward canvas start row (8)
    int              zaya_canvas_rows;     // single_forward canvas count (16; 0 = disabled)
    int              zaya_anchor_row;      // single_forward anchor row (0)
    float          **zaya_spec_qk;         // [nl][V2_SPEC_MAX_M * cca_qk_dim]
    float          **zaya_spec_vdel;       // [nl][V2_SPEC_MAX_M * cca_v_half]

    // General-purpose runtime PEFT/GGUF LoRA adapter (shared V2LoraRuntime)
    V2LoraRuntime    lora;

    // Wave 7B strictly opt-in KV-page scoring M=1 CPU decode shadow/sparse hook (default OFF)
    struct {
        int                  mode;                /* 0=off, 1=shadow, 2=sparse */
        int                  model_eligible;      /* 1 iff homogeneous pure-GQA full-attn model */
        int                  approx_state;        /* 1 once any sparse attention step ran (forbids exact checkpoint publish) */
        float                budget;              /* [0.10, 1.00], default 0.20 */
        int                  stride;              /* scored-layer stride, default 6 */
        uint32_t             pin_sink;            /* default 4 */
        uint32_t             pin_recent;          /* default 8 */
        uint32_t             log_every;           /* shadow log cadence (decode steps), default 64 */
        int                  n_layers;            /* allocated per-layer table length (= M.spec.nl) */
        uint32_t             kv_gen;              /* global monotonic generation (never 0) */
        uint32_t            *layer_gen;           /* [n_layers] per-layer generation tag */
        int                 *layer_hw;            /* [n_layers] committed KV high-water token count */
        uint32_t            *layer_cap_pages;     /* [n_layers] allocated page summary capacity */
        float              **summaries;           /* [n_layers][cap_pages * 2 * NKV * HD] FP32 [kmin|kmax] */
        TriPiKvPageMeta    **page_meta;           /* [n_layers][cap_pages] */
        float               *q_pool_buf;          /* [NKV * HD] */
        float               *scores_buf;          /* [scratch_pages] */
        uint32_t            *active_pages;        /* [scratch_pages] */
        uint32_t            *own_pages;           /* [scratch_pages] (shadow cross-layer overlap) */
        uint32_t             scratch_pages;
        uint32_t             active_n_pages;
        uint32_t             active_seq_len;
        int                  active_scored_layer;
        uint64_t             score_calls;
        double               sum_score_us;
        double               max_score_us;
        uint64_t             shadow_steps;
        uint64_t             shadow_evals;
        double               sum_min_mass;
        double               sum_p5_mass;
        double               sum_med_mass;
        float                worst_min_mass;
        uint64_t             overlap_evals;
        double               sum_jaccard;
        double               sum_recall;
        float                min_jaccard;
        uint64_t             sparse_calls;
    } kv_page;
} V2Moe;

#define V2_SPEC_MAX_M 64
#define V2_LOOPRES_MAX_LOOPS 16
#define V2_LOOPRES_MAX_BANK  256
#define V2_LOOPRES_DEF_CAP   64

struct TriPiV2MoeCtx {
    V2Moe                 moe;
    V2ActBuf              act_buf;
    int                   next_kv_type;
    int                   next_kv_win;
    int                   next_kv_sinks;
    TriPiStreamStore     *stream_store;
    TriPiStreamPolicy    *stream_policy;
    int                   stream_prefetch_mode;
    int                   stream_prefill_bypass;
    int                   stream_last_err;
    FILE                 *trace_fp;
    int32_t               pf_pred_ids[128][32];
    int32_t               pf_pred_cnt[128];
    uint64_t              pf_pred_total;
    uint64_t              pf_pred_hits;
    uint64_t              pf_actual_total;
    TriPiTransitionEntry *trans_table;
    int                   trans_nl;
    int                   trans_ne;
    int                   trans_k;
    uint16_t              trans_min_prob_q15;
    void                 *slots_buf; /* V2MoeStateSlot[MOE_MAX_SLOTS] */
    void                 *mtp_buf;   /* V2MoeMtp */
    float                *mid_f32_buf;    /* [32 * mid_cap_ff] per-instance M=1 MoE scratch */
    TriPiQ8KBlock        *mid_q8k_buf;    /* [32 * mid_q8k_stride] */
    TriPiQ80Block        *mid_q80_buf;    /* [32 * mid_q80_stride] */
    int                   mid_cap_ff;
    int                   mid_q8k_stride;
    int                   mid_q80_stride;
};

static struct TriPiV2MoeCtx g_default_moe_ctx = { .stream_prefill_bypass = 1 };
static _Thread_local struct TriPiV2MoeCtx *g_cur_moe_ctx = &g_default_moe_ctx;

#define M                     (g_cur_moe_ctx->moe)
#define V2_MOE_NEXT_KV_TYPE   (g_cur_moe_ctx->next_kv_type)
#define V2_MOE_NEXT_KV_WIN    (g_cur_moe_ctx->next_kv_win)
#define V2_MOE_NEXT_KV_SINKS  (g_cur_moe_ctx->next_kv_sinks)
#define M_STREAM_STORE        (g_cur_moe_ctx->stream_store)
#define M_STREAM_POLICY       (g_cur_moe_ctx->stream_policy)
#define M_STREAM_PREFETCH_MODE  (g_cur_moe_ctx->stream_prefetch_mode)
#define M_STREAM_PREFILL_BYPASS (g_cur_moe_ctx->stream_prefill_bypass)
#define M_STREAM_LAST_ERR     (g_cur_moe_ctx->stream_last_err)
#define M_TRACE_FP            (g_cur_moe_ctx->trace_fp)
#define M_PF_PRED_IDS         (g_cur_moe_ctx->pf_pred_ids)
#define M_PF_PRED_CNT         (g_cur_moe_ctx->pf_pred_cnt)
#define M_PF_PRED_TOTAL       (g_cur_moe_ctx->pf_pred_total)
#define M_PF_PRED_HITS        (g_cur_moe_ctx->pf_pred_hits)
#define M_PF_ACTUAL_TOTAL     (g_cur_moe_ctx->pf_actual_total)
#define M_TRANS_TABLE         (g_cur_moe_ctx->trans_table)
#define M_TRANS_NL            (g_cur_moe_ctx->trans_nl)
#define M_TRANS_NE            (g_cur_moe_ctx->trans_ne)
#define M_TRANS_K             (g_cur_moe_ctx->trans_k)
#define M_TRANS_MIN_PROB_Q15  (g_cur_moe_ctx->trans_min_prob_q15)

void tripi_v2_moe_slot_free_all(void);

#define V2_KV_PAGE_MODE_OFF    0
#define V2_KV_PAGE_MODE_SHADOW 1
#define V2_KV_PAGE_MODE_SPARSE 2

static int v2_kv_page_parse_float_env(const char *name, float def_val, float min_val, float max_val, float *out) {
    const char *s = getenv(name);
    if (!s || !s[0]) { *out = def_val; return 0; }
    char *end = NULL;
    float v = strtof(s, &end);
    if (end == s || (end && *end != '\0') || !isfinite(v) || v < min_val || v > max_val) {
        fprintf(stderr, "[kv-page] invalid %s='%s' (expected [%g, %g]); disabling KV-page scoring fail-closed\n",
                name, s, (double)min_val, (double)max_val);
        return -1;
    }
    *out = v;
    return 0;
}

static int v2_kv_page_parse_int_env(const char *name, int def_val, int min_val, int max_val, int *out) {
    const char *s = getenv(name);
    if (!s || !s[0]) { *out = def_val; return 0; }
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || (end && *end != '\0') || v < (long)min_val || v > (long)max_val) {
        fprintf(stderr, "[kv-page] invalid %s='%s' (expected [%d, %d]); disabling KV-page scoring fail-closed\n",
                name, s, min_val, max_val);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static inline void v2_kv_page_bump_gen(uint32_t *g) {
    if (++(*g) == 0u) *g = 1u;
}

static int v2_moe_kv_page_check_model_eligible(void) {
    if (M.spec.nl <= 0 || M.spec.num_loops > 1 || M.loopres_active) return 0;
    if (M.spec.NH <= 0 || M.spec.NKV <= 0 || (M.spec.NH % M.spec.NKV) != 0) return 0;
    if (M.spec.HD <= 0 || (M.spec.HD & 7) != 0) return 0;
    if (M.kv_ring_cap != 0 || M.kv_window != 0 || M.kv_sinks != 0 || M.swa_ring_cap != 0) return 0;
    if (M.kv_type != 0 && !(M.kv_type == 1 && (M.spec.HD % 32) == 0)) return 0;
    for (int l = 0; l < M.spec.nl; l++) {
        if (M.layers[l].is_conv != 0 || M.layers[l].is_swa != 0) return 0;
    }
    return 1;
}

static void v2_moe_kv_page_log_shadow(const char *tag) {
    if (M.kv_page.shadow_evals == 0u) return;
    const double inv_e = 1.0 / (double)M.kv_page.shadow_evals;
    const double avg_us = (M.kv_page.score_calls > 0u)
        ? (M.kv_page.sum_score_us / (double)M.kv_page.score_calls) : 0.0;
    const double avg_jac = (M.kv_page.overlap_evals > 0u)
        ? (M.kv_page.sum_jaccard / (double)M.kv_page.overlap_evals) : 1.0;
    const double avg_rec = (M.kv_page.overlap_evals > 0u)
        ? (M.kv_page.sum_recall / (double)M.kv_page.overlap_evals) : 1.0;
    fprintf(stderr,
            "[kv-page-shadow:%s] evals=%llu steps=%llu budget=%.2f stride=%d pins=%u/%u "
            "mass(worst_min=%.4f avg_min=%.4f avg_p5=%.4f avg_med=%.4f) "
            "overlap(n=%llu jac_avg=%.4f jac_min=%.4f rec_avg=%.4f) "
            "score_us(n=%llu avg=%.1f max=%.1f)\n",
            tag,
            (unsigned long long)M.kv_page.shadow_evals,
            (unsigned long long)M.kv_page.shadow_steps,
            (double)M.kv_page.budget,
            M.kv_page.stride,
            M.kv_page.pin_sink,
            M.kv_page.pin_recent,
            (double)M.kv_page.worst_min_mass,
            M.kv_page.sum_min_mass * inv_e,
            M.kv_page.sum_p5_mass * inv_e,
            M.kv_page.sum_med_mass * inv_e,
            (unsigned long long)M.kv_page.overlap_evals,
            avg_jac,
            (double)M.kv_page.min_jaccard,
            avg_rec,
            (unsigned long long)M.kv_page.score_calls,
            avg_us,
            M.kv_page.max_score_us);
}

static void v2_moe_kv_page_init_from_env(void) {
    memset(&M.kv_page, 0, sizeof(M.kv_page));
    M.kv_page.active_scored_layer = -1;
    M.kv_page.worst_min_mass = 1.0f;
    M.kv_page.min_jaccard = 1.0f;
    M.kv_page.kv_gen = 1u;

    const char *ms = getenv("TRIPI_KV_PAGE_MODE");
    if (!ms || !ms[0] || strcmp(ms, "0") == 0 || strcmp(ms, "off") == 0 ||
        strcmp(ms, "OFF") == 0 || strcmp(ms, "none") == 0 || strcmp(ms, "false") == 0) {
        return; /* Default OFF: zero overhead, zero allocations */
    }
    int mode = V2_KV_PAGE_MODE_OFF;
    if (strcmp(ms, "shadow") == 0 || strcmp(ms, "SHADOW") == 0) {
        mode = V2_KV_PAGE_MODE_SHADOW;
    } else if (strcmp(ms, "sparse") == 0 || strcmp(ms, "SPARSE") == 0) {
        mode = V2_KV_PAGE_MODE_SPARSE;
    } else {
        fprintf(stderr, "[kv-page] unknown TRIPI_KV_PAGE_MODE='%s' (expected off|shadow|sparse); disabled\n", ms);
        return;
    }

    float budget = 0.20f;
    int stride = 6, pin_sink = 4, pin_recent = 8, log_every = 64;
    if (v2_kv_page_parse_float_env("TRIPI_KV_PAGE_BUDGET", 0.20f, 0.10f, 1.00f, &budget) != 0 ||
        v2_kv_page_parse_int_env("TRIPI_KV_PAGE_STRIDE", 6, 1, 128, &stride) != 0 ||
        v2_kv_page_parse_int_env("TRIPI_KV_PAGE_PIN_SINK", 4, 0, 1024, &pin_sink) != 0 ||
        v2_kv_page_parse_int_env("TRIPI_KV_PAGE_PIN_RECENT", 8, 0, 1024, &pin_recent) != 0 ||
        v2_kv_page_parse_int_env("TRIPI_KV_PAGE_LOG_EVERY", 64, 1, 1000000, &log_every) != 0) {
        return; /* Fail-closed OFF */
    }

    M.kv_page.mode = mode;
    M.kv_page.model_eligible = v2_moe_kv_page_check_model_eligible();
    M.kv_page.budget = budget;
    M.kv_page.stride = stride;
    M.kv_page.pin_sink = (uint32_t)pin_sink;
    M.kv_page.pin_recent = (uint32_t)pin_recent;
    M.kv_page.log_every = (uint32_t)log_every;
}

static void v2_moe_kv_page_invalidate_layer(int l) {
    if (M.kv_page.mode == V2_KV_PAGE_MODE_OFF) return;
    if (l >= 0 && l < M.kv_page.n_layers) {
        if (M.kv_page.layer_gen) v2_kv_page_bump_gen(&M.kv_page.layer_gen[l]);
        if (M.kv_page.layer_hw)  M.kv_page.layer_hw[l] = 0;
    }
    M.kv_page.active_scored_layer = -1;
}

static void v2_moe_kv_page_invalidate_all(void) {
    if (M.kv_page.mode == V2_KV_PAGE_MODE_OFF) return;
    v2_kv_page_bump_gen(&M.kv_page.kv_gen);
    for (int l = 0; l < M.kv_page.n_layers; l++) {
        if (M.kv_page.layer_gen) v2_kv_page_bump_gen(&M.kv_page.layer_gen[l]);
        if (M.kv_page.layer_hw)  M.kv_page.layer_hw[l] = 0;
    }
    M.kv_page.active_scored_layer = -1;
    M.kv_page.active_n_pages = 0u;
    M.kv_page.active_seq_len = 0u;
}

static void v2_moe_kv_page_reset_state(void) {
    M.kv_page.approx_state = 0;
    v2_moe_kv_page_invalidate_all();
}

static void v2_moe_kv_page_free(void) {
    if (M.kv_page.mode == V2_KV_PAGE_MODE_SHADOW && M.kv_page.shadow_evals > 0u) {
        v2_moe_kv_page_log_shadow("final");
    }
    if (M.kv_page.summaries) {
        for (int l = 0; l < M.kv_page.n_layers; l++) free(M.kv_page.summaries[l]);
        free(M.kv_page.summaries);
    }
    if (M.kv_page.page_meta) {
        for (int l = 0; l < M.kv_page.n_layers; l++) free(M.kv_page.page_meta[l]);
        free(M.kv_page.page_meta);
    }
    free(M.kv_page.layer_gen);
    free(M.kv_page.layer_hw);
    free(M.kv_page.layer_cap_pages);
    free(M.kv_page.q_pool_buf);
    free(M.kv_page.scores_buf);
    free(M.kv_page.active_pages);
    free(M.kv_page.own_pages);
    memset(&M.kv_page, 0, sizeof(M.kv_page));
    M.kv_page.active_scored_layer = -1;
}

/* Internal (non-exported, local under libtripi_v2.map) query for exact prefix
 * checkpoint publishers: returns 1 when the current MoE context has executed
 * approximate sparse KV-page attention and must NOT be saved as an exact checkpoint. */
int v2_moe_kv_page_is_approx(void) {
    return (M.active && M.kv_page.approx_state != 0) ? 1 : 0;
}

static int v2_moe_kv_page_ensure_tables(void) {
    if (M.kv_page.summaries && M.kv_page.page_meta && M.kv_page.layer_gen &&
        M.kv_page.layer_hw && M.kv_page.layer_cap_pages && M.kv_page.q_pool_buf) {
        return 0;
    }
    const int nl = M.spec.nl;
    const size_t E = (size_t)M.spec.NKV * (size_t)M.spec.HD;
    if (nl <= 0 || E == 0u) return -1;
    uint32_t *lg = (uint32_t *)calloc((size_t)nl, sizeof(uint32_t));
    int *lhw = (int *)calloc((size_t)nl, sizeof(int));
    uint32_t *lcap = (uint32_t *)calloc((size_t)nl, sizeof(uint32_t));
    float **sums = (float **)calloc((size_t)nl, sizeof(float *));
    TriPiKvPageMeta **metas = (TriPiKvPageMeta **)calloc((size_t)nl, sizeof(TriPiKvPageMeta *));
    float *qpb = (float *)v2_aligned_alloc(E * sizeof(float));
    if (!lg || !lhw || !lcap || !sums || !metas || !qpb) {
        free(lg); free(lhw); free(lcap); free(sums); free(metas); free(qpb);
        return -1;
    }
    for (int l = 0; l < nl; l++) lg[l] = M.kv_page.kv_gen ? M.kv_page.kv_gen : 1u;
    M.kv_page.layer_gen       = lg;
    M.kv_page.layer_hw        = lhw;
    M.kv_page.layer_cap_pages = lcap;
    M.kv_page.summaries       = sums;
    M.kv_page.page_meta       = metas;
    M.kv_page.q_pool_buf      = qpb;
    M.kv_page.n_layers        = nl;
    return 0;
}

static int v2_moe_kv_page_ensure_layer_pages(int l, uint32_t need_pages) {
    if (v2_moe_kv_page_ensure_tables() != 0) return -1;
    if (l < 0 || l >= M.kv_page.n_layers) return -1;
    const uint32_t max_pages = (uint32_t)(M.spec.tmax / (int)TRIPI_KV_PAGE_TOKENS);
    if (need_pages == 0u) return 0;
    if (need_pages > max_pages) return -1;

    if (need_pages > M.kv_page.scratch_pages) {
        uint32_t nc = M.kv_page.scratch_pages ? M.kv_page.scratch_pages : 256u;
        while (nc < need_pages) {
            if (nc > max_pages / 2u) { nc = max_pages; break; }
            nc *= 2u;
        }
        if (nc > max_pages) nc = max_pages;
        float *ns = (float *)v2_aligned_alloc((size_t)nc * sizeof(float));
        uint32_t *na = (uint32_t *)v2_aligned_alloc((size_t)nc * sizeof(uint32_t));
        uint32_t *no = (M.kv_page.mode == V2_KV_PAGE_MODE_SHADOW)
            ? (uint32_t *)v2_aligned_alloc((size_t)nc * sizeof(uint32_t)) : NULL;
        if (!ns || !na || (M.kv_page.mode == V2_KV_PAGE_MODE_SHADOW && !no)) {
            free(ns); free(na); free(no);
            return -1;
        }
        if (M.kv_page.active_pages && M.kv_page.active_n_pages > 0u && M.kv_page.active_n_pages <= M.kv_page.scratch_pages) {
            memcpy(na, M.kv_page.active_pages, (size_t)M.kv_page.active_n_pages * sizeof(uint32_t));
        }
        free(M.kv_page.scores_buf);
        free(M.kv_page.active_pages);
        free(M.kv_page.own_pages);
        M.kv_page.scores_buf = ns;
        M.kv_page.active_pages = na;
        M.kv_page.own_pages = no;
        M.kv_page.scratch_pages = nc;
    }

    if (need_pages > M.kv_page.layer_cap_pages[l]) {
        uint32_t old_cap = M.kv_page.layer_cap_pages[l];
        uint32_t nc = old_cap ? old_cap : 256u;
        while (nc < need_pages) {
            if (nc > max_pages / 2u) { nc = max_pages; break; }
            nc *= 2u;
        }
        if (nc > max_pages) nc = max_pages;
        const size_t stride = 2u * (size_t)M.spec.NKV * (size_t)M.spec.HD;
        if (stride == 0u || (size_t)nc > SIZE_MAX / (stride * sizeof(float))) return -1;
        float *new_sum = (float *)v2_aligned_alloc((size_t)nc * stride * sizeof(float));
        TriPiKvPageMeta *new_meta = (TriPiKvPageMeta *)calloc((size_t)nc, sizeof(TriPiKvPageMeta));
        if (!new_sum || !new_meta) {
            free(new_sum);
            free(new_meta);
            return -1;
        }
        if (old_cap > 0u && M.kv_page.summaries[l] && M.kv_page.page_meta[l]) {
            memcpy(new_sum, M.kv_page.summaries[l], (size_t)old_cap * stride * sizeof(float));
            memcpy(new_meta, M.kv_page.page_meta[l], (size_t)old_cap * sizeof(TriPiKvPageMeta));
        }
        free(M.kv_page.summaries[l]);
        free(M.kv_page.page_meta[l]);
        M.kv_page.summaries[l] = new_sum;
        M.kv_page.page_meta[l] = new_meta;
        M.kv_page.layer_cap_pages[l] = nc;
    }
    return 0;
}

static void v2_moe_kv_page_note_kv_write(int l, int pos0, int n) {
    if (M.kv_page.mode == V2_KV_PAGE_MODE_OFF) return;
    if (l < 0 || pos0 < 0 || n <= 0) return;

    /* Unconditionally clear approximate-state flag when a fresh non-verify sequence starts at pos0 == 0. */
    if (!M.in_verify && !M.spec_capture && pos0 == 0 && l == 0) {
        M.kv_page.approx_state = 0;
    }

    /* Speculative verify writes are uncommitted: invalidate any touched pages without advancing high-water. */
    if (M.in_verify || M.gdn_spec_active || M.spec_capture) {
        if (l < M.kv_page.n_layers && M.kv_page.page_meta && M.kv_page.page_meta[l]) {
            uint32_t first_p = (uint32_t)(pos0 / (int)TRIPI_KV_PAGE_TOKENS);
            uint32_t cap = M.kv_page.layer_cap_pages[l];
            for (uint32_t p = first_p; p < cap; p++) {
                M.kv_page.page_meta[l][p].valid_tokens = 0u;
                M.kv_page.page_meta[l][p].page_gen = 0u;
            }
        }
        M.kv_page.active_scored_layer = -1;
        return;
    }

    if (!M.kv_page.layer_hw || l >= M.kv_page.n_layers) return;

    if (pos0 < M.kv_page.layer_hw[l]) {
        if (pos0 == 0) {
            v2_kv_page_bump_gen(&M.kv_page.layer_gen[l]);
        } else if (M.kv_page.page_meta && M.kv_page.page_meta[l]) {
            uint32_t first_p = (uint32_t)(pos0 / (int)TRIPI_KV_PAGE_TOKENS);
            uint32_t cap = M.kv_page.layer_cap_pages[l];
            for (uint32_t p = first_p; p < cap; p++) {
                M.kv_page.page_meta[l][p].valid_tokens = 0u;
                M.kv_page.page_meta[l][p].page_gen = 0u;
            }
        }
        M.kv_page.active_scored_layer = -1;
    }
    M.kv_page.layer_hw[l] = pos0 + n;
}

static int v2_moe_kv_page_sync_and_select(
    int l, const float *q_m1, uint32_t n_full, int use_own_buf,
    TriPiKvPageSelectStats *out_stats, double *out_score_us
) {
    if (v2_moe_kv_page_ensure_layer_pages(l, n_full) != 0) return -1;
    uint32_t *out_ids = use_own_buf ? M.kv_page.own_pages : M.kv_page.active_pages;
    if (!out_ids || M.kv_page.scratch_pages < n_full) return -1;
    if (M.kv_page.layer_hw && M.kv_page.layer_hw[l] < (int)(n_full * TRIPI_KV_PAGE_TOKENS)) {
        M.kv_page.layer_hw[l] = (int)(n_full * TRIPI_KV_PAGE_TOKENS);
    }

    const uint32_t NH = (uint32_t)M.spec.NH;
    const uint32_t NKV = (uint32_t)M.spec.NKV;
    const uint32_t HD = (uint32_t)M.spec.HD;
    const size_t E = (size_t)NKV * (size_t)HD;
    const size_t stride = 2u * E;
    const size_t kv_rb = v2_kv_row_bytes(M.spec.NKV, M.spec.HD, M.kv_type);
    const uint32_t cur_gen = M.kv_page.layer_gen[l];
    float *sum_base = M.kv_page.summaries[l];
    TriPiKvPageMeta *meta = M.kv_page.page_meta[l];

    /* Incrementally build summaries ONLY for committed full 16-token pages. */
    for (uint32_t p = 0u; p < n_full; p++) {
        if (meta[p].page_gen == cur_gen && meta[p].valid_tokens == TRIPI_KV_PAGE_TOKENS) {
            continue;
        }
        const uint8_t *k_page = M.k_cache[l] + (size_t)p * (size_t)TRIPI_KV_PAGE_TOKENS * kv_rb;
        float *kmin = sum_base + (size_t)p * stride;
        float *kmax = kmin + E;
        int rc = (M.kv_type == 0)
            ? tripi_kv_page_summarize_f16((const uint16_t *)k_page, TRIPI_KV_PAGE_TOKENS, NKV, HD, kmin, kmax)
            : tripi_kv_page_summarize_q8_0(k_page, TRIPI_KV_PAGE_TOKENS, NKV, HD, kmin, kmax);
        if (rc != TRIPI_KV_PAGE_OK) {
            meta[p].valid_tokens = 0u;
            meta[p].page_gen = 0u;
            return -1;
        }
        meta[p].valid_tokens = TRIPI_KV_PAGE_TOKENS;
        meta[p].page_gen = cur_gen;
    }

    double t0_us = v2_now_ms() * 1000.0;
    if (tripi_kv_page_pool_query_gqa_m1(q_m1, NH, NKV, HD, M.kv_page.q_pool_buf) != TRIPI_KV_PAGE_OK) return -1;
    if (tripi_kv_page_score_f32(M.kv_page.q_pool_buf, sum_base, n_full, NKV, HD, M.kv_page.scores_buf) != TRIPI_KV_PAGE_OK) return -1;
    if (tripi_kv_page_select_full(
            M.kv_page.scores_buf, n_full, M.kv_page.budget,
            M.kv_page.pin_sink, M.kv_page.pin_recent,
            out_ids, M.kv_page.scratch_pages, out_stats) != TRIPI_KV_PAGE_OK) {
        return -1;
    }
    if (out_score_us) *out_score_us = v2_now_ms() * 1000.0 - t0_us;
    return 0;
}

static void v2_moe_kv_page_run_attn(
    int l, int l_w, const TriPiMoeLayer *L, int n, V2AttnCtx *ac, int ss_mode
) {
    /* Fail-closed Wave 7B eligibility checks: fall back to dense if ANY guard fails. */
    if (!M.kv_page.model_eligible || n != 1 || ac->attn_mode != 0 || ss_mode != 0 ||
        M.in_verify || M.gdn_spec_active || M.spec_capture ||
        M.ss_has_pos_ids || M.ss_has_gdn_parents || M.ss_lora_active ||
        M.loopres_active || M.spec.num_loops > 1 ||
        l < 0 || l >= M.spec.nl || l != l_w ||
        L->is_conv != 0 || L->is_swa != 0 ||
        ac->swa_window != 0 || ac->kv_sinks != 0 || ac->kv_ring_cap != 0 || ac->kv_ring_sinks != 0 ||
        M.kv_ring_cap != 0 || M.kv_window != 0 || M.kv_sinks != 0 ||
        (ac->kv_type != 0 && ac->kv_type != 1) ||
        (ac->kv_type == 1 && (ac->HD % 32) != 0) ||
        ac->pos0 < 0 || ac->pos0 >= M.kv_phys_cap || ac->pos0 >= M.spec.tmax) {
        v2_run_attn(ac);
        return;
    }

    const uint32_t seq_len = (uint32_t)ac->pos0 + 1u;
    const uint32_t n_full = seq_len / TRIPI_KV_PAGE_TOKENS;
    if (n_full == 0u) {
        v2_run_attn(ac);
        return;
    }

    const int stride = M.kv_page.stride;
    const int group_anchor = l - (l % stride);
    const int is_scored = (l == group_anchor);

    if (M.kv_page.mode == V2_KV_PAGE_MODE_SHADOW) {
        /* Shadow mode ALWAYS runs unchanged dense attention. */
        v2_run_attn(ac);
        if (is_scored) {
            TriPiKvPageSelectStats st;
            double sc_us = 0.0;
            if (v2_moe_kv_page_sync_and_select(l, ac->q_all, n_full, 0, &st, &sc_us) != 0) {
                M.kv_page.active_scored_layer = -1;
                return;
            }
            M.kv_page.active_scored_layer = l;
            M.kv_page.active_seq_len = seq_len;
            M.kv_page.active_n_pages = st.n_selected;
            M.kv_page.score_calls++;
            M.kv_page.sum_score_us += sc_us;
            if (sc_us > M.kv_page.max_score_us) M.kv_page.max_score_us = sc_us;
        }
        if (M.kv_page.active_scored_layer == group_anchor && M.kv_page.active_seq_len == seq_len) {
            TriPiKvPageRetainedMass rm;
            if (tripi_kv_page_measure_retained_mass(
                    ac->q_all, ac->k_cache, ac->kv_type, seq_len,
                    (uint32_t)ac->NH, (uint32_t)ac->NKV, (uint32_t)ac->HD, ac->scale,
                    M.kv_page.active_pages, M.kv_page.active_n_pages, NULL, &rm) == TRIPI_KV_PAGE_OK) {
                M.kv_page.shadow_evals++;
                M.kv_page.sum_min_mass += (double)rm.min_mass;
                M.kv_page.sum_p5_mass  += (double)rm.p5_mass;
                M.kv_page.sum_med_mass += (double)rm.median_mass;
                if (rm.min_mass < M.kv_page.worst_min_mass) M.kv_page.worst_min_mass = rm.min_mass;
            }
            if (!is_scored) {
                TriPiKvPageSelectStats own_st;
                if (v2_moe_kv_page_sync_and_select(l, ac->q_all, n_full, 1, &own_st, NULL) == 0 &&
                    M.kv_page.own_pages) {
                    TriPiKvPageOverlapStats ov;
                    if (tripi_kv_page_overlap(
                            M.kv_page.active_pages, M.kv_page.active_n_pages,
                            M.kv_page.own_pages, own_st.n_selected, &ov) == TRIPI_KV_PAGE_OK) {
                        M.kv_page.overlap_evals++;
                        M.kv_page.sum_jaccard += (double)ov.jaccard;
                        M.kv_page.sum_recall  += (double)ov.recall_a_in_b;
                        if (ov.jaccard < M.kv_page.min_jaccard) M.kv_page.min_jaccard = ov.jaccard;
                    }
                }
            }
            if (l == M.spec.nl - 1) {
                M.kv_page.shadow_steps++;
                if (M.kv_page.log_every > 0u && (M.kv_page.shadow_steps % M.kv_page.log_every) == 0u) {
                    v2_moe_kv_page_log_shadow("step");
                }
            }
        }
        return;
    }

    /* V2_KV_PAGE_MODE_SPARSE */
    if (is_scored) {
        TriPiKvPageSelectStats st;
        double sc_us = 0.0;
        if (v2_moe_kv_page_sync_and_select(l, ac->q_all, n_full, 0, &st, &sc_us) != 0) {
            M.kv_page.active_scored_layer = -1;
            v2_run_attn(ac);
            return;
        }
        M.kv_page.active_scored_layer = l;
        M.kv_page.active_seq_len = seq_len;
        M.kv_page.active_n_pages = st.n_selected;
        M.kv_page.score_calls++;
        M.kv_page.sum_score_us += sc_us;
        if (sc_us > M.kv_page.max_score_us) M.kv_page.max_score_us = sc_us;
    } else if (M.kv_page.active_scored_layer != group_anchor || M.kv_page.active_seq_len != seq_len) {
        v2_run_attn(ac);
        return;
    }

    if (v2_run_attn_m1_paged(ac, M.kv_page.active_pages, M.kv_page.active_n_pages) != 0) {
        v2_run_attn(ac);
        return;
    }
    M.kv_page.sparse_calls++;
    /* Mark context approximate so exact prefix checkpoints NEVER publish sparse state. */
    M.kv_page.approx_state = 1;
}

static inline int v2_moe_nl_mem(void) {
    return (M.nl_mem > 0) ? M.nl_mem : M.spec.nl;
}

static inline int v2_moe_layer_has_kv(int is_conv) {
    return (is_conv == 0 || is_conv == 3);
}

static inline int v2_moe_layer_kv_cap(const TriPiMoeLayer *L) {
    if (L->is_swa) return (M.swa_ring_cap > 0) ? M.swa_ring_cap : M.spec.tmax;
    return M.kv_phys_cap;
}

static inline int v2_moe_layer_rcap(const TriPiMoeLayer *L) {
    return L->is_swa ? M.swa_ring_cap : M.kv_ring_cap;
}

static inline int v2_moe_layer_rsinks(const TriPiMoeLayer *L) {
    return L->is_swa ? 0 : M.kv_ring_sinks;
}

static inline int v2_moe_phys_layer(int il_mem) {
    if (il_mem < M.spec.nl) return il_mem;
    if (M.loopres_active && il_mem < M.nl_mem) {
        const int core_len = M.loopres_spec.loop_end - M.loopres_spec.loop_start;
        return M.loopres_spec.loop_start + ((il_mem - M.spec.nl) % core_len);
    }
    if (M.spec.num_loops > 1 && il_mem < M.nl_mem) {
        return il_mem % M.spec.nl;
    }
    return il_mem;
}

static inline int v2_moe_loopres_mem_layer(int il, int pass_idx) {
    if (pass_idx <= 1 || !M.loopres_active) return il;
    const int core_len = M.loopres_spec.loop_end - M.loopres_spec.loop_start;
    return M.spec.nl + (pass_idx - 2) * core_len + (il - M.loopres_spec.loop_start);
}

static void v2_moe_free_spec_and_snap(int n_slots) {
    if (M.conv_snap) {
        for (int l = 0; l < n_slots; l++) free(M.conv_snap[l]);
        free(M.conv_snap);
        M.conv_snap = NULL;
    }
    if (M.gdn_snap) {
        for (int l = 0; l < n_slots; l++) free(M.gdn_snap[l]);
        free(M.gdn_snap);
        M.gdn_snap = NULL;
    }
    if (M.spec_conv_in) {
        for (int l = 0; l < n_slots; l++) {
            free(M.spec_conv_in[l]);
            if (M.spec_gdn_qkv)   free(M.spec_gdn_qkv[l]);
            if (M.spec_gdn_alpha) free(M.spec_gdn_alpha[l]);
            if (M.spec_gdn_beta)  free(M.spec_gdn_beta[l]);
        }
        free(M.spec_conv_in);   M.spec_conv_in   = NULL;
        free(M.spec_gdn_qkv);   M.spec_gdn_qkv   = NULL;
        free(M.spec_gdn_alpha); M.spec_gdn_alpha = NULL;
        free(M.spec_gdn_beta);  M.spec_gdn_beta  = NULL;
    }
    M.spec_cap = 0;
    M.gdn_spec_active = 0;
    M.gdn_spec_written = 0;
    M.in_verify = 0;
    M.spec_capture = 0;
    M.next_verify_keep_rows = 0;
    M.spec_keep_rows = 0;
    M.spec_exact_replay = 0;
}

static void v2_loopres_free_buffers(void) {
    if (M.loopres_bank_v) {
        for (int i = 0; i < M.loopres_num_bank; i++) free(M.loopres_bank_v[i]);
        free(M.loopres_bank_v);
        M.loopres_bank_v = NULL;
    }
    if (M.loopres_bank_kn) {
        for (int i = 0; i < M.loopres_num_bank; i++) free(M.loopres_bank_kn[i]);
        free(M.loopres_bank_kn);
        M.loopres_bank_kn = NULL;
    }
    free(M.loopres_bank_n);  M.loopres_bank_n  = NULL;
    free(M.loopres_q_buf);   M.loopres_q_buf   = NULL;
    free(M.loopres_hc_norm); M.loopres_hc_norm = NULL;
    free(M.loopres_q_mid);   M.loopres_q_mid   = NULL;
    M.loopres_bank_cap = 0;
    M.loopres_num_bank = 0;
}

void tripi_v2_moe_set_next_kv_config(int kv_type, int window, int sinks) {
    V2_MOE_NEXT_KV_TYPE  = (kv_type == 1) ? 1 : 0;
    V2_MOE_NEXT_KV_WIN   = (window > 0) ? window : 0;
    V2_MOE_NEXT_KV_SINKS = (sinks > 0 && sinks < window) ? sinks : 0;
}

static inline void v2_moe_compute_kv_layout(int tmax, int max_pf, int window, int sinks,
                                            int *out_phys_cap, int *out_ring_cap, int *out_ring_sinks) {
    if (window > 0 && window + max_pf < tmax) {
        const int sk = (sinks > 0 && sinks < window) ? sinks : 0;
        *out_phys_cap = window + max_pf;
        *out_ring_cap = window + max_pf;
        *out_ring_sinks = sk;
    } else {
        *out_phys_cap = tmax;
        *out_ring_cap = 0;
        *out_ring_sinks = 0;
    }
}

static int v2_moe_realloc_kv_caches(int kv_type, int window, int sinks) {
    if (!M.active) return -1;
    const TriPiMoeSpec *s = &M.spec;
    if (kv_type != 0 && kv_type != 1) return -2;
    if (kv_type == 1 && (s->HD % 32) != 0) return -3;
    const int eff_win = (window > 0) ? window : 0;
    const int eff_sinks = (sinks > 0 && sinks < eff_win) ? sinks : 0;
    if (kv_type == M.kv_type && eff_win == M.kv_window && eff_sinks == M.kv_sinks) return 0;
    tripi_v2_moe_slot_free_all();
    int phys_cap = s->tmax, ring_cap = 0, ring_sinks = 0;
    v2_moe_compute_kv_layout(s->tmax, M.max_pf, eff_win, eff_sinks, &phys_cap, &ring_cap, &ring_sinks);
    const size_t rb = v2_kv_row_bytes(s->NKV, s->HD, kv_type);

    const int nl_mem = v2_moe_nl_mem();
    uint8_t **new_k = (uint8_t **)calloc((size_t)nl_mem, sizeof(uint8_t *));
    uint8_t **new_v = (uint8_t **)calloc((size_t)nl_mem, sizeof(uint8_t *));
    if (!new_k || !new_v) {
        free(new_k);
        free(new_v);
        return -4;
    }
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (!v2_moe_layer_has_kv(M.layers[pl].is_conv)) continue;
        const int cap_l = M.layers[pl].is_swa ? ((M.swa_ring_cap > 0) ? M.swa_ring_cap : s->tmax) : phys_cap;
        const size_t bytes_l = (size_t)cap_l * rb;
        uint8_t *nk = (uint8_t *)v2_aligned_alloc(bytes_l);
        uint8_t *nv = (uint8_t *)v2_aligned_alloc(bytes_l);
        if (!nk || !nv) {
            free(nk);
            free(nv);
            for (int j = 0; j < l; j++) {
                free(new_k[j]);
                free(new_v[j]);
            }
            free(new_k);
            free(new_v);
            return -4;
        }
        memset(nk, 0, bytes_l);
        memset(nv, 0, bytes_l);
        new_k[l] = nk;
        new_v[l] = nv;
    }
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (!v2_moe_layer_has_kv(M.layers[pl].is_conv)) continue;
        free(M.k_cache[l]);
        free(M.v_cache[l]);
        M.k_cache[l] = new_k[l];
        M.v_cache[l] = new_v[l];
    }
    free(new_k);
    free(new_v);
    M.kv_type = kv_type;
    M.kv_window = eff_win;
    M.kv_sinks = eff_sinks;
    M.kv_phys_cap = phys_cap;
    M.kv_ring_cap = ring_cap;
    M.kv_ring_sinks = ring_sinks;
    v2_moe_kv_page_reset_state();
    if (M.kv_page.mode != V2_KV_PAGE_MODE_OFF) {
        M.kv_page.model_eligible = v2_moe_kv_page_check_model_eligible();
    }
    return 0;
}

int tripi_v2_moe_configure_kv(int kv_type, int window, int sinks) {
    if (!M.active) {
        tripi_v2_moe_set_next_kv_config(kv_type, window, sinks);
        return 0;
    }
    return v2_moe_realloc_kv_caches(kv_type, window, sinks);
}

int tripi_v2_moe_get_kv_type(void) {
    return M.active ? M.kv_type : V2_MOE_NEXT_KV_TYPE;
}

uint64_t tripi_v2_moe_get_kv_bytes(void) {
    if (!M.active) return 0;
    const TriPiMoeSpec *s = &M.spec;
    const int nl_mem = v2_moe_nl_mem();
    const size_t rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    uint64_t total = 0;
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (v2_moe_layer_has_kv(M.layers[pl].is_conv) && M.k_cache[l] && M.v_cache[l]) {
            const int cap_l = v2_moe_layer_kv_cap(&M.layers[pl]);
            total += (uint64_t)cap_l * (uint64_t)rb * 2ULL;
        }
    }
    return total;
}

static inline int v2_active_topk(void) {
    if (M.topk_override > 0 && M.topk_override <= M.spec.NE && M.topk_override <= 32) {
        return M.topk_override;
    }
    return M.spec.TOPK;
}

static uint16_t *v2_try_pack_exact_bf16(const float *src, size_t n_elems) {
    if (!src || n_elems == 0) return NULL;
    const uint32_t *u = (const uint32_t *)src;
    for (size_t i = 0; i < n_elems; i++) {
        if ((u[i] & 0xFFFFu) != 0u) return NULL;
    }
    uint16_t *dst = (uint16_t *)v2_aligned_alloc(n_elems * sizeof(uint16_t));
    if (!dst) return NULL;
    for (size_t i = 0; i < n_elems; i++) dst[i] = (uint16_t)(u[i] >> 16);
    return dst;
}

void tripi_v2_moe_slot_free_all(void);

static void v2_moe_free_partial(void) {
    v2_moe_kv_page_free();
    tripi_v2_moe_slot_free_all();
    const int nl_mem = v2_moe_nl_mem();
    v2_moe_free_spec_and_snap(nl_mem);
    v2_loopres_free_buffers();
    for (int l = 0; l < nl_mem; l++) {
        if (M.k_cache)        free(M.k_cache[l]);
        if (M.v_cache)        free(M.v_cache[l]);
        if (M.conv_state)     free(M.conv_state[l]);
        if (M.gdn_state)      free(M.gdn_state[l]);
        if (M.zaya_spec_qk)   free(M.zaya_spec_qk[l]);
        if (M.zaya_spec_vdel) free(M.zaya_spec_vdel[l]);
    }
    for (int l = 0; l < M.spec.nl; l++) {
        if (M.router_bf16) free(M.router_bf16[l]);
        if (M.cca_grp_f16) free(M.cca_grp_f16[l]);
    }
    free(M.k_cache); free(M.v_cache); free(M.conv_state); free(M.gdn_state); free(M.router_bf16);
    free(M.cca_grp_f16); free(M.zaya_spec_qk); free(M.zaya_spec_vdel);
    free(M.cca_qk_raw); free(M.cca_dw_out); free(M.cca_grp_out);
    free(M.zaya_router_state); free(M.zaya_router_tmp1); free(M.zaya_router_tmp2);
    free(M.aux_buf);
    free(M.conv_in); free(M.conv_mid); free(M.dense_gate); free(M.dense_up);
    free(M.gdn_qkv); free(M.gdn_z); free(M.gdn_alpha); free(M.gdn_beta); free(M.gdn_out); free(M.qg_buf);
    free(M.rope_cos); free(M.rope_sin);
    free(M.rope_cos_swa); free(M.rope_sin_swa);
    free(M.x_buf); free(M.h_buf); free(M.q_buf); free(M.k_buf); free(M.v_buf);
    free(M.attn_buf); free(M.o_buf); free(M.moe_out); free(M.router_in); free(M.router_logits);
    free(M.m_q8k); free(M.m_q80); free(M.thr_acc);
    free(M.moe_thr_out); free(M.moe_exp_tok); free(M.moe_exp_wt);
    free(M.npu_etok); free(M.npu_ek); free(M.npu_ewt);
    free(M.batch_top_ids); free(M.batch_top_wts);
    free(M.sm_mid_f32); free(M.sm_slot_out); free(M.sm_mid_q8k); free(M.sm_mid_q80);
    free(M.sm_xq_h); free(M.sm_xs_h); free(M.sm_xm_h);
    free(M.sm_xq_f); free(M.sm_xs_f); free(M.sm_xm_f);
    v2_moe_batch_scratch_free(&M.batch_scratch);
    free(M.tmp_h_buf); free(M.tmp_h2_buf);
    free(M.hdmd_layer_masks);
    for (int i = 0; i < M.hdmd_n_signs; i++) free(M.hdmd_sign_p[i]);
    free(M.hdmd_buf);
    free(M.ss_lora_a);
    free(M.ss_lora_b);
    free(M.ss_lora_mid);
    free(M.ss_lora_out);
    v2_lora_rt_free(&M.lora);
    free(M.layers);
    (void)tripi_v2_moe_set_transition_table(NULL, 0, 0, 0, 0);
    tripi_v2_moe_set_stream_store(NULL, 0, 1);
    free(g_cur_moe_ctx->mid_f32_buf); g_cur_moe_ctx->mid_f32_buf = NULL;
    free(g_cur_moe_ctx->mid_q8k_buf); g_cur_moe_ctx->mid_q8k_buf = NULL;
    free(g_cur_moe_ctx->mid_q80_buf); g_cur_moe_ctx->mid_q80_buf = NULL;
    g_cur_moe_ctx->mid_cap_ff = 0;
    g_cur_moe_ctx->mid_q8k_stride = 0;
    g_cur_moe_ctx->mid_q80_stride = 0;
    memset(&M, 0, sizeof(M));
}

int tripi_v2_moe_init(const TriPiMoeSpec *spec) {
    if (!spec || !spec->layers) return -1;
    if (spec->nl <= 0 || spec->H <= 0 || spec->H > V2_MAX_K || (spec->H & 3) != 0) return -1;
    if (spec->NE < 0 || spec->NE > 512 || spec->TOPK < 0 || spec->TOPK > 32) return -1;
    if (spec->NE > 0 && spec->TOPK > spec->NE) return -1;
    if (spec->NH <= 0 || spec->NKV <= 0 || (spec->NH % spec->NKV) != 0) return -1;
    if (spec->HD <= 0 || (spec->HD & 7) != 0 || spec->NH > V2_MAX_K / spec->HD) return -1;
    if (spec->FF < 0 || spec->FF > V2_MAX_K || spec->tmax <= 0 || spec->vocab <= 0) return -1;
    int has_gdn = 0;
    for (int l = 0; l < spec->nl; l++) {
        if (spec->layers[l].ff_exp < 0 || spec->layers[l].ff_exp > V2_MAX_K ||
            spec->layers[l].shexp_ff < 0 || spec->layers[l].shexp_ff > V2_MAX_K) return -1;
        if (spec->layers[l].is_conv == 2) has_gdn = 1;
    }
    if (has_gdn) {
        if (spec->gdn_dconv < 2) return -1;
        if (spec->gdn_nk <= 0 || spec->gdn_nv <= 0 || spec->gdn_dk <= 0 || spec->gdn_dv <= 0) return -1;
    } else if (spec->gdn_nv > 0 && spec->gdn_dconv < 1) {
        return -1;
    }
    if (spec->num_loops > V2_LOOPRES_MAX_LOOPS) return -1;
    tripi_v2_moe_free();
    M.spec = *spec;
    const int n_loops = (spec->num_loops > 1) ? spec->num_loops : 1;
    M.nl_mem = spec->nl * n_loops;
    M.layers = (TriPiMoeLayer *)malloc((size_t)spec->nl * sizeof(TriPiMoeLayer));
    if (!M.layers) goto fail;
    memcpy(M.layers, spec->layers, (size_t)spec->nl * sizeof(TriPiMoeLayer));
    M.spec.layers = M.layers;

    const int nl = spec->nl, nl_mem = M.nl_mem, H = spec->H, NH = spec->NH, NKV = spec->NKV, HD = spec->HD, tmax = spec->tmax;
    const int rot_dim = (spec->rope_dim > 0) ? spec->rope_dim : HD;
    if (rot_dim < 2 || (rot_dim & 1) != 0 || rot_dim > HD) goto fail;
    const int gdn_c = (spec->gdn_nv > 0) ? (2 * spec->gdn_nk * spec->gdn_dk + spec->gdn_nv * spec->gdn_dv) : 0;
    const int gdn_zdim = (spec->gdn_nv > 0) ? (spec->gdn_nv * spec->gdn_dv) : 0;
    M.shortconv_k_state = (spec->shortconv_l_cache > 1) ? (spec->shortconv_l_cache - 1) : 2;
    M.max_pf = 512;
    M.swa_ring_cap = (spec->swa_window > 0 && tmax > spec->swa_window + M.max_pf)
                     ? (spec->swa_window + M.max_pf) : 0;
    int has_cca = 0;
    for (int l = 0; l < nl; l++) if (M.layers[l].is_conv == 3) { has_cca = 1; break; }
    if (has_cca) {
        M.cca_qk_dim = (NH + NKV) * HD;
        M.cca_v_half = (NKV * HD) / 2;
        M.cca_state_floats = 2 * M.cca_qk_dim + M.cca_v_half;
    }
    M.kv_type = (V2_MOE_NEXT_KV_TYPE == 1 && (HD % 32) == 0) ? 1 : 0;
    M.kv_window = V2_MOE_NEXT_KV_WIN;
    M.kv_sinks  = (V2_MOE_NEXT_KV_SINKS > 0 && V2_MOE_NEXT_KV_SINKS < M.kv_window) ? V2_MOE_NEXT_KV_SINKS : 0;
    V2_MOE_NEXT_KV_TYPE = 0;
    V2_MOE_NEXT_KV_WIN = 0;
    V2_MOE_NEXT_KV_SINKS = 0;
    v2_moe_compute_kv_layout(tmax, M.max_pf, M.kv_window, M.kv_sinks, &M.kv_phys_cap, &M.kv_ring_cap, &M.kv_ring_sinks);
    M.k_cache     = (uint8_t  **)calloc((size_t)nl_mem, sizeof(uint8_t  *));
    M.v_cache     = (uint8_t  **)calloc((size_t)nl_mem, sizeof(uint8_t  *));
    M.conv_state  = (float    **)calloc((size_t)nl_mem, sizeof(float    *));
    M.gdn_state   = (float    **)calloc((size_t)nl_mem, sizeof(float    *));
    M.router_bf16 = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
    if (!M.k_cache || !M.v_cache || !M.conv_state || !M.gdn_state || !M.router_bf16) goto fail;
    if (has_cca) {
        M.cca_grp_f16    = (uint16_t **)calloc((size_t)nl, sizeof(uint16_t *));
        M.zaya_spec_qk   = (float    **)calloc((size_t)nl_mem, sizeof(float *));
        M.zaya_spec_vdel = (float    **)calloc((size_t)nl_mem, sizeof(float *));
        if (!M.cca_grp_f16 || !M.zaya_spec_qk || !M.zaya_spec_vdel) goto fail;
    }
    const size_t kv_rb = v2_kv_row_bytes(NKV, HD, M.kv_type);
    int max_dense_ff = spec->FF;
    const int cca_keep_f32 = (getenv("TRIPI_ZAYA_CCA_F32") && atoi(getenv("TRIPI_ZAYA_CCA_F32")) != 0);
    for (int l = 0; l < nl; l++) {
        if (!M.layers[l].is_dense_ffn && M.layers[l].router_w && spec->NE > 0) {
            const size_t r_rows = (spec->router_type == 1 && spec->router_hidden > 0)
                                  ? (size_t)spec->router_hidden : (size_t)spec->NE;
            M.router_bf16[l] = v2_try_pack_exact_bf16(M.layers[l].router_w, r_rows * (size_t)H);
        }
        if (M.layers[l].ff_exp > max_dense_ff) max_dense_ff = M.layers[l].ff_exp;
        if (M.layers[l].shexp_ff > max_dense_ff) max_dense_ff = M.layers[l].shexp_ff;
        if (has_cca && !cca_keep_f32 && M.layers[l].is_conv == 3 && M.layers[l].cca_conv_grp_w) {
            const size_t n_grp_el = (size_t)2 * (size_t)(NH + NKV) * (size_t)HD * (size_t)HD;
            M.cca_grp_f16[l] = (uint16_t *)v2_aligned_alloc(n_grp_el * sizeof(uint16_t));
            if (M.cca_grp_f16[l]) {
                v2_f32_to_f16_vec(M.layers[l].cca_conv_grp_w, (__fp16 *)M.cca_grp_f16[l], (int)n_grp_el);
            }
        }
    }
    if (max_dense_ff < 1) max_dense_ff = 1;
    M.max_dense_ff = max_dense_ff;
    for (int l = 0; l < nl_mem; l++) {
        const int pl = l % nl;
        if (M.layers[pl].is_conv == 1) {
            const size_t csz = (size_t)M.shortconv_k_state * (size_t)H * sizeof(float);
            M.conv_state[l] = (float *)v2_aligned_alloc(csz);
            if (!M.conv_state[l]) goto fail;
            memset(M.conv_state[l], 0, csz);
        } else if (M.layers[pl].is_conv == 2) {
            const size_t conv_bytes = (size_t)(spec->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
            const size_t gdn_bytes  = (size_t)spec->gdn_nv * (size_t)spec->gdn_dk * (size_t)spec->gdn_dv * sizeof(float);
            M.conv_state[l] = (float *)v2_aligned_alloc(conv_bytes);
            M.gdn_state[l]  = (float *)v2_aligned_alloc(gdn_bytes);
            if (!M.conv_state[l] || !M.gdn_state[l]) goto fail;
            memset(M.conv_state[l], 0, conv_bytes);
            memset(M.gdn_state[l], 0, gdn_bytes);
        } else {
            if (M.layers[pl].is_conv == 3) {
                const size_t csz = (size_t)M.cca_state_floats * sizeof(float);
                M.conv_state[l]     = (float *)v2_aligned_alloc(csz);
                M.zaya_spec_qk[l]   = (float *)v2_aligned_alloc((size_t)V2_SPEC_MAX_M * (size_t)M.cca_qk_dim * sizeof(float));
                M.zaya_spec_vdel[l] = (float *)v2_aligned_alloc((size_t)V2_SPEC_MAX_M * (size_t)M.cca_v_half * sizeof(float));
                if (!M.conv_state[l] || !M.zaya_spec_qk[l] || !M.zaya_spec_vdel[l]) goto fail;
                memset(M.conv_state[l], 0, csz);
            }
            const int cap_l = v2_moe_layer_kv_cap(&M.layers[pl]);
            if (cap_l <= 0 || (size_t)cap_l > SIZE_MAX / kv_rb) goto fail;
            const size_t kv_bytes_l = (size_t)cap_l * kv_rb;
            M.k_cache[l] = (uint8_t *)v2_aligned_alloc(kv_bytes_l);
            M.v_cache[l] = (uint8_t *)v2_aligned_alloc(kv_bytes_l);
            if (!M.k_cache[l] || !M.v_cache[l]) goto fail;
            memset(M.k_cache[l], 0, kv_bytes_l);
            memset(M.v_cache[l], 0, kv_bytes_l);
        }
    }
    if (has_cca) {
        M.cca_qk_raw  = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)M.cca_qk_dim * sizeof(float));
        M.cca_dw_out  = (float *)v2_aligned_alloc((size_t)(M.max_pf + 1) * (size_t)M.cca_qk_dim * sizeof(float));
        M.cca_grp_out = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)M.cca_qk_dim * sizeof(float));
        if (!M.cca_qk_raw || !M.cca_dw_out || !M.cca_grp_out) goto fail;
    }
    if (spec->router_type == 1 && spec->router_hidden > 0) {
        M.zaya_router_state = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)spec->router_hidden * sizeof(float));
        M.zaya_router_tmp1  = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)spec->router_hidden * sizeof(float));
        M.zaya_router_tmp2  = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)spec->router_hidden * sizeof(float));
        if (!M.zaya_router_state || !M.zaya_router_tmp1 || !M.zaya_router_tmp2) goto fail;
    }
    M.conv_in    = (float *)v2_aligned_alloc((size_t)M.max_pf * 3u * (size_t)H * sizeof(float));
    M.conv_mid   = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)H * sizeof(float));
    if (!M.conv_in || !M.conv_mid) goto fail;
    if (gdn_c > 0) {
        M.gdn_qkv   = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)gdn_c * sizeof(float));
        M.gdn_z     = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)(gdn_zdim > NH * HD ? gdn_zdim : NH * HD) * sizeof(float));
        M.gdn_alpha = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)spec->gdn_nv * sizeof(float));
        M.gdn_beta  = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)spec->gdn_nv * sizeof(float));
        M.gdn_out   = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)gdn_zdim * sizeof(float));
        if (!M.gdn_qkv || !M.gdn_z || !M.gdn_alpha || !M.gdn_beta || !M.gdn_out) goto fail;
    }
    if (spec->attn_q_gated) {
        if (spec->attn_q_gated == 1) {
            M.qg_buf = (float *)v2_aligned_alloc((size_t)M.max_pf * 2u * (size_t)NH * (size_t)HD * sizeof(float));
            if (!M.qg_buf) goto fail;
        }
        if (!M.gdn_z) {
            M.gdn_z = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
            if (!M.gdn_z) goto fail;
        }
    }
    M.dense_gate = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)max_dense_ff * sizeof(float));
    M.dense_up   = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)max_dense_ff * sizeof(float));
    M.rope_cos   = (float *)v2_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
    M.rope_sin   = (float *)v2_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
    if (!M.dense_gate || !M.dense_up || !M.rope_cos || !M.rope_sin) goto fail;
    v2_build_rope_table_ex(tmax, rot_dim, spec->rope_theta, spec->rope_freq_factors, M.rope_cos, M.rope_sin);
    if (spec->swa_window > 0 && spec->rope_theta_swa > 0.0f &&
        (spec->rope_theta_swa != spec->rope_theta || spec->rope_freq_factors != NULL)) {
        M.rope_cos_swa = (float *)v2_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
        M.rope_sin_swa = (float *)v2_aligned_alloc((size_t)tmax * (size_t)(rot_dim / 2) * sizeof(float));
        if (!M.rope_cos_swa || !M.rope_sin_swa) goto fail;
        v2_build_rope_table_ex(tmax, rot_dim, spec->rope_theta_swa, NULL, M.rope_cos_swa, M.rope_sin_swa);
    }

    const size_t nb256_h = (size_t)((H + 255) / 256);
    const size_t nb32_h  = (size_t)((H + 31)  / 32);
    M.x_buf     = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)H * sizeof(float));
    M.h_buf     = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)H * sizeof(float));
    M.q_buf     = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    M.k_buf     = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    M.v_buf     = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)NKV * (size_t)HD * sizeof(float));
    M.attn_buf  = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)NH * (size_t)HD * sizeof(float));
    M.o_buf     = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)H * sizeof(float));
    M.moe_out   = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)H * sizeof(float));
    M.router_in = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)H * sizeof(float));
    const int rlog_cols = (spec->NE > 0) ? (spec->NE + (spec->router_type == 1 ? 1 : 0)) : 1;
    M.router_logits = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)rlog_cols * sizeof(float));
    M.m_q8k     = (TriPiQ8KBlock *)v2_aligned_alloc((size_t)M.max_pf * nb256_h * sizeof(TriPiQ8KBlock));
    M.m_q80     = (TriPiQ80Block *)v2_aligned_alloc((size_t)M.max_pf * nb32_h  * sizeof(TriPiQ80Block));
    M.tmp_h_buf  = (float *)v2_aligned_alloc((size_t)H * sizeof(float));
    M.tmp_h2_buf = (float *)v2_aligned_alloc((size_t)H * sizeof(float));
    {
        const int acc_slots = (spec->TOPK > V2_MAX_THREADS) ? spec->TOPK : V2_MAX_THREADS;
        M.thr_acc   = (float *)v2_aligned_alloc((size_t)acc_slots * (size_t)H * sizeof(float));
    }
    if (!M.x_buf || !M.h_buf || !M.q_buf || !M.k_buf || !M.v_buf || !M.attn_buf ||
        !M.o_buf || !M.moe_out || !M.router_in || !M.router_logits || !M.m_q8k || !M.m_q80 ||
        !M.tmp_h_buf || !M.tmp_h2_buf || !M.thr_acc) {
        goto fail;
    }
    if (spec->NE > 0) {
        int max_exp_ff = 0;
        for (int l = 0; l < nl; l++) {
            if (!M.layers[l].is_dense_ffn && M.layers[l].ff_exp > max_exp_ff) max_exp_ff = M.layers[l].ff_exp;
        }
        if (max_exp_ff < 256) max_exp_ff = 256;
        M.sm_max_ff = max_exp_ff;
        const size_t nb256_f = (size_t)((max_exp_ff + 255) / 256);
        const size_t nb32_f  = (size_t)((max_exp_ff + 31)  / 32);
        const size_t top_cap = (size_t)M.max_pf * (size_t)(spec->TOPK > 32 ? spec->TOPK : 32);
        M.moe_thr_out   = (float   *)v2_aligned_alloc((size_t)V2_MAX_THREADS * (size_t)M.max_pf * (size_t)H * sizeof(float));
        M.moe_exp_tok   = (int32_t *)v2_aligned_alloc(top_cap * sizeof(int32_t));
        M.moe_exp_wt    = (float   *)v2_aligned_alloc(top_cap * sizeof(float));
        M.npu_etok      = (int32_t *)v2_aligned_alloc(top_cap * sizeof(int32_t));
        M.npu_ek        = (int32_t *)v2_aligned_alloc(top_cap * sizeof(int32_t));
        M.npu_ewt       = (float   *)v2_aligned_alloc(top_cap * sizeof(float));
        M.batch_top_ids = (int32_t *)v2_aligned_alloc(top_cap * sizeof(int32_t));
        M.batch_top_wts = (float   *)v2_aligned_alloc(top_cap * sizeof(float));
        M.sm_mid_f32    = (float   *)v2_aligned_alloc((size_t)V2_SM_MAX_SLOTS * (size_t)max_exp_ff * sizeof(float));
        M.sm_slot_out   = (float   *)v2_aligned_alloc((size_t)V2_SM_MAX_SLOTS * (size_t)H * sizeof(float));
        M.sm_mid_q8k    = (TriPiQ8KBlock *)v2_aligned_alloc((size_t)V2_SM_MAX_SLOTS * nb256_f * sizeof(TriPiQ8KBlock));
        M.sm_mid_q80    = (TriPiQ80Block *)v2_aligned_alloc((size_t)V2_SM_MAX_SLOTS * nb32_f  * sizeof(TriPiQ80Block));
        M.sm_xq_h       = (int8_t  *)v2_aligned_alloc((size_t)V2_SM_MAX_PAIRS * 2u * (size_t)H * sizeof(int8_t));
        M.sm_xs_h       = (float   *)v2_aligned_alloc((size_t)V2_SM_MAX_PAIRS * nb32_h * 4u * sizeof(float));
        M.sm_xm_h       = (float   *)v2_aligned_alloc((size_t)V2_SM_MAX_PAIRS * nb32_h * 4u * sizeof(float));
        M.sm_xq_f       = (int8_t  *)v2_aligned_alloc((size_t)V2_SM_MAX_PAIRS * 2u * (size_t)max_exp_ff * sizeof(int8_t));
        M.sm_xs_f       = (float   *)v2_aligned_alloc((size_t)V2_SM_MAX_PAIRS * nb32_f * 4u * sizeof(float));
        M.sm_xm_f       = (float   *)v2_aligned_alloc((size_t)V2_SM_MAX_PAIRS * nb32_f * 4u * sizeof(float));
        if (!M.moe_thr_out || !M.moe_exp_tok || !M.moe_exp_wt || !M.npu_etok || !M.npu_ek || !M.npu_ewt ||
            !M.batch_top_ids || !M.batch_top_wts || !M.sm_mid_f32 || !M.sm_slot_out ||
            !M.sm_mid_q8k || !M.sm_mid_q80 || !M.sm_xq_h || !M.sm_xs_h || !M.sm_xm_h ||
            !M.sm_xq_f || !M.sm_xs_f || !M.sm_xm_f) {
            goto fail;
        }
        M.top_buf_cap = top_cap;
    }
    M.active = 1;
    v2_moe_kv_page_init_from_env();
    return 0;

fail:
    v2_moe_free_partial();
    return -1;
}

void tripi_v2_moe_free(void) {
    if (!M.active) return;
    v2_moe_free_partial();
}

// ============================================================================
// SoloSpec Per-Layer LoRA (o_proj / out_proj) & Custom Mask / Tree Controls
// ============================================================================
static inline int v2_ss_rope_pos(int pos0, int t) {
    return (M.ss_has_pos_ids && t < M.ss_n_rows) ? (pos0 + M.ss_pos_ids[t]) : (pos0 + t);
}

static inline void v2_moe_apply_solospec_lora(
    int layer, const float *o_in, int wo_k, int n, float *dst, int dst_stride
) {
    if (!M.ss_lora_active || M.ss_lora_row0 >= M.ss_lora_row1) return;
    if (layer < 0 || layer >= M.ss_lora_nl || !M.ss_lora_a || !M.ss_lora_b) return;
    const uint8_t *wa = M.ss_lora_a[layer];
    const uint8_t *wb = M.ss_lora_b[layer];
    if (!wa || !wb || wo_k != M.ss_lora_wo_k) return;
    int r0 = M.ss_lora_row0;
    int r1 = M.ss_lora_row1;
    if (r0 < 0) r0 = 0;
    if (r1 > n) r1 = n;
    int nr = r1 - r0;
    if (nr <= 0 || nr > V2_SPEC_MAX_M) return;
    const int rank = M.ss_lora_rank;
    const int H = M.spec.H;
    v2_linear_batch(wa, M.ss_lora_fmt, rank, wo_k, nr, o_in + (size_t)r0 * wo_k, M.ss_lora_mid, rank);
    v2_linear_batch(wb, M.ss_lora_fmt, H,    rank, nr, M.ss_lora_mid, M.ss_lora_out, H);
    const float sc = M.ss_lora_scale;
    const float32x4_t vsc = vdupq_n_f32(sc);
    for (int t = 0; t < nr; t++) {
        float *dt = dst + (size_t)(r0 + t) * dst_stride;
        const float *lt = M.ss_lora_out + (size_t)t * H;
        int i = 0;
        for (; i + 8 <= H; i += 8) {
            vst1q_f32(dt + i,     vfmaq_f32(vld1q_f32(dt + i),     vld1q_f32(lt + i),     vsc));
            vst1q_f32(dt + i + 4, vfmaq_f32(vld1q_f32(dt + i + 4), vld1q_f32(lt + i + 4), vsc));
        }
        for (; i + 4 <= H; i += 4) {
            vst1q_f32(dt + i, vfmaq_f32(vld1q_f32(dt + i), vld1q_f32(lt + i), vsc));
        }
        for (; i < H; i++) dt[i] += sc * lt[i];
    }
}

int tripi_v2_moe_set_solospec_lora(
    int nl, int rank, int wo_k, float scale, int fmt,
    const uint8_t *const *lora_a, const uint8_t *const *lora_b
) {
    if (!M.active) return -1;
    free(M.ss_lora_a); M.ss_lora_a = NULL;
    free(M.ss_lora_b); M.ss_lora_b = NULL;
    free(M.ss_lora_mid); M.ss_lora_mid = NULL;
    free(M.ss_lora_out); M.ss_lora_out = NULL;
    M.ss_lora_active = 0;
    M.ss_lora_nl = 0;
    M.ss_lora_rank = 0;
    M.ss_lora_wo_k = 0;
    M.ss_lora_row0 = 0;
    M.ss_lora_row1 = 0;
    if (nl <= 0 || rank <= 0 || !lora_a || !lora_b) return 0;
    if (nl > M.spec.nl || rank > V2_MAX_K || wo_k <= 0 || wo_k > V2_MAX_K) return -1;
    if (fmt != TRIPI_GGML_BF16 && fmt != TRIPI_GGML_F32) return -1;
    M.ss_lora_a = (const uint8_t **)calloc((size_t)nl, sizeof(const uint8_t *));
    M.ss_lora_b = (const uint8_t **)calloc((size_t)nl, sizeof(const uint8_t *));
    M.ss_lora_mid = (float *)v2_aligned_alloc((size_t)V2_SPEC_MAX_M * rank * sizeof(float));
    M.ss_lora_out = (float *)v2_aligned_alloc((size_t)V2_SPEC_MAX_M * M.spec.H * sizeof(float));
    if (!M.ss_lora_a || !M.ss_lora_b || !M.ss_lora_mid || !M.ss_lora_out) return -1;
    for (int l = 0; l < nl; l++) {
        M.ss_lora_a[l] = lora_a[l];
        M.ss_lora_b[l] = lora_b[l];
    }
    M.ss_lora_nl = nl;
    M.ss_lora_rank = rank;
    M.ss_lora_wo_k = wo_k;
    M.ss_lora_fmt = fmt;
    M.ss_lora_scale = scale;
    M.ss_lora_active = 1;
    return 0;
}

void tripi_v2_moe_set_solospec_lora_rows(int row0, int row1) {
    if (!M.active) return;
    if (row0 < 0) row0 = 0;
    if (row1 < row0) row1 = row0;
    if (row1 > V2_SPEC_MAX_M) row1 = V2_SPEC_MAX_M;
    M.ss_lora_row0 = row0;
    M.ss_lora_row1 = row1;
}

int tripi_v2_moe_set_lora(const TriPiLoraSpec *spec) {
    if (!M.active) return -1;
    if (!spec || spec->nl <= 0 || !spec->layers) { v2_lora_rt_free(&M.lora); return 0; }
    if (spec->nl > M.spec.nl) return -1;

    const TriPiMoeSpec *ms = &M.spec;
    const int q_dim  = ms->NH * ms->HD;
    const int kv_dim = ms->NKV * ms->HD;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int gdn_c  = 2 * ms->gdn_nk * ms->gdn_dk + ms->gdn_nv * ms->gdn_dv;
    const int gdn_z  = ms->gdn_nv * ms->gdn_dv;
    for (int l = 0; l < spec->nl; l++) {
        const TriPiMoeLayer *ml = &M.layers[l];
        const int is_sc  = (ml->is_conv == 1);
        const int is_gdn = (ml->is_conv == 2);
        const int dff    = (ml->ff_exp > 0) ? ml->ff_exp : ms->FF;
        const int sff    = ml->shexp_ff;
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            int exp_in = 0, exp_out = 0;
            switch (s) {
                case TRIPI_LORA_Q:
                    exp_in  = ms->H;
                    exp_out = is_sc ? (3 * ms->H) : (is_gdn ? gdn_c : ((ms->attn_q_gated == 1) ? (2 * q_dim) : q_dim));
                    break;
                case TRIPI_LORA_K:
                    exp_in  = ms->H;
                    exp_out = is_gdn ? gdn_z : kv_dim;
                    break;
                case TRIPI_LORA_V:
                    exp_in  = ms->H;
                    exp_out = kv_dim;
                    break;
                case TRIPI_LORA_QKV:
                    if (is_sc || is_gdn) return -1;
                    exp_in  = ms->H;
                    exp_out = qkv_dim;
                    break;
                case TRIPI_LORA_ATTN_GATE:
                    exp_in = ms->H;
                    if (is_gdn)                     exp_out = gdn_z;
                    else if (ms->attn_q_gated == 2) exp_out = q_dim;
                    else if (ms->attn_q_gated == 3) exp_out = ms->NH;
                    else return -1;
                    break;
                case TRIPI_LORA_O:
                    exp_in  = is_sc ? ms->H : (is_gdn ? gdn_z : q_dim);
                    exp_out = ms->H;
                    break;
                case TRIPI_LORA_ALPHA:
                case TRIPI_LORA_BETA:
                    if (!is_gdn) return -1;
                    exp_in  = ms->H;
                    exp_out = ms->gdn_nv;
                    break;
                case TRIPI_LORA_FFN_GATE:
                case TRIPI_LORA_FFN_UP:
                    if (!ml->is_dense_ffn) return -1;
                    exp_in  = ms->H;
                    exp_out = dff;
                    break;
                case TRIPI_LORA_FFN_GATE_UP:
                    if (!ml->is_dense_ffn) return -1;
                    exp_in  = ms->H;
                    exp_out = 2 * dff;
                    break;
                case TRIPI_LORA_FFN_DOWN:
                    if (!ml->is_dense_ffn) return -1;
                    exp_in  = dff;
                    exp_out = ms->H;
                    break;
                case TRIPI_LORA_SHEXP_GATE:
                case TRIPI_LORA_SHEXP_UP:
                    if (sff <= 0) return -1;
                    exp_in  = ms->H;
                    exp_out = sff;
                    break;
                case TRIPI_LORA_SHEXP_DOWN:
                    if (sff <= 0) return -1;
                    exp_in  = sff;
                    exp_out = ms->H;
                    break;
                default:
                    return -1;
            }
            if (exp_in <= 0 || exp_out <= 0 || lm->in_dim != exp_in || lm->out_dim != exp_out) {
                return -1;
            }
        }
    }
    uint8_t is_gdn_l[256] = {0};
    const int n_chk = (spec->nl < 256) ? spec->nl : 256;
    for (int l = 0; l < n_chk; l++) {
        is_gdn_l[l] = (M.layers[l].is_conv == 2) ? 1u : 0u;
    }
    const int gdn_tiled = (!M.hdmd_gdn_v_grouped && ms->gdn_nv > ms->gdn_nk && ms->gdn_nk > 0);
    return v2_lora_rt_init_ex(&M.lora, spec, M.spec.nl,
                              gdn_tiled ? is_gdn_l : NULL,
                              ms->gdn_nk, ms->gdn_nv, ms->gdn_dk, ms->gdn_dv);
}

int tripi_v2_moe_set_lora_scale(float scale_mult) {
    if (!M.active) return -1;
    return v2_lora_rt_set_scale(&M.lora, scale_mult);
}

static inline int v2_moe_layer_has_ffn_gu_lora(int layer) {
    return (v2_lora_rt_has(&M.lora, layer, TRIPI_LORA_FFN_GATE) ||
            v2_lora_rt_has(&M.lora, layer, TRIPI_LORA_FFN_UP) ||
            v2_lora_rt_has(&M.lora, layer, TRIPI_LORA_FFN_GATE_UP));
}

static inline int v2_moe_layer_has_shexp_lora(int layer) {
    return (v2_lora_rt_has(&M.lora, layer, TRIPI_LORA_SHEXP_GATE) ||
            v2_lora_rt_has(&M.lora, layer, TRIPI_LORA_SHEXP_UP) ||
            v2_lora_rt_has(&M.lora, layer, TRIPI_LORA_SHEXP_DOWN));
}

static inline void v2_moe_apply_lora_slot(
    int layer, int slot_idx, const float *x, int K, int n, float *dst, int dst_stride
) {
    v2_lora_rt_apply(&M.lora, layer, slot_idx, x, K, n, dst, dst_stride);
}

int tripi_v2_moe_set_solospec_mask(
    int attn_mode, int n_rows,
    const uint8_t *block_mask, const int32_t *pos_ids, const int32_t *gdn_parents
) {
    if (!M.active) return -1;
    if (attn_mode == 0 && n_rows == 0 && !block_mask && !pos_ids && !gdn_parents) {
        M.ss_attn_mode = 0;
        M.ss_n_rows = 0;
        M.ss_has_pos_ids = 0;
        M.ss_has_gdn_parents = 0;
        return 0;
    }
    if (attn_mode < 0 || attn_mode > 2 || n_rows <= 0 || n_rows > V2_SPEC_MAX_M) return -1;
    if (attn_mode == 2 && !block_mask) return -1;
    if (gdn_parents) {
        for (int t = 0; t < n_rows; t++) {
            if (gdn_parents[t] < -1 || gdn_parents[t] >= t) return -1;
        }
    }
    M.ss_attn_mode = attn_mode;
    M.ss_n_rows = n_rows;
    if (attn_mode == 2) {
        memcpy(M.ss_block_mask, block_mask, (size_t)n_rows * n_rows);
    }
    if (pos_ids) {
        memcpy(M.ss_pos_ids, pos_ids, (size_t)n_rows * sizeof(int32_t));
        M.ss_has_pos_ids = 1;
    } else {
        M.ss_has_pos_ids = 0;
    }
    if (gdn_parents) {
        memcpy(M.ss_gdn_parents, gdn_parents, (size_t)n_rows * sizeof(int32_t));
        M.ss_has_gdn_parents = 1;
    } else {
        M.ss_has_gdn_parents = 0;
    }
    return 0;
}

// ============================================================================
// Exact PrismML Hadamard Transform Helpers (Normalized Sylvester Walsh-Hadamard)
// ============================================================================
static inline const float *v2_hdmd_find_signs(int K) {
    for (int i = 0; i < M.hdmd_n_signs; i++) {
        if (M.hdmd_sign_w[i] == K) return M.hdmd_sign_p[i];
    }
    return NULL;
}

static inline uint32_t v2_hdmd_layer_mask(int layer) {
    if (M.hdmd_block_size <= 0 || !M.hdmd_layer_masks || layer < 0 || layer >= M.spec.nl) return 0;
    return M.hdmd_layer_masks[layer];
}

typedef struct {
    const float *src;
    float       *dst;
    const float *signs;
    int          n, K, bs;
    int          gdn_hd, gdn_nk, gdn_rep;
} V2HdmdCtx;

static void v2_hdmd_task(int tid, int nt, void *p) {
    V2HdmdCtx *c = (V2HdmdCtx *)p;
    const int K = c->K, bs = c->bs;
    for (int t = tid; t < c->n; t += nt) {
        const float *sr = c->src + (size_t)t * K;
        float *dr = c->dst + (size_t)t * K;
        if (c->gdn_rep > 1) {
            const int hd = c->gdn_hd, nk = c->gdn_nk, rep = c->gdn_rep;
            for (int r = 0; r < rep; r++) {
                for (int k = 0; k < nk; k++) {
                    const int src_hv = r * nk + k;
                    const int dst_hv = k * rep + r;
                    memcpy(dr + (size_t)dst_hv * hd, sr + (size_t)src_hv * hd, (size_t)hd * sizeof(float));
                }
            }
        } else if (dr != sr) {
            memcpy(dr, sr, (size_t)K * sizeof(float));
        }
        if (c->signs) {
            int i = 0;
            for (; i + 4 <= K; i += 4) {
                vst1q_f32(dr + i, vmulq_f32(vld1q_f32(dr + i), vld1q_f32(c->signs + i)));
            }
            for (; i < K; i++) dr[i] *= c->signs[i];
        }
        tripi_fwht_f32_inplace(dr, K, bs);
    }
}

static void v2_hdmd_transform_batch(const float *src, float *dst, int n, int K, int gdn_hd, int gdn_nk, int gdn_rep) {
    V2HdmdCtx c = { src, dst, v2_hdmd_find_signs(K), n, K, M.hdmd_block_size, gdn_hd, gdn_nk, gdn_rep };
    if (n >= 4 && P.nt > 1) v2_parallel(v2_hdmd_task, &c);
    else                    v2_hdmd_task(0, 1, &c);
}

static void v2_hdmd_transform_slice_batch(const float *src, float *dst, int n, int k_off, int k_len, int K_full) {
    const float *full_s = v2_hdmd_find_signs(K_full);
    V2HdmdCtx c = { src, dst, full_s ? (full_s + k_off) : NULL, n, k_len, M.hdmd_block_size, 0, 0, 0 };
    if (n >= 4 && P.nt > 1) v2_parallel(v2_hdmd_task, &c);
    else                    v2_hdmd_task(0, 1, &c);
}

static inline void v2_hdmd_inverse_row(float *x, int K) {
    if (M.hdmd_block_size <= 0) return;
    tripi_fwht_f32_inplace(x, K, M.hdmd_block_size);
    const float *signs = v2_hdmd_find_signs(K);
    if (signs) {
        int i = 0;
        for (; i + 4 <= K; i += 4) {
            vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vld1q_f32(signs + i)));
        }
        for (; i < K; i++) x[i] *= signs[i];
    }
}

static inline const float *v2_hdmd_prep_head_row(const float *h_in, float *tmp_buf, int H) {
    if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
        v2_hdmd_transform_batch(h_in, tmp_buf, 1, H, 0, 0, 0);
        return tmp_buf;
    }
    return h_in;
}

void tripi_v2_fwht_rows_f32(float *x, int n_rows, int K, int block_size, const float *signs_opt) {
    if (block_size <= 1 || n_rows <= 0 || K <= 0) return;
    V2HdmdCtx c = { x, x, signs_opt, n_rows, K, block_size, 0, 0, 0 };
    if (n_rows >= 4 && P.nt > 1) v2_parallel(v2_hdmd_task, &c);
    else                         v2_hdmd_task(0, 1, &c);
}

void tripi_v2_moe_set_hadamard(
    int block_size, int gdn_v_grouped, uint32_t global_mask,
    const uint32_t *layer_masks, int nl,
    int n_sign_widths, const int32_t *sign_widths, const float *const *sign_ptrs
) {
    if (!M.active) return;
    free(M.hdmd_layer_masks); M.hdmd_layer_masks = NULL;
    for (int i = 0; i < M.hdmd_n_signs; i++) { free(M.hdmd_sign_p[i]); M.hdmd_sign_p[i] = NULL; }
    M.hdmd_n_signs = 0;
    free(M.hdmd_buf); M.hdmd_buf = NULL;
    M.hdmd_block_size = block_size;
    M.hdmd_gdn_v_grouped = gdn_v_grouped;
    M.hdmd_global_mask = global_mask;
    if (block_size <= 0) return;
    if (nl > M.spec.nl) nl = M.spec.nl;
    M.hdmd_layer_masks = (uint32_t *)calloc((size_t)M.spec.nl, sizeof(uint32_t));
    if (!M.hdmd_layer_masks) { M.hdmd_block_size = 0; return; }
    if (layer_masks && nl > 0) memcpy(M.hdmd_layer_masks, layer_masks, (size_t)nl * sizeof(uint32_t));
    int max_k = M.spec.H;
    if (M.spec.NH * M.spec.HD > max_k) max_k = M.spec.NH * M.spec.HD;
    if (M.spec.gdn_nv * M.spec.gdn_dv > max_k) max_k = M.spec.gdn_nv * M.spec.gdn_dv;
    for (int l = 0; l < M.spec.nl; l++) {
        if (M.layers[l].ff_exp > max_k) max_k = M.layers[l].ff_exp;
    }
    if (n_sign_widths > 16) n_sign_widths = 16;
    for (int i = 0; i < n_sign_widths; i++) {
        int w = sign_widths[i];
        if (w <= 0 || !sign_ptrs[i]) continue;
        float *sp_buf = (float *)v2_aligned_alloc((size_t)w * sizeof(float));
        if (!sp_buf) goto hdmd_fail;
        M.hdmd_sign_w[M.hdmd_n_signs] = w;
        M.hdmd_sign_p[M.hdmd_n_signs] = sp_buf;
        memcpy(sp_buf, sign_ptrs[i], (size_t)w * sizeof(float));
        if (w > max_k) max_k = w;
        M.hdmd_n_signs++;
    }
    M.hdmd_buf = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)max_k * sizeof(float));
    if (!M.hdmd_buf) goto hdmd_fail;
    return;

hdmd_fail:
    free(M.hdmd_layer_masks); M.hdmd_layer_masks = NULL;
    for (int i = 0; i < M.hdmd_n_signs; i++) { free(M.hdmd_sign_p[i]); M.hdmd_sign_p[i] = NULL; }
    M.hdmd_n_signs = 0;
    free(M.hdmd_buf); M.hdmd_buf = NULL;
    M.hdmd_block_size = 0;
    M.hdmd_global_mask = 0;
}

// ============================================================================
// LoopRes Recurrent-Depth Routing (Sabi-Noema-1.5 / arXiv:2611.31094)
// Exact FP32 NEON multi-head depth attention + A_FULL virtual KV/GDN slots.
// ============================================================================
static int v2_loopres_alloc_bank_buffers(int num_bank, int cap, int H, int query_rank) {
    float **bv = (float **)calloc((size_t)num_bank, sizeof(float *));
    float **bk = (float **)calloc((size_t)num_bank, sizeof(float *));
    int32_t *bn = (int32_t *)calloc((size_t)num_bank, sizeof(int32_t));
    float *qb = (float *)v2_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
    float *hn = (float *)v2_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
    int qr_eff = (query_rank > 0) ? query_rank : 1;
    float *qm = (float *)v2_aligned_alloc((size_t)cap * (size_t)qr_eff * sizeof(float));
    if (!bv || !bk || !bn || !qb || !hn || !qm) goto oom;
    for (int i = 0; i < num_bank; i++) {
        bv[i] = (float *)v2_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
        bk[i] = (float *)v2_aligned_alloc((size_t)cap * (size_t)H * sizeof(float));
        if (!bv[i] || !bk[i]) goto oom;
    }
    v2_loopres_free_buffers();
    M.loopres_bank_v   = bv;
    M.loopres_bank_kn  = bk;
    M.loopres_bank_n   = bn;
    M.loopres_q_buf    = qb;
    M.loopres_hc_norm  = hn;
    M.loopres_q_mid    = qm;
    M.loopres_num_bank = num_bank;
    M.loopres_bank_cap = cap;
    return 0;

oom:
    if (bv) { for (int i = 0; i < num_bank; i++) free(bv[i]); free(bv); }
    if (bk) { for (int i = 0; i < num_bank; i++) free(bk[i]); free(bk); }
    free(bn); free(qb); free(hn); free(qm);
    return -1;
}

static int v2_loopres_ensure_cap(int n) {
    if (!M.loopres_active || n <= 0 || n > M.max_pf) return -1;
    if (n <= M.loopres_bank_cap) return 0;
    int new_cap = M.loopres_bank_cap > 0 ? M.loopres_bank_cap : V2_LOOPRES_DEF_CAP;
    while (new_cap < n) new_cap *= 2;
    if (new_cap > M.max_pf) new_cap = M.max_pf;
    return v2_loopres_alloc_bank_buffers(M.loopres_num_bank, new_cap, M.spec.H, M.loopres_spec.query_rank);
}

static void v2_moe_shrink_virtual_states(void) {
    if (!M.active) return;
    const int nl = M.spec.nl;
    const int old_nl_mem = v2_moe_nl_mem();
    tripi_v2_moe_slot_free_all();
    v2_moe_free_spec_and_snap(old_nl_mem);
    v2_loopres_free_buffers();
    if (old_nl_mem > nl) {
        for (int l = nl; l < old_nl_mem; l++) {
            if (M.k_cache)    { free(M.k_cache[l]);    M.k_cache[l]    = NULL; }
            if (M.v_cache)    { free(M.v_cache[l]);    M.v_cache[l]    = NULL; }
            if (M.conv_state) { free(M.conv_state[l]); M.conv_state[l] = NULL; }
            if (M.gdn_state)  { free(M.gdn_state[l]);  M.gdn_state[l]  = NULL; }
        }
    }
    M.nl_mem = nl;
    M.loopres_active = 0;
    memset(&M.loopres_spec, 0, sizeof(M.loopres_spec));
    M.loopres_num_sb = 0;
    M.loopres_num_sites = 0;
    M.loopres_num_pass_slots = 0;
    M.loopres_num_key_ids = 0;
    M.loopres_num_rel_slots = 0;
}

int tripi_v2_moe_set_loopres(const TriPiLoopResSpec *spec) {
    if (!M.active) return -1;
    if (!spec || spec->num_loops < 2) {
        v2_moe_shrink_virtual_states();
        return 0;
    }

    const TriPiMoeSpec *s = &M.spec;
    const int nl = s->nl, H = s->H;
    const int R = spec->num_loops;
    const int max_loops = (spec->max_loops >= R) ? spec->max_loops : R;
    if (R > V2_LOOPRES_MAX_LOOPS || max_loops > V2_LOOPRES_MAX_LOOPS) return -1;
    if (spec->loop_start < 0 || spec->loop_start >= spec->loop_end || spec->loop_end > nl) return -1;
    const int core_len = spec->loop_end - spec->loop_start;
    if ((core_len % 4) != 0) return -1;
    if (spec->window < 0) return -1;
    if (spec->num_heads < 1 || (H % spec->num_heads) != 0) return -1;
    if (spec->query_rank < 0 || spec->query_rank > V2_MAX_K) return -1;
    if (!spec->norm_key || !spec->k_loop || !spec->w_pseudo || !spec->rel_bias) return -1;
    if (spec->query_rank > 0 && (!spec->norm_query || !spec->a_q || !spec->b_q)) return -1;

    const int num_sb = core_len / 4;
    const int num_sites = num_sb + (spec->exit_attn ? 1 : 0);
    const int num_pass_slots = (max_loops > 1) ? (max_loops - 1) : 1;
    const int num_key_ids = 1 + max_loops * num_sb;
    const int num_rel_slots = 1 + max_loops * num_sb;
    const int num_bank = 1 + R * num_sb;
    const int new_nl_mem = nl + (R - 1) * core_len;
    if (num_bank <= 0 || num_bank > V2_LOOPRES_MAX_BANK || new_nl_mem <= nl) return -1;

    v2_moe_shrink_virtual_states();

    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);

    uint8_t **nk = (uint8_t **)calloc((size_t)new_nl_mem, sizeof(uint8_t *));
    uint8_t **nv = (uint8_t **)calloc((size_t)new_nl_mem, sizeof(uint8_t *));
    float   **nc = (float   **)calloc((size_t)new_nl_mem, sizeof(float   *));
    float   **ng = (float   **)calloc((size_t)new_nl_mem, sizeof(float   *));
    if (!nk || !nv || !nc || !ng) {
        free(nk); free(nv); free(nc); free(ng);
        return -1;
    }
    for (int l = 0; l < nl; l++) {
        nk[l] = M.k_cache[l];
        nv[l] = M.v_cache[l];
        nc[l] = M.conv_state[l];
        ng[l] = M.gdn_state[l];
    }
    int alloc_err = 0;
    for (int lm = nl; lm < new_nl_mem; lm++) {
        const int pl = spec->loop_start + ((lm - nl) % core_len);
        if (M.layers[pl].is_conv == 1) {
            const size_t sz = (size_t)M.shortconv_k_state * (size_t)H * sizeof(float);
            nc[lm] = (float *)v2_aligned_alloc(sz);
            if (!nc[lm]) { alloc_err = 1; break; }
            memset(nc[lm], 0, sz);
        } else if (M.layers[pl].is_conv == 2) {
            const size_t csz = (size_t)(s->gdn_dconv - 1) * (size_t)gdn_c * sizeof(float);
            const size_t gsz = (size_t)s->gdn_nv * (size_t)s->gdn_dk * (size_t)s->gdn_dv * sizeof(float);
            nc[lm] = (float *)v2_aligned_alloc(csz);
            ng[lm] = (float *)v2_aligned_alloc(gsz);
            if (!nc[lm] || !ng[lm]) { alloc_err = 1; break; }
            memset(nc[lm], 0, csz);
            memset(ng[lm], 0, gsz);
        } else {
            const int cap_l = v2_moe_layer_kv_cap(&M.layers[pl]);
            const size_t kv_bytes_l = (size_t)cap_l * kv_rb;
            nk[lm] = (uint8_t *)v2_aligned_alloc(kv_bytes_l);
            nv[lm] = (uint8_t *)v2_aligned_alloc(kv_bytes_l);
            if (!nk[lm] || !nv[lm]) { alloc_err = 1; break; }
            memset(nk[lm], 0, kv_bytes_l);
            memset(nv[lm], 0, kv_bytes_l);
        }
    }
    const int def_cap = (M.max_pf < V2_LOOPRES_DEF_CAP) ? M.max_pf : V2_LOOPRES_DEF_CAP;
    if (alloc_err || v2_loopres_alloc_bank_buffers(num_bank, def_cap, H, spec->query_rank) != 0) {
        for (int lm = nl; lm < new_nl_mem; lm++) {
            free(nk[lm]); free(nv[lm]); free(nc[lm]); free(ng[lm]);
        }
        free(nk); free(nv); free(nc); free(ng);
        v2_loopres_free_buffers();
        return -1;
    }

    free(M.k_cache);    M.k_cache    = nk;
    free(M.v_cache);    M.v_cache    = nv;
    free(M.conv_state); M.conv_state = nc;
    free(M.gdn_state);  M.gdn_state  = ng;

    M.nl_mem                 = new_nl_mem;
    M.loopres_spec           = *spec;
    M.loopres_spec.max_loops = max_loops;
    M.loopres_num_sb         = num_sb;
    M.loopres_num_sites      = num_sites;
    M.loopres_num_pass_slots = num_pass_slots;
    M.loopres_num_key_ids    = num_key_ids;
    M.loopres_num_rel_slots  = num_rel_slots;
    M.loopres_active         = 1;
    return 0;
}

void tripi_v2_moe_get_loopres_info(TriPiLoopResInfo *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!M.active) return;
    out->nl_mem = v2_moe_nl_mem();
    if (!M.loopres_active) return;
    out->active           = 1;
    out->num_loops        = M.loopres_spec.num_loops;
    out->max_loops        = M.loopres_spec.max_loops;
    out->loop_start       = M.loopres_spec.loop_start;
    out->loop_end         = M.loopres_spec.loop_end;
    out->num_sb           = M.loopres_num_sb;
    out->window           = M.loopres_spec.window;
    out->include_prelude  = M.loopres_spec.include_prelude ? 1 : 0;
    out->query_rank       = M.loopres_spec.query_rank;
    out->exit_attn        = M.loopres_spec.exit_attn ? 1 : 0;
    out->num_heads        = M.loopres_spec.num_heads;
    out->granularity_loop = M.loopres_spec.granularity_loop ? 1 : 0;
    out->bank_cap         = M.loopres_bank_cap;
}

void tripi_v2_moe_capture_aux_at(int aux_id, int n) {
    if (!M.active || M.n_aux <= 0 || !M.aux_buf || n <= 0) return;
    if (n > M.max_pf) n = M.max_pf;
    const int H = M.spec.H;
    for (int ai = 0; ai < M.n_aux; ai++) {
        if (M.aux_layers[ai] == aux_id) {
            for (int t = 0; t < n; t++) {
                memcpy(M.aux_buf + ((size_t)t * M.n_aux + ai) * H,
                       M.x_buf + (size_t)t * H, (size_t)H * sizeof(float));
            }
        }
    }
}

typedef struct {
    const float *src;
    float       *dst_v;
    float       *dst_kn;
    const float *norm_w;
    int          n, H;
    float        eps;
} V2LrStoreCtx;

static void v2_lr_store_task(int tid, int nt, void *p) {
    const V2LrStoreCtx *c = (const V2LrStoreCtx *)p;
    const int H = c->H;
    for (int t = tid; t < c->n; t += nt) {
        const float *sr = c->src + (size_t)t * H;
        memcpy(c->dst_v + (size_t)t * H, sr, (size_t)H * sizeof(float));
        v2_rmsnorm(sr, c->norm_w, H, c->eps, c->dst_kn + (size_t)t * H);
    }
}

int tripi_v2_moe_loopres_store_bank(int slot, int n) {
    if (!M.active || !M.loopres_active || slot < 0 || slot >= M.loopres_num_bank || n <= 0 || n > M.max_pf) {
        return -1;
    }
    if (slot == 0) {
        if (v2_loopres_ensure_cap(n) != 0) return -1;
        if (M.loopres_bank_n && M.loopres_num_bank > 1) {
            memset(M.loopres_bank_n + 1, 0, (size_t)(M.loopres_num_bank - 1) * sizeof(int32_t));
        }
    } else if (n > M.loopres_bank_cap) {
        return -1;
    }
    V2LrStoreCtx sc = { M.x_buf, M.loopres_bank_v[slot], M.loopres_bank_kn[slot],
                        M.loopres_spec.norm_key, n, M.spec.H, M.spec.eps };
    if (n >= 4 && P.nt > 1) v2_parallel(v2_lr_store_task, &sc);
    else                    v2_lr_store_task(0, 1, &sc);
    M.loopres_bank_n[slot] = n;
    return 0;
}

typedef struct {
    const float *src;
    const float *norm_w;
    float       *dst;
    int          n, H;
    float        eps;
} V2LrNormCtx;

static void v2_lr_norm_task(int tid, int nt, void *p) {
    const V2LrNormCtx *c = (const V2LrNormCtx *)p;
    const int H = c->H;
    for (int t = tid; t < c->n; t += nt) {
        v2_rmsnorm(c->src + (size_t)t * H, c->norm_w, H, c->eps, c->dst + (size_t)t * H);
    }
}

static inline float v2_lr_dot_f32(const float *a, const float *b, int len) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= len; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= len; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float acc = vaddvq_f32(s0);
    for (; i < len; i++) acc += a[i] * b[i];
    return acc;
}

typedef struct {
    const float *hc_norm;
    const float *a_q;
    const float *b_q;
    const float *w_ps;
    float       *q_mid;
    float       *q_out;
    int          n, H, rank;
} V2LrQueryCtx;

static void v2_lr_aq_silu_task(int tid, int nt, void *p) {
    const V2LrQueryCtx *c = (const V2LrQueryCtx *)p;
    const int H = c->H, R = c->rank, n = c->n;
    const int r0 = (R * tid) / nt;
    const int r1 = (R * (tid + 1)) / nt;
    for (int r = r0; r < r1; r++) {
        const float *ar = c->a_q + (size_t)r * H;
        int t = 0;
        for (; t + 4 <= n; t += 4) {
            const float *x0 = c->hc_norm + (size_t)(t + 0) * H;
            const float *x1 = c->hc_norm + (size_t)(t + 1) * H;
            const float *x2 = c->hc_norm + (size_t)(t + 2) * H;
            const float *x3 = c->hc_norm + (size_t)(t + 3) * H;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= H; i += 4) {
                float32x4_t wv = vld1q_f32(ar + i);
                a0 = vfmaq_f32(a0, vld1q_f32(x0 + i), wv);
                a1 = vfmaq_f32(a1, vld1q_f32(x1 + i), wv);
                a2 = vfmaq_f32(a2, vld1q_f32(x2 + i), wv);
                a3 = vfmaq_f32(a3, vld1q_f32(x3 + i), wv);
            }
            float v0 = vaddvq_f32(a0), v1 = vaddvq_f32(a1), v2 = vaddvq_f32(a2), v3 = vaddvq_f32(a3);
            for (; i < H; i++) {
                const float w = ar[i];
                v0 += x0[i] * w; v1 += x1[i] * w; v2 += x2[i] * w; v3 += x3[i] * w;
            }
            c->q_mid[(size_t)(t + 0) * R + r] = v0 / (1.0f + expf(-v0));
            c->q_mid[(size_t)(t + 1) * R + r] = v1 / (1.0f + expf(-v1));
            c->q_mid[(size_t)(t + 2) * R + r] = v2 / (1.0f + expf(-v2));
            c->q_mid[(size_t)(t + 3) * R + r] = v3 / (1.0f + expf(-v3));
        }
        for (; t < n; t++) {
            const float v = v2_lr_dot_f32(c->hc_norm + (size_t)t * H, ar, H);
            c->q_mid[(size_t)t * R + r] = v / (1.0f + expf(-v));
        }
    }
}

static void v2_lr_bq_add_task(int tid, int nt, void *p) {
    const V2LrQueryCtx *c = (const V2LrQueryCtx *)p;
    const int H = c->H, R = c->rank, n = c->n;
    const int d0 = (H * tid) / nt;
    const int d1 = (H * (tid + 1)) / nt;
    for (int d = d0; d < d1; d++) {
        const float *bd = c->b_q + (size_t)d * R;
        const float bp = c->w_ps[d];
        int t = 0;
        for (; t + 4 <= n; t += 4) {
            const float *m0 = c->q_mid + (size_t)(t + 0) * R;
            const float *m1 = c->q_mid + (size_t)(t + 1) * R;
            const float *m2 = c->q_mid + (size_t)(t + 2) * R;
            const float *m3 = c->q_mid + (size_t)(t + 3) * R;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 4 <= R; i += 4) {
                float32x4_t wv = vld1q_f32(bd + i);
                a0 = vfmaq_f32(a0, vld1q_f32(m0 + i), wv);
                a1 = vfmaq_f32(a1, vld1q_f32(m1 + i), wv);
                a2 = vfmaq_f32(a2, vld1q_f32(m2 + i), wv);
                a3 = vfmaq_f32(a3, vld1q_f32(m3 + i), wv);
            }
            float v0 = vaddvq_f32(a0), v1 = vaddvq_f32(a1), v2 = vaddvq_f32(a2), v3 = vaddvq_f32(a3);
            for (; i < R; i++) {
                const float w = bd[i];
                v0 += m0[i] * w; v1 += m1[i] * w; v2 += m2[i] * w; v3 += m3[i] * w;
            }
            c->q_out[(size_t)(t + 0) * H + d] = v0 + bp;
            c->q_out[(size_t)(t + 1) * H + d] = v1 + bp;
            c->q_out[(size_t)(t + 2) * H + d] = v2 + bp;
            c->q_out[(size_t)(t + 3) * H + d] = v3 + bp;
        }
        for (; t < n; t++) {
            const float v = v2_lr_dot_f32(c->q_mid + (size_t)t * R, bd, R);
            c->q_out[(size_t)t * H + d] = v + bp;
        }
    }
}

typedef struct {
    const float *q_buf;
    const float *k_loop;
    const float *rel_bias_site;
    float *const *bank_v;
    float *const *bank_kn;
    float       *out_buf;
    const int   *src_slots;
    const int   *key_ids;
    const int   *rel_ids;
    int          n, H, num_heads, d_h, K, num_rel_slots;
    float        scale;
} V2LrAttnCtx;

static void v2_lr_depth_attn_task(int tid, int nt, void *p) {
    const V2LrAttnCtx *c = (const V2LrAttnCtx *)p;
    const int H = c->H, NH = c->num_heads, dh = c->d_h, K = c->K;
    const int tot = c->n * NH;
    float logits[V2_LOOPRES_MAX_BANK];
    float alpha[V2_LOOPRES_MAX_BANK];
    for (int job = tid; job < tot; job += nt) {
        const int t = job / NH;
        const int h = job % NH;
        const size_t th_off = (size_t)t * H + (size_t)h * dh;
        const size_t h_off  = (size_t)h * dh;
        const float *q_th = c->q_buf + th_off;
        const float *b_sh = c->rel_bias_site + (size_t)h * c->num_rel_slots;

        float max_l = -1e30f;
        for (int j = 0; j < K; j++) {
            const float *kn = c->bank_kn[c->src_slots[j]] + th_off;
            const float *kl = c->k_loop + (size_t)c->key_ids[j] * H + h_off;
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 8 <= dh; i += 8) {
                float32x4_t k0 = vaddq_f32(vld1q_f32(kn + i),     vld1q_f32(kl + i));
                float32x4_t k1 = vaddq_f32(vld1q_f32(kn + i + 4), vld1q_f32(kl + i + 4));
                s0 = vfmaq_f32(s0, vld1q_f32(q_th + i),     k0);
                s1 = vfmaq_f32(s1, vld1q_f32(q_th + i + 4), k1);
            }
            s0 = vaddq_f32(s0, s1);
            for (; i + 4 <= dh; i += 4) {
                s0 = vfmaq_f32(s0, vld1q_f32(q_th + i), vaddq_f32(vld1q_f32(kn + i), vld1q_f32(kl + i)));
            }
            float dot = vaddvq_f32(s0);
            for (; i < dh; i++) dot += q_th[i] * (kn[i] + kl[i]);
            float lg = dot * c->scale + b_sh[c->rel_ids[j]];
            logits[j] = lg;
            if (lg > max_l) max_l = lg;
        }
        float sum_e = 0.0f;
        for (int j = 0; j < K; j++) {
            float e = expf(logits[j] - max_l);
            alpha[j] = e;
            sum_e += e;
        }
        const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / (float)K);
        for (int j = 0; j < K; j++) alpha[j] *= inv_s;

        float *out_th = c->out_buf + th_off;
        {
            const float a0 = alpha[0];
            const float32x4_t va = vdupq_n_f32(a0);
            const float *v0 = c->bank_v[c->src_slots[0]] + th_off;
            int i = 0;
            for (; i + 16 <= dh; i += 16) {
                float32x4x4_t vv = vld1q_f32_x4(v0 + i);
                vv.val[0] = vmulq_f32(vv.val[0], va);
                vv.val[1] = vmulq_f32(vv.val[1], va);
                vv.val[2] = vmulq_f32(vv.val[2], va);
                vv.val[3] = vmulq_f32(vv.val[3], va);
                vst1q_f32_x4(out_th + i, vv);
            }
            for (; i + 4 <= dh; i += 4) vst1q_f32(out_th + i, vmulq_f32(vld1q_f32(v0 + i), va));
            for (; i < dh; i++) out_th[i] = a0 * v0[i];
        }
        for (int j = 1; j < K; j++) {
            const float aj = alpha[j];
            const float32x4_t va = vdupq_n_f32(aj);
            const float *vj = c->bank_v[c->src_slots[j]] + th_off;
            int i = 0;
            for (; i + 16 <= dh; i += 16) {
                float32x4x4_t ao = vld1q_f32_x4(out_th + i);
                float32x4x4_t vv = vld1q_f32_x4(vj + i);
                ao.val[0] = vfmaq_f32(ao.val[0], va, vv.val[0]);
                ao.val[1] = vfmaq_f32(ao.val[1], va, vv.val[1]);
                ao.val[2] = vfmaq_f32(ao.val[2], va, vv.val[2]);
                ao.val[3] = vfmaq_f32(ao.val[3], va, vv.val[3]);
                vst1q_f32_x4(out_th + i, ao);
            }
            for (; i + 4 <= dh; i += 4) vst1q_f32(out_th + i, vfmaq_f32(vld1q_f32(out_th + i), va, vld1q_f32(vj + i)));
            for (; i < dh; i++) out_th[i] += aj * vj[i];
        }
    }
}

int tripi_v2_moe_loopres_route(int pass_idx, int site_idx, int n) {
    if (!M.active || !M.loopres_active || n <= 0 || n > M.max_pf || n > M.loopres_bank_cap) return -1;
    const TriPiLoopResSpec *ls = &M.loopres_spec;
    if (pass_idx < 2 || pass_idx > ls->num_loops || site_idx < 0 || site_idx >= M.loopres_num_sites) return -1;

    const int S = M.loopres_num_sb;
    const int H = M.spec.H;
    const int num_key_ids = M.loopres_num_key_ids;
    const int num_rel_slots = M.loopres_num_rel_slots;
    int src_slots[V2_LOOPRES_MAX_BANK];
    int key_ids[V2_LOOPRES_MAX_BANK];
    int rel_ids[V2_LOOPRES_MAX_BANK];
    int K = 0;

#define ADD_LR_SRC(SLOT, KID, RID) do { \
    int _sl = (SLOT); \
    if (_sl < 0 || _sl >= M.loopres_num_bank || M.loopres_bank_n[_sl] != n || K >= V2_LOOPRES_MAX_BANK) return -1; \
    int _kid = (KID); if (_kid >= num_key_ids) _kid = num_key_ids - 1; \
    int _rid = (RID); if (_rid >= num_rel_slots) _rid = num_rel_slots - 1; \
    src_slots[K] = _sl; key_ids[K] = _kid; rel_ids[K] = _rid; K++; \
} while (0)

    if (ls->include_prelude) {
        ADD_LR_SRC(0, 0, 0);
    }
    const int r_start = (ls->window == 0) ? 1 : ((pass_idx > ls->window) ? (pass_idx - ls->window) : 1);
    for (int r_prev = r_start; r_prev < pass_idx; r_prev++) {
        const int lag = pass_idx - r_prev;
        if (!ls->granularity_loop) {
            for (int s_prev = 0; s_prev < S; s_prev++) {
                int sl = 1 + (r_prev - 1) * S + s_prev;
                ADD_LR_SRC(sl, sl, 1 + lag * S + s_prev);
            }
        } else {
            int s_prev = S - 1;
            int sl = 1 + (r_prev - 1) * S + s_prev;
            ADD_LR_SRC(sl, sl, 1 + lag * S + s_prev);
        }
    }
    if (site_idx > 0) {
        if (!ls->granularity_loop) {
            const int s_upper = (site_idx >= S) ? S : site_idx;
            for (int s_cur = 0; s_cur < s_upper; s_cur++) {
                int sl = 1 + (pass_idx - 1) * S + s_cur;
                ADD_LR_SRC(sl, sl, 1 + s_cur);
            }
        } else {
            int s_cur = S - 1;
            int sl = 1 + (pass_idx - 1) * S + s_cur;
            ADD_LR_SRC(sl, sl, 1 + s_cur);
        }
    }
#undef ADD_LR_SRC
    if (K <= 0) return -1;

    const int p_idx = (pass_idx - 2 < M.loopres_num_pass_slots - 1) ? (pass_idx - 2) : (M.loopres_num_pass_slots - 1);
    const float *w_ps = ls->w_pseudo + ((size_t)p_idx * (size_t)M.loopres_num_sites + (size_t)site_idx) * (size_t)H;
    const float *h_curr = M.loopres_bank_v[src_slots[K - 1]];

    if (ls->query_rank > 0) {
        V2LrNormCtx nc = { h_curr, ls->norm_query, M.loopres_hc_norm, n, H, M.spec.eps };
        if (n >= 4 && P.nt > 1) v2_parallel(v2_lr_norm_task, &nc);
        else                    v2_lr_norm_task(0, 1, &nc);
        const float *a_q_s = ls->a_q + (size_t)site_idx * (size_t)ls->query_rank * (size_t)H;
        const float *b_q_s = ls->b_q + (size_t)site_idx * (size_t)H * (size_t)ls->query_rank;
        V2LrQueryCtx qc = { M.loopres_hc_norm, a_q_s, b_q_s, w_ps, M.loopres_q_mid, M.loopres_q_buf, n, H, ls->query_rank };
        v2_parallel(v2_lr_aq_silu_task, &qc);
        v2_parallel(v2_lr_bq_add_task,  &qc);
    } else {
        for (int t = 0; t < n; t++) {
            memcpy(M.loopres_q_buf + (size_t)t * H, w_ps, (size_t)H * sizeof(float));
        }
    }

    const int nh = ls->num_heads;
    const int dh = H / nh;
    const float *rel_bias_site = ls->rel_bias + (size_t)site_idx * (size_t)nh * (size_t)num_rel_slots;
    V2LrAttnCtx ac = {
        M.loopres_q_buf, ls->k_loop, rel_bias_site,
        M.loopres_bank_v, M.loopres_bank_kn, M.x_buf,
        src_slots, key_ids, rel_ids,
        n, H, nh, dh, K, num_rel_slots, 1.0f / sqrtf((float)dh)
    };
    v2_parallel(v2_lr_depth_attn_task, &ac);
    return 0;
}

void tripi_v2_moe_reset_kv(void) {
    if (!M.active) return;
    M.last_chunk_n = 0;
    M.gdn_spec_active = 0;
    M.gdn_spec_written = 0;
    M.in_verify = 0;
    M.spec_capture = 0;
    M.next_verify_keep_rows = 0;
    M.spec_keep_rows = 0;
    M.spec_exact_replay = 0;
    const int nl_mem = v2_moe_nl_mem();
    const int gdn_c = (M.spec.gdn_nv > 0) ? (2 * M.spec.gdn_nk * M.spec.gdn_dk + M.spec.gdn_nv * M.spec.gdn_dv) : 0;
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (M.layers[pl].is_conv == 1 && M.conv_state[l]) {
            memset(M.conv_state[l], 0, (size_t)M.shortconv_k_state * (size_t)M.spec.H * sizeof(float));
        } else if (M.layers[pl].is_conv == 2) {
            if (M.conv_state[l]) memset(M.conv_state[l], 0, (size_t)(M.spec.gdn_dconv - 1) * gdn_c * sizeof(float));
            if (M.gdn_state[l])  memset(M.gdn_state[l],  0, (size_t)M.spec.gdn_nv * M.spec.gdn_dk * M.spec.gdn_dv * sizeof(float));
        } else if (M.layers[pl].is_conv == 3 && M.conv_state[l]) {
            memset(M.conv_state[l], 0, (size_t)M.cca_state_floats * sizeof(float));
        }
    }
    M.zaya_canvas_start = 0;
    M.zaya_canvas_rows  = 0;
    M.zaya_anchor_row   = 0;
    if (M.loopres_bank_n && M.loopres_num_bank > 0) {
        memset(M.loopres_bank_n, 0, (size_t)M.loopres_num_bank * sizeof(int32_t));
    }
    v2_moe_kv_page_reset_state();
}

void tripi_v2_moe_set_kv_f16(int layer, int pos0, int n, const uint16_t *k_f16, const uint16_t *v_f16) {
    if (!M.active || layer < 0 || layer >= v2_moe_nl_mem() || !M.k_cache || !M.v_cache ||
        !M.k_cache[layer] || !M.v_cache[layer] || n <= 0) return;
    v2_moe_kv_page_invalidate_layer(layer);
    const int NKV = M.spec.NKV, HD = M.spec.HD;
    const size_t kv_dim = (size_t)NKV * HD;
    const int pl = v2_moe_phys_layer(layer);
    const int rcap = v2_moe_layer_rcap(&M.layers[pl]);
    const int rsinks = v2_moe_layer_rsinks(&M.layers[pl]);
    if (M.kv_type == 0) {
        for (int t = 0; t < n; t++) {
            const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
            memcpy((__fp16 *)M.k_cache[layer] + (size_t)pk * kv_dim, k_f16 + (size_t)t * kv_dim, kv_dim * sizeof(uint16_t));
            memcpy((__fp16 *)M.v_cache[layer] + (size_t)pk * kv_dim, v_f16 + (size_t)t * kv_dim, kv_dim * sizeof(uint16_t));
        }
    } else {
        float *kt = (float *)malloc(kv_dim * sizeof(float));
        float *vt = (float *)malloc(kv_dim * sizeof(float));
        if (kt && vt) {
            for (int t = 0; t < n; t++) {
                const __fp16 *ks = (const __fp16 *)(k_f16 + (size_t)t * kv_dim);
                const __fp16 *vs = (const __fp16 *)(v_f16 + (size_t)t * kv_dim);
                for (size_t i = 0; i < kv_dim; i++) { kt[i] = (float)ks[i]; vt[i] = (float)vs[i]; }
                const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
                v2_kv_store_row(M.k_cache[layer], M.v_cache[layer], pk, kt, vt, NKV, HD, M.kv_type);
            }
        }
        free(kt); free(vt);
    }
}

void tripi_v2_moe_get_kv_f16(int layer, int pos0, int n, uint16_t *k_f16, uint16_t *v_f16) {
    if (!M.active || layer < 0 || layer >= v2_moe_nl_mem() || !M.k_cache || !M.v_cache ||
        !M.k_cache[layer] || !M.v_cache[layer] || n <= 0) return;
    const int NKV = M.spec.NKV, HD = M.spec.HD;
    const size_t kv_dim = (size_t)NKV * HD;
    const int pl = v2_moe_phys_layer(layer);
    const int rcap = v2_moe_layer_rcap(&M.layers[pl]);
    const int rsinks = v2_moe_layer_rsinks(&M.layers[pl]);
    if (M.kv_type == 0) {
        for (int t = 0; t < n; t++) {
            const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
            memcpy(k_f16 + (size_t)t * kv_dim, (__fp16 *)M.k_cache[layer] + (size_t)pk * kv_dim, kv_dim * sizeof(uint16_t));
            memcpy(v_f16 + (size_t)t * kv_dim, (__fp16 *)M.v_cache[layer] + (size_t)pk * kv_dim, kv_dim * sizeof(uint16_t));
        }
    } else {
        const size_t hb = v2_kv_head_bytes(HD, M.kv_type);
        const size_t rb = (size_t)NKV * hb;
        float *tmp = (float *)malloc((size_t)HD * sizeof(float));
        if (tmp) {
            for (int t = 0; t < n; t++) {
                const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
                const uint8_t *kr = M.k_cache[layer] + (size_t)pk * rb;
                const uint8_t *vr = M.v_cache[layer] + (size_t)pk * rb;
                for (int h = 0; h < NKV; h++) {
                    v2_kv_dequant_head_q8_0(kr + (size_t)h * hb, HD, tmp);
                    v2_f32_to_f16_vec(tmp, (__fp16 *)(k_f16 + (size_t)t * kv_dim + (size_t)h * HD), HD);
                    v2_kv_dequant_head_q8_0(vr + (size_t)h * hb, HD, tmp);
                    v2_f32_to_f16_vec(tmp, (__fp16 *)(v_f16 + (size_t)t * kv_dim + (size_t)h * HD), HD);
                }
            }
        }
        free(tmp);
    }
}

typedef struct {
    const TriPiMoeLayer *L;
    const float         *x_in;
    int                  n;
    int32_t             *top_ids;
    float               *top_wts;
} V2RouteCtx;

static void v2_moe_route_task(int tid, int nt, void *p) {
    V2RouteCtx *c = (V2RouteCtx *)p;
    const TriPiMoeLayer *L = c->L;
    const int NE = M.spec.NE;
    const int k_train = M.spec.TOPK;
    const int TOPK = v2_active_topk();
    const int k_sel = (M.wyn_mode == 1 && k_train > TOPK) ? k_train : TOPK;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    float logits[512];
    for (int t = t0; t < t1; t++) {
        const float *lt = c->x_in + (size_t)t * NE;
        float mx = -1e30f;
        for (int e = 0; e < NE; e++) {
            float s = lt[e];
            logits[e] = s;
            if (s > mx) mx = s;
        }
        if (M.spec.router_func == 1) {
            for (int e = 0; e < NE; e++) logits[e] = 1.0f / (1.0f + expf(-logits[e]));
        } else {
            float sum = 0.0f;
            for (int e = 0; e < NE; e++) { logits[e] = expf(logits[e] - mx); sum += logits[e]; }
            float inv = 1.0f / sum;
            for (int e = 0; e < NE; e++) logits[e] *= inv;
        }
        int32_t ti_all[64];
        float   tw_all[64];
        float   ts[64];
        for (int k = 0; k < k_sel; k++) { ti_all[k] = -1; ts[k] = -1e30f; tw_all[k] = 0.0f; }
        for (int e = 0; e < NE; e++) {
            float sel = logits[e] + (L->router_bias ? L->router_bias[e] : 0.0f);
            if (sel > ts[k_sel - 1]) {
                int p0 = k_sel - 1;
                while (p0 > 0 && sel > ts[p0 - 1]) {
                    ts[p0] = ts[p0 - 1]; tw_all[p0] = tw_all[p0 - 1]; ti_all[p0] = ti_all[p0 - 1]; p0--;
                }
                ts[p0] = sel; tw_all[p0] = logits[e]; ti_all[p0] = e;
            }
        }
        int32_t *ti = c->top_ids + (size_t)t * TOPK;
        float   *tw = c->top_wts + (size_t)t * TOPK;
        for (int k = 0; k < TOPK; k++) { ti[k] = ti_all[k]; tw[k] = tw_all[k]; }
        float sum_r = 0.0f;
        for (int k = 0; k < TOPK; k++) sum_r += tw[k];
        if (M.spec.norm_topk_prob) {
            float denom = (sum_r < 6.103515625e-5f) ? 6.103515625e-5f : sum_r;
            float inv = 1.0f / denom;
            for (int k = 0; k < TOPK; k++) tw[k] *= inv;
        }
        if (M.spec.expert_weights_scale > 0.0f && M.spec.expert_weights_scale != 1.0f) {
            for (int k = 0; k < TOPK; k++) tw[k] *= M.spec.expert_weights_scale;
        }
        // Watch Your Norms (Ebing & Glavas, EMNLP 2026):
        //   mode 1 (token_alpha, Eq. 4): rescale routed weights by sum(S_r) / sum(S_k_train) (exact identity at r==k_train!)
        //   mode 2 (global_alpha, Eq. 3): rescale routed weights by constant global_alpha
        if (M.wyn_mode == 1 && TOPK != k_train) {
            float sum_kt = 0.0f;
            for (int k = 0; k < k_train; k++) sum_kt += tw_all[k];
            if (sum_kt < 1e-8f) sum_kt = 1e-8f;
            float alpha = sum_r / sum_kt;
            for (int k = 0; k < TOPK; k++) tw[k] *= alpha;
        } else if (M.wyn_mode == 2 && M.global_alpha > 0.0f) {
            for (int k = 0; k < TOPK; k++) tw[k] *= M.global_alpha;
        }
    }
}

static void v2_zaya_route_tokens(const TriPiMoeLayer *L, int li, const float *x_in, int n, int32_t *top_ids, float *top_wts) {
    const int H = M.spec.H, NE = M.spec.NE, R = M.spec.router_hidden, TOPK = v2_active_topk();
    const uint16_t *w_bf16 = (M.router_bf16 && li >= 0 && li < M.spec.nl) ? M.router_bf16[li] : NULL;
    float *r_buf = M.zaya_router_tmp1;
    float *z_buf = M.zaya_router_tmp2;
    if (w_bf16) {
        v2_linear_batch((const uint8_t *)w_bf16, TRIPI_GGML_BF16, R, H, n, x_in, r_buf, R);
    } else {
        v2_linear_batch((const uint8_t *)L->router_w, TRIPI_GGML_F32, R, H, n, x_in, r_buf, R);
    }
    for (int t = 0; t < n; t++) {
        float *rt = r_buf + (size_t)t * R;
        float *st = M.zaya_router_state + (size_t)t * R;
        if (L->router_inp_b) {
            for (int j = 0; j < R; j += 4) {
                vst1q_f32(rt + j, vaddq_f32(vld1q_f32(rt + j), vld1q_f32(L->router_inp_b + j)));
            }
        }
        if (li > 0 && L->router_eda) {
            for (int j = 0; j < R; j += 4) {
                vst1q_f32(rt + j, vfmaq_f32(vld1q_f32(rt + j), vld1q_f32(st + j), vld1q_f32(L->router_eda + j)));
            }
        }
        memcpy(st, rt, (size_t)R * sizeof(float));
        v2_rmsnorm(rt, L->router_norm, R, M.spec.eps, z_buf + (size_t)t * R);
    }
    v2_linear_batch((const uint8_t *)L->router_fc1_w, TRIPI_GGML_F32, R, R, n, z_buf, r_buf, R);
    const float inv_sqrt2 = 0.7071067811865475244f;
    for (int t = 0; t < n; t++) {
        float *rt = r_buf + (size_t)t * R;
        for (int j = 0; j < R; j++) {
            float v = rt[j] + (L->router_fc1_b ? L->router_fc1_b[j] : 0.0f);
            rt[j] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        }
    }
    v2_linear_batch((const uint8_t *)L->router_fc2_w, TRIPI_GGML_F32, R, R, n, r_buf, z_buf, R);
    for (int t = 0; t < n; t++) {
        float *zt = z_buf + (size_t)t * R;
        for (int j = 0; j < R; j++) {
            float v = zt[j] + (L->router_fc2_b ? L->router_fc2_b[j] : 0.0f);
            zt[j] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        }
    }
    const int n_cls = NE + 1;
    v2_linear_batch((const uint8_t *)L->router_out_w, TRIPI_GGML_F32, n_cls, R, n, z_buf, M.router_logits, n_cls);
    for (int t = 0; t < n; t++) {
        const float *lt = M.router_logits + (size_t)t * n_cls;
        float mx = lt[0];
        for (int e = 1; e < n_cls; e++) if (lt[e] > mx) mx = lt[e];
        float probs[64] = {0};
        float sum = 0.0f;
        for (int e = 0; e < n_cls; e++) {
            probs[e] = expf(lt[e] - mx);
            sum += probs[e];
        }
        float inv_sum = 1.0f / sum;
        for (int e = 0; e < n_cls; e++) probs[e] *= inv_sum;

        int best_e = 0;
        float best_sc = probs[0] + (L->router_bias ? L->router_bias[0] : 0.0f);
        for (int e = 1; e < NE; e++) {
            float sc = probs[e] + (L->router_bias ? L->router_bias[e] : 0.0f);
            if (sc > best_sc) { best_sc = sc; best_e = e; }
        }
        float skip_sc = probs[NE] + (L->router_bias ? L->router_bias[NE] : 0.0f);
        int32_t *ti = top_ids + (size_t)t * TOPK;
        float   *tw = top_wts + (size_t)t * TOPK;
        if (skip_sc > best_sc) {
            for (int k = 0; k < TOPK; k++) { ti[k] = -1; tw[k] = 0.0f; }
        } else {
            ti[0] = best_e;
            tw[0] = probs[best_e];
            for (int k = 1; k < TOPK; k++) { ti[k] = -1; tw[k] = 0.0f; }
        }
    }
}

static void v2_moe_route_tokens(const TriPiMoeLayer *L, const float *x_in, int n, int32_t *top_ids, float *top_wts) {
    const int H = M.spec.H, NE = M.spec.NE;
    const int li = (int)(L - M.layers);
    if (M.spec.router_type == 1 && L->router_fc1_w && L->router_out_w) {
        v2_zaya_route_tokens(L, li, x_in, n, top_ids, top_wts);
        return;
    }
    const uint16_t *w_bf16 = (M.router_bf16 && li >= 0 && li < M.spec.nl) ? M.router_bf16[li] : NULL;
    if (w_bf16) {
        v2_linear_batch((const uint8_t *)w_bf16, TRIPI_GGML_BF16, NE, H, n, x_in, M.router_logits, NE);
    } else {
        v2_linear_batch((const uint8_t *)L->router_w, TRIPI_GGML_F32, NE, H, n, x_in, M.router_logits, NE);
    }
    if (M.shared_block_routing && n > 1 && n <= 32) {
        // SoloSpec Block-Shared MoE Routing: compute per-token router probs, select ONE shared top-r expert union
        // from the block-averaged probabilities, and weight each token with its OWN normalized router score!
        const int TOPK = v2_active_topk();
        float probs[32 * 512];
        float avg_p[512] = {0};
        for (int t = 0; t < n; t++) {
            const float *lt = M.router_logits + (size_t)t * NE;
            float *pt = probs + (size_t)t * NE;
            float mx = -1e30f;
            for (int e = 0; e < NE; e++) {
                float s = lt[e];
                pt[e] = s;
                if (s > mx) mx = s;
            }
            if (M.spec.router_func == 1) {
                for (int e = 0; e < NE; e++) { pt[e] = 1.0f / (1.0f + expf(-pt[e])); avg_p[e] += pt[e]; }
            } else {
                float sum = 0.0f;
                for (int e = 0; e < NE; e++) { pt[e] = expf(pt[e] - mx); sum += pt[e]; }
                float inv = 1.0f / sum;
                for (int e = 0; e < NE; e++) { pt[e] *= inv; avg_p[e] += pt[e]; }
            }
        }
        int32_t sh_ids[64];
        float   sh_sc[64];
        for (int k = 0; k < TOPK; k++) { sh_ids[k] = -1; sh_sc[k] = -1e30f; }
        for (int e = 0; e < NE; e++) {
            float sel = avg_p[e] / (float)n + (L->router_bias ? L->router_bias[e] : 0.0f);
            if (sel > sh_sc[TOPK - 1]) {
                int p0 = TOPK - 1;
                while (p0 > 0 && sel > sh_sc[p0 - 1]) { sh_sc[p0] = sh_sc[p0 - 1]; sh_ids[p0] = sh_ids[p0 - 1]; p0--; }
                sh_sc[p0] = sel; sh_ids[p0] = e;
            }
        }
        for (int t = 0; t < n; t++) {
            const float *pt = probs + (size_t)t * NE;
            int32_t *ti = top_ids + (size_t)t * TOPK;
            float   *tw = top_wts + (size_t)t * TOPK;
            float s = 0.0f;
            for (int k = 0; k < TOPK; k++) { ti[k] = sh_ids[k]; tw[k] = pt[sh_ids[k]]; s += tw[k]; }
            if (M.spec.norm_topk_prob) {
                if (s < 6.103515625e-5f) s = 6.103515625e-5f;
                float inv = 1.0f / s;
                for (int k = 0; k < TOPK; k++) tw[k] *= inv;
            }
            if (M.spec.expert_weights_scale > 0.0f && M.spec.expert_weights_scale != 1.0f) {
                for (int k = 0; k < TOPK; k++) tw[k] *= M.spec.expert_weights_scale;
            }
        }
        return;
    }
    V2RouteCtx rc = { L, M.router_logits, n, top_ids, top_wts };
    if (n >= 4 && P.nt > 1) v2_parallel(v2_moe_route_task, &rc);
    else v2_moe_route_task(0, 1, &rc);
}

// Contiguous 2-Phase Lock-Free Work-Stealing M=1 MoE:
//   Phase 1: 16 contiguous gate+up+act row-halves across TOPK experts -> zero DRAM stride waste!
//   Phase 2: 16 contiguous down row-halves reading ALL nb_FF super-blocks contiguously per row!
typedef struct {
    const TriPiMoeLayer *L;
    const int32_t       *top_ids;
    const float         *top_wts;
    int                  n_exp;
    int                  phase; // 0 = gate+up+act, 1 = down
    TriPiQ8KBlock       *mid_q8k; // [n_exp, mid_q8k_stride]
    TriPiQ80Block       *mid_q80; // [n_exp, mid_q80_stride]
    float               *mid_f32; // [n_exp, FF]
    int                  mid_q8k_stride;
    int                  mid_q80_stride;
    _Atomic int          next_job;
} V2MoeM1Ctx;

static void v2_moe_m1_task(int tid, int nt, void *p) {
    V2MoeM1Ctx *c = (V2MoeM1Ctx *)p;
    const TriPiMoeLayer *L = c->L;
    const int H = M.spec.H, FF = L->ff_exp;
    const int nb_H = H / 256, nb_FF = FF / 256;
    const int nb32_H = H / 32, nb32_FF = FF / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    (void)nt;

    if (c->phase == 0) {
        // Align gate/up jobs to down quantization block (32 for IQ4_NL, 256 for Q8_K) & fuse L1-hot quant!
        const int down_q80 = (L->tdown == TRIPI_GGML_IQ4_NL);
        const int qblk = down_q80 ? 32 : 256;
        const int can_fuse = (FF >= qblk) && ((FF % qblk) == 0);
        const int n_chunks = can_fuse ? ((FF / qblk <= 4) ? (FF / qblk) : 4) : 4;
        const int nq_ff = FF / 4;
        const int total = c->n_exp * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total) break;
            int k = job / n_chunks;
            int h = job % n_chunks;
            int e = c->top_ids[k];
            if (e < 0 || e >= M.spec.NE) continue;
            int r0, r1;
            if (can_fuse) {
                int nb_tot = FF / qblk;
                r0 = ((nb_tot * h) / n_chunks) * qblk;
                r1 = ((nb_tot * (h + 1)) / n_chunks) * qblk;
            } else {
                r0 = (nq_ff * h / n_chunks) * 4;
                r1 = (nq_ff * (h + 1) / n_chunks) * 4;
            }
            const uint8_t *wg = L->wgate_exps + (size_t)e * L->gate_stride;
            const uint8_t *wu = L->wup_exps   + (size_t)e * L->up_stride;
            float *mid = c->mid_f32 + (size_t)k * FF;
            for (int r = r0; r < r1; r += 4) {
                float g4[4], u4[4];
                if (L->tgate == TRIPI_GGML_Q4_K) {
                    tripi_dot_q4k_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                            wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_Q5_K) {
                    tripi_dot_q5k_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                            wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_Q6_K) {
                    tripi_dot_q6k_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                            wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ2_XXS) {
                    tripi_dot_iq2xxs_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                               wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ3_XXS) {
                    tripi_dot_iq3xxs_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                               wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ3_S) {
                    tripi_dot_iq3s_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                             wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ2_S) {
                    tripi_dot_iq2s_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                             wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ2_XS) {
                    tripi_dot_iq2xs_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                              wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ1_M) {
                    tripi_dot_iq1m_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                             wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ4_XS) {
                    tripi_dot_iq4xs_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                              wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                } else if (L->tgate == TRIPI_GGML_IQ4_NL) {
                    tripi_dot_iq4nl_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                          wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q80[0], nb32_H, g4);
                } else if (L->tgate == TRIPI_FMT_Q3K_FAST) {
                    tripi_dot_q3kf_q8k_4rows(wg + (size_t)r * rb_g, A_BUF.q8k, nb_H, g4);
                } else {
                    tripi_dot_q3k_q8k_4rows(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g,
                                            wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, A_BUF.q8k, nb_H, g4);
                }
                if (L->tup == TRIPI_GGML_Q4_K) {
                    tripi_dot_q4k_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                            wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_Q5_K) {
                    tripi_dot_q5k_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                            wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_Q6_K) {
                    tripi_dot_q6k_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                            wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ2_XXS) {
                    tripi_dot_iq2xxs_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                               wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ3_XXS) {
                    tripi_dot_iq3xxs_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                               wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ3_S) {
                    tripi_dot_iq3s_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                             wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ2_S) {
                    tripi_dot_iq2s_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                             wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ2_XS) {
                    tripi_dot_iq2xs_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                              wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ1_M) {
                    tripi_dot_iq1m_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                             wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ4_XS) {
                    tripi_dot_iq4xs_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                              wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                } else if (L->tup == TRIPI_GGML_IQ4_NL) {
                    tripi_dot_iq4nl_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                          wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q80[0], nb32_H, u4);
                } else if (L->tup == TRIPI_FMT_Q3K_FAST) {
                    tripi_dot_q3kf_q8k_4rows(wu + (size_t)r * rb_u, A_BUF.q8k, nb_H, u4);
                } else {
                    tripi_dot_q3k_q8k_4rows(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u,
                                            wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, A_BUF.q8k, nb_H, u4);
                }
                if (M.spec.act_type == 1) {
                    for (int j = 0; j < 4; j++) mid[r + j] = (g4[j] > 0.0f ? g4[j] : 0.0f) * u4[j];
                } else {
                    float32x4_t vg = vld1q_f32(g4);
                    float32x4_t vu = vld1q_f32(u4);
                    float32x4_t vsig = vdivq_f32(vg, vaddq_f32(vdupq_n_f32(1.0f), v2_fast_exp_f32x4(vnegq_f32(vg))));
                    vst1q_f32(mid + r, vmulq_f32(vsig, vu));
                }
            }
            if (can_fuse && r1 > r0) {
                if (down_q80) tripi_quant_row_q8_0(mid + r0, r1 - r0, c->mid_q80 + (size_t)k * c->mid_q80_stride + r0 / 32);
                else          tripi_quant_row_q8_k(mid + r0, r1 - r0, c->mid_q8k + (size_t)k * c->mid_q8k_stride + r0 / 256);
            }
        }
    } else {
        // Phase 1: 100% contiguous down rows split into 4 quarters per expert -> zero stragglers & bit-exact deterministic!
        const int n_chunks = 4;
        const int nq_h = H / 4;
        const int total = c->n_exp * n_chunks;
        (void)tid;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total) break;
            int k = job / n_chunks;
            int h = job % n_chunks;
            int e = c->top_ids[k];
            float wt = c->top_wts[k];
            int r0 = (nq_h * h / n_chunks) * 4;
            int r1 = (nq_h * (h + 1) / n_chunks) * 4;
            float *dst = M.thr_acc + (size_t)k * H;
            if (e < 0 || e >= M.spec.NE) {
                memset(dst + r0, 0, (size_t)(r1 - r0) * sizeof(float));
                continue;
            }
            const uint8_t *wd = L->wdown_exps + (size_t)e * L->down_stride;
            const TriPiQ8KBlock *mq = c->mid_q8k + (size_t)k * c->mid_q8k_stride;
            const TriPiQ80Block *mq0 = c->mid_q80 + (size_t)k * c->mid_q80_stride;
            for (int r = r0; r < r1; r += 4) {
                float d4[4];
                if (L->tdown == TRIPI_GGML_Q4_K) {
                    tripi_dot_q4k_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                            wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_Q5_K) {
                    tripi_dot_q5k_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                            wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_Q6_K) {
                    tripi_dot_q6k_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                            wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ2_XXS) {
                    tripi_dot_iq2xxs_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                               wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ3_XXS) {
                    tripi_dot_iq3xxs_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                               wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ3_S) {
                    tripi_dot_iq3s_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                             wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ2_S) {
                    tripi_dot_iq2s_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                             wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ2_XS) {
                    tripi_dot_iq2xs_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                              wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ1_M) {
                    tripi_dot_iq1m_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                             wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ4_XS) {
                    tripi_dot_iq4xs_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                              wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                } else if (L->tdown == TRIPI_GGML_IQ4_NL) {
                    tripi_dot_iq4nl_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                          wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq0, nb32_FF, d4);
                } else if (L->tdown == TRIPI_FMT_Q3K_FAST) {
                    tripi_dot_q3kf_q8k_4rows(wd + (size_t)r * rb_d, mq, nb_FF, d4);
                } else {
                    tripi_dot_q3k_q8k_4rows(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d,
                                            wd + (size_t)(r + 2) * rb_d, wd + (size_t)(r + 3) * rb_d, mq, nb_FF, d4);
                }
                dst[r + 0] = wt * d4[0];
                dst[r + 1] = wt * d4[1];
                dst[r + 2] = wt * d4[2];
                dst[r + 3] = wt * d4[3];
            }
        }
    }
}

static inline void v2_moe_dot_4rows_dispatch(
    const uint8_t *w, int fmt, size_t rb, int K,
    const TriPiQ8KBlock *q8k, const TriPiQ80Block *q80, float out4[4]
) {
    const uint8_t *w0 = w, *w1 = w + rb, *w2 = w + 2 * rb, *w3 = w + 3 * rb;
    const int nb256 = K / 256, nb32 = K / 32;
    if (fmt == TRIPI_GGML_Q4_K)         tripi_dot_q4k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q5_K)    tripi_dot_q5k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q6_K)    tripi_dot_q6k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_XXS) tripi_dot_iq2xxs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ3_XXS) tripi_dot_iq3xxs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ3_S)   tripi_dot_iq3s_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_S)   tripi_dot_iq2s_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ2_XS)  tripi_dot_iq2xs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ1_M)   tripi_dot_iq1m_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ4_XS)  tripi_dot_iq4xs_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_PQ2_0)   tripi_dot_pq2_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q2_0)    tripi_dot_q2_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_Q4_0)    tripi_dot_q4_0_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
    else if (fmt == TRIPI_GGML_IQ4_NL)  tripi_dot_iq4nl_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_GGML_Q8_0)    tripi_dot_q8_0_4rows(w0, w1, w2, w3, q80, nb32, out4);
    else if (fmt == TRIPI_FMT_Q3K_FAST) tripi_dot_q3kf_q8k_4rows(w0, q8k, nb256, out4);
    else                                tripi_dot_q3k_q8k_4rows(w0, w1, w2, w3, q8k, nb256, out4);
}

// Token-Grouped Batched MoE Prefill (streams every active expert ONCE across all assigned tokens!)
typedef struct {
    const TriPiMoeLayer *L;
    const int32_t       *exp_off;   // [NE + 1]
    const int32_t       *exp_tok;   // [n * TOPK]
    const float         *exp_wt;    // [n * TOPK]
    const int32_t       *act_exps;  // LPT-sorted active experts (optional)
    int                  n_act, exp_lo, exp_hi, n_tok;
    float               *out_accum; // [n_tok, H] (updated atomically per token or via per-thread buffer!)
    const float *m_in_f32;          // [n_tok, H] for on-the-fly USMMLA Q4_K!
    float       *thr_out;           // [nt, n_tok, H]
    _Atomic int  next_e;
    int          det_static;        // 1 = deterministic LPT snake assignment across threads
} V2MoeBatchCtx;

static inline void v2_usmmla_2rows_dispatch_m16(
    const uint8_t *w0, const uint8_t *w1, int fmt, int K, int mc,
    const int8_t *xq, const float *xs, const float *xm, float o0[16], float o1[16]
) {
    if (fmt == TRIPI_GGML_Q4_K) v2_q4k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
    else                        v2_q5k_usmmla_2rows_m16(w0, w1, K, mc, xq, xs, xm, o0, o1);
}

// Thread-local 0-spill Q4_g32 USMMLA (M<=4, 621 GOPS) & Q8_i8mm4 SMMLA (M<=8, 610 GOPS) for MoE prefill!
static __attribute__((noinline)) void v2_gemm_q4g32_local_m4(
    const uint8_t * restrict w_base, int N, int K, int m_rows,
    const int8_t * restrict xq, const float * restrict xs_us, const float * restrict xsum_us,
    float * restrict y, int y_stride
) {
    const int nb = K / 32, n_b2 = nb / 2, nq = N / 4;
    const int has_p1 = (m_rows > 2);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    for (int q = 0; q < nq; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 160;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 160;
            __builtin_prefetch(p + 320, 0, 0);
            float16x8_t va16 = vld1q_f16((const __fp16 *)(p + 128));
            float16x8_t vb16 = vld1q_f16((const __fp16 *)(p + 144));
            float32x4_t aa = vcvt_f32_f16(vget_low_f16(va16));
            float32x4_t ab = vcvt_f32_f16(vget_high_f16(va16));
            float32x4_t ba = vcvt_f32_f16(vget_low_f16(vb16));
            float32x4_t bb = vcvt_f32_f16(vget_high_f16(vb16));
            for (int sub = 0; sub < 2; sub++) {
                __asm__ volatile("" : "+r"(sub));
                const int bi = b2 * 2 + sub;
                const uint8_t *ps = p + sub * 64;
                float32x4_t as = (sub == 0) ? aa : ab;
                float32x4_t bs = (sub == 0) ? ba : bb;
                float32x4_t a_lo = vzip1q_f32(as, as), a_hi = vzip2q_f32(as, as);
                float32x4_t b_lo = vzip1q_f32(bs, bs), b_hi = vzip2q_f32(bs, bs);
                uint8x16_t p0_01 = vld1q_u8(ps + 0),  p0_23 = vld1q_u8(ps + 16);
                uint8x16_t p1_01 = vld1q_u8(ps + 32), p1_23 = vld1q_u8(ps + 48);
                uint8x16_t u0 = vandq_u8(p0_01, vmask), u1 = vshrq_n_u8(p0_01, 4);
                uint8x16_t u2 = vandq_u8(p0_23, vmask), u3 = vshrq_n_u8(p0_23, 4);
                uint8x16_t v0 = vandq_u8(p1_01, vmask), v1 = vshrq_n_u8(p1_01, 4);
                uint8x16_t v2 = vandq_u8(p1_23, vmask), v3 = vshrq_n_u8(p1_23, 4);
                {
                    const int8_t *x = xq + (size_t)bi * 64;
                    int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t d0 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), u0, x0), u1, x1), u2, x2), u3, x3);
                    int32x4_t d1 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), v0, x0), v1, x1), v2, x2), v3, x3);
                    float32x4_t xs  = vld1q_f32(xs_us   + (size_t)bi * 4);
                    float32x4_t xsm = vld1q_f32(xsum_us + (size_t)bi * 4);
                    vf0_0 = vaddq_f32(vf0_0, vfmaq_f32(vmulq_f32(b_lo, xsm), vcvtq_f32_s32(d0), vmulq_f32(a_lo, xs)));
                    vf1_0 = vaddq_f32(vf1_0, vfmaq_f32(vmulq_f32(b_hi, xsm), vcvtq_f32_s32(d1), vmulq_f32(a_hi, xs)));
                }
                if (has_p1) {
                    const int8_t *x = xq + (size_t)(nb + bi) * 64;
                    int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t d0 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), u0, x0), u1, x1), u2, x2), u3, x3);
                    int32x4_t d1 = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vdupq_n_s32(0), v0, x0), v1, x1), v2, x2), v3, x3);
                    float32x4_t xs  = vld1q_f32(xs_us   + (size_t)(nb + bi) * 4);
                    float32x4_t xsm = vld1q_f32(xsum_us + (size_t)(nb + bi) * 4);
                    vf0_1 = vaddq_f32(vf0_1, vfmaq_f32(vmulq_f32(b_lo, xsm), vcvtq_f32_s32(d0), vmulq_f32(a_lo, xs)));
                    vf1_1 = vaddq_f32(vf1_1, vfmaq_f32(vmulq_f32(b_hi, xsm), vcvtq_f32_s32(d1), vmulq_f32(a_hi, xs)));
                }
            }
        }
        vst1q_f32(y + (size_t)0 * y_stride + r, vuzp1q_f32(vf0_0, vf1_0));
        if (m_rows > 1) vst1q_f32(y + (size_t)1 * y_stride + r, vuzp2q_f32(vf0_0, vf1_0));
        if (m_rows > 2) vst1q_f32(y + (size_t)2 * y_stride + r, vuzp1q_f32(vf0_1, vf1_1));
        if (m_rows > 3) vst1q_f32(y + (size_t)3 * y_stride + r, vuzp2q_f32(vf0_1, vf1_1));
    }
}

static __attribute__((noinline)) void v2_gemm_q8i8mm4_local_m8(
    const uint8_t * restrict w_base, int N, int K, int m_rows,
    const int8_t * restrict xq, const float * restrict xs_us,
    float * restrict y, int y_stride
) {
    // Note: xs_us has lane order {s0, s1, s0, s1}; SMMLA needs {s0, s0, s1, s1} = vtrn1q_f32(xs_us, xs_us)!!
    const int nb = K / 32, n_b2 = nb / 2, nq = N / 4;
    const int mpairs = (m_rows + 1) / 2;
    for (int q = 0; q < nq; q++) {
        const int r = q * 4;
        const uint8_t *wp = w_base + (size_t)q * n_b2 * 272;
        float32x4_t vf0_0 = vdupq_n_f32(0), vf0_1 = vdupq_n_f32(0), vf0_2 = vdupq_n_f32(0), vf0_3 = vdupq_n_f32(0);
        float32x4_t vf1_0 = vdupq_n_f32(0), vf1_1 = vdupq_n_f32(0), vf1_2 = vdupq_n_f32(0), vf1_3 = vdupq_n_f32(0);
        for (int b2 = 0; b2 < n_b2; b2++) {
            const uint8_t *p = wp + (size_t)b2 * 272;
            __builtin_prefetch(p + 544, 0, 0);
            float16x8_t vs16 = vld1q_f16((const __fp16 *)(p + 256));
            float32x4_t sa = vcvt_f32_f16(vget_low_f16(vs16));
            float32x4_t sb = vcvt_f32_f16(vget_high_f16(vs16));
            for (int sub = 0; sub < 2; sub++) {
                __asm__ volatile("" : "+r"(sub));
                const int bi = b2 * 2 + sub;
                float32x4_t sc = (sub == 0) ? sa : sb;
                float32x4_t s0 = vcombine_f32(vget_low_f32(sc),  vget_low_f32(sc));
                float32x4_t s1 = vcombine_f32(vget_high_f32(sc), vget_high_f32(sc));
                const int8_t *w0 = (const int8_t *)(p + sub * 128);
                const int8_t *w1 = w0 + 64;
                int8x16_t u0 = vld1q_s8(w0 + 0), u1 = vld1q_s8(w0 + 16), u2 = vld1q_s8(w0 + 32), u3 = vld1q_s8(w0 + 48);
                int8x16_t v0 = vld1q_s8(w1 + 0), v1 = vld1q_s8(w1 + 16), v2 = vld1q_s8(w1 + 32), v3 = vld1q_s8(w1 + 48);
                for (int mp = 0; mp < mpairs; mp++) {
                    const int8_t *x = xq + ((size_t)mp * nb + bi) * 64;
                    int8x16_t x0 = vld1q_s8(x + 0), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48);
                    int32x4_t a0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, u0), x1, u1), x2, u2), x3, u3);
                    int32x4_t a1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), x0, v0), x1, v1), x2, v2), x3, v3);
                    float32x4_t xu = vld1q_f32(xs_us + ((size_t)mp * nb + bi) * 4); // {s0, s1, s0, s1}
                    float32x4_t xs = vzip1q_f32(xu, xu);                            // {s0, s0, s1, s1}!
                    if (mp == 0)      { vf0_0 = vfmaq_f32(vf0_0, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_0 = vfmaq_f32(vf1_0, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else if (mp == 1) { vf0_1 = vfmaq_f32(vf0_1, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_1 = vfmaq_f32(vf1_1, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else if (mp == 2) { vf0_2 = vfmaq_f32(vf0_2, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_2 = vfmaq_f32(vf1_2, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                    else              { vf0_3 = vfmaq_f32(vf0_3, vcvtq_f32_s32(a0), vmulq_f32(xs, s0)); vf1_3 = vfmaq_f32(vf1_3, vcvtq_f32_s32(a1), vmulq_f32(xs, s1)); }
                }
            }
        }
        vst1q_f32(y + (size_t)0 * y_stride + r, vcombine_f32(vget_low_f32(vf0_0),  vget_low_f32(vf1_0)));
        if (m_rows > 1) vst1q_f32(y + (size_t)1 * y_stride + r, vcombine_f32(vget_high_f32(vf0_0), vget_high_f32(vf1_0)));
        if (m_rows > 2) vst1q_f32(y + (size_t)2 * y_stride + r, vcombine_f32(vget_low_f32(vf0_1),  vget_low_f32(vf1_1)));
        if (m_rows > 3) vst1q_f32(y + (size_t)3 * y_stride + r, vcombine_f32(vget_high_f32(vf0_1), vget_high_f32(vf1_1)));
        if (m_rows > 4) vst1q_f32(y + (size_t)4 * y_stride + r, vcombine_f32(vget_low_f32(vf0_2),  vget_low_f32(vf1_2)));
        if (m_rows > 5) vst1q_f32(y + (size_t)5 * y_stride + r, vcombine_f32(vget_high_f32(vf0_2), vget_high_f32(vf1_2)));
        if (m_rows > 6) vst1q_f32(y + (size_t)6 * y_stride + r, vcombine_f32(vget_low_f32(vf0_3),  vget_low_f32(vf1_3)));
        if (m_rows > 7) vst1q_f32(y + (size_t)7 * y_stride + r, vcombine_f32(vget_high_f32(vf0_3), vget_high_f32(vf1_3)));
    }
}

static void v2_moe_batch_task(int tid, int nt, void *p) {
    V2MoeBatchCtx *c = (V2MoeBatchCtx *)p;
    const TriPiMoeLayer *L = c->L;
    const int H = M.spec.H, FF = L->ff_exp;
    const int nb_H = H / 256, nb_FF = FF / 256;
    const int nb32_H = H / 32, nb32_FF = FF / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    float *my_out = c->thr_out + (size_t)tid * c->n_tok * H;
    memset(my_out, 0, (size_t)c->n_tok * H * sizeof(float));
    (void)nt;

    const int gu_packed = (L->wgate_pf_exps && L->tgate_pf == TRIPI_FMT_Q4_G32 && L->wup_pf_exps && L->tup_pf == TRIPI_FMT_Q4_G32);
    const int dn_packed_q8 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_FMT_Q8_I8MM4);
    const int dn_packed_q4 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_FMT_Q4_G32);
    const int gu_usmmla = (!gu_packed && (L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                           (L->tup == TRIPI_GGML_Q4_K || L->tup == TRIPI_GGML_Q5_K) && (FF & 1) == 0);
    const int dn_usmmla = (!dn_packed_q8 && !dn_packed_q4 && (L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K) && (H & 1) == 0);
    const int gu_need_q80 = (!gu_packed && !gu_usmmla && (L->tgate == TRIPI_GGML_IQ4_NL || L->tup == TRIPI_GGML_IQ4_NL));
    const int dn_need_q80 = (!dn_packed_q8 && !dn_packed_q4 && !dn_usmmla && L->tdown == TRIPI_GGML_IQ4_NL);
    const int gu_iq_smmla = (!gu_packed && !gu_usmmla && v2_fmt_uses_iq_smmla(L->tgate, H) && v2_fmt_uses_iq_smmla(L->tup, H) && (FF & 1) == 0);
    const int dn_iq_smmla = (!dn_packed_q8 && !dn_packed_q4 && !dn_usmmla && v2_fmt_uses_iq_smmla(L->tdown, FF) && (H & 1) == 0);
    const int gu_iq4nl_m16 = (!gu_packed && !gu_usmmla && !gu_iq_smmla && L->tgate == TRIPI_GGML_IQ4_NL && L->tup == TRIPI_GGML_IQ4_NL && (FF & 1) == 0);
    const int dn_iq4nl_m16 = (!dn_packed_q8 && !dn_packed_q4 && !dn_usmmla && !dn_iq_smmla && L->tdown == TRIPI_GGML_IQ4_NL && (H & 1) == 0);
    const int step_m = (dn_packed_q4) ? 4 :
                       (((gu_iq_smmla || gu_usmmla || gu_iq4nl_m16) && (dn_iq_smmla || dn_usmmla || dn_iq4nl_m16)) ? 16 : 8);

    const V2MoeBatchScratch *bs = &M.batch_scratch;
    uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
    const int x8_stride  = bs->x8_stride;
    const int m8_stride  = bs->m8_stride;
    const int x80_stride = bs->x80_stride;
    const int m80_stride = bs->m80_stride;
    TriPiQ8KBlock *x8       = (TriPiQ8KBlock *)(tbase + bs->off_x8);
    TriPiQ8KBlock *m8       = (TriPiQ8KBlock *)(tbase + bs->off_m8);
    TriPiQ80Block *x80      = (TriPiQ80Block *)(tbase + bs->off_x80);
    TriPiQ80Block *m80      = (TriPiQ80Block *)(tbase + bs->off_m80);
    float         *x_f32_16 = (float         *)(tbase + bs->off_x_f32);
    int8_t        *xq_h     = (int8_t        *)(tbase + bs->off_xq_h);
    float         *xs_h     = (float         *)(tbase + bs->off_xs_h);
    float         *xm_h     = (float         *)(tbase + bs->off_xm_h);
    int8_t        *xq_f     = (int8_t        *)(tbase + bs->off_xq_f);
    float         *xs_f     = (float         *)(tbase + bs->off_xs_f);
    float         *xm_f     = (float         *)(tbase + bs->off_xm_f);
    float         *gate_b   = (float         *)(tbase + bs->off_gate_b);
    float         *up_b     = (float         *)(tbase + bs->off_up_b);
    float         *mid8     = (float         *)(tbase + bs->off_mid8);
    float         *dn_b     = (float         *)(tbase + bs->off_dn_b);

    int local_step = 0;
    while (1) {
        int idx_e;
        if (c->det_static) {
            int blk = local_step++;
            int lane = (blk & 1) ? (nt - 1 - tid) : tid;
            idx_e = blk * nt + lane;
        } else {
            idx_e = atomic_fetch_add_explicit(&c->next_e, 1, memory_order_relaxed);
        }
        int e;
        if (c->act_exps) {
            if (idx_e >= c->n_act) break;
            e = c->act_exps[idx_e];
        } else {
            if (idx_e >= c->exp_hi) break;
            e = idx_e;
        }
        const int s0 = c->exp_off[e], s1 = c->exp_off[e + 1];
        if (s0 >= s1) continue;
        const uint8_t *wg = L->wgate_exps + (size_t)e * L->gate_stride;
        const uint8_t *wu = L->wup_exps   + (size_t)e * L->up_stride;
        const uint8_t *wd = L->wdown_exps + (size_t)e * L->down_stride;
        const uint8_t *wg_pf = L->wgate_pf_exps ? (L->wgate_pf_exps + (size_t)e * L->gate_pf_stride) : NULL;
        const uint8_t *wu_pf = L->wup_pf_exps   ? (L->wup_pf_exps   + (size_t)e * L->up_pf_stride)   : NULL;
        const uint8_t *wd_pf = L->wdown_pf_exps ? (L->wdown_pf_exps + (size_t)e * L->down_pf_stride) : NULL;

        for (int idx = s0; idx < s1; idx += step_m) {
            const int mc = (s1 - idx < step_m) ? (s1 - idx) : step_m;
            int toks[16];
            float wts[16];
            for (int t = 0; t < mc; t++) {
                toks[t] = c->exp_tok[idx + t];
                wts[t]  = c->exp_wt[idx + t];
                if (gu_packed || gu_usmmla) memcpy(x_f32_16 + (size_t)t * H, c->m_in_f32 + (size_t)toks[t] * H, (size_t)H * sizeof(float));
                else {
                    memcpy(x8 + (size_t)t * x8_stride, M.m_q8k + (size_t)toks[t] * nb_H, (size_t)nb_H * sizeof(TriPiQ8KBlock));
                    if (gu_need_q80) tripi_quant_row_q8_0(c->m_in_f32 + (size_t)toks[t] * H, H, x80 + (size_t)t * x80_stride);
                }
            }
            if (gu_packed) {
                v2_quant_q4k_usmmla_acts(x_f32_16, mc, H, xq_h, xs_h, xm_h);
                const int m0 = (mc < 4) ? mc : 4;
                v2_gemm_q4g32_local_m4(wg_pf, FF, H, m0, xq_h, xs_h, xm_h, gate_b, FF);
                v2_gemm_q4g32_local_m4(wu_pf, FF, H, m0, xq_h, xs_h, xm_h, up_b,   FF);
                if (mc > 4) {
                    const int nb_h = H / 32;
                    v2_gemm_q4g32_local_m4(wg_pf, FF, H, mc - 4, xq_h + (size_t)2 * nb_h * 64, xs_h + (size_t)2 * nb_h * 4, xm_h + (size_t)2 * nb_h * 4, gate_b + (size_t)4 * FF, FF);
                    v2_gemm_q4g32_local_m4(wu_pf, FF, H, mc - 4, xq_h + (size_t)2 * nb_h * 64, xs_h + (size_t)2 * nb_h * 4, xm_h + (size_t)2 * nb_h * 4, up_b   + (size_t)4 * FF, FF);
                }
                const float32x4_t one = vdupq_n_f32(1.0f);
                const float32x4_t zero = vdupq_n_f32(0.0f);
                for (int t = 0; t < mc; t++) {
                    const float *gt = gate_b + (size_t)t * FF;
                    const float *ut = up_b   + (size_t)t * FF;
                    float *mt = mid8 + (size_t)t * FF;
                    if (M.spec.act_type == 1) {
                        for (int r = 0; r < FF; r += 4) vst1q_f32(mt + r, vmulq_f32(vmaxq_f32(vld1q_f32(gt + r), zero), vld1q_f32(ut + r)));
                    } else {
                        for (int r = 0; r < FF; r += 4) {
                            float32x4_t g = vld1q_f32(gt + r);
                            vst1q_f32(mt + r, vmulq_f32(vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g)))), vld1q_f32(ut + r)));
                        }
                    }
                }
            } else if (gu_usmmla) {
                v2_quant_q4k_usmmla_acts(x_f32_16, mc, H, xq_h, xs_h, xm_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    v2_usmmla_2rows_dispatch_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, H, mc, xq_h, xs_h, xm_h, g0, g1);
                    v2_usmmla_2rows_dispatch_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   H, mc, xq_h, xs_h, xm_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * FF + r] = g0[t]; gate_b[(size_t)t * FF + r + 1] = g1[t];
                        up_b[(size_t)t * FF + r]   = u0[t]; up_b[(size_t)t * FF + r + 1]   = u1[t];
                    }
                }
                const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
                for (int t = 0; t < mc; t++) {
                    const float *gt = gate_b + (size_t)t * FF, *ut = up_b + (size_t)t * FF;
                    float *mt = mid8 + (size_t)t * FF;
                    if (M.spec.act_type == 1) {
                        for (int r = 0; r < FF; r += 4) vst1q_f32(mt + r, vmulq_f32(vmaxq_f32(vld1q_f32(gt + r), zero), vld1q_f32(ut + r)));
                    } else {
                        for (int r = 0; r < FF; r += 4) {
                            float32x4_t g = vld1q_f32(gt + r);
                            vst1q_f32(mt + r, vmulq_f32(vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g)))), vld1q_f32(ut + r)));
                        }
                    }
                }
            } else if (mc == 1 && (FF & 3) == 0) {
                const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
                float *mt = mid8;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    v2_moe_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, x8, x80, g4);
                    v2_moe_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, x8, x80, u4);
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    if (M.spec.act_type == 1) {
                        vst1q_f32(mt + r, vmulq_f32(vmaxq_f32(vg, zero), vu));
                    } else {
                        vst1q_f32(mt + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                    }
                }
            } else if (mc > 1 && gu_iq_smmla) {
                tripi_pack_q8k_smmla_m16(x8, x8_stride, nb_H, mc, xq_h, xs_h);
                if (L->tgate == TRIPI_FMT_Q3K_FAST && L->tup == TRIPI_FMT_Q3K_FAST && (FF & 3) == 0) {
                    for (int r = 0; r < FF; r += 4) {
                        float g0[16], g1[16], g2[16], g3[16], u0[16], u1[16], u2[16], u3[16];
                        tripi_q3kf_smmla_4rows_m16(wg + (size_t)r * rb_g, nb_H, mc, xq_h, xs_h, g0, g1, g2, g3);
                        tripi_q3kf_smmla_4rows_m16(wu + (size_t)r * rb_u, nb_H, mc, xq_h, xs_h, u0, u1, u2, u3);
                        for (int t = 0; t < mc; t++) {
                            float *gt = gate_b + (size_t)t * FF + r, *ut = up_b + (size_t)t * FF + r;
                            gt[0] = g0[t]; gt[1] = g1[t]; gt[2] = g2[t]; gt[3] = g3[t];
                            ut[0] = u0[t]; ut[1] = u1[t]; ut[2] = u2[t]; ut[3] = u3[t];
                        }
                    }
                } else {
                    for (int r = 0; r < FF; r += 2) {
                        float g0[16], g1[16], u0[16], u1[16];
                        tripi_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, L->tgate, nb_H, mc, xq_h, xs_h, g0, g1);
                        tripi_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, L->tup,   nb_H, mc, xq_h, xs_h, u0, u1);
                        for (int t = 0; t < mc; t++) {
                            gate_b[(size_t)t * FF + r]     = g0[t]; gate_b[(size_t)t * FF + r + 1] = g1[t];
                            up_b[(size_t)t * FF + r]       = u0[t]; up_b[(size_t)t * FF + r + 1]   = u1[t];
                        }
                    }
                }
                const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
                for (int t = 0; t < mc; t++) {
                    const float *gt = gate_b + (size_t)t * FF, *ut = up_b + (size_t)t * FF;
                    float *mt = mid8 + (size_t)t * FF;
                    if (M.spec.act_type == 1) {
                        for (int r = 0; r < FF; r += 4) vst1q_f32(mt + r, vmulq_f32(vmaxq_f32(vld1q_f32(gt + r), zero), vld1q_f32(ut + r)));
                    } else {
                        for (int r = 0; r < FF; r += 4) {
                            float32x4_t g = vld1q_f32(gt + r);
                            vst1q_f32(mt + r, vmulq_f32(vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g)))), vld1q_f32(ut + r)));
                        }
                    }
                }
            } else if (mc > 1 && gu_iq4nl_m16) {
                tripi_pack_q80_smmla_m8(x80, x80_stride, nb32_H, mc, xq_h, xs_h);
                for (int r = 0; r < FF; r += 2) {
                    float g0[16], g1[16], u0[16], u1[16];
                    tripi_iq4nl_smmla_2rows_m16(wg + (size_t)r * rb_g, wg + (size_t)(r + 1) * rb_g, nb32_H, mc, xq_h, xs_h, g0, g1);
                    tripi_iq4nl_smmla_2rows_m16(wu + (size_t)r * rb_u, wu + (size_t)(r + 1) * rb_u, nb32_H, mc, xq_h, xs_h, u0, u1);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * FF + r]     = g0[t]; gate_b[(size_t)t * FF + r + 1] = g1[t];
                        up_b[(size_t)t * FF + r]       = u0[t]; up_b[(size_t)t * FF + r + 1]   = u1[t];
                    }
                }
                const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
                for (int t = 0; t < mc; t++) {
                    const float *gt = gate_b + (size_t)t * FF, *ut = up_b + (size_t)t * FF;
                    float *mt = mid8 + (size_t)t * FF;
                    if (M.spec.act_type == 1) {
                        for (int r = 0; r < FF; r += 4) vst1q_f32(mt + r, vmulq_f32(vmaxq_f32(vld1q_f32(gt + r), zero), vld1q_f32(ut + r)));
                    } else {
                        for (int r = 0; r < FF; r += 4) {
                            float32x4_t g = vld1q_f32(gt + r);
                            vst1q_f32(mt + r, vmulq_f32(vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g)))), vld1q_f32(ut + r)));
                        }
                    }
                }
            } else {
                for (int r = 0; r < FF; r++) {
                    float g8[8], u8[8];
                    if (L->tgate == TRIPI_GGML_Q4_K)        tripi_gemm_q4k_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_Q5_K)   tripi_gemm_q5k_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_Q6_K)   tripi_gemm_q6k_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ2_XXS) tripi_gemm_iq2xxs_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ3_XXS) tripi_gemm_iq3xxs_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ3_S)  tripi_gemm_iq3s_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ2_S)  tripi_gemm_iq2s_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ2_XS) tripi_gemm_iq2xs_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ1_M)  tripi_gemm_iq1m_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ4_XS) tripi_gemm_iq4xs_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    else if (L->tgate == TRIPI_GGML_IQ4_NL) tripi_gemm_iq4nl_m8(wg + (size_t)r * rb_g, x80, x80_stride, nb32_H, mc, g8);
                    else                                    tripi_gemm_q3k_m8(wg + (size_t)r * rb_g, x8, x8_stride, nb_H, mc, g8);
                    if (L->tup == TRIPI_GGML_Q4_K)          tripi_gemm_q4k_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_Q5_K)     tripi_gemm_q5k_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_Q6_K)     tripi_gemm_q6k_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ2_XXS)  tripi_gemm_iq2xxs_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ3_XXS)  tripi_gemm_iq3xxs_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ3_S)    tripi_gemm_iq3s_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ2_S)    tripi_gemm_iq2s_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ2_XS)   tripi_gemm_iq2xs_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ1_M)    tripi_gemm_iq1m_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ4_XS)   tripi_gemm_iq4xs_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    else if (L->tup == TRIPI_GGML_IQ4_NL)   tripi_gemm_iq4nl_m8(wu + (size_t)r * rb_u, x80, x80_stride, nb32_H, mc, u8);
                    else                                    tripi_gemm_q3k_m8(wu + (size_t)r * rb_u, x8, x8_stride, nb_H, mc, u8);
                    for (int t = 0; t < mc; t++) {
                        gate_b[(size_t)t * FF + r] = g8[t];
                        up_b[(size_t)t * FF + r]   = u8[t];
                    }
                }
                const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);
                for (int t = 0; t < mc; t++) {
                    const float *gt = gate_b + (size_t)t * FF, *ut = up_b + (size_t)t * FF;
                    float *mt = mid8 + (size_t)t * FF;
                    if (M.spec.act_type == 1) {
                        for (int r = 0; r < FF; r += 4) vst1q_f32(mt + r, vmulq_f32(vmaxq_f32(vld1q_f32(gt + r), zero), vld1q_f32(ut + r)));
                    } else {
                        for (int r = 0; r < FF; r += 4) {
                            float32x4_t g = vld1q_f32(gt + r);
                            vst1q_f32(mt + r, vmulq_f32(vdivq_f32(g, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g)))), vld1q_f32(ut + r)));
                        }
                    }
                }
            }
            if (dn_packed_q8 || dn_packed_q4) {
                v2_quant_q4k_usmmla_acts(mid8, mc, FF, xq_f, xs_f, xm_f);
                if (dn_packed_q8) v2_gemm_q8i8mm4_local_m8(wd_pf, H, FF, mc, xq_f, xs_f, dn_b, H);
                else              v2_gemm_q4g32_local_m4(wd_pf, H, FF, mc, xq_f, xs_f, xm_f, dn_b, H);
                for (int t = 0; t < mc; t++) {
                    float *dst = my_out + (size_t)toks[t] * H;
                    const float *src = dn_b + (size_t)t * H;
                    float32x4_t vw = vdupq_n_f32(wts[t]);
                    for (int r = 0; r < H; r += 4) vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(src + r), vw));
                }
            } else if (dn_usmmla) {
                v2_quant_q4k_usmmla_acts(mid8, mc, FF, xq_f, xs_f, xm_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    v2_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF, mc, xq_f, xs_f, xm_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                        my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                    }
                }
            } else if (mc == 1 && (H & 3) == 0) {
                if (dn_need_q80) tripi_quant_row_q8_0(mid8, FF, m80);
                else             tripi_quant_row_q8_k(mid8, FF, m8);
                float *dst = my_out + (size_t)toks[0] * H;
                float32x4_t vw = vdupq_n_f32(wts[0]);
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    v2_moe_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, m8, m80, d4);
                    vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
            } else if (mc > 1 && dn_iq_smmla) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_k(mid8 + (size_t)t * FF, FF, m8 + (size_t)t * m8_stride);
                tripi_pack_q8k_smmla_m16(m8, m8_stride, nb_FF, mc, xq_f, xs_f);
                if (L->tdown == TRIPI_FMT_Q3K_FAST && (H & 3) == 0) {
                    for (int r = 0; r < H; r += 4) {
                        float d0[16], d1[16], d2[16], d3[16];
                        tripi_q3kf_smmla_4rows_m16(wd + (size_t)r * rb_d, nb_FF, mc, xq_f, xs_f, d0, d1, d2, d3);
                        for (int t = 0; t < mc; t++) {
                            float *dst = my_out + (size_t)toks[t] * H + r;
                            float wt = wts[t];
                            dst[0] += wt * d0[t]; dst[1] += wt * d1[t]; dst[2] += wt * d2[t]; dst[3] += wt * d3[t];
                        }
                    }
                } else {
                    for (int r = 0; r < H; r += 2) {
                        float d0[16], d1[16];
                        tripi_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, nb_FF, mc, xq_f, xs_f, d0, d1);
                        for (int t = 0; t < mc; t++) {
                            my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                            my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                        }
                    }
                }
            } else if (mc > 1 && dn_iq4nl_m16) {
                for (int t = 0; t < mc; t++) tripi_quant_row_q8_0(mid8 + (size_t)t * FF, FF, m80 + (size_t)t * m80_stride);
                tripi_pack_q80_smmla_m8(m80, m80_stride, nb32_FF, mc, xq_f, xs_f);
                for (int r = 0; r < H; r += 2) {
                    float d0[16], d1[16];
                    tripi_iq4nl_smmla_2rows_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, nb32_FF, mc, xq_f, xs_f, d0, d1);
                    for (int t = 0; t < mc; t++) {
                        my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                        my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                    }
                }
            } else {
                if (dn_need_q80) {
                    for (int t = 0; t < mc; t++) tripi_quant_row_q8_0(mid8 + (size_t)t * FF, FF, m80 + (size_t)t * m80_stride);
                } else {
                    for (int t = 0; t < mc; t++) tripi_quant_row_q8_k(mid8 + (size_t)t * FF, FF, m8  + (size_t)t * m8_stride);
                }
                for (int r = 0; r < H; r++) {
                    float d8[8];
                    if (L->tdown == TRIPI_GGML_Q5_K)         tripi_gemm_q5k_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_Q6_K)    tripi_gemm_q6k_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ2_XXS) tripi_gemm_iq2xxs_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ3_XXS) tripi_gemm_iq3xxs_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ3_S)   tripi_gemm_iq3s_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ2_S)   tripi_gemm_iq2s_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ2_XS)  tripi_gemm_iq2xs_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ1_M)   tripi_gemm_iq1m_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ4_XS)  tripi_gemm_iq4xs_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    else if (L->tdown == TRIPI_GGML_IQ4_NL)  tripi_gemm_iq4nl_m8(wd + (size_t)r * rb_d, m80, m80_stride, nb32_FF, mc, d8);
                    else                                     tripi_gemm_q3k_m8(wd + (size_t)r * rb_d, m8, m8_stride, nb_FF, mc, d8);
                    for (int t = 0; t < mc; t++) {
                        my_out[(size_t)toks[t] * H + r] += wts[t] * d8[t];
                    }
                }
            }
        }
    }
}

static inline int v2_sm_det_reduce_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_SM_DET_REDUCE");
        v = (!e || e[0] != '0') ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static inline int v2_early_route_pf_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_EARLY_ROUTE_PF");
        v = (!e || e[0] != '0') ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static inline int v2_sm_packed_mode(void) {
    static _Atomic int cached = -999;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v == -999) {
        const char *e = getenv("TRIPI_SM_PACKED");
        v = e ? atoi(e) : 1;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static inline int v2_sm_fused_single_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_SM_FUSED_SINGLE");
        v = (e && e[0] == '1') ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static inline int v2_moe_lpt_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_MOE_LPT");
        v = (!e || e[0] != '0') ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

typedef struct {
    const float   *slot_out;
    const int32_t *rank_to_slot;
    float         *out_accum;
    int            n_tok, H, topk;
} V2MoeSlotReduceCtx;

static void v2_moe_slot_reduce_task(int tid, int nt, void *p) {
    const V2MoeSlotReduceCtx *c = (const V2MoeSlotReduceCtx *)p;
    const int H = c->H, topk = c->topk;
    const int n16 = H / 16;
    int h0, h1;
    if (n16 >= nt) {
        h0 = ((n16 * tid) / nt) * 16;
        h1 = (tid == nt - 1) ? H : (((n16 * (tid + 1)) / nt) * 16);
    } else {
        const int n4 = H / 4;
        h0 = ((n4 * tid) / nt) * 4;
        h1 = (tid == nt - 1) ? H : (((n4 * (tid + 1)) / nt) * 4);
    }
    if (h0 >= h1) return;
    for (int t = 0; t < c->n_tok; t++) {
        const int32_t *r2s = c->rank_to_slot + (size_t)t * topk;
        float *dst = c->out_accum + (size_t)t * H;
        int h = h0;
        for (; h + 4 <= h1; h += 4) {
            float32x4_t acc = vld1q_f32(dst + h);
            for (int k = 0; k < topk; k++) {
                const int ps = r2s[k];
                if (ps >= 0) {
                    acc = vaddq_f32(acc, vld1q_f32(c->slot_out + (size_t)ps * H + h));
                }
            }
            vst1q_f32(dst + h, acc);
        }
        for (; h < h1; h++) {
            float acc = dst[h];
            for (int k = 0; k < topk; k++) {
                const int ps = r2s[k];
                if (ps >= 0) acc += c->slot_out[(size_t)ps * H + h];
            }
            dst[h] = acc;
        }
    }
}

typedef struct {
    const TriPiMoeLayer *L;
    const float         *m_in;
    const int32_t       *exp_tok;
    const float         *exp_wt;
    const int32_t       *act_e;
    const int32_t       *act_a;
    const int32_t       *act_mc;
    const int32_t       *act_mp_off;
    int                  n_act, n_multi, n_tok, phase;
    int                  gu_packed, dn_packed_q8, dn_packed_q4;
    int                  gu_usmmla, gu_iq_smmla, dn_usmmla, dn_iq_smmla, dn_need_q80;
    int                  fused_single, det_reduce;
    float               *thr_out;
    float               *slot_out;
    _Atomic int          next_job;
} V2MoeSmCtx;

static void v2_moe_sm_task(int tid, int nt, void *p) {
    V2MoeSmCtx *c = (V2MoeSmCtx *)p;
    const TriPiMoeLayer *L = c->L;
    const int H = M.spec.H, FF = L->ff_exp;
    const int nb_H = H / 256, nb32_H = H / 32, nb_ff = FF / 256, nb32_ff = FF / 32;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const size_t rb_d = tripi_ggml_row_bytes(L->tdown, FF);
    const float32x4_t one = vdupq_n_f32(1.0f), zero = vdupq_n_f32(0.0f);

    if (c->phase == 0) {
        const int n_work = c->fused_single ? c->n_multi : c->n_act;
        if (n_work <= 0) return;
        const int n_chunks = (FF >= 256) ? 4 : 2;
        const int nq_ff = FF / 4;
        const int total_jobs = n_work * n_chunks;
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total_jobs) break;
            int ae = job / n_chunks, ch = job % n_chunks;
            int e  = c->act_e[ae], a = c->act_a[ae], mc = c->act_mc[ae];
            int r0 = (nq_ff * ch / n_chunks) * 4, r1 = (nq_ff * (ch + 1) / n_chunks) * 4;
            const uint8_t *wg = L->wgate_exps + (size_t)e * L->gate_stride;
            const uint8_t *wu = L->wup_exps   + (size_t)e * L->up_stride;
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                const TriPiQ8KBlock *x8_0  = M.m_q8k + (size_t)tok0 * nb_H;
                const TriPiQ80Block *x80_0 = M.m_q80 + (size_t)tok0 * nb32_H;
                float *mid = M.sm_mid_f32 + (size_t)a * FF;
                for (int r = r0; r < r1; r += 4) {
                    float g4[4], u4[4];
                    v2_moe_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, x8_0, x80_0, g4);
                    v2_moe_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, x8_0, x80_0, u4);
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    if (M.spec.act_type == 1) vst1q_f32(mid + r, vmulq_f32(vmaxq_f32(vg, zero), vu));
                    else vst1q_f32(mid + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                }
            } else if (c->gu_packed) {
                int mp_off = c->act_mp_off[ae];
                const int rc = r1 - r0;
                const int8_t *xq = M.sm_xq_h + (size_t)mp_off * 2 * H;
                const float  *xs = M.sm_xs_h + (size_t)mp_off * nb32_H * 4;
                const float  *xm = M.sm_xm_h + (size_t)mp_off * nb32_H * 4;
                const size_t qoff = (size_t)(r0 / 4) * (size_t)(H / 64) * 160;
                const uint8_t *wgp = L->wgate_pf_exps + (size_t)e * L->gate_pf_stride + qoff;
                const uint8_t *wup = L->wup_pf_exps   + (size_t)e * L->up_pf_stride   + qoff;
                const V2MoeBatchScratch *bs = &M.batch_scratch;
                uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
                float *gb = (float *)(tbase + bs->off_gate_b);
                float *ub = (float *)(tbase + bs->off_up_b);
                const int m0 = (mc < 4) ? mc : 4;
                v2_gemm_q4g32_local_m4(wgp, rc, H, m0, xq, xs, xm, gb, rc);
                v2_gemm_q4g32_local_m4(wup, rc, H, m0, xq, xs, xm, ub, rc);
                if (mc > 4) {
                    v2_gemm_q4g32_local_m4(wgp, rc, H, mc - 4, xq + (size_t)2 * nb32_H * 64, xs + (size_t)2 * nb32_H * 4, xm + (size_t)2 * nb32_H * 4, gb + (size_t)4 * rc, rc);
                    v2_gemm_q4g32_local_m4(wup, rc, H, mc - 4, xq + (size_t)2 * nb32_H * 64, xs + (size_t)2 * nb32_H * 4, xm + (size_t)2 * nb32_H * 4, ub + (size_t)4 * rc, rc);
                }
                for (int t = 0; t < mc; t++) {
                    const float *gt = gb + (size_t)t * rc, *ut = ub + (size_t)t * rc;
                    float *dst = M.sm_mid_f32 + (size_t)(a + t) * FF + r0;
                    if (M.spec.act_type == 1) {
                        for (int r = 0; r < rc; r += 4) vst1q_f32(dst + r, vmulq_f32(vmaxq_f32(vld1q_f32(gt + r), zero), vld1q_f32(ut + r)));
                    } else {
                        for (int r = 0; r < rc; r += 4) {
                            float32x4_t vg = vld1q_f32(gt + r);
                            vst1q_f32(dst + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vld1q_f32(ut + r)));
                        }
                    }
                }
            } else if (c->gu_usmmla) {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = M.sm_xq_h + (size_t)mp_off * 2 * H;
                const float  *xs = M.sm_xs_h + (size_t)mp_off * nb32_H * 4;
                const float  *xm = M.sm_xm_h + (size_t)mp_off * nb32_H * 4;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16], ua0[16], ua1[16], ub0[16], ub1[16];
                    v2_usmmla_2rows_dispatch_m16(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, L->tgate, H, mc, xq, xs, xm, ga0, ga1);
                    v2_usmmla_2rows_dispatch_m16(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, L->tgate, H, mc, xq, xs, xm, gb0, gb1);
                    v2_usmmla_2rows_dispatch_m16(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, L->tup,   H, mc, xq, xs, xm, ua0, ua1);
                    v2_usmmla_2rows_dispatch_m16(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, L->tup,   H, mc, xq, xs, xm, ub0, ub1);
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                        float *dst = M.sm_mid_f32 + (size_t)(a + t) * FF + r;
                        if (M.spec.act_type == 1) vst1q_f32(dst, vmulq_f32(vmaxq_f32(vg, zero), vu));
                        else vst1q_f32(dst, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                    }
                }
            } else {
                int mp_off = c->act_mp_off[ae];
                const int8_t *xq = M.sm_xq_h + (size_t)mp_off * 2 * H;
                const float  *xs = M.sm_xs_h + (size_t)mp_off * nb_H * 4;
                for (int r = r0; r < r1; r += 4) {
                    float ga0[16], ga1[16], gb0[16], gb1[16], ua0[16], ua1[16], ub0[16], ub1[16];
                    if (L->tgate == TRIPI_FMT_Q3K_FAST) tripi_q3kf_smmla_4rows_m16(wg + (size_t)r * rb_g, nb_H, mc, xq, xs, ga0, ga1, gb0, gb1);
                    else {
                        tripi_iq_smmla_2rows_dispatch(wg + (size_t)r * rb_g,       wg + (size_t)(r + 1) * rb_g, L->tgate, nb_H, mc, xq, xs, ga0, ga1);
                        tripi_iq_smmla_2rows_dispatch(wg + (size_t)(r + 2) * rb_g, wg + (size_t)(r + 3) * rb_g, L->tgate, nb_H, mc, xq, xs, gb0, gb1);
                    }
                    if (L->tup == TRIPI_FMT_Q3K_FAST) tripi_q3kf_smmla_4rows_m16(wu + (size_t)r * rb_u, nb_H, mc, xq, xs, ua0, ua1, ub0, ub1);
                    else {
                        tripi_iq_smmla_2rows_dispatch(wu + (size_t)r * rb_u,       wu + (size_t)(r + 1) * rb_u, L->tup,   nb_H, mc, xq, xs, ua0, ua1);
                        tripi_iq_smmla_2rows_dispatch(wu + (size_t)(r + 2) * rb_u, wu + (size_t)(r + 3) * rb_u, L->tup,   nb_H, mc, xq, xs, ub0, ub1);
                    }
                    for (int t = 0; t < mc; t++) {
                        float g4[4] = { ga0[t], ga1[t], gb0[t], gb1[t] };
                        float u4[4] = { ua0[t], ua1[t], ub0[t], ub1[t] };
                        float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                        float *dst = M.sm_mid_f32 + (size_t)(a + t) * FF + r;
                        if (M.spec.act_type == 1) vst1q_f32(dst, vmulq_f32(vmaxq_f32(vg, zero), vu));
                        else vst1q_f32(dst, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                    }
                }
            }
        }
    } else if (c->phase == 1) {
        const int n_work = c->fused_single ? c->n_multi : c->n_act;
        for (int ae = tid; ae < n_work; ae += nt) {
            int a = c->act_a[ae], mc = c->act_mc[ae];
            if (mc == 1) {
                if (c->dn_need_q80) tripi_quant_row_q8_0(M.sm_mid_f32 + (size_t)a * FF, FF, M.sm_mid_q80 + (size_t)a * nb32_ff);
                else                tripi_quant_row_q8_k(M.sm_mid_f32 + (size_t)a * FF, FF, M.sm_mid_q8k + (size_t)a * nb_ff);
            } else {
                int mp_off = c->act_mp_off[ae];
                if (c->dn_usmmla || c->dn_packed_q8 || c->dn_packed_q4) {
                    v2_quant_q4k_usmmla_acts(
                        M.sm_mid_f32 + (size_t)a * FF, mc, FF,
                        M.sm_xq_f + (size_t)mp_off * 2 * FF,
                        M.sm_xs_f + (size_t)mp_off * nb32_ff * 4,
                        M.sm_xm_f + (size_t)mp_off * nb32_ff * 4
                    );
                } else {
                    for (int t = 0; t < mc; t++) {
                        tripi_quant_row_q8_k(M.sm_mid_f32 + (size_t)(a + t) * FF, FF, M.sm_mid_q8k + (size_t)(a + t) * nb_ff);
                    }
                    tripi_pack_q8k_smmla_m16(
                        M.sm_mid_q8k + (size_t)a * nb_ff, nb_ff, nb_ff, mc,
                        M.sm_xq_f + (size_t)mp_off * 2 * FF,
                        M.sm_xs_f + (size_t)mp_off * nb_ff * 4
                    );
                }
            }
        }
    } else {
        const int n_chunks = 4;
        const int nq_h = H / 4;
        const int multi_jobs = c->fused_single ? (c->n_multi * n_chunks) : (c->n_act * n_chunks);
        const int total_jobs = c->fused_single ? (multi_jobs + (c->n_act - c->n_multi)) : multi_jobs;
        const int det = c->det_reduce;
        float *my_out = det ? NULL : (c->thr_out + (size_t)tid * c->n_tok * H);
        if (!det) memset(my_out, 0, (size_t)c->n_tok * H * sizeof(float));
        const V2MoeBatchScratch *bs = &M.batch_scratch;
        uint8_t *tbase = (uint8_t *)bs->slab + (size_t)tid * bs->per_thr_bytes;
        float         *mid_s = (float         *)(tbase + bs->off_mid8);
        TriPiQ8KBlock *mq_s  = (TriPiQ8KBlock *)(tbase + bs->off_m8);
        TriPiQ80Block *mq0_s = (TriPiQ80Block *)(tbase + bs->off_m80);
        float         *db    = (float         *)(tbase + bs->off_dn_b);
        while (1) {
            int job = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
            if (job >= total_jobs) break;
            if (c->fused_single && job >= multi_jobs) {
                // Fused L1-resident end-to-end singleton expert: zero DRAM mid roundtrip & zero extra barriers!
                int ae = c->n_multi + (job - multi_jobs);
                int e  = c->act_e[ae], a = c->act_a[ae];
                int tok0 = c->exp_tok[a];
                float wt0 = c->exp_wt[a];
                const uint8_t *wg = L->wgate_exps + (size_t)e * L->gate_stride;
                const uint8_t *wu = L->wup_exps   + (size_t)e * L->up_stride;
                const uint8_t *wd = L->wdown_exps + (size_t)e * L->down_stride;
                const TriPiQ8KBlock *x8_0  = M.m_q8k + (size_t)tok0 * nb_H;
                const TriPiQ80Block *x80_0 = M.m_q80 + (size_t)tok0 * nb32_H;
                for (int r = 0; r < FF; r += 4) {
                    float g4[4], u4[4];
                    v2_moe_dot_4rows_dispatch(wg + (size_t)r * rb_g, L->tgate, rb_g, H, x8_0, x80_0, g4);
                    v2_moe_dot_4rows_dispatch(wu + (size_t)r * rb_u, L->tup,   rb_u, H, x8_0, x80_0, u4);
                    float32x4_t vg = vld1q_f32(g4), vu = vld1q_f32(u4);
                    if (M.spec.act_type == 1) vst1q_f32(mid_s + r, vmulq_f32(vmaxq_f32(vg, zero), vu));
                    else vst1q_f32(mid_s + r, vmulq_f32(vdivq_f32(vg, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vg)))), vu));
                }
                if (c->dn_need_q80) tripi_quant_row_q8_0(mid_s, FF, mq0_s);
                else                tripi_quant_row_q8_k(mid_s, FF, mq_s);
                float *dst = det ? (c->slot_out + (size_t)a * H) : (my_out + (size_t)tok0 * H);
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = 0; r < H; r += 4) {
                    float d4[4];
                    v2_moe_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mq_s, mq0_s, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
                continue;
            }
            int ae = job / n_chunks, ch = job % n_chunks;
            int e  = c->act_e[ae], a = c->act_a[ae], mc = c->act_mc[ae];
            int r0 = (nq_h * ch / n_chunks) * 4, r1 = (nq_h * (ch + 1) / n_chunks) * 4;
            const uint8_t *wd = L->wdown_exps + (size_t)e * L->down_stride;
            if (mc == 1) {
                int tok0 = c->exp_tok[a];
                float wt0 = c->exp_wt[a];
                const TriPiQ8KBlock *mq  = M.sm_mid_q8k + (size_t)a * nb_ff;
                const TriPiQ80Block *mq0 = M.sm_mid_q80 + (size_t)a * nb32_ff;
                float *dst = det ? (c->slot_out + (size_t)a * H) : (my_out + (size_t)tok0 * H);
                float32x4_t vw = vdupq_n_f32(wt0);
                for (int r = r0; r < r1; r += 4) {
                    float d4[4];
                    v2_moe_dot_4rows_dispatch(wd + (size_t)r * rb_d, L->tdown, rb_d, FF, mq, mq0, d4);
                    if (det) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(d4), vw));
                    else     vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(d4), vw));
                }
            } else {
                int mp_off = c->act_mp_off[ae];
                const int32_t *toks = c->exp_tok + a;
                const float   *wts  = c->exp_wt  + a;
                const int8_t  *xq   = M.sm_xq_f + (size_t)mp_off * 2 * FF;
                if (c->dn_packed_q8 || c->dn_packed_q4) {
                    const int rc = r1 - r0;
                    const float *xs = M.sm_xs_f + (size_t)mp_off * nb32_ff * 4;
                    const float *xm = M.sm_xm_f + (size_t)mp_off * nb32_ff * 4;
                    const size_t qbytes = c->dn_packed_q8 ? (size_t)(FF / 64) * 272 : (size_t)(FF / 64) * 160;
                    const uint8_t *wdp = L->wdown_pf_exps + (size_t)e * L->down_pf_stride + (size_t)(r0 / 4) * qbytes;
                    if (c->dn_packed_q8) {
                        v2_gemm_q8i8mm4_local_m8(wdp, rc, FF, mc, xq, xs, db, rc);
                    } else {
                        const int m0 = (mc < 4) ? mc : 4;
                        v2_gemm_q4g32_local_m4(wdp, rc, FF, m0, xq, xs, xm, db, rc);
                        if (mc > 4) {
                            v2_gemm_q4g32_local_m4(wdp, rc, FF, mc - 4, xq + (size_t)2 * nb32_ff * 64, xs + (size_t)2 * nb32_ff * 4, xm + (size_t)2 * nb32_ff * 4, db + (size_t)4 * rc, rc);
                        }
                    }
                    for (int t = 0; t < mc; t++) {
                        float *dst = det ? (c->slot_out + (size_t)(a + t) * H + r0) : (my_out + (size_t)toks[t] * H + r0);
                        const float *src = db + (size_t)t * rc;
                        float32x4_t vw = vdupq_n_f32(wts[t]);
                        if (det) {
                            for (int r = 0; r < rc; r += 4) vst1q_f32(dst + r, vmulq_f32(vld1q_f32(src + r), vw));
                        } else {
                            for (int r = 0; r < rc; r += 4) vst1q_f32(dst + r, vfmaq_f32(vld1q_f32(dst + r), vld1q_f32(src + r), vw));
                        }
                    }
                } else if (c->dn_usmmla) {
                    const float *xs = M.sm_xs_f + (size_t)mp_off * nb32_ff * 4;
                    const float *xm = M.sm_xm_f + (size_t)mp_off * nb32_ff * 4;
                    for (int r = r0; r < r1; r += 2) {
                        float d0[16], d1[16];
                        v2_usmmla_2rows_dispatch_m16(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, FF, mc, xq, xs, xm, d0, d1);
                        if (det) {
                            for (int t = 0; t < mc; t++) {
                                float *dst = c->slot_out + (size_t)(a + t) * H;
                                dst[r]     = wts[t] * d0[t];
                                dst[r + 1] = wts[t] * d1[t];
                            }
                        } else {
                            for (int t = 0; t < mc; t++) {
                                my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                                my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                            }
                        }
                    }
                } else {
                    const float *xs = M.sm_xs_f + (size_t)mp_off * nb_ff * 4;
                    if (L->tdown == TRIPI_FMT_Q3K_FAST) {
                        for (int r = r0; r < r1; r += 4) {
                            float d0[16], d1[16], d2[16], d3[16];
                            tripi_q3kf_smmla_4rows_m16(wd + (size_t)r * rb_d, nb_ff, mc, xq, xs, d0, d1, d2, d3);
                            if (det) {
                                for (int t = 0; t < mc; t++) {
                                    float *dst = c->slot_out + (size_t)(a + t) * H + r;
                                    float wt = wts[t];
                                    dst[0] = wt * d0[t]; dst[1] = wt * d1[t]; dst[2] = wt * d2[t]; dst[3] = wt * d3[t];
                                }
                            } else {
                                for (int t = 0; t < mc; t++) {
                                    float *dst = my_out + (size_t)toks[t] * H + r;
                                    float wt = wts[t];
                                    dst[0] += wt * d0[t]; dst[1] += wt * d1[t]; dst[2] += wt * d2[t]; dst[3] += wt * d3[t];
                                }
                            }
                        }
                    } else {
                        for (int r = r0; r < r1; r += 2) {
                            float d0[16], d1[16];
                            tripi_iq_smmla_2rows_dispatch(wd + (size_t)r * rb_d, wd + (size_t)(r + 1) * rb_d, L->tdown, nb_ff, mc, xq, xs, d0, d1);
                            if (det) {
                                for (int t = 0; t < mc; t++) {
                                    float *dst = c->slot_out + (size_t)(a + t) * H;
                                    dst[r]     = wts[t] * d0[t];
                                    dst[r + 1] = wts[t] * d1[t];
                                }
                            } else {
                                for (int t = 0; t < mc; t++) {
                                    my_out[(size_t)toks[t] * H + r]     += wts[t] * d0[t];
                                    my_out[(size_t)toks[t] * H + r + 1] += wts[t] * d1[t];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

typedef struct {
    const float *m_in;
    int          n_tok, H;
} V2MoePreqCtx;

static void v2_moe_preq_task(int tid, int nt, void *p) {
    V2MoePreqCtx *c = (V2MoePreqCtx *)p;
    const int nb_H = c->H / 256;
    for (int t = tid; t < c->n_tok; t += nt) {
        tripi_quant_row_q8_k(c->m_in + (size_t)t * c->H, c->H, M.m_q8k + (size_t)t * nb_H);
    }
}

typedef struct {
    const float *thr_out;
    float       *out_accum;
    int          n_elems, n_thr;
} V2MoeReduceCtx;

static void v2_moe_reduce_task(int tid, int nt, void *p) {
    V2MoeReduceCtx *c = (V2MoeReduceCtx *)p;
    const int nq = c->n_elems / 4;
    const int i0 = ((nq * tid) / nt) * 4;
    const int i1 = ((nq * (tid + 1)) / nt) * 4;
    for (int i = i0; i < i1; i += 4) {
        float32x4_t acc = vld1q_f32(c->out_accum + i);
        for (int t = 0; t < c->n_thr; t++) {
            acc = vaddq_f32(acc, vld1q_f32(c->thr_out + (size_t)t * c->n_elems + i));
        }
        vst1q_f32(c->out_accum + i, acc);
    }
}

static inline void v2_moe_reduce_thr_out(const float *thr_out, float *out_accum, int n_elems, int n_thr) {
    if (n_thr < 1) n_thr = 1;
    if (n_elems >= 8192 && P.nt > 1) {
        V2MoeReduceCtx rc = { thr_out, out_accum, n_elems, n_thr };
        v2_parallel(v2_moe_reduce_task, &rc);
    } else {
        for (int tid = 0; tid < n_thr; tid++) {
            const float *src = thr_out + (size_t)tid * n_elems;
            for (int i = 0; i < n_elems; i += 4) {
                vst1q_f32(out_accum + i, vaddq_f32(vld1q_f32(out_accum + i), vld1q_f32(src + i)));
            }
        }
    }
}

void tripi_v2_moe_run_experts_batch(
    int layer, const float *m_in, int n_tok,
    const int32_t *top_ids, const float *top_wts,
    int exp_lo, int exp_hi, float *out_accum
) {
    const TriPiMoeLayer *L = &M.layers[layer];
    const int H = M.spec.H, NE = M.spec.NE, FF = L->ff_exp, TOPK = v2_active_topk();
    const int nb_H = H / 256, nb32_H = H / 32;
    if (exp_lo < 0) exp_lo = 0;
    if (exp_hi <= 0 || exp_hi > NE) exp_hi = NE;

    const int gu_packed    = (L->wgate_pf_exps && L->tgate_pf == TRIPI_FMT_Q4_G32 && L->wup_pf_exps && L->tup_pf == TRIPI_FMT_Q4_G32);
    const int dn_packed_q8 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_FMT_Q8_I8MM4);
    const int dn_packed_q4 = (L->wdown_pf_exps && L->tdown_pf == TRIPI_FMT_Q4_G32);
    const int dn_packed    = (dn_packed_q8 || dn_packed_q4);
    const int raw_gu_usmmla   = ((L->tgate == TRIPI_GGML_Q4_K || L->tgate == TRIPI_GGML_Q5_K) &&
                                 (L->tup   == TRIPI_GGML_Q4_K || L->tup   == TRIPI_GGML_Q5_K));
    const int raw_dn_usmmla   = (L->tdown == TRIPI_GGML_Q4_K || L->tdown == TRIPI_GGML_Q5_K);
    const int raw_gu_iq_smmla = (!raw_gu_usmmla && v2_fmt_uses_iq_smmla(L->tgate, H) && v2_fmt_uses_iq_smmla(L->tup, H) && (FF & 3) == 0);
    const int raw_dn_iq_smmla = (!raw_dn_usmmla && v2_fmt_uses_iq_smmla(L->tdown, FF) && (H & 3) == 0);
    const int gu_usmmla    = (!gu_packed && raw_gu_usmmla);

    int32_t counts[512] = {0};
    int32_t exp_off[513];
    for (int i = 0; i < n_tok * TOPK; i++) {
        int e = top_ids[i];
        if (e >= exp_lo && e < exp_hi) counts[e]++;
    }
    exp_off[0] = 0;
    for (int e = 0; e < NE; e++) exp_off[e + 1] = exp_off[e] + counts[e];
    const int total = exp_off[NE];
    if (total == 0) return;

    if (v2_moe_batch_scratch_ensure(&M.batch_scratch, H, FF) != 0) {
        M_STREAM_LAST_ERR = -12;
        return;
    }

    int32_t *exp_tok = (M.moe_exp_tok && (size_t)total <= M.top_buf_cap) ? M.moe_exp_tok : (int32_t *)malloc((size_t)total * sizeof(int32_t));
    float   *exp_wt  = (M.moe_exp_wt  && (size_t)total <= M.top_buf_cap) ? M.moe_exp_wt  : (float   *)malloc((size_t)total * sizeof(float));
    float   *thr_out = (M.moe_thr_out && n_tok <= M.max_pf) ? M.moe_thr_out : (float *)v2_aligned_alloc((size_t)V2_MAX_THREADS * (size_t)n_tok * (size_t)H * sizeof(float));
    if (!exp_tok || !exp_wt || !thr_out) {
        if (thr_out && thr_out != M.moe_thr_out) free(thr_out);
        if (exp_tok && exp_tok != M.moe_exp_tok) free(exp_tok);
        if (exp_wt  && exp_wt  != M.moe_exp_wt)  free(exp_wt);
        M_STREAM_LAST_ERR = -12;
        return;
    }
    int32_t rank_to_slot[8 * 32];
    const int track_r2s = (n_tok <= 8 && TOPK <= 32);
    if (track_r2s) {
        for (int i = 0; i < n_tok * TOPK; i++) rank_to_slot[i] = -1;
    }
    int32_t cur[512];
    memcpy(cur, exp_off, (size_t)NE * sizeof(int32_t));
    for (int t = 0; t < n_tok; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = top_ids[t * TOPK + k];
            if (e >= exp_lo && e < exp_hi) {
                int p = cur[e]++;
                exp_tok[p] = t;
                exp_wt[p]  = top_wts[t * TOPK + k];
                if (track_r2s) rank_to_slot[t * TOPK + k] = p;
            }
        }
    }

    // Fine-grained Small-M (2..8) MoE path (now supports packed LFM2 experts + fused L1 singletons!)
    const int sm_pk_mode = v2_sm_packed_mode(); // 1=packed in sm_task when available, 0=raw in sm_task, -1=legacy bypass
    const int allow_sm_pk = (sm_pk_mode == 1 && !M.in_verify);
    const int sm_gu_packed    = (allow_sm_pk && gu_packed);
    const int sm_dn_packed_q8 = (allow_sm_pk && dn_packed_q8);
    const int sm_dn_packed_q4 = (allow_sm_pk && dn_packed_q4);
    const int sm_gu_ok = (sm_pk_mode < 0) ? ((!gu_packed) && (raw_gu_usmmla || raw_gu_iq_smmla))
                                          : (sm_gu_packed || raw_gu_usmmla || raw_gu_iq_smmla);
    const int sm_dn_ok = (sm_pk_mode < 0) ? ((!dn_packed) && (raw_dn_usmmla || raw_dn_iq_smmla))
                                          : (sm_dn_packed_q8 || sm_dn_packed_q4 || raw_dn_usmmla || raw_dn_iq_smmla);
    if (n_tok >= 2 && n_tok <= 8 && total <= V2_SM_MAX_SLOTS && M.sm_mid_f32 && FF <= M.sm_max_ff &&
        (FF & 3) == 0 && (H & 3) == 0 && sm_gu_ok && sm_dn_ok) {
        int32_t act_e[V2_SM_MAX_SLOTS], act_a[V2_SM_MAX_SLOTS], act_mc[V2_SM_MAX_SLOTS], act_mp_off[V2_SM_MAX_SLOTS];
        int n_act = 0, n_multi = 0, mp_sum = 0, max_mc = 0;
        for (int e = exp_lo; e < exp_hi; e++) {
            int mc = exp_off[e + 1] - exp_off[e];
            if (mc >= 2 && n_act < V2_SM_MAX_SLOTS) {
                act_e[n_act] = e; act_a[n_act] = exp_off[e]; act_mc[n_act] = mc; act_mp_off[n_act] = 0;
                if (mc > max_mc) max_mc = mc;
                n_act++; n_multi++;
            }
        }
        // Sort multi-token experts descending by token count (LPT scheduling)
        for (int i = 1; i < n_multi; i++) {
            int ke = act_e[i], ka = act_a[i], km = act_mc[i], j = i - 1;
            while (j >= 0 && act_mc[j] < km) {
                act_e[j + 1] = act_e[j]; act_a[j + 1] = act_a[j]; act_mc[j + 1] = act_mc[j];
                j--;
            }
            act_e[j + 1] = ke; act_a[j + 1] = ka; act_mc[j + 1] = km;
        }
        for (int i = 0; i < n_multi; i++) {
            act_mp_off[i] = mp_sum;
            mp_sum += (act_mc[i] + 1) / 2;
        }
        for (int e = exp_lo; e < exp_hi; e++) {
            int mc = exp_off[e + 1] - exp_off[e];
            if (mc == 1 && n_act < V2_SM_MAX_SLOTS) {
                act_e[n_act] = e; act_a[n_act] = exp_off[e]; act_mc[n_act] = 1; act_mp_off[n_act] = 0;
                n_act++;
            }
        }
        if (n_act > 0 && mp_sum <= V2_SM_MAX_PAIRS && max_mc <= 8) {
            const int sm_gu_usmmla   = (!sm_gu_packed && raw_gu_usmmla);
            const int sm_gu_iq_smmla = (!sm_gu_packed && !sm_gu_usmmla && raw_gu_iq_smmla);
            const int sm_dn_usmmla   = (!sm_dn_packed_q8 && !sm_dn_packed_q4 && raw_dn_usmmla);
            const int sm_dn_iq_smmla = (!sm_dn_packed_q8 && !sm_dn_packed_q4 && !sm_dn_usmmla && raw_dn_iq_smmla);
            const int allow_fs = v2_sm_fused_single_enabled(); // Default 0: 4-chunk Phase 0/2 beats coarse whole-expert singletons on LFM2/Qwen3/Qwen4!
            const int n_single = n_act - n_multi;
            const int fused_single = (allow_fs && n_single >= v2_pool_active_nt());

            for (int t = 0; t < n_tok; t++) tripi_quant_row_q8_k(m_in + (size_t)t * H, H, M.m_q8k + (size_t)t * nb_H);
            if (n_multi > 0) {
                const V2MoeBatchScratch *bs = &M.batch_scratch;
                uint8_t *tbase0 = (uint8_t *)bs->slab;
                if (sm_gu_packed || sm_gu_usmmla) {
                    float *xf = (float *)(tbase0 + bs->off_x_f32);
                    for (int ae = 0; ae < n_multi; ae++) {
                        int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                        for (int t = 0; t < mc; t++) memcpy(xf + (size_t)t * H, m_in + (size_t)exp_tok[a + t] * H, (size_t)H * sizeof(float));
                        v2_quant_q4k_usmmla_acts(xf, mc, H, M.sm_xq_h + (size_t)mp_off * 2 * H, M.sm_xs_h + (size_t)mp_off * nb32_H * 4, M.sm_xm_h + (size_t)mp_off * nb32_H * 4);
                    }
                } else {
                    TriPiQ8KBlock *lx8 = (TriPiQ8KBlock *)(tbase0 + bs->off_x8);
                    const int x8_st = bs->x8_stride;
                    for (int ae = 0; ae < n_multi; ae++) {
                        int a = act_a[ae], mc = act_mc[ae], mp_off = act_mp_off[ae];
                        for (int t = 0; t < mc; t++) memcpy(lx8 + (size_t)t * x8_st, M.m_q8k + (size_t)exp_tok[a + t] * nb_H, (size_t)nb_H * sizeof(TriPiQ8KBlock));
                        tripi_pack_q8k_smmla_m16(lx8, x8_st, nb_H, mc, M.sm_xq_h + (size_t)mp_off * 2 * H, M.sm_xs_h + (size_t)mp_off * nb_H * 4);
                    }
                }
            }
            V2MoeSmCtx sc;
            sc.L = L; sc.m_in = m_in; sc.exp_tok = exp_tok; sc.exp_wt = exp_wt;
            sc.act_e = act_e; sc.act_a = act_a; sc.act_mc = act_mc; sc.act_mp_off = act_mp_off;
            sc.n_act = n_act; sc.n_multi = n_multi; sc.n_tok = n_tok;
            sc.gu_packed = sm_gu_packed; sc.dn_packed_q8 = sm_dn_packed_q8; sc.dn_packed_q4 = sm_dn_packed_q4;
            sc.gu_usmmla = sm_gu_usmmla; sc.gu_iq_smmla = sm_gu_iq_smmla;
            sc.dn_usmmla = sm_dn_usmmla; sc.dn_iq_smmla = sm_dn_iq_smmla;
            sc.dn_need_q80 = (L->tdown == TRIPI_GGML_IQ4_NL);
            sc.fused_single = fused_single;
            const int use_det = (v2_sm_det_reduce_enabled() && track_r2s && M.sm_slot_out != NULL);
            sc.det_reduce = use_det;
            sc.thr_out = thr_out;
            sc.slot_out = M.sm_slot_out;
            if (!fused_single || n_multi > 0) {
                sc.phase = 0; atomic_store(&sc.next_job, 0);
                v2_parallel(v2_moe_sm_task, &sc);
                sc.phase = 1;
                v2_parallel(v2_moe_sm_task, &sc);
            }
            sc.phase = 2; atomic_store(&sc.next_job, 0);
            const int sm_nt = v2_parallel_nt(v2_moe_sm_task, &sc);
            if (use_det) {
                V2MoeSlotReduceCtx rc = { M.sm_slot_out, rank_to_slot, out_accum, n_tok, H, TOPK };
                if (n_tok * H >= 2048 && P.nt > 1) v2_parallel(v2_moe_slot_reduce_task, &rc);
                else v2_moe_slot_reduce_task(0, 1, &rc);
            } else {
                v2_moe_reduce_thr_out(thr_out, out_accum, n_tok * H, sm_nt);
            }
            if (thr_out != M.moe_thr_out) free(thr_out);
            if (exp_tok != M.moe_exp_tok) free(exp_tok);
            if (exp_wt  != M.moe_exp_wt)  free(exp_wt);
            return;
        }
    }

    if (!gu_packed && !gu_usmmla) {
        if (n_tok >= 8 && P.nt > 1) {
            V2MoePreqCtx pc = { m_in, n_tok, H };
            v2_parallel(v2_moe_preq_task, &pc);
        } else {
            for (int t = 0; t < n_tok; t++) {
                tripi_quant_row_q8_k(m_in + (size_t)t * H, H, M.m_q8k + (size_t)t * nb_H);
            }
        }
    }

    // Route-count-aware LPT expert scheduling: heaviest experts first so light experts fill tail!
    int32_t act_exps[512];
    int n_act_e = 0;
    for (int e = exp_lo; e < exp_hi; e++) {
        if (exp_off[e + 1] > exp_off[e]) act_exps[n_act_e++] = e;
    }
    if (v2_moe_lpt_enabled()) {
        for (int i = 1; i < n_act_e; i++) {
            int ke = act_exps[i];
            int kc = exp_off[ke + 1] - exp_off[ke];
            int j = i - 1;
            while (j >= 0 && (exp_off[act_exps[j] + 1] - exp_off[act_exps[j]]) < kc) {
                act_exps[j + 1] = act_exps[j];
                j--;
            }
            act_exps[j + 1] = ke;
        }
    }

    V2MoeBatchCtx bc;
    bc.L = L; bc.exp_off = exp_off; bc.exp_tok = exp_tok; bc.exp_wt = exp_wt;
    bc.act_exps = act_exps; bc.n_act = n_act_e;
    bc.exp_lo = exp_lo; bc.exp_hi = exp_hi; bc.n_tok = n_tok;
    bc.out_accum = out_accum; bc.m_in_f32 = m_in; bc.thr_out = thr_out;
    bc.det_static = v2_sm_det_reduce_enabled();
    atomic_store(&bc.next_e, 0);
    const int batch_nt = v2_parallel_nt(v2_moe_batch_task, &bc);

    // Parallel worker-output reduction preserving exact worker-ID accumulation order!
    v2_moe_reduce_thr_out(thr_out, out_accum, n_tok * H, batch_nt);
    if (thr_out != M.moe_thr_out) free(thr_out);
    if (exp_tok != M.moe_exp_tok) free(exp_tok);
    if (exp_wt  != M.moe_exp_wt)  free(exp_wt);
}

// ============================================================================
// Qwen3.5 Gated DeltaNet: Parallel 4-Tap Conv1D+SiLU + Single-Pass L1-Fused
// Work-Stealing Recurrence & Gated RMSNorm (beats llama.cpp's 4-pass by ~3x!)
// ============================================================================
typedef struct {
    const float *conv_w;     // [4, C]
    float       *conv_state; // [3, C]
    float       *qkv;        // [n, C] in-place!
    int          n, C;
} V2GdnConvCtx;

static void v2_gdn_conv_silu_task(int tid, int nt, void *p) {
    V2GdnConvCtx *c = (V2GdnConvCtx *)p;
    const int C = c->C, n = c->n;
    const int nq = C / 4;
    const int d0 = ((nq * tid) / nt) * 4;
    const int d1 = ((nq * (tid + 1)) / nt) * 4;
    if (d0 >= d1) return;
    const float *w0 = c->conv_w;
    const float *w1 = c->conv_w + C;
    const float *w2 = c->conv_w + 2 * C;
    const float *w3 = c->conv_w + 3 * C;
    float *st0 = c->conv_state;
    float *st1 = c->conv_state + C;
    float *st2 = c->conv_state + 2 * C;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int t = 0; t < n; t++) {
        float *xt = c->qkv + (size_t)t * C;
        for (int d = d0; d < d1; d += 4) {
            float32x4_t u0 = vld1q_f32(st0 + d);
            float32x4_t u1 = vld1q_f32(st1 + d);
            float32x4_t u2 = vld1q_f32(st2 + d);
            float32x4_t u3 = vld1q_f32(xt + d);
            float32x4_t y = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(u0, vld1q_f32(w0 + d)), u1, vld1q_f32(w1 + d)),
                    u2, vld1q_f32(w2 + d)),
                u3, vld1q_f32(w3 + d));
            vst1q_f32(st0 + d, u1);
            vst1q_f32(st1 + d, u2);
            vst1q_f32(st2 + d, u3);
            float32x4_t sy = vdivq_f32(y, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(y))));
            vst1q_f32(xt + d, sy);
        }
    }
}

typedef struct {
    const float   *conv_w;     // [4, C]
    const float   *conv_state; // [3, C] read-only immutable prefix conv state
    float         *qkv;        // [n, C] in-place (reverse topological pass)
    const int32_t *parents;    // [n] each in [-1, t-1]
    int            n, C;
} V2GdnTreeConvCtx;

static void v2_gdn_tree_conv_silu_task(int tid, int nt, void *p) {
    const V2GdnTreeConvCtx *c = (const V2GdnTreeConvCtx *)p;
    const int C = c->C, n = c->n;
    const int nq = C / 4;
    const int d0 = ((nq * tid) / nt) * 4;
    const int d1 = ((nq * (tid + 1)) / nt) * 4;
    if (d0 >= d1) return;
    const float *w0 = c->conv_w;
    const float *w1 = c->conv_w + C;
    const float *w2 = c->conv_w + 2 * C;
    const float *w3 = c->conv_w + 3 * C;
    const float32x4_t one = vdupq_n_f32(1.0f);
    // Reverse topological order guarantees parents[t] < t are still raw pre-conv inputs.
    for (int t = n - 1; t >= 0; t--) {
        const float *tap[4];
        int cur = t;
        int pref_idx = 2;
        tap[3] = c->qkv + (size_t)t * C;
        for (int k = 2; k >= 0; k--) {
            if (cur >= 0) {
                cur = c->parents[cur];
                if (cur >= 0) {
                    tap[k] = c->qkv + (size_t)cur * C;
                } else {
                    tap[k] = c->conv_state + (size_t)pref_idx * C;
                    pref_idx--;
                }
            } else {
                tap[k] = c->conv_state + (size_t)pref_idx * C;
                pref_idx--;
            }
        }
        const float *t0 = tap[0], *t1 = tap[1], *t2 = tap[2], *t3 = tap[3];
        float *dst = c->qkv + (size_t)t * C;
        for (int d = d0; d < d1; d += 4) {
            float32x4_t y = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vmulq_f32(vld1q_f32(t0 + d), vld1q_f32(w0 + d)),
                              vld1q_f32(t1 + d), vld1q_f32(w1 + d)),
                    vld1q_f32(t2 + d), vld1q_f32(w2 + d)),
                vld1q_f32(t3 + d), vld1q_f32(w3 + d));
            float32x4_t sy = vdivq_f32(y, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(y))));
            vst1q_f32(dst + d, sy);
        }
    }
}

static inline void v2_gdn_run_conv_silu(const TriPiMoeLayer *L, int layer, int n, int gdn_c) {
    if (M.ss_has_gdn_parents && n == M.ss_n_rows) {
        V2GdnTreeConvCtx tc = { L->conv_w, M.conv_state[layer], M.gdn_qkv, M.ss_gdn_parents, n, gdn_c };
        if (n >= 4 && P.nt > 1) v2_parallel(v2_gdn_tree_conv_silu_task, &tc);
        else                    v2_gdn_tree_conv_silu_task(0, 1, &tc);
    } else {
        V2GdnConvCtx cc = { L->conv_w, M.conv_state[layer], M.gdn_qkv, n, gdn_c };
        if (n >= 4 && P.nt > 1) v2_parallel(v2_gdn_conv_silu_task, &cc);
        else                    v2_gdn_conv_silu_task(0, 1, &cc);
    }
}

typedef struct {
    const TriPiMoeLayer *L;
    int                  layer, n, NK, NV, DK, DV, C;
    float                eps;
    const float         *S_in;
    float               *S_out;
    const float         *qkv;
    const float         *z_all;
    const float         *alpha;
    const float         *beta;
    const float         *kq_all;
    float               *out_all;
    int                  row_tile;
    _Atomic int          next_hv;
} V2GdnRecCtx;

static inline int v2_gdn_overlap_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_GDN_OVERLAP");
        v = (!e || atoi(e) != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static inline int v2_gdn_tile_rows(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_GDN_TILE");
        int parsed = e ? atoi(e) : 32;
        v = (parsed > 0 && (parsed & 1) == 0) ? parsed : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static inline float v2_gdn_kq(const float *k, const float *q, int DK) {
    float32x4_t vkq0 = vdupq_n_f32(0.0f), vkq1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < DK; i += 8) {
        vkq0 = vfmaq_f32(vkq0, vld1q_f32(k + i),     vld1q_f32(q + i));
        vkq1 = vfmaq_f32(vkq1, vld1q_f32(k + i + 4), vld1q_f32(q + i + 4));
    }
    return vaddvq_f32(vaddq_f32(vkq0, vkq1));
}

static inline void v2_gdn_gate_range(float *out, const float *z, int count) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (int j = 0; j < count; j += 4) {
        float32x4_t vz = vld1q_f32(z + j);
        float32x4_t sz = vdivq_f32(vz, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(vz))));
        vst1q_f32(out + j, vmulq_f32(vld1q_f32(out + j), sz));
    }
}

static void v2_gdn_gate_task(int tid, int nt, void *p) {
    const int count = *(const int *)p;
    int lo, hi;
    v2_split_range(tid, nt, count, 4, &lo, &hi);
    v2_gdn_gate_range(M.gdn_out + lo, M.gdn_z + lo, hi - lo);
}

static void v2_gdn_recurrence_task(int tid, int nt, void *p) {
    V2GdnRecCtx *c = (V2GdnRecCtx *)p;
    const TriPiMoeLayer *L = c->L;
    const int n = c->n, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const float scale = 1.0f / sqrtf((float)DK);
    const int rtile = (c->row_tile > 0 && n > 1 && n <= V2_SPEC_MAX_M && (DV & 1) == 0) ? c->row_tile : 0;
    float o_tmp[256] __attribute__((aligned(64)));
    (void)tid; (void)nt;

    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK; // GGUF tiled V-head convention verified in ggml ops.cpp!
        const float *S_in0 = c->S_in  + (size_t)hv * DV * DK;
        float       *S_out = c->S_out + (size_t)hv * DV * DK;
        const float a_val = L->ssm_a[hv];
        const float dt_b  = L->ssm_dt_bias[hv];

        if (rtile > 0) {
            float decay_t[V2_SPEC_MAX_M], beta_t[V2_SPEC_MAX_M], kq_t[V2_SPEC_MAX_M];
            for (int t = 0; t < n; t++) {
                const size_t ix = (size_t)t * NV + hv;
                const float alp = c->alpha[ix] + dt_b;
                const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
                decay_t[t] = expf(a_val * sp);
                beta_t[t]  = 1.0f / (1.0f + expf(-c->beta[ix]));
                if (c->kq_all) {
                    kq_t[t] = c->kq_all[(size_t)t * NK + hk];
                } else {
                    const float *q = c->qkv + (size_t)t * C + (size_t)hk * DK;
                    const float *k = c->qkv + (size_t)t * C + (size_t)(NK + hk) * DK;
                    kq_t[t] = v2_gdn_kq(k, q, DK);
                }
            }
            // State-row tiled traversal: keep rtile rows (e.g. 32 * 128 * 4B = 16 KiB) hot in L1D across t=0..n-1!
            for (int j0 = 0; j0 < DV; j0 += rtile) {
                const int j1 = (j0 + rtile < DV) ? (j0 + rtile) : DV;
                for (int t = 0; t < n; t++) {
                    const float *S_rd = (t == 0) ? S_in0 : S_out;
                    const float decay  = decay_t[t];
                    const float beta_v = beta_t[t];
                    const float kq     = kq_t[t];
                    const float32x4_t vdec = vdupq_n_f32(decay);
                    const float *q = c->qkv + (size_t)t * C + (size_t)hk * DK;
                    const float *k = c->qkv + (size_t)t * C + (size_t)(NK + hk) * DK;
                    const float *v = c->qkv + (size_t)t * C + (size_t)(2 * NK * DK) + (size_t)hv * DV;
                    float *out_h   = c->out_all + (size_t)t * (NV * DV) + (size_t)hv * DV;
                    for (int j = j0; j < j1; j += 2) {
                        const float *sr0 = S_rd  + (size_t)j * DK;
                        const float *sr1 = sr0   + DK;
                        float       *sw0 = S_out + (size_t)j * DK;
                        float       *sw1 = sw0   + DK;
                        float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                        float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            float32x4_t vq = vld1q_f32(q + i);
                            float32x4_t s0 = vld1q_f32(sr0 + i);
                            float32x4_t s1 = vld1q_f32(sr1 + i);
                            sk0 = vfmaq_f32(sk0, s0, vk);
                            sq0 = vfmaq_f32(sq0, s0, vq);
                            sk1 = vfmaq_f32(sk1, s1, vk);
                            sq1 = vfmaq_f32(sq1, s1, vq);
                        }
                        const float d0 = (v[j]     - decay * vaddvq_f32(sk0)) * beta_v;
                        const float d1 = (v[j + 1] - decay * vaddvq_f32(sk1)) * beta_v;
                        out_h[j]     = (decay * vaddvq_f32(sq0) + d0 * kq) * scale;
                        out_h[j + 1] = (decay * vaddvq_f32(sq1) + d1 * kq) * scale;
                        const float32x4_t vd0 = vdupq_n_f32(d0);
                        const float32x4_t vd1 = vdupq_n_f32(d1);
                        for (int i = 0; i < DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                            vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                        }
                    }
                }
            }
            for (int t = 0; t < n; t++) {
                float *out_h = c->out_all + (size_t)t * (NV * DV) + (size_t)hv * DV;
                v2_rmsnorm(out_h, L->ssm_norm, DV, c->eps, out_h);
                if (c->z_all) {
                    const float *z = c->z_all + (size_t)t * (NV * DV) + (size_t)hv * DV;
                    v2_gdn_gate_range(out_h, z, DV);
                }
            }
            continue;
        }

        for (int t = 0; t < n; t++) {
            const float *S_rd = (t == 0) ? S_in0 : S_out;
            const float alp = c->alpha[(size_t)t * NV + hv] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            const float decay  = expf(a_val * sp);
            const float beta_v = 1.0f / (1.0f + expf(-c->beta[(size_t)t * NV + hv]));

            const float *q = c->qkv + (size_t)t * C + (size_t)hk * DK;
            const float *k = c->qkv + (size_t)t * C + (size_t)(NK + hk) * DK;
            const float *v = c->qkv + (size_t)t * C + (size_t)(2 * NK * DK) + (size_t)hv * DV;
            float *out_h   = c->out_all + (size_t)t * (NV * DV) + (size_t)hv * DV;

            const float kq = c->kq_all ? c->kq_all[(size_t)t * NK + hk] : v2_gdn_kq(k, q, DK);
            const float32x4_t vdec = vdupq_n_f32(decay);

            // 2-row fused single-pass L1-resident update (t=0 reads S_in0 -> writes S_out for 0-copy spec):
            //   S_new = decay * S + delta * k^T, out[j] = (decay * (S_j . q) + delta_j * (k . q)) * scale
            for (int j = 0; j < DV; j += 2) {
                const float *sr0 = S_rd  + (size_t)j * DK;
                const float *sr1 = sr0   + DK;
                float       *sw0 = S_out + (size_t)j * DK;
                float       *sw1 = sw0   + DK;
                float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < DK; i += 4) {
                    float32x4_t vk = vld1q_f32(k + i);
                    float32x4_t vq = vld1q_f32(q + i);
                    float32x4_t s0 = vld1q_f32(sr0 + i);
                    float32x4_t s1 = vld1q_f32(sr1 + i);
                    sk0 = vfmaq_f32(sk0, s0, vk);
                    sq0 = vfmaq_f32(sq0, s0, vq);
                    sk1 = vfmaq_f32(sk1, s1, vk);
                    sq1 = vfmaq_f32(sq1, s1, vq);
                }
                const float d0 = (v[j]     - decay * vaddvq_f32(sk0)) * beta_v;
                const float d1 = (v[j + 1] - decay * vaddvq_f32(sk1)) * beta_v;
                o_tmp[j]     = (decay * vaddvq_f32(sq0) + d0 * kq) * scale;
                o_tmp[j + 1] = (decay * vaddvq_f32(sq1) + d1 * kq) * scale;
                const float32x4_t vd0 = vdupq_n_f32(d0);
                const float32x4_t vd1 = vdupq_n_f32(d1);
                for (int i = 0; i < DK; i += 4) {
                    float32x4_t vk = vld1q_f32(k + i);
                    vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                    vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                }
            }

            // Gated RMSNorm: rmsnorm(o, ssm_norm, eps) * silu(z) (or defer silu(z) when overlapping with NPU attn_gate!)
            v2_rmsnorm(o_tmp, L->ssm_norm, DV, c->eps, out_h);
            if (c->z_all) {
                const float *z = c->z_all + (size_t)t * (NV * DV) + (size_t)hv * DV;
                v2_gdn_gate_range(out_h, z, DV);
            }
        }
    }
}

typedef struct {
    const TriPiMoeLayer *L;
    int                  layer, n, NK, NV, DK, DV, C;
    float                eps;
    const float         *S_in;
    const float         *qkv;
    const float         *z_all;
    const float         *alpha;
    const float         *beta;
    const float         *kq_all;
    float               *out_all;
    int                  n_slots;
    int                  ord[V2_SPEC_MAX_M];
    int                  src_slot[V2_SPEC_MAX_M];
    int                  dst_slot[V2_SPEC_MAX_M];
    _Atomic int          next_hv;
} V2GdnTreeRecCtx;

static void v2_gdn_build_tree_plan(const int32_t *parents, int n, V2GdnTreeRecCtx *rc) {
    int sub_sz[V2_SPEC_MAX_M];
    int child_cnt[V2_SPEC_MAX_M];
    int child_off[V2_SPEC_MAX_M];
    int child_cur[V2_SPEC_MAX_M];
    int children[V2_SPEC_MAX_M];
    int roots[V2_SPEC_MAX_M], n_roots = 0;

    for (int i = 0; i < n; i++) { sub_sz[i] = 1; child_cnt[i] = 0; }
    for (int i = n - 1; i >= 0; i--) {
        int p = parents[i];
        if (p >= 0) {
            sub_sz[p] += sub_sz[i];
            child_cnt[p]++;
        } else {
            roots[n_roots++] = i;
        }
    }
    int tot_c = 0;
    for (int i = 0; i < n; i++) {
        child_off[i] = tot_c;
        child_cur[i] = tot_c;
        tot_c += child_cnt[i];
    }
    for (int i = 0; i < n; i++) {
        int p = parents[i];
        if (p >= 0) children[child_cur[p]++] = i;
    }
    // Sort each node's children by descending sub_sz so stack pop visits smallest first, largest last.
    for (int i = 0; i < n; i++) {
        int off = child_off[i], cnt = child_cnt[i];
        for (int a = 1; a < cnt; a++) {
            int key = children[off + a];
            int b = a - 1;
            while (b >= 0 && sub_sz[children[off + b]] < sub_sz[key]) {
                children[off + b + 1] = children[off + b];
                b--;
            }
            children[off + b + 1] = key;
        }
    }
    int stk[V2_SPEC_MAX_M], sp = 0, ord_len = 0;
    for (int r = 0; r < n_roots; r++) {
        stk[sp++] = roots[r];
        while (sp > 0) {
            int u = stk[--sp];
            rc->ord[ord_len++] = u;
            int off = child_off[u], cnt = child_cnt[u];
            for (int a = 0; a < cnt; a++) stk[sp++] = children[off + a];
        }
    }
    // Simulate heavy-path in-place slot reuse (max_slots <= floor(log2(n)) + 1 <= 7).
    int slot_of[V2_SPEC_MAX_M], rem_ch[V2_SPEC_MAX_M], free_stk[V2_SPEC_MAX_M];
    int n_free = 0, max_slots = 0;
    for (int i = 0; i < n; i++) { slot_of[i] = -1; rem_ch[i] = child_cnt[i]; }
    for (int step = 0; step < ord_len; step++) {
        int u = rc->ord[step];
        int p = parents[u];
        int ss = (p < 0) ? -1 : slot_of[p];
        int p_done = 0;
        if (p >= 0) {
            rem_ch[p]--;
            if (rem_ch[p] == 0) p_done = 1;
        }
        int ds = -1;
        if (child_cnt[u] > 0) {
            if (p_done && ss >= 0) {
                ds = ss;
            } else {
                ds = (n_free > 0) ? free_stk[--n_free] : max_slots++;
            }
            slot_of[u] = ds;
        } else if (p_done && ss >= 0) {
            free_stk[n_free++] = ss;
        }
        rc->src_slot[step] = ss;
        rc->dst_slot[step] = ds;
    }
    rc->n_slots = max_slots;
}

static void v2_gdn_tree_recurrence_task(int tid, int nt, void *p) {
    V2GdnTreeRecCtx *c = (V2GdnTreeRecCtx *)p;
    const TriPiMoeLayer *L = c->L;
    const int n = c->n, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const float scale = 1.0f / sqrtf((float)DK);
    const int n_slots = c->n_slots;
    int rtile = 16;
    if (n_slots <= 1)      rtile = 32;
    else if (n_slots <= 4) rtile = 16;
    else if (n_slots <= 8) rtile = 8;
    else                   rtile = 4;
    if (rtile > DV) rtile = DV;
    if ((rtile & 1) != 0 && rtile > 1) rtile &= ~1;
    const size_t tile_elems = (size_t)rtile * (size_t)DK;
    const size_t need_elems = (size_t)(n_slots > 0 ? n_slots : 1) * tile_elems;
    float stack_buf[8192] __attribute__((aligned(64)));
    float *slot_buf = (need_elems <= 8192) ? stack_buf : (float *)v2_aligned_alloc(need_elems * sizeof(float));
    if (!slot_buf) return;
    (void)tid; (void)nt;

    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK;
        const float *S_in0 = c->S_in + (size_t)hv * DV * DK;
        const float a_val = L->ssm_a[hv];
        const float dt_b  = L->ssm_dt_bias[hv];

        float decay_u[V2_SPEC_MAX_M], beta_u[V2_SPEC_MAX_M], kq_u[V2_SPEC_MAX_M];
        for (int t = 0; t < n; t++) {
            const size_t ix = (size_t)t * NV + hv;
            const float alp = c->alpha[ix] + dt_b;
            const float sp  = (alp > 20.0f) ? alp : log1pf(expf(alp));
            decay_u[t] = expf(a_val * sp);
            beta_u[t]  = 1.0f / (1.0f + expf(-c->beta[ix]));
            if (c->kq_all) {
                kq_u[t] = c->kq_all[(size_t)t * NK + hk];
            } else {
                const float *q = c->qkv + (size_t)t * C + (size_t)hk * DK;
                const float *k = c->qkv + (size_t)t * C + (size_t)(NK + hk) * DK;
                kq_u[t] = v2_gdn_kq(k, q, DK);
            }
        }

        for (int j0 = 0; j0 < DV; j0 += rtile) {
            const int j1 = (j0 + rtile < DV) ? (j0 + rtile) : DV;
            for (int step = 0; step < n; step++) {
                const int u = c->ord[step];
                const int ss = c->src_slot[step];
                const int ds = c->dst_slot[step];
                const float *src_base = (ss < 0) ? (S_in0 + (size_t)j0 * DK) : (slot_buf + (size_t)ss * tile_elems);
                float *dst_base = (ds < 0) ? NULL : (slot_buf + (size_t)ds * tile_elems);
                const float decay  = decay_u[u];
                const float beta_v = beta_u[u];
                const float kq     = kq_u[u];
                const float32x4_t vdec = vdupq_n_f32(decay);
                const float *q = c->qkv + (size_t)u * C + (size_t)hk * DK;
                const float *k = c->qkv + (size_t)u * C + (size_t)(NK + hk) * DK;
                const float *v = c->qkv + (size_t)u * C + (size_t)(2 * NK * DK) + (size_t)hv * DV;
                float *out_h   = c->out_all + (size_t)u * (NV * DV) + (size_t)hv * DV;
                int j = j0;
                for (; j + 2 <= j1; j += 2) {
                    const size_t off = (size_t)(j - j0) * DK;
                    const float *sr0 = src_base + off;
                    const float *sr1 = sr0 + DK;
                    float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                    float32x4_t sk1 = vdupq_n_f32(0.0f), sq1 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < DK; i += 4) {
                        float32x4_t vk = vld1q_f32(k + i);
                        float32x4_t vq = vld1q_f32(q + i);
                        float32x4_t s0 = vld1q_f32(sr0 + i);
                        float32x4_t s1 = vld1q_f32(sr1 + i);
                        sk0 = vfmaq_f32(sk0, s0, vk);
                        sq0 = vfmaq_f32(sq0, s0, vq);
                        sk1 = vfmaq_f32(sk1, s1, vk);
                        sq1 = vfmaq_f32(sq1, s1, vq);
                    }
                    const float d0 = (v[j]     - decay * vaddvq_f32(sk0)) * beta_v;
                    const float d1 = (v[j + 1] - decay * vaddvq_f32(sk1)) * beta_v;
                    out_h[j]     = (decay * vaddvq_f32(sq0) + d0 * kq) * scale;
                    out_h[j + 1] = (decay * vaddvq_f32(sq1) + d1 * kq) * scale;
                    if (dst_base) {
                        float *sw0 = dst_base + off;
                        float *sw1 = sw0 + DK;
                        const float32x4_t vd0 = vdupq_n_f32(d0);
                        const float32x4_t vd1 = vdupq_n_f32(d1);
                        for (int i = 0; i < DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                            vst1q_f32(sw1 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vdec), vd1, vk));
                        }
                    }
                }
                for (; j < j1; j++) {
                    const size_t off = (size_t)(j - j0) * DK;
                    const float *sr0 = src_base + off;
                    float32x4_t sk0 = vdupq_n_f32(0.0f), sq0 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < DK; i += 4) {
                        float32x4_t vk = vld1q_f32(k + i);
                        float32x4_t vq = vld1q_f32(q + i);
                        float32x4_t s0 = vld1q_f32(sr0 + i);
                        sk0 = vfmaq_f32(sk0, s0, vk);
                        sq0 = vfmaq_f32(sq0, s0, vq);
                    }
                    const float d0 = (v[j] - decay * vaddvq_f32(sk0)) * beta_v;
                    out_h[j] = (decay * vaddvq_f32(sq0) + d0 * kq) * scale;
                    if (dst_base) {
                        float *sw0 = dst_base + off;
                        const float32x4_t vd0 = vdupq_n_f32(d0);
                        for (int i = 0; i < DK; i += 4) {
                            float32x4_t vk = vld1q_f32(k + i);
                            vst1q_f32(sw0 + i, vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vdec), vd0, vk));
                        }
                    }
                }
            }
        }

        for (int t = 0; t < n; t++) {
            float *out_h = c->out_all + (size_t)t * (NV * DV) + (size_t)hv * DV;
            v2_rmsnorm(out_h, L->ssm_norm, DV, c->eps, out_h);
            if (c->z_all) {
                const float *z = c->z_all + (size_t)t * (NV * DV) + (size_t)hv * DV;
                v2_gdn_gate_range(out_h, z, DV);
            }
        }
    }
    if (slot_buf != stack_buf) free(slot_buf);
}

static inline void v2_gdn_run_recurrence_impl(
    const TriPiMoeLayer *L, int layer, int n, int NK, int NV, int DK, int DV, int gdn_c, int defer_gate, const float *kq_all
) {
    if (M.ss_has_gdn_parents && n == M.ss_n_rows) {
        V2GdnTreeRecCtx trc;
        trc.L = L; trc.layer = layer; trc.n = n; trc.NK = NK; trc.NV = NV; trc.DK = DK; trc.DV = DV; trc.C = gdn_c;
        trc.eps = M.spec.eps; trc.S_in = M.gdn_state[layer]; trc.qkv = M.gdn_qkv;
        trc.z_all = defer_gate ? NULL : M.gdn_z;
        trc.alpha = M.gdn_alpha; trc.beta = M.gdn_beta; trc.kq_all = kq_all; trc.out_all = M.gdn_out;
        v2_gdn_build_tree_plan(M.ss_gdn_parents, n, &trc);
        atomic_store(&trc.next_hv, 0);
        if (P.initialized && P.nt > 1) v2_parallel(v2_gdn_tree_recurrence_task, &trc);
        else                           v2_gdn_tree_recurrence_task(0, 1, &trc);
        return;
    }
    V2GdnRecCtx rc;
    rc.L = L; rc.layer = layer; rc.n = n; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
    rc.eps = M.spec.eps; rc.qkv = M.gdn_qkv; rc.z_all = defer_gate ? NULL : M.gdn_z;
    rc.alpha = M.gdn_alpha; rc.beta = M.gdn_beta; rc.kq_all = kq_all; rc.out_all = M.gdn_out;
    rc.row_tile = v2_gdn_tile_rows();
    if (M.gdn_spec_active && M.in_verify && M.gdn_snap && M.gdn_snap[layer]) {
        rc.S_in  = M.gdn_state[layer];
        rc.S_out = M.gdn_snap[layer];
        M.gdn_spec_written = 1;
    } else {
        if (!M.in_verify) {
            M.gdn_spec_active = 0;
            M.gdn_spec_written = 0;
        }
        rc.S_in  = M.gdn_state[layer];
        rc.S_out = M.gdn_state[layer];
    }
    atomic_store(&rc.next_hv, 0);
    v2_parallel(v2_gdn_recurrence_task, &rc);
}

static inline void v2_gdn_run_recurrence(
    const TriPiMoeLayer *L, int layer, int n, int NK, int NV, int DK, int DV, int gdn_c
) {
    v2_gdn_run_recurrence_impl(L, layer, n, NK, NV, DK, DV, gdn_c, 0, NULL);
}

typedef struct {
    const float    *dw;         // [n_seg + 1, n_qk]
    const uint16_t *w_f16;      // [2, n_group, HD, HD] or NULL
    const float    *w_f32;      // [2, n_group, HD, HD]
    const float    *b_grp;      // [n_qk]
    float          *out;        // [n_seg, n_qk]
    int             n_seg, n_group, HD, n_qk;
} V2ZayaGrpConvCtx;

static void v2_zaya_grp_conv_task(int tid, int nt, void *p) {
    V2ZayaGrpConvCtx *c = (V2ZayaGrpConvCtx *)p;
    const int n_seg = c->n_seg, n_group = c->n_group, HD = c->HD, n_qk = c->n_qk;
    const int total = n_seg * n_group;
    const int j0 = (total * tid) / nt;
    const int j1 = (total * (tid + 1)) / nt;
    const size_t g_stride = (size_t)HD * (size_t)HD;
    const size_t t_stride = (size_t)n_group * g_stride;
    for (int job = j0; job < j1; job++) {
        const int t = job / n_group;
        const int g = job % n_group;
        const float *x0 = c->dw + (size_t)t * n_qk + (size_t)g * HD;
        const float *x1 = c->dw + (size_t)(t + 1) * n_qk + (size_t)g * HD;
        float *dst = c->out + (size_t)t * n_qk + (size_t)g * HD;
        const float *bg = c->b_grp ? (c->b_grp + (size_t)g * HD) : NULL;
        if (c->w_f16) {
            const __fp16 *w0g = (const __fp16 *)c->w_f16 + (size_t)g * g_stride;
            const __fp16 *w1g = (const __fp16 *)c->w_f16 + t_stride + (size_t)g * g_stride;
            for (int o = 0; o < HD; o++) {
                const __fp16 *r0 = w0g + (size_t)o * HD;
                const __fp16 *r1 = w1g + (size_t)o * HD;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < HD; i += 8) {
                    float16x8_t h0 = vld1q_f16(r0 + i);
                    float16x8_t h1 = vld1q_f16(r1 + i);
                    float32x4_t xl0 = vld1q_f32(x0 + i), xh0 = vld1q_f32(x0 + i + 4);
                    float32x4_t xl1 = vld1q_f32(x1 + i), xh1 = vld1q_f32(x1 + i + 4);
                    a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)),  xl0);
                    a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h0)), xh0);
                    a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h1)),  xl1);
                    a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h1)), xh1);
                }
                dst[o] = vaddvq_f32(vaddq_f32(a0, a1)) + (bg ? bg[o] : 0.0f);
            }
        } else {
            const float *w0g = c->w_f32 + (size_t)g * g_stride;
            const float *w1g = c->w_f32 + t_stride + (size_t)g * g_stride;
            for (int o = 0; o < HD; o++) {
                const float *r0 = w0g + (size_t)o * HD;
                const float *r1 = w1g + (size_t)o * HD;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < HD; i += 4) {
                    a0 = vfmaq_f32(a0, vld1q_f32(r0 + i), vld1q_f32(x0 + i));
                    a1 = vfmaq_f32(a1, vld1q_f32(r1 + i), vld1q_f32(x1 + i));
                }
                dst[o] = vaddvq_f32(vaddq_f32(a0, a1)) + (bg ? bg[o] : 0.0f);
            }
        }
    }
}

static void v2_zaya_cca_depthwise_seg(
    const float *w_dw0, const float *w_dw1, const float *b_dw,
    const float *h0, const float *h1, const float *seq, int n_seg, int n_qk, float *dw_out
) {
    for (int u = 0; u <= n_seg; u++) {
        const float *p0 = (u == 0) ? h0 : ((u == 1) ? h1 : (seq + (size_t)(u - 2) * n_qk));
        const float *p1 = (u == 0) ? h1 : (seq + (size_t)(u - 1) * n_qk);
        float *dst = dw_out + (size_t)u * n_qk;
        for (int c = 0; c < n_qk; c += 4) {
            float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(w_dw0 + c), vld1q_f32(p0 + c)),
                                      vld1q_f32(w_dw1 + c), vld1q_f32(p1 + c));
            if (b_dw) v = vaddq_f32(v, vld1q_f32(b_dw + c));
            vst1q_f32(dst + c, v);
        }
    }
}

static void v2_zaya_cca_run(const TriPiMoeLayer *L, int l_w, int l, int n, int pos0) {
    const TriPiMoeSpec *s = &M.spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int n_qk = M.cca_qk_dim, v_half = M.cca_v_half;
    const int n_rep = NH / NKV, n_group = NH + NKV;

    if (pos0 == 0) memset(M.conv_state[l], 0, (size_t)M.cca_state_floats * sizeof(float));
    float *hist0 = M.conv_state[l];
    float *hist1 = hist0 + n_qk;
    float *v_st  = hist1 + n_qk;

    const uint8_t *wq = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
    const int      tq = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
    const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
    const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
    const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
    const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
    const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
    const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;

    v2_linear_batch(wq, tq, q_dim,  H, n, M.h_buf, M.q_buf, q_dim);
    v2_linear_batch(wk, tk, kv_dim, H, n, M.h_buf, M.k_buf, kv_dim);
    v2_linear_batch(wv, tv, kv_dim, H, n, M.h_buf, M.v_buf, kv_dim);

    // Pack qk_raw [n, n_qk] and compute cross-head residual in M.q_buf / M.k_buf in-place
    const float inv_nrep = 1.0f / (float)n_rep;
    for (int t = 0; t < n; t++) {
        float *qt = M.q_buf + (size_t)t * q_dim;
        float *kt = M.k_buf + (size_t)t * kv_dim;
        float *qkr = M.cca_qk_raw + (size_t)t * n_qk;
        memcpy(qkr, qt, (size_t)q_dim * sizeof(float));
        memcpy(qkr + q_dim, kt, (size_t)kv_dim * sizeof(float));
        for (int kv = 0; kv < NKV; kv++) {
            float *kh = kt + (size_t)kv * HD;
            for (int r = 0; r < n_rep; r++) {
                float *qh = qt + (size_t)(kv * n_rep + r) * HD;
                for (int d = 0; d < HD; d += 4) {
                    vst1q_f32(qh + d, vmulq_n_f32(vaddq_f32(vld1q_f32(qh + d), vld1q_f32(kh + d)), 0.5f));
                }
            }
            for (int d = 0; d < HD; d += 4) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int r = 0; r < n_rep; r++) {
                    acc = vaddq_f32(acc, vld1q_f32(qt + (size_t)(kv * n_rep + r) * HD + d));
                }
                vst1q_f32(kh + d, vmulq_n_f32(acc, inv_nrep));
            }
        }
    }

    const int canvas_mode = (M.zaya_canvas_rows > 0 && n == M.zaya_canvas_start + M.zaya_canvas_rows);
    const int n_save = canvas_mode ? M.zaya_canvas_start : n;
    if ((canvas_mode || M.spec_capture) && n_save <= V2_SPEC_MAX_M && M.zaya_spec_qk && M.zaya_spec_qk[l]) {
        memcpy(M.zaya_spec_qk[l], M.cca_qk_raw, (size_t)n_save * (size_t)n_qk * sizeof(float));
        for (int t = 0; t < n_save; t++) {
            memcpy(M.zaya_spec_vdel[l] + (size_t)t * v_half,
                   M.v_buf + (size_t)t * kv_dim + v_half, (size_t)v_half * sizeof(float));
        }
    }

    const float *w_dw0 = L->conv_w;
    const float *w_dw1 = L->conv_w + n_qk;
    const uint16_t *w_f16 = (M.cca_grp_f16 && M.cca_grp_f16[l_w]) ? M.cca_grp_f16[l_w] : NULL;

    if (!canvas_mode) {
        v2_zaya_cca_depthwise_seg(w_dw0, w_dw1, L->cca_conv_dw_b, hist0, hist1, M.cca_qk_raw, n, n_qk, M.cca_dw_out);
        V2ZayaGrpConvCtx gc = { M.cca_dw_out, w_f16, L->cca_conv_grp_w, L->cca_conv_grp_b,
                                M.cca_grp_out, n, n_group, HD, n_qk };
        if (P.nt > 1) v2_parallel(v2_zaya_grp_conv_task, &gc);
        else          v2_zaya_grp_conv_task(0, 1, &gc);

        // Update persistent conv history (snapshot/restore protects verify!)
        if (n >= 2) {
            memcpy(hist0, M.cca_qk_raw + (size_t)(n - 2) * n_qk, (size_t)n_qk * sizeof(float));
            memcpy(hist1, M.cca_qk_raw + (size_t)(n - 1) * n_qk, (size_t)n_qk * sizeof(float));
        } else {
            memcpy(hist0, hist1, (size_t)n_qk * sizeof(float));
            memcpy(hist1, M.cca_qk_raw, (size_t)n_qk * sizeof(float));
        }
        // Delayed value head (KV head 1 = v_del[t-1], KV head 0 = v_cur[t])
        float last_vdel[256];
        memcpy(last_vdel, M.v_buf + (size_t)(n - 1) * kv_dim + v_half, (size_t)v_half * sizeof(float));
        for (int t = n - 1; t >= 1; t--) {
            memcpy(M.v_buf + (size_t)t * kv_dim + v_half,
                   M.v_buf + (size_t)(t - 1) * kv_dim + v_half, (size_t)v_half * sizeof(float));
        }
        memcpy(M.v_buf + v_half, v_st, (size_t)v_half * sizeof(float));
        memcpy(v_st, last_vdel, (size_t)v_half * sizeof(float));
    } else {
        // Single-forward canvas mode: verify [0..cs-1] causal from (hist0, hist1, v_st);
        // canvas [cs..cs+cr-1] isolated from unverified drafts, chaining off anchor (row anchor_row)!
        const int cs = M.zaya_canvas_start;
        const int cr = M.zaya_canvas_rows;
        const int anc = M.zaya_anchor_row;
        // 1. Verify segment
        v2_zaya_cca_depthwise_seg(w_dw0, w_dw1, L->cca_conv_dw_b, hist0, hist1, M.cca_qk_raw, cs, n_qk, M.cca_dw_out);
        V2ZayaGrpConvCtx gcv = { M.cca_dw_out, w_f16, L->cca_conv_grp_w, L->cca_conv_grp_b,
                                 M.cca_grp_out, cs, n_group, HD, n_qk };
        if (P.nt > 1) v2_parallel(v2_zaya_grp_conv_task, &gcv);
        else          v2_zaya_grp_conv_task(0, 1, &gcv);
        // 2. Canvas segment anchored at (hist1, qk_raw[anc])
        v2_zaya_cca_depthwise_seg(w_dw0, w_dw1, L->cca_conv_dw_b, hist1, M.cca_qk_raw + (size_t)anc * n_qk,
                                  M.cca_qk_raw + (size_t)cs * n_qk, cr, n_qk, M.cca_dw_out);
        V2ZayaGrpConvCtx gcc = { M.cca_dw_out, w_f16, L->cca_conv_grp_w, L->cca_conv_grp_b,
                                 M.cca_grp_out + (size_t)cs * n_qk, cr, n_group, HD, n_qk };
        if (P.nt > 1) v2_parallel(v2_zaya_grp_conv_task, &gcc);
        else          v2_zaya_grp_conv_task(0, 1, &gcc);
        // 3. Delayed value heads (leave v_st and hist0/hist1 untouched; commit happens via tripi_v2_moe_zaya_commit_cca!)
        float anc_vdel[256];
        memcpy(anc_vdel, M.v_buf + (size_t)anc * kv_dim + v_half, (size_t)v_half * sizeof(float));
        for (int r = cr - 1; r >= 1; r--) {
            memcpy(M.v_buf + (size_t)(cs + r) * kv_dim + v_half,
                   M.v_buf + (size_t)(cs + r - 1) * kv_dim + v_half, (size_t)v_half * sizeof(float));
        }
        memcpy(M.v_buf + (size_t)cs * kv_dim + v_half, anc_vdel, (size_t)v_half * sizeof(float));
        for (int t = cs - 1; t >= 1; t--) {
            memcpy(M.v_buf + (size_t)t * kv_dim + v_half,
                   M.v_buf + (size_t)(t - 1) * kv_dim + v_half, (size_t)v_half * sizeof(float));
        }
        memcpy(M.v_buf + v_half, v_st, (size_t)v_half * sizeof(float));
    }

    // Add conv output + cross-head residual, apply ZayaQKNorm + partial NEOX RoPE + KV store
    const float head_scale = sqrtf((float)HD);
    const float *rc = (L->is_swa && M.rope_cos_swa) ? M.rope_cos_swa : M.rope_cos;
    const float *rs = (L->is_swa && M.rope_sin_swa) ? M.rope_sin_swa : M.rope_sin;
    const int rcap = v2_moe_layer_rcap(L);
    const int rsinks = v2_moe_layer_rsinks(L);
    for (int t = 0; t < n; t++) {
        float *qt = M.q_buf + (size_t)t * q_dim;
        float *kt = M.k_buf + (size_t)t * kv_dim;
        float *vt = M.v_buf + (size_t)t * kv_dim;
        const float *cq = M.cca_grp_out + (size_t)t * n_qk;
        const float *ck = cq + q_dim;
        for (int i = 0; i < q_dim; i += 4)  vst1q_f32(qt + i, vaddq_f32(vld1q_f32(qt + i), vld1q_f32(cq + i)));
        for (int i = 0; i < kv_dim; i += 4) vst1q_f32(kt + i, vaddq_f32(vld1q_f32(kt + i), vld1q_f32(ck + i)));
        for (int h = 0; h < NH; h++) {
            float *qh = qt + (size_t)h * HD;
            float32x4_t sq = vdupq_n_f32(0.0f);
            for (int d = 0; d < HD; d += 4) { float32x4_t v = vld1q_f32(qh + d); sq = vfmaq_f32(sq, v, v); }
            float n2 = sqrtf(vaddvq_f32(sq));
            float sc = head_scale / (n2 > 1e-6f ? n2 : 1e-6f);
            float32x4_t vsc = vdupq_n_f32(sc);
            for (int d = 0; d < HD; d += 4) vst1q_f32(qh + d, vmulq_f32(vld1q_f32(qh + d), vsc));
        }
        for (int kv = 0; kv < NKV; kv++) {
            float *kh = kt + (size_t)kv * HD;
            float32x4_t sk = vdupq_n_f32(0.0f);
            for (int d = 0; d < HD; d += 4) { float32x4_t v = vld1q_f32(kh + d); sk = vfmaq_f32(sk, v, v); }
            float n2 = sqrtf(vaddvq_f32(sk));
            float temp_kv = L->cca_temp ? L->cca_temp[kv] : 1.0f;
            float sc = (head_scale / (n2 > 1e-6f ? n2 : 1e-6f)) * temp_kv;
            float32x4_t vsc = vdupq_n_f32(sc);
            for (int d = 0; d < HD; d += 4) vst1q_f32(kh + d, vmulq_f32(vld1q_f32(kh + d), vsc));
        }
        if (L->use_rope) {
            const int rpos = v2_ss_rope_pos(pos0, t);
            v2_rope_apply_partial(qt, NH,  HD, s->rope_dim, rpos, s->rope_type, rc, rs);
            v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, rpos, s->rope_type, rc, rs);
        }
        const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
        v2_kv_store_row(M.k_cache[l], M.v_cache[l], pk, kt, vt, NKV, HD, M.kv_type);
    }

    const int eff_win = L->is_swa ? s->swa_window : M.kv_window;
    const int eff_sinks = L->is_swa ? 0 : M.kv_sinks;
    const int ss_mode = (M.ss_attn_mode != 0 && n == M.ss_n_rows) ? M.ss_attn_mode : 0;
    V2AttnCtx ac = {
        M.q_buf, M.k_cache[l], M.v_cache[l], M.attn_buf,
        NH, NKV, HD, n, pos0, eff_win, 1.0f / head_scale, eff_sinks, 0,
        ss_mode, (ss_mode == 2) ? M.ss_block_mask : NULL, (ss_mode == 2) ? n : 0,
        M.kv_type, rcap, rsinks
    };
    v2_run_attn(&ac);
    v2_linear_batch(wo, to, H, q_dim, n, M.attn_buf, M.o_buf, H);
    v2_moe_apply_solospec_lora(l_w, M.attn_buf, q_dim, n, M.o_buf, H);
}

static void v2_moe_run_layer_attn_ex(int l, int n, int pos0, const int32_t *early_top_ids) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(l);
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);

    // Optional DSpark/DFlash aux hidden-state capture (post-layer / pre-next-layer input matching HF hidden_states[l]!)
    // LoopRes models capture explicitly at post-layer / post-exit points to match vllm-loopres/model.py.
    if (!M.loopres_active && M.n_aux > 0 && M.aux_buf) {
        for (int ai = 0; ai < M.n_aux; ai++) {
            if (M.aux_layers[ai] == l) {
                for (int t = 0; t < n; t++) {
                    memcpy(M.aux_buf + ((size_t)t * M.n_aux + ai) * H, M.x_buf + (size_t)t * H, (size_t)H * sizeof(float));
                }
            }
        }
    }
    if (s->pre_attn_router && !early_top_ids) {
        memcpy(M.router_in, M.x_buf, (size_t)n * H * sizeof(float));
    }
    for (int t = 0; t < n; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * H, L->attn_norm, H, s->eps, M.h_buf + (size_t)t * H);
    }

    if (L->is_conv == 1) {
        // LFM2 (3-tap) / LFM3 (7-tap) ShortConv: b|c|g = in_proj(h); u = b * g; v_t = sum_j w[j]*u_{t-k_st+j}; y = out_proj(c * v)
        const int k_st = M.shortconv_k_state;
        if (pos0 == 0) memset(M.conv_state[l], 0, (size_t)k_st * (size_t)H * sizeof(float));
        const uint8_t *wi = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      ti = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        v2_linear_batch(wi, ti, 3 * H, H, n, M.h_buf, M.conv_in, 3 * H);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_Q, M.h_buf, H, n, M.conv_in, 3 * H);
        if (M.spec_capture && n <= M.spec_cap && M.spec_conv_in && M.spec_conv_in[l]) {
            memcpy(M.spec_conv_in[l], M.conv_in, (size_t)n * 3 * H * sizeof(float));
        }
        if (k_st == 2) {
            const float *w0 = L->conv_w;
            const float *w1 = L->conv_w + H;
            const float *w2 = L->conv_w + 2 * H;
            float *st0 = M.conv_state[l];
            float *st1 = M.conv_state[l] + H;
            for (int t = 0; t < n; t++) {
                const float *bcg = M.conv_in + (size_t)t * (3 * H);
                const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
                float *dst = M.conv_mid + (size_t)t * H;
                for (int d = 0; d < H; d += 4) {
                    float32x4_t u2 = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                    float32x4_t u0 = vld1q_f32(st0 + d);
                    float32x4_t u1 = vld1q_f32(st1 + d);
                    float32x4_t v = vfmaq_f32(vfmaq_f32(vmulq_f32(u0, vld1q_f32(w0 + d)), u1, vld1q_f32(w1 + d)), u2, vld1q_f32(w2 + d));
                    vst1q_f32(dst + d, vmulq_f32(vld1q_f32(cv + d), v));
                    vst1q_f32(st0 + d, u1);
                    vst1q_f32(st1 + d, u2);
                }
            }
        } else if (k_st == 6) {
            const float *w0 = L->conv_w,         *w1 = L->conv_w + H,     *w2 = L->conv_w + 2 * H;
            const float *w3 = L->conv_w + 3 * H, *w4 = L->conv_w + 4 * H, *w5 = L->conv_w + 5 * H;
            const float *w6 = L->conv_w + 6 * H;
            float *st0 = M.conv_state[l],         *st1 = M.conv_state[l] + H,     *st2 = M.conv_state[l] + 2 * H;
            float *st3 = M.conv_state[l] + 3 * H, *st4 = M.conv_state[l] + 4 * H, *st5 = M.conv_state[l] + 5 * H;
            for (int t = 0; t < n; t++) {
                const float *bcg = M.conv_in + (size_t)t * (3 * H);
                const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
                float *dst = M.conv_mid + (size_t)t * H;
                for (int d = 0; d < H; d += 4) {
                    float32x4_t u0 = vld1q_f32(st0 + d), u1 = vld1q_f32(st1 + d), u2 = vld1q_f32(st2 + d);
                    float32x4_t u3 = vld1q_f32(st3 + d), u4 = vld1q_f32(st4 + d), u5 = vld1q_f32(st5 + d);
                    float32x4_t u6 = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                    float32x4_t v = vmulq_f32(u0, vld1q_f32(w0 + d));
                    v = vfmaq_f32(v, u1, vld1q_f32(w1 + d));
                    v = vfmaq_f32(v, u2, vld1q_f32(w2 + d));
                    v = vfmaq_f32(v, u3, vld1q_f32(w3 + d));
                    v = vfmaq_f32(v, u4, vld1q_f32(w4 + d));
                    v = vfmaq_f32(v, u5, vld1q_f32(w5 + d));
                    v = vfmaq_f32(v, u6, vld1q_f32(w6 + d));
                    vst1q_f32(dst + d, vmulq_f32(vld1q_f32(cv + d), v));
                    vst1q_f32(st0 + d, u1); vst1q_f32(st1 + d, u2); vst1q_f32(st2 + d, u3);
                    vst1q_f32(st3 + d, u4); vst1q_f32(st4 + d, u5); vst1q_f32(st5 + d, u6);
                }
            }
        } else {
            for (int t = 0; t < n; t++) {
                const float *bcg = M.conv_in + (size_t)t * (3 * H);
                const float *bv = bcg, *cv = bcg + H, *gv = bcg + 2 * H;
                float *dst = M.conv_mid + (size_t)t * H;
                for (int d = 0; d < H; d += 4) {
                    float32x4_t u_new = vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d));
                    float32x4_t v = vmulq_f32(u_new, vld1q_f32(L->conv_w + (size_t)k_st * H + d));
                    for (int k = 0; k < k_st; k++) {
                        v = vfmaq_f32(v, vld1q_f32(M.conv_state[l] + (size_t)k * H + d),
                                         vld1q_f32(L->conv_w + (size_t)k * H + d));
                    }
                    vst1q_f32(dst + d, vmulq_f32(vld1q_f32(cv + d), v));
                    for (int k = 0; k + 1 < k_st; k++) {
                        vst1q_f32(M.conv_state[l] + (size_t)k * H + d,
                                  vld1q_f32(M.conv_state[l] + (size_t)(k + 1) * H + d));
                    }
                    vst1q_f32(M.conv_state[l] + (size_t)(k_st - 1) * H + d, u_new);
                }
            }
        }
        v2_linear_batch(wo, to, H, H, n, M.conv_mid, M.o_buf, H);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_O, M.conv_mid, H, n, M.o_buf, H);
    } else if (L->is_conv == 3) {
        v2_zaya_cca_run(L, l_w, l, n, pos0);
    } else if (L->is_conv == 2) {
        // Qwen3.5 Gated DeltaNet
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        if (pos0 == 0) {
            memset(M.conv_state[l], 0, (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
            memset(M.gdn_state[l],  0, (size_t)NV * DK * DV * sizeof(float));
        }
        const uint8_t *wqkv = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wz   = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tz   = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wo   = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to   = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = M.h_buf;
        if (lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK)) {
            v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, n, H, 0, 0, 0);
            h_rot = M.hdmd_buf;
        }
        const float *h_qkv = (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf;
        const float *h_z   = (lmask & TRIPI_HDMD_WK) ? h_rot : M.h_buf;
        if (tqkv == tz && h_qkv == h_z && !(tqkv == TRIPI_GGML_PQ2_0 && n == 48 && v2_pq48_block_rows() > 0)) {
            const int tile = (tqkv == TRIPI_FMT_Q4_G32) ? 4 :
                             ((tqkv == TRIPI_GGML_Q4_K || tqkv == TRIPI_GGML_Q5_K || tqkv == TRIPI_GGML_IQ4_NL ||
                               v2_fmt_uses_m16_q8k_smmla(tqkv, H)) ? 16 : V2_MAX_M_TILE);
            for (int m0 = 0; m0 < n; m0 += tile) {
                int mc = (n - m0 < tile) ? (n - m0) : tile;
                v2_quant_act_for_fmt(h_qkv + (size_t)m0 * H, mc, H, tqkv);
                V2LinDualCtx dc = { wqkv, wz, M.gdn_qkv + (size_t)m0 * gdn_c, M.gdn_z + (size_t)m0 * gdn_z,
                                    tqkv, gdn_c, gdn_z, H, mc, gdn_c, gdn_z };
                v2_parallel(v2_lin_dual_task, &dc);
            }
        } else {
            v2_linear_batch(wqkv, tqkv, gdn_c, H, n, h_qkv, M.gdn_qkv, gdn_c);
            v2_linear_batch(wz,   tz,   gdn_z, H, n, h_z,   M.gdn_z,   gdn_z);
        }
        if (L->t_alpha == L->t_beta && n == 1) {
            v2_quant_act_for_fmt(M.h_buf, 1, H, L->t_alpha);
            V2LinDualCtx dab = { L->ssm_alpha_w, L->ssm_beta_w, M.gdn_alpha, M.gdn_beta,
                                 L->t_alpha, NV, NV, H, 1, NV, NV };
            v2_parallel(v2_lin_dual_task, &dab);
        } else {
            v2_linear_batch(L->ssm_alpha_w, L->t_alpha, NV, H, n, M.h_buf, M.gdn_alpha, NV);
            v2_linear_batch(L->ssm_beta_w,  L->t_beta,  NV, H, n, M.h_buf, M.gdn_beta,  NV);
        }
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_Q,         h_qkv,   H, n, M.gdn_qkv,   gdn_c);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_K,         h_z,     H, n, M.gdn_z,     gdn_z);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_ATTN_GATE, h_z,     H, n, M.gdn_z,     gdn_z);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_ALPHA,     M.h_buf, H, n, M.gdn_alpha, NV);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_BETA,      M.h_buf, H, n, M.gdn_beta,  NV);
        if (M.spec_capture && n <= M.spec_cap && M.spec_conv_in && M.spec_conv_in[l]) {
            memcpy(M.spec_conv_in[l], M.gdn_qkv, (size_t)n * gdn_c * sizeof(float));
        }

        v2_gdn_run_conv_silu(L, l, n, gdn_c);

        // L2-normalize Q and K per head (eps = s->eps = 1e-6)
        for (int t = 0; t < n; t++) {
            float *qt = M.gdn_qkv + (size_t)t * gdn_c;
            float *kt = qt + (size_t)NK * DK;
            for (int hk = 0; hk < NK; hk++) {
                float *qh = qt + (size_t)hk * DK;
                float *kh = kt + (size_t)hk * DK;
                float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
                for (int i = 0; i < DK; i += 4) {
                    float32x4_t vq = vld1q_f32(qh + i);
                    float32x4_t vk = vld1q_f32(kh + i);
                    sq = vfmaq_f32(sq, vq, vq);
                    sk = vfmaq_f32(sk, vk, vk);
                }
                float32x4_t iq = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sq) + s->eps));
                float32x4_t ik = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sk) + s->eps));
                for (int i = 0; i < DK; i += 4) {
                    vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), iq));
                    vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), ik));
                }
            }
        }

        if (M.spec_capture && n <= M.spec_cap && M.spec_gdn_qkv && M.spec_gdn_qkv[l]) {
            memcpy(M.spec_gdn_qkv[l],   M.gdn_qkv,   (size_t)n * gdn_c * sizeof(float));
            memcpy(M.spec_gdn_alpha[l], M.gdn_alpha, (size_t)n * NV    * sizeof(float));
            memcpy(M.spec_gdn_beta[l],  M.gdn_beta,  (size_t)n * NV    * sizeof(float));
        }

        v2_gdn_run_recurrence(L, l, n, NK, NV, DK, DV, gdn_c);

        const float *o_in = M.gdn_out;
        if (lmask & TRIPI_HDMD_WO) {
            const int rep = (M.hdmd_gdn_v_grouped && NK > 0 && NV > NK) ? (NV / NK) : 1;
            v2_hdmd_transform_batch(M.gdn_out, M.hdmd_buf, n, gdn_z, DV, NK, rep);
            o_in = M.hdmd_buf;
        }
        v2_linear_batch(wo, to, H, gdn_z, n, o_in, M.o_buf, H);
        v2_moe_apply_solospec_lora(l_w, o_in, gdn_z, n, M.o_buf, H);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_O, o_in, gdn_z, n, M.o_buf, H);
    } else {
        const uint8_t *wq = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tq = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        const float *h_rot = M.h_buf;
        if (lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK | TRIPI_HDMD_WV)) {
            v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, n, H, 0, 0, 0);
            h_rot = M.hdmd_buf;
        }
        int kv_done = 0;
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v2_linear_batch(wq,   tq,   q_dim, H, n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.q_buf, q_dim);
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_Q, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, H, n, M.q_buf, q_dim);
            v2_linear_batch(wg_a, tg_a, NH,    H, n, M.h_buf, M.gdn_z, NH);
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_ATTN_GATE, M.h_buf, H, n, M.gdn_z, NH);
        } else if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            if (tq == tg_a && tg_a == tk && tk == tv &&
                !(lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK | TRIPI_HDMD_WV))) {
                const uint8_t *ws[4] = { wq, wg_a, wk, wv };
                float         *ys[4] = { M.q_buf, M.gdn_z, M.k_buf, M.v_buf };
                const int      ns[4] = { q_dim, q_dim, kv_dim, kv_dim };
                const int      ss[4] = { q_dim, q_dim, kv_dim, kv_dim };
                v2_linear_multi_batch(4, ws, ys, ns, ss, tq, H, n, M.h_buf);
                kv_done = 1;
            } else {
                v2_linear_batch(wq,   tq,   q_dim, H, n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.q_buf, q_dim);
                v2_linear_batch(wg_a, tg_a, q_dim, H, n, M.h_buf, M.gdn_z, q_dim);
            }
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_Q, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, H, n, M.q_buf, q_dim);
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_ATTN_GATE, M.h_buf, H, n, M.gdn_z, q_dim);
        } else if (s->attn_q_gated == 1) {
            v2_linear_batch(wq, tq, 2 * q_dim, H, n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.qg_buf, 2 * q_dim);
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_Q, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, H, n, M.qg_buf, 2 * q_dim);
            for (int t = 0; t < n; t++) {
                const float *qg = M.qg_buf + (size_t)t * (2 * q_dim);
                float *qt = M.q_buf + (size_t)t * q_dim;
                float *gt = M.gdn_z + (size_t)t * q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * HD, qg + (size_t)h * (2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * HD, qg + (size_t)h * (2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            v2_linear_batch(wq, tq, q_dim, H, n, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, M.q_buf, q_dim);
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_Q, (lmask & TRIPI_HDMD_WQ) ? h_rot : M.h_buf, H, n, M.q_buf, q_dim);
        }
        if (!kv_done) {
            const int hk = (lmask & TRIPI_HDMD_WK) != 0;
            const int hv = (lmask & TRIPI_HDMD_WV) != 0;
            if (tk == tv && hk == hv) {
                const uint8_t *ws[2] = { wk, wv };
                float         *ys[2] = { M.k_buf, M.v_buf };
                const int      ns[2] = { kv_dim, kv_dim };
                const int      ss[2] = { kv_dim, kv_dim };
                v2_linear_multi_batch(2, ws, ys, ns, ss, tk, H, n, hk ? h_rot : M.h_buf);
            } else {
                v2_linear_batch(wk, tk, kv_dim, H, n, hk ? h_rot : M.h_buf, M.k_buf, kv_dim);
                v2_linear_batch(wv, tv, kv_dim, H, n, hv ? h_rot : M.h_buf, M.v_buf, kv_dim);
            }
        }
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_K, (lmask & TRIPI_HDMD_WK) ? h_rot : M.h_buf, H, n, M.k_buf, kv_dim);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_V, (lmask & TRIPI_HDMD_WV) ? h_rot : M.h_buf, H, n, M.v_buf, kv_dim);
        v2_lora_rt_apply_split3(&M.lora, l_w, TRIPI_LORA_QKV, M.h_buf, H, n,
                                M.q_buf, q_dim, q_dim, M.k_buf, kv_dim, kv_dim, M.v_buf, kv_dim, kv_dim);

        const float *rc = (L->is_swa && M.rope_cos_swa) ? M.rope_cos_swa : M.rope_cos;
        const float *rs = (L->is_swa && M.rope_sin_swa) ? M.rope_sin_swa : M.rope_sin;
        const int rcap = v2_moe_layer_rcap(L);
        const int rsinks = v2_moe_layer_rsinks(L);
        for (int t = 0; t < n; t++) {
            float *qt = M.q_buf + (size_t)t * q_dim;
            float *kt = M.k_buf + (size_t)t * kv_dim;
            float *vt = M.v_buf + (size_t)t * kv_dim;
            if (L->q_norm) for (int h = 0; h < NH;  h++) v2_rmsnorm(qt + h * HD, L->q_norm, HD, s->eps, qt + h * HD);
            if (L->k_norm) for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + h * HD, L->k_norm, HD, s->eps, kt + h * HD);
            if (L->use_rope) {
                const int rpos = v2_ss_rope_pos(pos0, t);
                v2_rope_apply_partial(qt, NH,  HD, s->rope_dim, rpos, s->rope_type, rc, rs);
                v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, rpos, s->rope_type, rc, rs);
            }
            const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
            v2_kv_store_row(M.k_cache[l], M.v_cache[l], pk, kt, vt, NKV, HD, M.kv_type);
        }
        const int eff_win = L->is_swa ? s->swa_window : M.kv_window;
        const int eff_sinks = L->is_swa ? 0 : M.kv_sinks;
        const int ss_mode = (M.ss_attn_mode != 0 && n == M.ss_n_rows) ? M.ss_attn_mode : 0;
        V2AttnCtx ac = {
            M.q_buf, M.k_cache[l], M.v_cache[l], M.attn_buf,
            NH, NKV, HD, n, pos0, eff_win, 1.0f / sqrtf((float)HD), eff_sinks, 0,
            ss_mode, (ss_mode == 2) ? M.ss_block_mask : NULL, (ss_mode == 2) ? n : 0,
            M.kv_type, rcap, rsinks
        };
        if (__builtin_expect(M.kv_page.mode != V2_KV_PAGE_MODE_OFF, 0)) {
            v2_moe_kv_page_note_kv_write(l, pos0, n);
            v2_moe_kv_page_run_attn(l, l_w, L, n, &ac, ss_mode);
        } else {
            v2_run_attn(&ac);
        }
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            for (int t = 0; t < n; t++) {
                const float *gt = M.gdn_z + (size_t)t * NH;
                float *at = M.attn_buf + (size_t)t * q_dim;
                for (int h = 0; h < NH; h++) {
                    float sig = 1.0f / (1.0f + expf(-gt[h]));
                    float32x4_t vs = vdupq_n_f32(sig);
                    float *ah = at + (size_t)h * HD;
                    for (int d = 0; d < HD; d += 4) vst1q_f32(ah + d, vmulq_f32(vld1q_f32(ah + d), vs));
                }
            }
        } else if (s->attn_q_gated) {
            const float32x4_t one = vdupq_n_f32(1.0f);
            const int tot = n * q_dim;
            for (int i = 0; i < tot; i += 4) {
                float32x4_t g = vld1q_f32(M.gdn_z + i);
                float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
                vst1q_f32(M.attn_buf + i, vmulq_f32(vld1q_f32(M.attn_buf + i), sig));
            }
        }
        const float *o_in = M.attn_buf;
        if (lmask & TRIPI_HDMD_WO) {
            v2_hdmd_transform_batch(M.attn_buf, M.hdmd_buf, n, q_dim, 0, 0, 0);
            o_in = M.hdmd_buf;
        }
        // Early pre-attention routing prefetch for selected experts' leading lines during wo + RMSNorm!
        if (early_top_ids && n == 1 && !L->is_dense_ffn && v2_early_route_pf_enabled()) {
            const int tk = v2_active_topk();
            for (int k = 0; k < tk; k++) {
                int e = early_top_ids[k];
                const uint8_t *wg = L->wgate_exps + (size_t)e * L->gate_stride;
                const uint8_t *wu = L->wup_exps   + (size_t)e * L->up_stride;
                for (int off = 0; off < 4096; off += 256) {
                    __builtin_prefetch(wg + off, 0, 1);
                    __builtin_prefetch(wu + off, 0, 1);
                }
            }
        }
        v2_linear_batch(wo, to, H, q_dim, n, o_in, M.o_buf, H);
        v2_moe_apply_solospec_lora(l_w, o_in, q_dim, n, M.o_buf, H);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_O, o_in, q_dim, n, M.o_buf, H);
    }
    if (L->attn_res_hs && L->attn_res_s) {
        for (int t = 0; t < n; t++) {
            float *xt = M.x_buf + (size_t)t * H;
            const float *ot = M.o_buf + (size_t)t * H;
            for (int i = 0; i < H; i += 4) {
                float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(ot + i), vld1q_f32(L->attn_res_hs + i)),
                                          vld1q_f32(xt + i), vld1q_f32(L->attn_res_s + i));
                if (L->attn_res_b) v = vaddq_f32(v, vld1q_f32(L->attn_res_b + i));
                vst1q_f32(xt + i, v);
            }
        }
    } else {
        if (L->post_attn_norm) {
            const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
            for (int t = 0; t < n; t++) {
                v2_rmsnorm(M.o_buf + (size_t)t * H, L->post_attn_norm, H, pn_eps, M.o_buf + (size_t)t * H);
            }
        }
        for (int i = 0; i < n * H; i += 4) {
            vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.o_buf + i)));
        }
    }
    // Post-attention FFN RMSNorm -> M.h_buf
    for (int t = 0; t < n; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * H, L->ffn_norm, H, s->eps, M.h_buf + (size_t)t * H);
    }
}

static inline void v2_moe_run_layer_attn(int l, int n, int pos0) {
    v2_moe_run_layer_attn_ex(l, n, pos0, NULL);
}

/* Streaming, policy, trace & prefetch state moved into TriPiV2MoeCtx (R1 + W10). */

void tripi_v2_moe_set_stream_store(TriPiStreamStore *store, int prefetch_mode, int prefill_bypass) {
    M_STREAM_STORE = store;
    M_STREAM_PREFETCH_MODE = prefetch_mode;
    M_STREAM_PREFILL_BYPASS = prefill_bypass;
    memset(M_PF_PRED_CNT, 0, sizeof(M_PF_PRED_CNT));
    if (M_STREAM_POLICY) {
        tripi_stream_policy_destroy(M_STREAM_POLICY);
        M_STREAM_POLICY = NULL;
    }
    if (store && M.active && M.spec.nl > 0 && M.spec.NE > 0) {
        TriPiStreamStats st;
        tripi_stream_get_stats(store, &st);
        uint32_t exp_b = (st.arena_slots > 0 && st.arena_bytes > 0)
            ? (uint32_t)(st.arena_bytes / (uint64_t)st.arena_slots)
            : (2u * 1024u * 1024u);
        TriPiStreamPolicyConfig pcfg;
        tripi_stream_policy_config_default(
            &pcfg, TRIPI_STREAM_MODEL_MOE, M.spec.nl, M.spec.NE, v2_active_topk(), exp_b
        );
        tripi_stream_policy_apply_env(&pcfg);
        M_STREAM_POLICY = tripi_stream_policy_create(&pcfg);
        if (M_STREAM_POLICY && M_TRANS_TABLE && M_TRANS_NL > 1) {
            tripi_stream_policy_set_transition_table(
                M_STREAM_POLICY,
                (const TriPiStreamTransitionEntry *)M_TRANS_TABLE,
                M_TRANS_NL, M_TRANS_NE, M_TRANS_K, M_TRANS_MIN_PROB_Q15
            );
        }
    }
}

int tripi_v2_moe_set_transition_table(
    const TriPiTransitionEntry *entries, int n_layers, int n_experts, int top_k, uint16_t min_prob_q15
) {
    free(M_TRANS_TABLE);
    M_TRANS_TABLE = NULL;
    M_TRANS_NL = M_TRANS_NE = M_TRANS_K = 0;
    M_TRANS_MIN_PROB_Q15 = 0;
    if (M_STREAM_POLICY) {
        tripi_stream_policy_set_transition_table(M_STREAM_POLICY, NULL, 0, 0, 0, 0);
    }
    if (!entries || n_layers <= 1 || n_experts <= 0 || top_k <= 0) return 0;
    size_t count = (size_t)(n_layers - 1) * (size_t)n_experts * (size_t)top_k;
    M_TRANS_TABLE = (TriPiTransitionEntry *)malloc(count * sizeof(TriPiTransitionEntry));
    if (!M_TRANS_TABLE) return -1;
    memcpy(M_TRANS_TABLE, entries, count * sizeof(TriPiTransitionEntry));
    M_TRANS_NL = n_layers;
    M_TRANS_NE = n_experts;
    M_TRANS_K = top_k;
    M_TRANS_MIN_PROB_Q15 = min_prob_q15;
    if (M_STREAM_POLICY) {
        tripi_stream_policy_set_transition_table(
            M_STREAM_POLICY,
            (const TriPiStreamTransitionEntry *)M_TRANS_TABLE,
            n_layers, n_experts, top_k, min_prob_q15
        );
    }
    return 0;
}

int  tripi_v2_moe_get_last_error(void) { return M_STREAM_LAST_ERR; }
void tripi_v2_moe_clear_error(void) { M_STREAM_LAST_ERR = 0; }

int tripi_v2_moe_set_trace(const char *path) {
    if (M_TRACE_FP) { fclose(M_TRACE_FP); M_TRACE_FP = NULL; }
    if (!path || !path[0]) return 0;
    M_TRACE_FP = fopen(path, "wb");
    return M_TRACE_FP ? 0 : -1;
}

void tripi_v2_moe_get_prefetch_stats(uint64_t *pred_total, uint64_t *pred_hits, uint64_t *actual_total) {
    if (M_STREAM_POLICY) {
        TriPiStreamPolicyStats ps;
        tripi_stream_policy_get_stats(M_STREAM_POLICY, &ps);
        if (pred_total)   *pred_total   = ps.pred_total;
        if (pred_hits)    *pred_hits    = ps.pred_hits;
        if (actual_total) *actual_total = ps.actual_total;
        return;
    }
    if (pred_total)   *pred_total   = M_PF_PRED_TOTAL;
    if (pred_hits)    *pred_hits    = M_PF_PRED_HITS;
    if (actual_total) *actual_total = M_PF_ACTUAL_TOTAL;
}

void tripi_v2_moe_get_policy_stats(TriPiStreamPolicyStats *out) {
    if (!out) return;
    if (M_STREAM_POLICY) {
        if (M_STREAM_STORE) {
            TriPiStreamStats ss;
            tripi_stream_get_stats(M_STREAM_STORE, &ss);
            tripi_stream_policy_sync_stats(M_STREAM_POLICY, &ss, -1.0);
        }
        tripi_stream_policy_get_stats(M_STREAM_POLICY, out);
    } else {
        memset(out, 0, sizeof(*out));
    }
}

void tripi_v2_moe_reset_prefetch_stats(void) {
    M_PF_PRED_TOTAL = M_PF_PRED_HITS = M_PF_ACTUAL_TOTAL = 0;
    memset(M_PF_PRED_CNT, 0, sizeof(M_PF_PRED_CNT));
    if (M_STREAM_POLICY) tripi_stream_policy_reset_stats(M_STREAM_POLICY);
    if (M_STREAM_STORE)  tripi_stream_reset_stall_window(M_STREAM_STORE);
}

static void v2_moe_stream_prefetch_next(int l, const float *x_res, const int32_t *cur_ids, int TOPK) {
    if (!M_STREAM_STORE || M_STREAM_PREFETCH_MODE == 0 || l + 1 >= M.spec.nl || l + 1 >= 128) return;
    const TriPiMoeLayer *Ln = &M.layers[l + 1];
    if (Ln->is_dense_ffn || !Ln->router_w) return;
    int32_t pids[32];
    float   pprobs[32];
    int np = 0;
    const int k_cap = (TOPK > 32) ? 32 : TOPK;
    if (M_STREAM_PREFETCH_MODE == 4 && M_TRANS_TABLE && l < M_TRANS_NL - 1 && cur_ids && M.spec.NE <= 512) {
        uint32_t score[512];
        memset(score, 0, (size_t)M.spec.NE * sizeof(uint32_t));
        const size_t loff = (size_t)l * (size_t)M_TRANS_NE * (size_t)M_TRANS_K;
        for (int ci = 0; ci < TOPK; ci++) {
            int32_t pe = cur_ids[ci];
            if (pe < 0 || pe >= M_TRANS_NE) continue;
            const TriPiTransitionEntry *row = M_TRANS_TABLE + loff + (size_t)pe * (size_t)M_TRANS_K;
            for (int j = 0; j < M_TRANS_K; j++) {
                uint16_t ne = row[j].expert_id;
                uint16_t pq = row[j].prob_q15;
                if (pq == 0 || (int)ne >= M.spec.NE) continue;
                score[ne] += (uint32_t)pq;
            }
        }
        const uint32_t thr = (uint32_t)M_TRANS_MIN_PROB_Q15;
        for (int pick = 0; pick < k_cap; pick++) {
            int best_e = -1;
            uint32_t best_sc = thr;
            for (int e = 0; e < M.spec.NE; e++) {
                if (score[e] >= best_sc && score[e] > 0) {
                    best_sc = score[e];
                    best_e = e;
                }
            }
            if (best_e < 0) break;
            pids[np] = best_e;
            float pr = (float)best_sc / 32768.0f;
            pprobs[np] = (pr > 0.95f) ? 0.95f : pr;
            np++;
            score[best_e] = 0;
        }
    } else {
        float *tmp_n = M.tmp_h_buf;
        float pwts[32];
        v2_rmsnorm(x_res, Ln->ffn_norm, M.spec.H, M.spec.eps, tmp_n);
        v2_moe_route_tokens(Ln, tmp_n, 1, pids, pwts);
        np = k_cap;
        for (int i = 0; i < np; i++) pprobs[i] = 0.78f;
    }
    if (np > 0 && M_STREAM_POLICY) {
        TriPiStreamStats ss;
        tripi_stream_get_stats(M_STREAM_STORE, &ss);
        tripi_stream_policy_sync_stats(M_STREAM_POLICY, &ss, tripi_stream_recent_io_stall_frac(M_STREAM_STORE));
        TriPiPrefetchCandidate cands[32], adm[32];
        int nc = 0;
        for (int i = 0; i < np; i++) {
            if (tripi_stream_is_resident(M_STREAM_STORE, l + 1, pids[i])) continue;
            cands[nc].target_layer   = l + 1;
            cands[nc].expert_id      = pids[i];
            cands[nc].lookahead_dist = 1;
            cands[nc].est_prob       = pprobs[i];
            nc++;
        }
        int na = (nc > 0) ? tripi_stream_policy_admit(M_STREAM_POLICY, cands, nc, adm, 32) : 0;
        if (na > 0) {
            int32_t adm_ids[32];
            for (int i = 0; i < na; i++) adm_ids[i] = adm[i].expert_id;
            M_PF_PRED_CNT[l + 1] = na;
            memcpy(M_PF_PRED_IDS[l + 1], adm_ids, (size_t)na * sizeof(int32_t));
            tripi_stream_prefetch(M_STREAM_STORE, l + 1, adm_ids, na, 1);
        } else {
            M_PF_PRED_CNT[l + 1] = 0;
        }
    } else if (np > 0) {
        M_PF_PRED_CNT[l + 1] = np;
        memcpy(M_PF_PRED_IDS[l + 1], pids, (size_t)np * sizeof(int32_t));
        tripi_stream_prefetch(M_STREAM_STORE, l + 1, pids, np, 1);
    } else {
        M_PF_PRED_CNT[l + 1] = 0;
    }
}

static void v2_moe_run_stream_layer(int l, int n, int pos0, const int32_t *top_ids, const float *top_wts) {
    const TriPiMoeSpec *s = &M.spec;
    const TriPiMoeLayer *L = &M.layers[l];
    const int H = s->H, NE = s->NE, FF = L->ff_exp, TOPK = v2_active_topk();

    if (n == 1) {
        if (M_STREAM_POLICY) {
            TriPiRouteEvent rev = { l, pos0, TOPK, 1, top_ids, top_wts, 0 };
            tripi_stream_policy_observe_route(M_STREAM_POLICY, &rev);
        }
        if (M_STREAM_PREFETCH_MODE > 0 && l > 0 && l < 128) {
            int np = M_PF_PRED_CNT[l];
            M_PF_ACTUAL_TOTAL += (uint64_t)TOPK;
            if (np > 0) {
                M_PF_PRED_TOTAL += (uint64_t)np;
                for (int i = 0; i < np; i++) {
                    for (int j = 0; j < TOPK; j++) {
                        if (top_ids[j] == M_PF_PRED_IDS[l][i]) { M_PF_PRED_HITS++; break; }
                    }
                }
                M_PF_PRED_CNT[l] = 0;
            }
        }
        if (M_TRACE_FP) {
            int32_t hdr[5] = { 0x4D4F4554, l, pos0, TOPK, 1 };
            fwrite(hdr, sizeof(int32_t), 5, M_TRACE_FP);
            fwrite(top_ids, sizeof(int32_t), (size_t)TOPK, M_TRACE_FP);
            fwrite(top_wts, sizeof(float),   (size_t)TOPK, M_TRACE_FP);
        }

        TriPiExpertView views[32];
        int n_hits = 0;
        (void)tripi_stream_expire_prefetch(M_STREAM_STORE, l, top_ids, TOPK);
        if (tripi_stream_begin_batch(M_STREAM_STORE, l, top_ids, TOPK, 0, views, &n_hits) != 0) {
            M_STREAM_LAST_ERR = -1;
            return;
        }
        v2_moe_stream_prefetch_next(l, M.x_buf, top_ids, TOPK);

        // Compute cache hits immediately while A520 streams misses!
        uint8_t consumed[32] = {0};
        int n_done = 0;
        for (int k = 0; k < TOPK; k++) {
            if (!views[k].was_hit) continue;
            v2_linear_batch(views[k].gate, L->tgate, FF, H, 1, M.h_buf, M.dense_gate, FF);
            v2_linear_batch(views[k].up,   L->tup,   FF, H, 1, M.h_buf, M.dense_up,   FF);
            V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, 1, FF, 0 };
            v2_swiglu_task(0, 1, &sc);
            v2_linear_batch(views[k].down, L->tdown, H, FF, 1, M.dense_gate, M.thr_acc + (size_t)k * H, H);
            consumed[k] = 1;
            n_done++;
        }
        // Batched completion-driven execution: drain all currently ready missed experts per wave!
        while (n_done < TOPK) {
            uint8_t rmask[32] = {0};
            int n_ready = 0;
            int wrc = tripi_stream_wait_ready(M_STREAM_STORE, views, consumed, TOPK, rmask, &n_ready);
            if (wrc < 0) {
                (void)tripi_stream_wait_batch(M_STREAM_STORE, views, TOPK);
                tripi_stream_release_batch(M_STREAM_STORE, views, TOPK);
                M_STREAM_LAST_ERR = -2;
                return;
            }
            if (wrc > 0 || n_ready <= 0) break;
            for (int k = 0; k < TOPK; k++) {
                if (!rmask[k]) continue;
                v2_linear_batch(views[k].gate, L->tgate, FF, H, 1, M.h_buf, M.dense_gate, FF);
                v2_linear_batch(views[k].up,   L->tup,   FF, H, 1, M.h_buf, M.dense_up,   FF);
                V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, 1, FF, 0 };
                v2_swiglu_task(0, 1, &sc);
                v2_linear_batch(views[k].down, L->tdown, H, FF, 1, M.dense_gate, M.thr_acc + (size_t)k * H, H);
                consumed[k] = 1;
                n_done++;
            }
        }
        tripi_stream_release_batch(M_STREAM_STORE, views, TOPK);

        // Deterministic rank-ordered weighted sum + residual
        for (int i = 0; i < H; i += 4) {
            float32x4_t acc = vld1q_f32(M.x_buf + i);
            for (int k = 0; k < TOPK; k++) {
                acc = vfmaq_f32(acc, vdupq_n_f32(top_wts[k]), vld1q_f32(M.thr_acc + (size_t)k * H + i));
            }
            vst1q_f32(M.x_buf + i, acc);
        }
        return;
    }

    // M >= 2: Expert-major grouped execution (Verify M=2..32 | Wave-Streaming Prefill M>32)
    int32_t counts[512] = {0}, exp_off[513], cur[512], act_exps[512];
    int n_active = 0;
    for (int i = 0; i < n * TOPK; i++) {
        int e = top_ids[i];
        if (e >= 0 && e < NE) counts[e]++;
    }
    exp_off[0] = 0;
    for (int e = 0; e < NE; e++) {
        if (counts[e] > 0) act_exps[n_active++] = e;
        exp_off[e + 1] = exp_off[e] + counts[e];
    }
    const int total = exp_off[NE];
    if (total == 0) return;

    int32_t *exp_tok  = (int32_t *)malloc((size_t)total * sizeof(int32_t));
    int32_t *exp_rank = (int32_t *)malloc((size_t)total * sizeof(int32_t));
    float   *exp_wt   = (float   *)malloc((size_t)total * sizeof(float));
    float   *e_in     = (float   *)v2_aligned_alloc((size_t)n * (size_t)H * sizeof(float));
    float   *e_gate   = (float   *)v2_aligned_alloc((size_t)n * (size_t)FF * sizeof(float));
    float   *e_up     = (float   *)v2_aligned_alloc((size_t)n * (size_t)FF * sizeof(float));
    float   *e_down   = (float   *)v2_aligned_alloc((size_t)n * (size_t)H * sizeof(float));
    const int use_det_rank = (n <= 64);
    float   *rank_out = use_det_rank ? (float *)v2_aligned_alloc((size_t)n * (size_t)TOPK * (size_t)H * sizeof(float)) : NULL;
    if (!exp_tok || !exp_rank || !exp_wt || !e_in || !e_gate || !e_up || !e_down) {
        M_STREAM_LAST_ERR = -12;
        goto cleanup;
    }

    memcpy(cur, exp_off, (size_t)NE * sizeof(int32_t));
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = top_ids[t * TOPK + k];
            if (e < 0 || e >= NE) continue;
            int p = cur[e]++;
            exp_tok[p]  = t;
            exp_rank[p] = k;
            exp_wt[p]   = top_wts[t * TOPK + k];
        }
    }

    if (!rank_out) memset(M.moe_out, 0, (size_t)n * H * sizeof(float));
    const int is_prefill = (n > 32);
    const int bypass = is_prefill ? M_STREAM_PREFILL_BYPASS : 0;
    const int wave_sz = is_prefill ? 4 : 32;

    if (is_prefill && n_active > wave_sz) {
        TriPiExpertView wviews[2][8];
        int wcnt[2] = {0, 0}, whits[2] = {0, 0}, wstart[2] = {0, 0}, cur_b = 0;
        wcnt[0] = wave_sz;
        wstart[0] = 0;
        if (tripi_stream_begin_batch(M_STREAM_STORE, l, act_exps, wcnt[0], bypass, wviews[0], &whits[0]) != 0) {
            M_STREAM_LAST_ERR = -3;
            goto cleanup;
        }
        for (int base = 0; base < n_active; base += wave_sz) {
            const int nxt_b = cur_b ^ 1;
            const int nxt_base = base + wave_sz;
            const int has_nxt = (nxt_base < n_active);
            if (has_nxt) {
                wcnt[nxt_b] = (n_active - nxt_base < wave_sz) ? (n_active - nxt_base) : wave_sz;
                wstart[nxt_b] = nxt_base;
                if (tripi_stream_begin_batch(M_STREAM_STORE, l, act_exps + nxt_base, wcnt[nxt_b], bypass, wviews[nxt_b], &whits[nxt_b]) != 0) {
                    tripi_stream_wait_batch(M_STREAM_STORE, wviews[cur_b], wcnt[cur_b]);
                    tripi_stream_release_batch(M_STREAM_STORE, wviews[cur_b], wcnt[cur_b]);
                    M_STREAM_LAST_ERR = -4;
                    goto cleanup;
                }
            }
            for (int pass = 0; pass < 2; pass++) {
                if (pass == 1 && whits[cur_b] < wcnt[cur_b]) {
                    if (tripi_stream_wait_batch(M_STREAM_STORE, wviews[cur_b], wcnt[cur_b]) != 0) {
                        tripi_stream_release_batch(M_STREAM_STORE, wviews[cur_b], wcnt[cur_b]);
                        if (has_nxt) {
                            tripi_stream_wait_batch(M_STREAM_STORE, wviews[nxt_b], wcnt[nxt_b]);
                            tripi_stream_release_batch(M_STREAM_STORE, wviews[nxt_b], wcnt[nxt_b]);
                        }
                        M_STREAM_LAST_ERR = -5;
                        goto cleanup;
                    }
                }
                for (int j = 0; j < wcnt[cur_b]; j++) {
                    if ((wviews[cur_b][j].was_hit != 0) != (pass == 0)) continue;
                    const int e = act_exps[wstart[cur_b] + j];
                    const int o0 = exp_off[e], cnt = counts[e];
                    for (int c = 0; c < cnt; c++) {
                        memcpy(e_in + (size_t)c * H, M.h_buf + (size_t)exp_tok[o0 + c] * H, (size_t)H * sizeof(float));
                    }
                    v2_linear_batch(wviews[cur_b][j].gate, L->tgate, FF, H, cnt, e_in, e_gate, FF);
                    v2_linear_batch(wviews[cur_b][j].up,   L->tup,   FF, H, cnt, e_in, e_up,   FF);
                    V2SwiGluCtx sc = { NULL, e_gate, e_up, e_gate, cnt, FF, 0 };
                    if (cnt >= 4) v2_parallel(v2_swiglu_task, &sc);
                    else          v2_swiglu_task(0, 1, &sc);
                    v2_linear_batch(wviews[cur_b][j].down, L->tdown, H, FF, cnt, e_gate, e_down, H);
                    for (int c = 0; c < cnt; c++) {
                        const float *src = e_down + (size_t)c * H;
                        if (rank_out) {
                            float *dst = rank_out + ((size_t)exp_tok[o0 + c] * TOPK + exp_rank[o0 + c]) * H;
                            memcpy(dst, src, (size_t)H * sizeof(float));
                        } else {
                            float *dst = M.moe_out + (size_t)exp_tok[o0 + c] * H;
                            const float32x4_t vw = vdupq_n_f32(exp_wt[o0 + c]);
                            for (int i = 0; i < H; i += 4) {
                                vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
                            }
                        }
                    }
                }
            }
            tripi_stream_release_batch(M_STREAM_STORE, wviews[cur_b], wcnt[cur_b]);
            cur_b = nxt_b;
        }
    } else {
        for (int base = 0; base < n_active; base += wave_sz) {
            const int cw = (n_active - base < wave_sz) ? (n_active - base) : wave_sz;
            TriPiExpertView views[32];
            int n_hits = 0;
            if (tripi_stream_begin_batch(M_STREAM_STORE, l, act_exps + base, cw, bypass, views, &n_hits) != 0) {
                M_STREAM_LAST_ERR = -6;
                goto cleanup;
            }
            if (!is_prefill && base + cw >= n_active) {
                const int pf_row = (M.in_verify && M.spec_keep_rows >= 2 && M.spec_keep_rows < n)
                                 ? (M.spec_keep_rows - 1) : (n - 1);
                v2_moe_stream_prefetch_next(l, M.x_buf + (size_t)pf_row * H, top_ids + (size_t)pf_row * TOPK, TOPK);
            }
            for (int pass = 0; pass < 2; pass++) {
                if (pass == 1 && n_hits < cw) {
                    if (tripi_stream_wait_batch(M_STREAM_STORE, views, cw) != 0) {
                        tripi_stream_release_batch(M_STREAM_STORE, views, cw);
                        M_STREAM_LAST_ERR = -7;
                        goto cleanup;
                    }
                }
                for (int j = 0; j < cw; j++) {
                    if ((views[j].was_hit != 0) != (pass == 0)) continue;
                    const int e = act_exps[base + j];
                    const int o0 = exp_off[e], cnt = counts[e];
                    for (int c = 0; c < cnt; c++) {
                        memcpy(e_in + (size_t)c * H, M.h_buf + (size_t)exp_tok[o0 + c] * H, (size_t)H * sizeof(float));
                    }
                    v2_linear_batch(views[j].gate, L->tgate, FF, H, cnt, e_in, e_gate, FF);
                    v2_linear_batch(views[j].up,   L->tup,   FF, H, cnt, e_in, e_up,   FF);
                    V2SwiGluCtx sc = { NULL, e_gate, e_up, e_gate, cnt, FF, 0 };
                    if (cnt >= 4) v2_parallel(v2_swiglu_task, &sc);
                    else          v2_swiglu_task(0, 1, &sc);
                    v2_linear_batch(views[j].down, L->tdown, H, FF, cnt, e_gate, e_down, H);
                    for (int c = 0; c < cnt; c++) {
                        const float *src = e_down + (size_t)c * H;
                        if (rank_out) {
                            float *dst = rank_out + ((size_t)exp_tok[o0 + c] * TOPK + exp_rank[o0 + c]) * H;
                            memcpy(dst, src, (size_t)H * sizeof(float));
                        } else {
                            float *dst = M.moe_out + (size_t)exp_tok[o0 + c] * H;
                            const float32x4_t vw = vdupq_n_f32(exp_wt[o0 + c]);
                            for (int i = 0; i < H; i += 4) {
                                vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(src + i)));
                            }
                        }
                    }
                }
            }
            tripi_stream_release_batch(M_STREAM_STORE, views, cw);
        }
    }

    if (rank_out) {
        // Strict deterministic router-rank reduction (identical to M=1 n==1 path!)
        for (int t = 0; t < n; t++) {
            float *xt = M.x_buf + (size_t)t * H;
            for (int i = 0; i < H; i += 4) {
                float32x4_t acc = vld1q_f32(xt + i);
                for (int k = 0; k < TOPK; k++) {
                    const int e = top_ids[t * TOPK + k];
                    if (e < 0 || e >= NE) continue;
                    const float *rk = rank_out + ((size_t)t * TOPK + k) * H;
                    acc = vfmaq_f32(acc, vdupq_n_f32(top_wts[t * TOPK + k]), vld1q_f32(rk + i));
                }
                vst1q_f32(xt + i, acc);
            }
        }
    } else {
        for (int i = 0; i < n * H; i += 4) {
            vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.moe_out + i)));
        }
    }
cleanup:
    free(rank_out); free(exp_rank);
    free(exp_tok); free(exp_wt);
    free(e_in); free(e_gate); free(e_up); free(e_down);
}

static inline void v2_moe_reduce_m1_acc(float *dst, const float *thr_acc, int topk, int H) {
    for (int k = 0; k < topk; k++) {
        const float *acc = thr_acc + (size_t)k * H;
        for (int i = 0; i < H; i += 4) {
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(acc + i)));
        }
    }
}

static void v2_moe_run_single_layer(
    int l_w, int l_m, int n, int pos0, int32_t *top_ids, float *top_wts
) {
    const TriPiMoeSpec *s = &M.spec;
    const int H = s->H, TOPK = v2_active_topk();
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int skip_moe = (!L->is_dense_ffn && M.skip_stride >= 2 && (l_w % M.skip_stride) == 1);
    const int early_route = (s->pre_attn_router && !L->is_dense_ffn && !skip_moe);
    if (early_route) {
        v2_moe_route_tokens(L, M.x_buf, n, top_ids, top_wts);
    }
    v2_moe_run_layer_attn_ex(l_m, n, pos0, early_route ? top_ids : NULL);
    if (L->is_dense_ffn) {
        const int dff = L->ff_exp;
        const uint32_t lmask = v2_hdmd_layer_mask(l_w);
        const uint8_t *wg = (n > 1 && L->wgate_pf_exps) ? L->wgate_pf_exps : L->wgate_exps;
        const int      tg = (n > 1 && L->wgate_pf_exps) ? L->tgate_pf      : L->tgate;
        const uint8_t *wu = (n > 1 && L->wup_pf_exps)   ? L->wup_pf_exps   : L->wup_exps;
        const int      tu = (n > 1 && L->wup_pf_exps)   ? L->tup_pf        : L->tup;
        const uint8_t *wd = (n > 1 && L->wdown_pf_exps) ? L->wdown_pf_exps : L->wdown_exps;
        const int      td = (n > 1 && L->wdown_pf_exps) ? L->tdown_pf      : L->tdown;
        const float *h_rot = M.h_buf;
        if (lmask & (TRIPI_HDMD_GATE | TRIPI_HDMD_UP)) {
            v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, n, H, 0, 0, 0);
            h_rot = M.hdmd_buf;
        }
        const float *xg = (lmask & TRIPI_HDMD_GATE) ? h_rot : M.h_buf;
        const float *xu = (lmask & TRIPI_HDMD_UP)   ? h_rot : M.h_buf;
        if (tg == tu && xg == xu && !v2_moe_layer_has_ffn_gu_lora(l_w) &&
            !(tg == TRIPI_GGML_PQ2_0 && n == 48 && v2_pq48_block_rows() > 0)) {
            const int tile = (tg == TRIPI_FMT_Q4_G32) ? 4 :
                             ((tg == TRIPI_GGML_Q4_K || tg == TRIPI_GGML_Q5_K || tg == TRIPI_GGML_IQ4_NL ||
                               v2_fmt_uses_m16_q8k_smmla(tg, H)) ? 16 : V2_MAX_M_TILE);
            for (int m0 = 0; m0 < n; m0 += tile) {
                int mc = (n - m0 < tile) ? (n - m0) : tile;
                v2_quant_act_for_fmt(xg + (size_t)m0 * H, mc, H, tg);
                V2LinSwiGluCtx sc = { wg, wu, M.dense_gate + (size_t)m0 * dff, M.dense_up + (size_t)m0 * dff,
                                      tg, dff, H, mc, dff };
                v2_parallel(v2_lin_swiglu_task, &sc);
            }
        } else {
            v2_linear_batch(wg, tg, dff, H, n, xg, M.dense_gate, dff);
            v2_linear_batch(wu, tu, dff, H, n, xu, M.dense_up,   dff);
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_FFN_GATE, xg, H, n, M.dense_gate, dff);
            v2_moe_apply_lora_slot(l_w, TRIPI_LORA_FFN_UP,   xu, H, n, M.dense_up,   dff);
            v2_lora_rt_apply_split2(&M.lora, l_w, TRIPI_LORA_FFN_GATE_UP, M.h_buf, H, n,
                                    M.dense_gate, dff, dff, M.dense_up, dff, dff);
            V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, n, dff, 0 };
            if (n == 1) v2_swiglu_task(0, 1, &sc);
            else        v2_parallel(v2_swiglu_task, &sc);
        }
        if (lmask & TRIPI_HDMD_DOWN) {
            v2_hdmd_transform_batch(M.dense_gate, M.dense_gate, n, dff, 0, 0, 0);
        }
        v2_linear_batch(wd, td, H, dff, n, M.dense_gate, M.o_buf, H);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_FFN_DOWN, M.dense_gate, dff, n, M.o_buf, H);
        if (L->post_ffw_norm) {
            const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
            for (int t = 0; t < n; t++) {
                v2_rmsnorm(M.o_buf + (size_t)t * H, L->post_ffw_norm, H, pn_eps, M.o_buf + (size_t)t * H);
            }
        }
        for (int i = 0; i < n * H; i += 4) {
            vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.o_buf + i)));
        }
        return;
    }
    if (skip_moe) {
        return; // SoloSpec draft-only MoE FFN layer skipping!
    }
    if (!early_route) {
        v2_moe_route_tokens(L, s->pre_attn_router ? M.router_in : M.h_buf, n, top_ids, top_wts);
    }
    if (M.in_verify && M.spec_keep_rows >= 2 && M.spec_keep_rows < n) {
        (void)tripi_spec_moe_skip_tail_strided(n, TOPK, TOPK, M.spec_keep_rows, top_ids, top_wts);
    }
    if (M.in_verify && M_STREAM_STORE && !L->wgate_exps && n >= 2 &&
        tripi_spec_moe_prune_allowed(M.spec_keep_rows, tripi_spec_moe_mask_enabled(), M.spec_exact_replay) &&
        tripi_moe_prune_mode_from_env() != TRIPI_MOE_PRUNE_OFF) {
        TriPiMoePruneConfig pcfg = tripi_moe_prune_config_from_env(TOPK);
        (void)tripi_moe_prune_strided(n, TOPK, TOPK, s->NE, top_ids, top_wts, &pcfg, NULL);
    }
    {
        uint64_t seen[8] = {0};
        uint64_t ucnt = 0;
        for (int ii = 0; ii < n * TOPK; ii++) {
            int e = top_ids[ii];
            if (e >= 0 && e < 512) {
                uint64_t bit = 1ULL << (e & 63);
                if (!(seen[e >> 6] & bit)) { seen[e >> 6] |= bit; ucnt++; }
            }
        }
        M.prof.layers_exec++;
        M.prof.unique_experts_sum += ucnt;
        M.prof.expert_bytes_sum += ucnt * (L->gate_stride + L->up_stride + L->down_stride);
    }

    int gpu_sh = (M.gpu_sh_submit && M.gpu_sh_wait_add && L->shexp_ff > 0 &&
                  !v2_moe_layer_has_shexp_lora(l_w) &&
                  n >= M.gpu_sh_min_m && n <= M.gpu_sh_max_m &&
                  M.gpu_sh_submit(l_w, M.h_buf, n) == 0);

    if (M_STREAM_STORE && !L->wgate_exps) {
        v2_moe_run_stream_layer(l_w, n, pos0, top_ids, top_wts);
        if (M_STREAM_LAST_ERR != 0) return;
    } else if (n == 1) {
        // Contiguous 2-phase work-stealing MoE decode (0 stride waste + 0 stragglers!)
        if (L->tgate == TRIPI_GGML_IQ4_NL || L->tup == TRIPI_GGML_IQ4_NL) {
            tripi_quant_row_q8_0(M.h_buf, H, A_BUF.q80[0]);
        }
        if (L->tgate != TRIPI_GGML_IQ4_NL || L->tup != TRIPI_GGML_IQ4_NL) {
            tripi_quant_row_q8_k(M.h_buf, H, A_BUF.q8k);
        }
        {
            const int need_ff = (L->ff_exp > M.sm_max_ff) ? L->ff_exp : ((M.sm_max_ff > 4096) ? M.sm_max_ff : 4096);
            if (!g_cur_moe_ctx->mid_f32_buf || !g_cur_moe_ctx->mid_q8k_buf || !g_cur_moe_ctx->mid_q80_buf ||
                g_cur_moe_ctx->mid_cap_ff < need_ff) {
                const int q8k_st = (need_ff + 255) / 256;
                const int q80_st = (need_ff + 31) / 32;
                float         *nf = (float         *)v2_aligned_alloc(32u * (size_t)need_ff * sizeof(float));
                TriPiQ8KBlock *nk = (TriPiQ8KBlock *)v2_aligned_alloc(32u * (size_t)q8k_st  * sizeof(TriPiQ8KBlock));
                TriPiQ80Block *n0 = (TriPiQ80Block *)v2_aligned_alloc(32u * (size_t)q80_st  * sizeof(TriPiQ80Block));
                if (!nf || !nk || !n0) {
                    free(nf); free(nk); free(n0);
                    M_STREAM_LAST_ERR = -1;
                    return;
                }
                free(g_cur_moe_ctx->mid_f32_buf);
                free(g_cur_moe_ctx->mid_q8k_buf);
                free(g_cur_moe_ctx->mid_q80_buf);
                g_cur_moe_ctx->mid_f32_buf = nf;
                g_cur_moe_ctx->mid_q8k_buf = nk;
                g_cur_moe_ctx->mid_q80_buf = n0;
                g_cur_moe_ctx->mid_cap_ff     = need_ff;
                g_cur_moe_ctx->mid_q8k_stride = q8k_st;
                g_cur_moe_ctx->mid_q80_stride = q80_st;
            }
        }
        float *mid_f32_buf = g_cur_moe_ctx->mid_f32_buf;
        TriPiQ8KBlock *mid_q8k_buf = g_cur_moe_ctx->mid_q8k_buf;
        TriPiQ80Block *mid_q80_buf = g_cur_moe_ctx->mid_q80_buf;
        V2MoeM1Ctx mc;
        memset(&mc, 0, sizeof(mc));
        mc.L = L; mc.top_ids = top_ids; mc.top_wts = top_wts; mc.n_exp = TOPK;
        mc.mid_f32 = mid_f32_buf; mc.mid_q8k = mid_q8k_buf; mc.mid_q80 = mid_q80_buf;
        mc.mid_q8k_stride = g_cur_moe_ctx->mid_q8k_stride;
        mc.mid_q80_stride = g_cur_moe_ctx->mid_q80_stride;
        mc.phase = 0;
        atomic_store(&mc.next_job, 0);
        v2_parallel(v2_moe_m1_task, &mc);
        {
            const int down_q80 = (L->tdown == TRIPI_GGML_IQ4_NL);
            const int qblk = down_q80 ? 32 : 256;
            if (!((L->ff_exp >= qblk) && ((L->ff_exp % qblk) == 0))) {
                if (down_q80) {
                    for (int k = 0; k < TOPK; k++) {
                        tripi_quant_row_q8_0(mid_f32_buf + (size_t)k * L->ff_exp, L->ff_exp, mid_q80_buf + (size_t)k * mc.mid_q80_stride);
                    }
                } else {
                    for (int k = 0; k < TOPK; k++) {
                        tripi_quant_row_q8_k(mid_f32_buf + (size_t)k * L->ff_exp, L->ff_exp, mid_q8k_buf + (size_t)k * mc.mid_q8k_stride);
                    }
                }
            }
        }
        mc.phase = 1;
        atomic_store(&mc.next_job, 0);
        v2_parallel(v2_moe_m1_task, &mc);
        if (L->ffn_res_hs && L->ffn_res_s) {
            // Zaya1.5 post-MLP residual scaling: x = moe_out * s_hs + x * s_res + b
            for (int i = 0; i < H; i += 4) {
                float32x4_t m_acc = vdupq_n_f32(0.0f);
                for (int k = 0; k < TOPK; k++) m_acc = vaddq_f32(m_acc, vld1q_f32(M.thr_acc + (size_t)k * H + i));
                float32x4_t v = vfmaq_f32(vmulq_f32(m_acc, vld1q_f32(L->ffn_res_hs + i)),
                                          vld1q_f32(M.x_buf + i), vld1q_f32(L->ffn_res_s + i));
                if (L->ffn_res_b) v = vaddq_f32(v, vld1q_f32(L->ffn_res_b + i));
                vst1q_f32(M.x_buf + i, v);
            }
        } else {
            v2_moe_reduce_m1_acc(M.x_buf, M.thr_acc, TOPK, H);
        }
    } else {
        memset(M.moe_out, 0, (size_t)n * H * sizeof(float));
        tripi_v2_moe_run_experts_batch(l_w, M.h_buf, n, top_ids, top_wts, 0, s->NE, M.moe_out);
        if (L->ffn_res_hs && L->ffn_res_s) {
            for (int t = 0; t < n; t++) {
                float *xt = M.x_buf + (size_t)t * H;
                const float *mt = M.moe_out + (size_t)t * H;
                for (int i = 0; i < H; i += 4) {
                    float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(mt + i), vld1q_f32(L->ffn_res_hs + i)),
                                              vld1q_f32(xt + i), vld1q_f32(L->ffn_res_s + i));
                    if (L->ffn_res_b) v = vaddq_f32(v, vld1q_f32(L->ffn_res_b + i));
                    vst1q_f32(xt + i, v);
                }
            }
        } else {
            for (int i = 0; i < n * H; i += 4) {
                vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.moe_out + i)));
            }
        }
    }
    int gpu_sh_ok = 0;
    if (gpu_sh) {
        if (M.gpu_sh_wait_add(n, M.x_buf) == 0) {
            gpu_sh_ok = 1;
        } else {
            fprintf(stderr,
                    "tripi_v2: GPU shared-expert wait failed on layer %d; disabling GPU shared-expert and falling back to CPU\n",
                    l_w);
            M.gpu_sh_submit = NULL;
            M.gpu_sh_wait_add = NULL;
            M.gpu_sh_min_m = 0;
            M.gpu_sh_max_m = 0;
        }
    }
    if (!gpu_sh_ok && L->shexp_ff > 0) {
        const int sff = L->shexp_ff;
        const uint8_t *wg = (n > 1 && L->wshexp_gate_pf) ? L->wshexp_gate_pf : L->wshexp_gate;
        const int      tg = (n > 1 && L->wshexp_gate_pf) ? L->tshexp_gate_pf : L->tshexp_gate;
        const uint8_t *wu = (n > 1 && L->wshexp_up_pf)   ? L->wshexp_up_pf   : L->wshexp_up;
        const int      tu = (n > 1 && L->wshexp_up_pf)   ? L->tshexp_up_pf   : L->tshexp_up;
        const uint8_t *wd = (n > 1 && L->wshexp_down_pf) ? L->wshexp_down_pf : L->wshexp_down;
        const int      td = (n > 1 && L->wshexp_down_pf) ? L->tshexp_down_pf : L->tshexp_down;
        v2_linear_batch(wg, tg, sff, H,   n, M.h_buf,      M.dense_gate, sff);
        v2_linear_batch(wu, tu, sff, H,   n, M.h_buf,      M.dense_up,   sff);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_SHEXP_GATE, M.h_buf, H, n, M.dense_gate, sff);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_SHEXP_UP,   M.h_buf, H, n, M.dense_up,   sff);
        V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, n, sff, 0 };
        if (n == 1) v2_swiglu_task(0, 1, &sc);
        else        v2_parallel(v2_swiglu_task, &sc);
        v2_linear_batch(wd, td, H,   sff, n, M.dense_gate, M.o_buf,      H);
        v2_moe_apply_lora_slot(l_w, TRIPI_LORA_SHEXP_DOWN, M.dense_gate, sff, n, M.o_buf, H);
        for (int t = 0; t < n; t++) {
            const float *ht = M.h_buf + (size_t)t * H;
            float sg = 1.0f;
            if (L->shexp_gate_inp) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < H; i += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(ht + i),     vld1q_f32(L->shexp_gate_inp + i));
                    a1 = vfmaq_f32(a1, vld1q_f32(ht + i + 4), vld1q_f32(L->shexp_gate_inp + i + 4));
                }
                sg = 1.0f / (1.0f + expf(-vaddvq_f32(vaddq_f32(a0, a1))));
            }
            float32x4_t vsg = vdupq_n_f32(sg);
            float *xt = M.x_buf + (size_t)t * H;
            const float *ot = M.o_buf + (size_t)t * H;
            for (int i = 0; i < H; i += 4) {
                vst1q_f32(xt + i, vfmaq_f32(vld1q_f32(xt + i), vld1q_f32(ot + i), vsg));
            }
        }
    }
}

void tripi_v2_moe_apply_relay_if_needed(int l_w, int n) {
    if (!M.active || n <= 0) return;
    const TriPiMoeSpec *s = &M.spec;
    if (!s->relay_w || l_w != s->relay_after_layer) return;
    const int H = s->H;
    v2_linear_batch(s->relay_w, s->relay_type, H, H, n, M.x_buf, M.o_buf, H);
    if (s->relay_b) {
        for (int t = 0; t < n; t++) {
            float *xt = M.x_buf + (size_t)t * H;
            const float *ot = M.o_buf + (size_t)t * H;
            for (int i = 0; i < H; i += 4) {
                vst1q_f32(xt + i, vaddq_f32(vld1q_f32(ot + i), vld1q_f32(s->relay_b + i)));
            }
        }
    } else {
        memcpy(M.x_buf, M.o_buf, (size_t)n * (size_t)H * sizeof(float));
    }
}

void tripi_v2_moe_apply_inter_loop_norm(int n) {
    if (!M.active || n <= 0 || !M.spec.out_norm) return;
    const int H = M.spec.H;
    for (int t = 0; t < n; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * H, M.spec.out_norm, H, M.spec.eps, M.x_buf + (size_t)t * H);
    }
}

int tripi_v2_moe_num_loops(void) {
    if (!M.active) return 1;
    return (M.spec.num_loops > 1) ? M.spec.num_loops : 1;
}

int tripi_v2_moe_skip_loop_final_norm(void) {
    if (!M.active) return 1;
    return M.spec.skip_loop_final_norm ? 1 : 0;
}

void tripi_v2_moe_set_zaya_canvas(int canvas_start, int canvas_rows, int anchor_row) {
    if (!M.active) return;
    M.zaya_canvas_start = (canvas_rows > 0) ? canvas_start : 0;
    M.zaya_canvas_rows  = (canvas_rows > 0) ? canvas_rows  : 0;
    M.zaya_anchor_row   = (canvas_rows > 0) ? anchor_row   : 0;
}

void tripi_v2_moe_zaya_commit_cca(int n_acc) {
    if (!M.active || n_acc <= 0 || !M.zaya_spec_qk || !M.zaya_spec_vdel) return;
    const int nl_mem = v2_moe_nl_mem();
    const int n_qk = M.cca_qk_dim, v_half = M.cca_v_half;
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (M.layers[pl].is_conv != 3 || !M.conv_state[l] || !M.zaya_spec_qk[l]) continue;
        float *hist0 = M.conv_state[l];
        float *hist1 = hist0 + n_qk;
        float *v_st  = hist1 + n_qk;
        if (n_acc >= 2) {
            memcpy(hist0, M.zaya_spec_qk[l] + (size_t)(n_acc - 2) * n_qk, (size_t)n_qk * sizeof(float));
            memcpy(hist1, M.zaya_spec_qk[l] + (size_t)(n_acc - 1) * n_qk, (size_t)n_qk * sizeof(float));
        } else {
            memcpy(hist0, hist1, (size_t)n_qk * sizeof(float));
            memcpy(hist1, M.zaya_spec_qk[l], (size_t)n_qk * sizeof(float));
        }
        memcpy(v_st, M.zaya_spec_vdel[l] + (size_t)(n_acc - 1) * v_half, (size_t)v_half * sizeof(float));
    }
}

static inline void v2_zaya_apply_res_scale_in(int n) {
    const TriPiMoeSpec *s = &M.spec;
    if (!s->res_scale_in_w) return;
    const int H = s->H;
    for (int t = 0; t < n; t++) {
        float *xt = M.x_buf + (size_t)t * H;
        for (int i = 0; i < H; i += 4) {
            float32x4_t v = vld1q_f32(xt + i);
            if (s->res_scale_in_b) v = vaddq_f32(v, vld1q_f32(s->res_scale_in_b + i));
            vst1q_f32(xt + i, vmulq_f32(v, vld1q_f32(s->res_scale_in_w + i)));
        }
    }
}

static void v2_moe_forward_chunk_ex(const int32_t *ids, const float *embeds_opt, int n, int pos0) {
    const TriPiMoeSpec *s = &M.spec;
    const int H = s->H, TOPK = v2_active_topk();
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);

    if (embeds_opt) {
        memcpy(M.x_buf, embeds_opt, (size_t)n * H * sizeof(float));
        if (s->embd_rms_norm) {
            for (int t = 0; t < n; t++) {
                float *xt = M.x_buf + (size_t)t * H;
                v2_rmsnorm(xt, NULL, H, s->eps, xt);
            }
        }
    } else {
        const int inv_emb = (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_EMBD));
        for (int t = 0; t < n; t++) {
            float *xt = M.x_buf + (size_t)t * H;
            tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, xt);
            if (inv_emb) v2_hdmd_inverse_row(xt, H);
            if (s->embd_rms_norm) v2_rmsnorm(xt, NULL, H, s->eps, xt);
        }
    }
    v2_zaya_apply_res_scale_in(n);

    const size_t top_need = (TOPK > 0) ? (size_t)n * (size_t)TOPK : 0;
    int32_t *top_ids = (top_need > 0)
        ? ((M.batch_top_ids && top_need <= M.top_buf_cap) ? M.batch_top_ids : (int32_t *)malloc(top_need * sizeof(int32_t)))
        : NULL;
    float   *top_wts = (top_need > 0)
        ? ((M.batch_top_wts && top_need <= M.top_buf_cap) ? M.batch_top_wts : (float   *)malloc(top_need * sizeof(float)))
        : NULL;
    if (top_need > 0 && (!top_ids || !top_wts)) {
        M_STREAM_LAST_ERR = -12;
        goto done_fwd;
    }
    M.last_chunk_n = n;
    M.prof.calls++;
    M.prof.tokens_exec += (uint64_t)n;

    if (!M.loopres_active) {
        const int n_loops = (s->num_loops > 1) ? s->num_loops : 1;
        for (int lp = 0; lp < n_loops; lp++) {
            for (int l = 0; l < s->nl; l++) {
                v2_moe_run_single_layer(l, lp * s->nl + l, n, pos0, top_ids, top_wts);
                if (M_STREAM_LAST_ERR != 0) goto done_fwd;
                tripi_v2_moe_apply_relay_if_needed(l, n);
            }
            if (lp + 1 < n_loops && !s->skip_loop_final_norm) {
                tripi_v2_moe_apply_inter_loop_norm(n);
            }
        }
    } else {
        const TriPiLoopResSpec *ls = &M.loopres_spec;
        const int loop_start = ls->loop_start;
        const int loop_end   = ls->loop_end;
        const int R          = ls->num_loops;
        const int num_sb     = M.loopres_num_sb;

        tripi_v2_moe_capture_aux_at(0, n);

        // 1. Prelude: physical layers [0, loop_start)
        for (int l = 0; l < loop_start; l++) {
            v2_moe_run_single_layer(l, l, n, pos0, top_ids, top_wts);
            if (M_STREAM_LAST_ERR != 0) goto done_fwd;
            tripi_v2_moe_capture_aux_at(l + 1, n);
        }
        if (tripi_v2_moe_loopres_store_bank(0, n) != 0) {
            M_STREAM_LAST_ERR = -14;
            goto done_fwd;
        }

        // 2. Core pass r == 1 (unmodified weights, physical state slots)
        for (int sb = 0; sb < num_sb; sb++) {
            const int sb_base = loop_start + 4 * sb;
            for (int k = 0; k < 4; k++) {
                v2_moe_run_single_layer(sb_base + k, sb_base + k, n, pos0, top_ids, top_wts);
                if (M_STREAM_LAST_ERR != 0) goto done_fwd;
            }
            if (tripi_v2_moe_loopres_store_bank(1 + sb, n) != 0) {
                M_STREAM_LAST_ERR = -14;
                goto done_fwd;
            }
        }

        // 3. Core passes r = 2..R (LoopRes routing + A_FULL virtual state slots)
        for (int r = 2; r <= R; r++) {
            for (int sb = 0; sb < num_sb; sb++) {
                if (!ls->granularity_loop || sb == 0) {
                    if (tripi_v2_moe_loopres_route(r, sb, n) != 0) {
                        M_STREAM_LAST_ERR = -14;
                        goto done_fwd;
                    }
                }
                const int sb_base = loop_start + 4 * sb;
                for (int k = 0; k < 4; k++) {
                    const int il = sb_base + k;
                    const int il_m = v2_moe_loopres_mem_layer(il, r);
                    v2_moe_run_single_layer(il, il_m, n, pos0, top_ids, top_wts);
                    if (M_STREAM_LAST_ERR != 0) goto done_fwd;
                    if (r == R && (il + 1) < loop_end) {
                        tripi_v2_moe_capture_aux_at(il + 1, n);
                    }
                }
                if (tripi_v2_moe_loopres_store_bank(1 + (r - 1) * num_sb + sb, n) != 0) {
                    M_STREAM_LAST_ERR = -14;
                    goto done_fwd;
                }
            }
            if (r == R && ls->exit_attn) {
                if (tripi_v2_moe_loopres_route(r, num_sb, n) != 0) {
                    M_STREAM_LAST_ERR = -14;
                    goto done_fwd;
                }
            }
            if (r == R) {
                tripi_v2_moe_capture_aux_at(loop_end, n);
            }
        }

        // 4. Coda: physical layers [loop_end, nl)
        for (int l = loop_end; l < s->nl; l++) {
            v2_moe_run_single_layer(l, l, n, pos0, top_ids, top_wts);
            if (M_STREAM_LAST_ERR != 0) goto done_fwd;
            tripi_v2_moe_capture_aux_at(l + 1, n);
        }
    }

done_fwd:
    if (top_ids && top_ids != M.batch_top_ids) free(top_ids);
    if (top_wts && top_wts != M.batch_top_wts) free(top_wts);
}

static inline void v2_moe_forward_chunk(const int32_t *ids, int n, int pos0) {
    v2_moe_forward_chunk_ex(ids, NULL, n, pos0);
}

int32_t tripi_v2_moe_prefill_embeds(const int32_t *ids, const float *embeds, int n, int pos0, float *out_h_opt, int do_head) {
    if (!M.active || n <= 0) return -1;
    const TriPiMoeSpec *s = &M.spec;
    const int eff_max_pf = (M.loopres_active && M.loopres_bank_cap > 0) ? M.loopres_bank_cap : M.max_pf;
    int done = 0, last_n = 0;
    while (done < n) {
        int cur = (n - done < eff_max_pf) ? (n - done) : eff_max_pf;
        v2_moe_forward_chunk_ex(ids ? (ids + done) : NULL, embeds ? (embeds + (size_t)done * s->H) : NULL, cur, pos0 + done);
        if (M_STREAM_LAST_ERR != 0) return -1;
        done += cur;
        last_n = cur;
    }
    float *h_last = M.tmp_h_buf;
    float *h_rot  = M.tmp_h2_buf;
    v2_rmsnorm(M.x_buf + (size_t)(last_n - 1) * s->H, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (!do_head) return -1;
    const float *h_in = v2_hdmd_prep_head_row(h_last, h_rot, s->H);
    return v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_in, 0, s->vocab, NULL, NULL);
}

int32_t tripi_v2_moe_prefill(const int32_t *ids, int n, int pos0, float *out_h_opt, int do_head) {
    return tripi_v2_moe_prefill_embeds(ids, NULL, n, pos0, out_h_opt, do_head);
}

int tripi_v2_moe_prefill_all_h(const int32_t *ids, int n, int pos0, float *out_all_h) {
    if (!M.active || !ids || !out_all_h || n <= 0) return -1;
    const TriPiMoeSpec *s = &M.spec;
    const int eff_max_pf = (M.loopres_active && M.loopres_bank_cap > 0) ? M.loopres_bank_cap : M.max_pf;
    int done = 0;
    while (done < n) {
        int cur = (n - done < eff_max_pf) ? (n - done) : eff_max_pf;
        v2_moe_forward_chunk_ex(ids + done, NULL, cur, pos0 + done);
        if (M_STREAM_LAST_ERR != 0) return -1;
        for (int t = 0; t < cur; t++) {
            v2_rmsnorm(M.x_buf + (size_t)t * s->H, s->out_norm, s->H, s->eps,
                       out_all_h + (size_t)(done + t) * s->H);
        }
        done += cur;
    }
    return 0;
}

int32_t tripi_v2_moe_step(int32_t tok, int pos, float *out_h_opt, int head_r0, int head_r1, float *out_best_val) {
    const TriPiMoeSpec *s = &M.spec;
    v2_moe_forward_chunk(&tok, 1, pos);
    float *h_last = M.tmp_h_buf;
    float *h_rot  = M.tmp_h2_buf;
    v2_rmsnorm(M.x_buf, s->out_norm, s->H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)s->H * sizeof(float));
    if (head_r1 < 0) return -1;
    const float *h_in = v2_hdmd_prep_head_row(h_last, h_rot, s->H);
    return v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_in, head_r0, head_r1, out_best_val, NULL);
}

void tripi_v2_moe_body_step(int32_t tok, int pos, float *out_x_raw, float *out_h_norm) {
    const TriPiMoeSpec *s = &M.spec;
    v2_moe_forward_chunk(&tok, 1, pos);
    if (out_x_raw) memcpy(out_x_raw, M.x_buf, (size_t)s->H * sizeof(float));
    if (out_h_norm) v2_rmsnorm(M.x_buf, s->out_norm, s->H, s->eps, out_h_norm);
}

void tripi_v2_moe_head_slice(const float *h_normed, int r0, int r1, float *out_val, int32_t *out_id) {
    const TriPiMoeSpec *s = &M.spec;
    float *h_rot = M.tmp_h2_buf;
    const float *h_in = v2_hdmd_prep_head_row(h_normed, h_rot, s->H);
    *out_id = v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_in, r0, r1, out_val, NULL);
}

void tripi_v2_moe_head_batch_slice(const float *h_all, int M_tok, int r0, int r1, float *out_vals, int32_t *out_ids) {
    if (!M.active || !h_all || !out_ids || M_tok <= 0) return;
    const TriPiMoeSpec *s = &M.spec;
    int done = 0;
    while (done < M_tok) {
        int cur = (M_tok - done > M.max_pf) ? M.max_pf : (M_tok - done);
        const float *h_in = h_all + (size_t)done * (size_t)s->H;
        if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
            v2_hdmd_transform_batch(h_in, M.hdmd_buf, cur, s->H, 0, 0, 0);
            h_in = M.hdmd_buf;
        }
        v2_run_head_batch_argmax_slice(s->output_w, s->output_type, s->vocab, s->H, h_in, cur, r0, r1,
                                       out_vals ? (out_vals + done) : NULL, out_ids + done);
        done += cur;
    }
}

void tripi_v2_moe_prep_head_rows(const float *h_normed, int M_tok, float *out_h_rot) {
    if (!M.active || !h_normed || !out_h_rot || M_tok <= 0) return;
    const int H = M.spec.H;
    if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
        v2_hdmd_transform_batch(h_normed, out_h_rot, M_tok, H, 0, 0, 0);
    } else if (out_h_rot != h_normed) {
        memcpy(out_h_rot, h_normed, (size_t)M_tok * (size_t)H * sizeof(float));
    }
}

void tripi_v2_moe_head_batch_topk(
    const float *h_all, int M_tok, int K, int mask_id,
    int32_t *out_ids, float *out_logp, float *out_lse_opt
) {
    if (!M.active || !h_all || !out_ids || !out_logp || M_tok <= 0 || K <= 0) return;
    const TriPiMoeSpec *s = &M.spec;
    const float *h_in = h_all;
    if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
        v2_hdmd_transform_batch(h_all, M.hdmd_buf, M_tok, s->H, 0, 0, 0);
        h_in = M.hdmd_buf;
    }
    v2_run_head_batch_topk(s->output_w, s->output_type, s->vocab, s->H, h_in, M_tok, K, mask_id, out_ids, out_logp, out_lse_opt);
}

void tripi_v2_moe_logits(const float *h_normed, float *out_logits) {
    const TriPiMoeSpec *s = &M.spec;
    float *h_rot = M.tmp_h2_buf;
    const float *h_in = v2_hdmd_prep_head_row(h_normed, h_rot, s->H);
    v2_run_head_slice(s->output_w, s->output_type, s->vocab, s->H, h_in, 0, s->vocab, NULL, out_logits);
    if (s->logit_scale > 0.0f && s->logit_scale != 1.0f) {
        const float ls = s->logit_scale;
        for (int i = 0; i < s->vocab; i++) out_logits[i] *= ls;
    }
    if (s->final_logit_softcapping > 0.0f) {
        const float cap = s->final_logit_softcapping;
        const float inv_cap = 1.0f / cap;
        for (int i = 0; i < s->vocab; i++) out_logits[i] = cap * tanhf(out_logits[i] * inv_cap);
    }
}

// ============================================================================
// Zero-Copy Zhouyi V3 NPU <-> Cortex-A720 Co-Execution Bridge (True 3-Way!)
// Parallelized PoC cache maintenance + NEON transforms across all A720 cores!
// ============================================================================
typedef struct {
    uintptr_t base;
    size_t    n_lines;
    int       op; // 0 = civac (inval), 1 = cvac (clean)
} V2CacheCtx;

static void v2_cache_task(int tid, int nt, void *p) {
    V2CacheCtx *c = (V2CacheCtx *)p;
    size_t l0 = (c->n_lines * (size_t)tid) / (size_t)nt;
    size_t l1 = (c->n_lines * (size_t)(tid + 1)) / (size_t)nt;
    uintptr_t a = c->base + l0 * 64;
    uintptr_t end = c->base + l1 * 64;
    if (c->op == 0) {
        for (; a < end; a += 64) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    } else {
        for (; a < end; a += 64) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

void tripi_v2_npu_inval(void *ptr, size_t nbytes) {
    uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)63;
    uintptr_t end = ((uintptr_t)ptr + nbytes + 63) & ~(uintptr_t)63;
    size_t n_lines = (end - a) / 64;
    if (n_lines >= 512 && P.nt > 1) {
        V2CacheCtx c = { a, n_lines, 0 };
        v2_parallel(v2_cache_task, &c);
    } else {
        for (; a < end; a += 64) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
}

void tripi_v2_npu_clean(void *ptr, size_t nbytes) {
    uintptr_t a = (uintptr_t)ptr & ~(uintptr_t)63;
    uintptr_t end = ((uintptr_t)ptr + nbytes + 63) & ~(uintptr_t)63;
    size_t n_lines = (end - a) / 64;
    if (n_lines >= 512 && P.nt > 1) {
        V2CacheCtx c = { a, n_lines, 1 };
        v2_parallel(v2_cache_task, &c);
    } else {
        for (; a < end; a += 64) __asm__ volatile("dc cvac, %0" :: "r"(a) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
}

typedef struct {
    float       *npu_va;
    const float *cpu_src;
    int          n_elems;
} V2NpuAddCtx;

static void v2_npu_add_task(int tid, int nt, void *p) {
    V2NpuAddCtx *c = (V2NpuAddCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    uintptr_t a = (uintptr_t)(c->npu_va + i0) & ~(uintptr_t)63;
    uintptr_t end = ((uintptr_t)(c->npu_va + i1) + 63) & ~(uintptr_t)63;
    for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
    int i = i0;
    for (; i + 4 <= i1; i += 4) {
        vst1q_f32(c->npu_va + i, vaddq_f32(vld1q_f32(c->npu_va + i), vld1q_f32(c->cpu_src + i)));
    }
    for (; i < i1; i++) c->npu_va[i] += c->cpu_src[i];
    for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

void tripi_v2_npu_add_f32(float *npu_va, const float *cpu_src, int n_elems) {
    V2NpuAddCtx c = { npu_va, cpu_src, n_elems };
    if (n_elems >= 4096 && P.nt > 1) v2_parallel(v2_npu_add_task, &c);
    else v2_npu_add_task(0, 1, &c);
}

typedef struct {
    const float *x1_va;
    const float *ffn_norm;
    float       *out_h_norm;
    int          n, H;
    float        eps;
} V2RmsNpuCtx;

static void v2_rms_npu_task(int tid, int nt, void *p) {
    V2RmsNpuCtx *c = (V2RmsNpuCtx *)p;
    const int H = c->H;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    if (t0 >= t1) return;
    uintptr_t a = (uintptr_t)(c->x1_va + (size_t)t0 * H) & ~(uintptr_t)63;
    uintptr_t end = ((uintptr_t)(c->x1_va + (size_t)t1 * H) + 63) & ~(uintptr_t)63;
    for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
    for (int t = t0; t < t1; t++) {
        v2_rmsnorm(c->x1_va + (size_t)t * H, c->ffn_norm, H, c->eps, c->out_h_norm + (size_t)t * H);
    }
}

void tripi_v2_moe_import_npu_kv_f32(int layer, int pos0, int n, const float *k_va, const float *v_va) {
    if (!M.active || M.loopres_active || layer < 0 || layer >= M.spec.nl || n <= 0) return;
    v2_moe_kv_page_invalidate_layer(layer);
    const int NKV = M.spec.NKV, HD = M.spec.HD;
    const size_t kv_dim = (size_t)NKV * HD;
    const size_t elems = (size_t)n * kv_dim;
    const float *ks = k_va + (size_t)pos0 * kv_dim;
    const float *vs = v_va + (size_t)pos0 * kv_dim;
    tripi_v2_npu_inval((void *)ks, elems * sizeof(float));
    tripi_v2_npu_inval((void *)vs, elems * sizeof(float));
    const int rcap = v2_moe_layer_rcap(&M.layers[layer]);
    const int rsinks = v2_moe_layer_rsinks(&M.layers[layer]);
    for (int t = 0; t < n; t++) {
        const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
        v2_kv_store_row(M.k_cache[layer], M.v_cache[layer], pk, ks + (size_t)t * kv_dim, vs + (size_t)t * kv_dim, NKV, HD, M.kv_type);
    }
}

int tripi_v2_moe_hybrid_prep(
    int layer, int n, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    const float *x1_va, const float *rlog_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts, float *out_h_norm
) {
    if (!M.active || M.loopres_active || layer < 0 || layer >= M.spec.nl) return -1;
    const TriPiMoeSpec *s = &M.spec;
    const TriPiMoeLayer *L = &M.layers[layer];
    const int H = s->H, NE = s->NE, TOPK = s->TOPK;

    tripi_v2_npu_inval((void *)rlog_va, (size_t)n * NE * sizeof(float));

    // 1. Softmax + stable top-K + renormalize on NPU router logits [n, NE]
    float probs[512];
    int32_t counts[512] = {0};
    for (int t = 0; t < n; t++) {
        const float *lg = rlog_va + (size_t)t * NE;
        float mx = -1e30f;
        for (int e = 0; e < NE; e++) if (lg[e] > mx) mx = lg[e];
        float sm = 0.0f;
        for (int e = 0; e < NE; e++) { probs[e] = expf(lg[e] - mx); sm += probs[e]; }
        float inv = 1.0f / sm;
        for (int e = 0; e < NE; e++) probs[e] *= inv;

        int32_t *ti = out_top_ids + (size_t)t * TOPK;
        float   *tw = out_top_wts + (size_t)t * TOPK;
        for (int k = 0; k < TOPK; k++) { ti[k] = -1; tw[k] = -1e30f; }
        for (int e = 0; e < NE; e++) {
            float v = probs[e];
            if (v > tw[TOPK - 1]) {
                int p = TOPK - 1;
                while (p > 0 && v > tw[p - 1]) { tw[p] = tw[p - 1]; ti[p] = ti[p - 1]; p--; }
                tw[p] = v; ti[p] = e;
            }
        }
        float ws = 0.0f;
        for (int k = 0; k < TOPK; k++) ws += tw[k];
        float winv = 1.0f / ws;
        for (int k = 0; k < TOPK; k++) {
            tw[k] *= winv;
            if (ti[k] < split_e) counts[ti[k]]++;
        }
    }

    // 2. Two-pass capacity check before mutating any NPU slot descriptors!
    if (split_e < 0 || split_e > NE || NE > 512 || ER <= 0 || SMAX < 0) return -1;
    int req_slots = 0;
    for (int e = 0; e < split_e; e++) {
        if (counts[e] > 0) req_slots += (counts[e] + ER - 1) / ER;
    }
    int s_run = ((req_slots + 15) / 16) * 16;
    if (s_run < 16) s_run = 16;
    if (req_slots > SMAX || s_run > SMAX || zero_row < 0) {
        if (out_h_norm && x1_va) {
            V2RmsNpuCtx rc = { x1_va, L->ffn_norm, out_h_norm, n, H, s->eps };
            if (n >= 16 && P.nt > 1) v2_parallel(v2_rms_npu_task, &rc);
            else v2_rms_npu_task(0, 1, &rc);
        }
        return -(req_slots > s_run ? req_slots : s_run);
    }

    // Pack ONLY experts e < split_e into NPU slot tables; point e >= split_e to zero_row!
    int32_t off[513];
    off[0] = 0;
    for (int e = 0; e < split_e; e++) off[e + 1] = off[e] + counts[e];
    const int tot_npu = off[split_e];
    int32_t cur[512];
    memcpy(cur, off, (size_t)split_e * sizeof(int32_t));
    int32_t *etok = (int32_t *)malloc((size_t)(tot_npu > 0 ? tot_npu : 1) * sizeof(int32_t));
    int32_t *ek   = (int32_t *)malloc((size_t)(tot_npu > 0 ? tot_npu : 1) * sizeof(int32_t));
    float   *ewt  = (float   *)malloc((size_t)(tot_npu > 0 ? tot_npu : 1) * sizeof(float));

    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = out_top_ids[t * TOPK + k];
            if (e < split_e) {
                int p = cur[e]++;
                etok[p] = t;
                ek[p]   = k;
                ewt[p]  = out_top_wts[t * TOPK + k];
            } else {
                npu_ent_va[t * TOPK + k] = zero_row;
            }
        }
    }

    int slot = 0;
    for (int e = 0; e < split_e; e++) {
        int a = off[e], b = off[e + 1];
        for (int i0 = a; i0 < b; i0 += ER) {
            int cnt = (b - i0 < ER) ? (b - i0) : ER;
            int32_t *st = npu_tok_va  + (size_t)slot * ER;
            float   *sw = npu_wrow_va + (size_t)slot * ER;
            for (int j = 0; j < cnt; j++) {
                int t = etok[i0 + j], k = ek[i0 + j];
                st[j] = t;
                sw[j] = ewt[i0 + j];
                npu_ent_va[t * TOPK + k] = slot * ER + j;
            }
            for (int j = cnt; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
            npu_sg_va[slot] = e * Sg;
            npu_sd_va[slot] = e * Sd;
            slot++;
        }
    }
    for (int s2 = slot; s2 < SMAX; s2++) {
        int32_t *st = npu_tok_va  + (size_t)s2 * ER;
        float   *sw = npu_wrow_va + (size_t)s2 * ER;
        for (int j = 0; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
        npu_sg_va[s2] = 0;
        npu_sd_va[s2] = 0;
    }

    tripi_v2_npu_clean(npu_tok_va,  (size_t)SMAX * ER * sizeof(int32_t));
    tripi_v2_npu_clean(npu_wrow_va, (size_t)SMAX * ER * sizeof(float));
    tripi_v2_npu_clean(npu_sg_va,   (size_t)SMAX * sizeof(int32_t));
    tripi_v2_npu_clean(npu_sd_va,   (size_t)SMAX * sizeof(int32_t));
    tripi_v2_npu_clean(npu_ent_va,  (size_t)n * TOPK * sizeof(int32_t));

    // 3. Parallel 7-core inval(x1_va) + RMSNorm -> out_h_norm (only if out_h_norm != NULL)
    if (out_h_norm && split_e < NE) {
        V2RmsNpuCtx rc = { x1_va, L->ffn_norm, out_h_norm, n, H, s->eps };
        if (n >= 16 && P.nt > 1) v2_parallel(v2_rms_npu_task, &rc);
        else v2_rms_npu_task(0, 1, &rc);
    }

    free(etok); free(ek); free(ewt);
    return s_run;
}

// ============================================================================
// CPU-Attention + Concurrent NPU/CPU Expert-Split Pipeline (Qwen3-30B-A3B!)
//   1. 7x/8x A720 runs Q4_g32 USMMLA Attention + FP16 KV + Router (~1.7s/48L!)
//   2. Parallel copy+clean M.x_buf -> npu_x1_va & pack NPU slots [0..split_e)
//   3. NPU runs [0..split_e) CONCURRENTLY with 7x A720 running [split_e..NE)
//   4. Parallel inval(npu_xb_va) + M.x_buf = npu_xb_va + M.moe_out (NO clean!)
// ============================================================================
void tripi_v2_moe_embed_batch(const int32_t *ids, int n) {
    const TriPiMoeSpec *s = &M.spec;
    const int H = s->H;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    const int inv_emb = (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_EMBD));
    M.last_chunk_n = n;
    for (int t = 0; t < n; t++) {
        float *xt = M.x_buf + (size_t)t * H;
        tripi_dequant_row(s->tok_embd + (size_t)ids[t] * emb_rb, s->tok_embd_type, H, xt);
        if (inv_emb) v2_hdmd_inverse_row(xt, H);
        if (s->embd_rms_norm) v2_rmsnorm(xt, NULL, H, s->eps, xt);
    }
    v2_zaya_apply_res_scale_in(n);
}

void tripi_v2_moe_embed_override(const float *embeds, int n) {
    M.last_chunk_n = n;
    memcpy(M.x_buf, embeds, (size_t)n * M.spec.H * sizeof(float));
    if (M.spec.embd_rms_norm) {
        for (int t = 0; t < n; t++) {
            float *xt = M.x_buf + (size_t)t * M.spec.H;
            v2_rmsnorm(xt, NULL, M.spec.H, M.spec.eps, xt);
        }
    }
    v2_zaya_apply_res_scale_in(n);
}

static int g_spec_alloc_fail_countdown = -1;

void tripi_v2_moe_set_spec_alloc_fail_for_test(int fail_after) {
    g_spec_alloc_fail_countdown = fail_after;
}

static void *v2_spec_alloc_checked(size_t bytes) {
    if (g_spec_alloc_fail_countdown == 0) {
        g_spec_alloc_fail_countdown = -1;
        return NULL;
    }
    if (g_spec_alloc_fail_countdown > 0) g_spec_alloc_fail_countdown--;
    return v2_aligned_alloc(bytes);
}

/* Returns: 0 = no recurrent layers, 1 = spec capture buffers ready, -1 = invalid M_tok or OOM (zero mutation!). */
static int v2_ensure_spec_capture(int M_tok) {
    const TriPiMoeSpec *s = &M.spec;
    if (M_tok <= 0 || M_tok > V2_SPEC_MAX_M) return -1;
    int has_rec = 0;
    for (int l = 0; l < s->nl; l++) if (M.layers[l].is_conv >= 1) { has_rec = 1; break; }
    if (!has_rec) return 0;
    int want = (M_tok <= 16) ? 16 : ((M_tok <= 32) ? 32 : V2_SPEC_MAX_M);
    if (M.spec_cap >= want && M.spec_conv_in) return 1;

    const int nl = v2_moe_nl_mem();
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    float **n_ci    = (float **)calloc((size_t)nl, sizeof(float *));
    float **n_qkv   = (float **)calloc((size_t)nl, sizeof(float *));
    float **n_alpha = (float **)calloc((size_t)nl, sizeof(float *));
    float **n_beta  = (float **)calloc((size_t)nl, sizeof(float *));
    if (!n_ci || !n_qkv || !n_alpha || !n_beta) goto oom;

    for (int l = 0; l < nl; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (M.layers[pl].is_conv == 1) {
            n_ci[l] = (float *)v2_spec_alloc_checked((size_t)want * 3u * (size_t)s->H * sizeof(float));
            if (!n_ci[l]) goto oom;
        } else if (M.layers[pl].is_conv == 2) {
            n_ci[l]    = (float *)v2_spec_alloc_checked((size_t)want * (size_t)gdn_c * sizeof(float));
            n_qkv[l]   = (float *)v2_spec_alloc_checked((size_t)want * (size_t)gdn_c * sizeof(float));
            n_alpha[l] = (float *)v2_spec_alloc_checked((size_t)want * (size_t)s->gdn_nv * sizeof(float));
            n_beta[l]  = (float *)v2_spec_alloc_checked((size_t)want * (size_t)s->gdn_nv * sizeof(float));
            if (!n_ci[l] || !n_qkv[l] || !n_alpha[l] || !n_beta[l]) goto oom;
        }
    }

    /* All new buffers allocated cleanly; now swap and free previous arrays atomically. */
    if (M.spec_conv_in) {
        for (int l = 0; l < nl; l++) {
            free(M.spec_conv_in[l]);
            if (M.spec_gdn_qkv)   free(M.spec_gdn_qkv[l]);
            if (M.spec_gdn_alpha) free(M.spec_gdn_alpha[l]);
            if (M.spec_gdn_beta)  free(M.spec_gdn_beta[l]);
        }
        free(M.spec_conv_in);
        free(M.spec_gdn_qkv);
        free(M.spec_gdn_alpha);
        free(M.spec_gdn_beta);
    }
    M.spec_conv_in   = n_ci;
    M.spec_gdn_qkv   = n_qkv;
    M.spec_gdn_alpha = n_alpha;
    M.spec_gdn_beta  = n_beta;
    M.spec_cap       = want;
    return 1;

oom:
    for (int l = 0; l < nl; l++) {
        if (n_ci)    free(n_ci[l]);
        if (n_qkv)   free(n_qkv[l]);
        if (n_alpha) free(n_alpha[l]);
        if (n_beta)  free(n_beta[l]);
    }
    free(n_ci);
    free(n_qkv);
    free(n_alpha);
    free(n_beta);
    return -1;
}

int tripi_v2_moe_set_spec_capture(int enable, int M_tok) {
    if (!enable) {
        M.spec_capture = 0;
        M.in_verify = 0;
        M.next_verify_keep_rows = 0;
        M.spec_keep_rows = 0;
        M.spec_exact_replay = 0;
        return 0;
    }
    if (enable == 2) {
        // Non-mutating draft-only pass: protect gdn_state without copying spec capture buffers.
        M.in_verify = 1;
        M.spec_capture = 0;
        return 0;
    }
    int rc = v2_ensure_spec_capture(M_tok);
    if (rc < 0) {
        M_STREAM_LAST_ERR = -12;
        return -1;
    }
    M.in_verify = 1;
    M.spec_capture = (rc > 0) ? 1 : 0;
    return 0;
}

static int v2_npu_nc_maint_enabled(void) {
    static _Atomic int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("TRIPI_NPU_NC_MAINT");
        v = (e && atoi(e) != 0) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

typedef struct {
    float       *dst;
    const float *src;
    int          n_elems;
    int          do_clean;
} V2DenseCopyCtx;

static void v2_dense_copy_task(int tid, int nt, void *p) {
    V2DenseCopyCtx *c = (V2DenseCopyCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    memcpy(c->dst + i0, c->src + i0, (size_t)(i1 - i0) * sizeof(float));
    if (c->do_clean) {
        uintptr_t a = (uintptr_t)(c->dst + i0) & ~(uintptr_t)63;
        uintptr_t end = ((uintptr_t)(c->dst + i1) + 63) & ~(uintptr_t)63;
        for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

void tripi_v2_moe_dense_attn_prep(int layer, int n, int pos0, float *npu_hin_va, float *gpu_hin_opt) {
    const int H = M.spec.H;
    const int l_w = v2_moe_phys_layer(layer);
    v2_moe_run_layer_attn(layer, n, pos0);
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);
    const float *x_in = M.h_buf;
    if (lmask & (TRIPI_HDMD_GATE | TRIPI_HDMD_UP)) {
        v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, n, H, 0, 0, 0);
        x_in = M.hdmd_buf;
    }
    const int tot = n * H;
    if (npu_hin_va) {
        V2DenseCopyCtx cc = { npu_hin_va, x_in, tot, v2_npu_nc_maint_enabled() };
        if (tot >= 8192 && P.nt > 1) v2_parallel(v2_dense_copy_task, &cc);
        else v2_dense_copy_task(0, 1, &cc);
    }
    if (gpu_hin_opt) {
        memcpy(gpu_hin_opt, x_in, (size_t)tot * sizeof(float));
    }
}

typedef struct {
    float       *dst;
    const float *src;
    int          n_rows, cols, dst_stride;
    int          do_inval;
} V2BurstReadCtx;

static void v2_burst_read_task(int tid, int nt, void *p) {
    V2BurstReadCtx *c = (V2BurstReadCtx *)p;
    const int tot = c->n_rows * c->cols;
    if (c->dst_stride == c->cols) {
        int i0 = (((tot / 16) * tid) / nt) * 16;
        int i1 = (tid == nt - 1) ? tot : ((((tot / 16) * (tid + 1)) / nt) * 16);
        if (i0 >= i1) return;
        if (c->do_inval) {
            uintptr_t a = (uintptr_t)(c->src + i0) & ~(uintptr_t)63;
            uintptr_t end = ((uintptr_t)(c->src + i1) + 63) & ~(uintptr_t)63;
            for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
        }
        __asm__ volatile("dsb sy" ::: "memory");
        int i = i0;
        for (; i + 16 <= i1; i += 16) vst1q_f32_x4(c->dst + i, vld1q_f32_x4(c->src + i));
        for (; i < i1; i++) c->dst[i] = c->src[i];
    } else {
        // Strided 2D splice: [n_rows, cols] -> dst[t, 0..cols) with row stride dst_stride
        int c0 = (((c->cols / 16) * tid) / nt) * 16;
        int c1 = (tid == nt - 1) ? c->cols : ((((c->cols / 16) * (tid + 1)) / nt) * 16);
        if (c0 >= c1) return;
        __asm__ volatile("dsb sy" ::: "memory");
        for (int t = 0; t < c->n_rows; t++) {
            const float *sr = c->src + (size_t)t * c->cols;
            float *dr = c->dst + (size_t)t * c->dst_stride;
            if (c->do_inval) {
                uintptr_t a = (uintptr_t)(sr + c0) & ~(uintptr_t)63;
                uintptr_t end = ((uintptr_t)(sr + c1) + 63) & ~(uintptr_t)63;
                for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
                __asm__ volatile("dsb sy" ::: "memory");
            }
            int j = c0;
            for (; j + 16 <= c1; j += 16) vst1q_f32_x4(dr + j, vld1q_f32_x4(sr + j));
            for (; j < c1; j++) dr[j] = sr[j];
        }
    }
}

typedef struct {
    float       *x_buf;
    const float *o_buf;     // optional residual source (when has_res != 0)
    const float *npu_wo;    // optional NPU wo prefix [n, wo_npu] (when wo_npu > 0)
    int          wo_npu;
    int          has_res;
    const float *norm_w;
    float       *h_buf;
    float       *hdmd_buf;  // optional Hadamard dst (when do_hdmd != 0)
    const float *signs;
    int          hdmd_bs;
    int          do_hdmd;
    int          npu_uses_hdmd;
    float       *npu_hin;   // optional NPU input dst [n, H]
    int          n;
    int          H;
    float        eps;
    int          do_maint;
} V2DenseNormHdmdCopyCtx;

static void v2_dense_norm_hdmd_copy_task(int tid, int nt, void *p) {
    const V2DenseNormHdmdCopyCtx *c = (const V2DenseNormHdmdCopyCtx *)p;
    const int H = c->H;
    for (int t = tid; t < c->n; t += nt) {
        float *xt = c->x_buf + (size_t)t * H;
        if (c->has_res) {
            const float *ot = c->o_buf + (size_t)t * H;
            int i = 0;
            if (c->wo_npu > 0 && c->npu_wo) {
                const float *nw = c->npu_wo + (size_t)t * c->wo_npu;
                if (c->do_maint) {
                    uintptr_t a = (uintptr_t)nw & ~(uintptr_t)63;
                    uintptr_t end = ((uintptr_t)(nw + c->wo_npu) + 63) & ~(uintptr_t)63;
                    for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
                    __asm__ volatile("dsb sy" ::: "memory");
                }
                for (; i + 16 <= c->wo_npu; i += 16) {
                    float32x4x4_t x4 = vld1q_f32_x4(xt + i);
                    float32x4x4_t w4 = vld1q_f32_x4(nw + i);
                    x4.val[0] = vaddq_f32(x4.val[0], w4.val[0]);
                    x4.val[1] = vaddq_f32(x4.val[1], w4.val[1]);
                    x4.val[2] = vaddq_f32(x4.val[2], w4.val[2]);
                    x4.val[3] = vaddq_f32(x4.val[3], w4.val[3]);
                    vst1q_f32_x4(xt + i, x4);
                }
                for (; i < c->wo_npu; i++) xt[i] += nw[i];
            }
            for (; i + 16 <= H; i += 16) {
                float32x4x4_t x4 = vld1q_f32_x4(xt + i);
                float32x4x4_t o4 = vld1q_f32_x4(ot + i);
                x4.val[0] = vaddq_f32(x4.val[0], o4.val[0]);
                x4.val[1] = vaddq_f32(x4.val[1], o4.val[1]);
                x4.val[2] = vaddq_f32(x4.val[2], o4.val[2]);
                x4.val[3] = vaddq_f32(x4.val[3], o4.val[3]);
                vst1q_f32_x4(xt + i, x4);
            }
            for (; i < H; i++) xt[i] += ot[i];
        }
        float *ht = c->h_buf + (size_t)t * H;
        v2_rmsnorm(xt, c->norm_w, H, c->eps, ht);
        const float *x_npu = ht;
        if (c->do_hdmd) {
            float *dt = c->hdmd_buf + (size_t)t * H;
            if (c->signs) {
                int i = 0;
                for (; i + 4 <= H; i += 4) vst1q_f32(dt + i, vmulq_f32(vld1q_f32(ht + i), vld1q_f32(c->signs + i)));
                for (; i < H; i++) dt[i] = ht[i] * c->signs[i];
            } else {
                memcpy(dt, ht, (size_t)H * sizeof(float));
            }
            tripi_fwht_f32_inplace(dt, H, c->hdmd_bs);
            if (c->npu_uses_hdmd) x_npu = dt;
        }
        if (c->npu_hin) {
            float *nh = c->npu_hin + (size_t)t * H;
            memcpy(nh, x_npu, (size_t)H * sizeof(float));
            if (c->do_maint) {
                uintptr_t a = (uintptr_t)nh & ~(uintptr_t)63;
                uintptr_t end = ((uintptr_t)(nh + H) + 63) & ~(uintptr_t)63;
                for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
            }
        }
    }
    if (c->npu_hin) __asm__ volatile("dsb sy" ::: "memory");
}

void tripi_v2_moe_dense_attn_start(int layer, int n, int pos0, float *npu_hin_va) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(layer);
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int H = s->H;
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);
    if (!M.loopres_active && M.n_aux > 0 && M.aux_buf) {
        for (int ai = 0; ai < M.n_aux; ai++) {
            if (M.aux_layers[ai] == layer) {
                for (int t = 0; t < n; t++) {
                    memcpy(M.aux_buf + ((size_t)t * M.n_aux + ai) * H, M.x_buf + (size_t)t * H, (size_t)H * sizeof(float));
                }
            }
        }
    }
    int do_hdmd = 0, npu_hdmd = 0;
    if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        if (pos0 == 0) {
            memset(M.conv_state[layer], 0, (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
            memset(M.gdn_state[layer],  0, (size_t)NV * DK * DV * sizeof(float));
        }
        do_hdmd  = (lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK)) ? 1 : 0;
        npu_hdmd = (lmask & TRIPI_HDMD_WK) ? 1 : 0;
    } else {
        do_hdmd  = (lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK | TRIPI_HDMD_WV)) ? 1 : 0;
        npu_hdmd = (lmask & TRIPI_HDMD_WQ) ? 1 : 0;
    }
    V2DenseNormHdmdCopyCtx nc = {
        M.x_buf, NULL, NULL, 0, 0, L->attn_norm, M.h_buf, M.hdmd_buf,
        do_hdmd ? v2_hdmd_find_signs(H) : NULL, M.hdmd_block_size, do_hdmd, npu_hdmd,
        npu_hin_va, n, H, s->eps, v2_npu_nc_maint_enabled()
    };
    if (n >= 4 && P.nt > 1) v2_parallel(v2_dense_norm_hdmd_copy_task, &nc);
    else                    v2_dense_norm_hdmd_copy_task(0, 1, &nc);
}

typedef struct {
    float       *dst_a;
    int          dst_a_stride;
    int          cols_a;
    float       *dst_b;
    int          dst_b_stride;
    int          cols_b;
    const float *src;
    int          src_stride;
    int          n_rows;
    int          do_inval;
} V2BurstSplitCtx;

static void v2_burst_split_task(int tid, int nt, void *p) {
    const V2BurstSplitCtx *c = (const V2BurstSplitCtx *)p;
    const int tot_cols = c->cols_a + c->cols_b;
    for (int t = tid; t < c->n_rows; t += nt) {
        const float *sr = c->src + (size_t)t * c->src_stride;
        if (c->do_inval) {
            uintptr_t a = (uintptr_t)sr & ~(uintptr_t)63;
            uintptr_t end = ((uintptr_t)(sr + tot_cols) + 63) & ~(uintptr_t)63;
            for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
            __asm__ volatile("dsb sy" ::: "memory");
        }
        float *da = c->dst_a + (size_t)t * c->dst_a_stride;
        int j = 0;
        for (; j + 16 <= c->cols_a; j += 16) vst1q_f32_x4(da + j, vld1q_f32_x4(sr + j));
        for (; j < c->cols_a; j++) da[j] = sr[j];
        if (c->dst_b && c->cols_b > 0) {
            const float *srb = sr + c->cols_a;
            float *db = c->dst_b + (size_t)t * c->dst_b_stride;
            int k = 0;
            for (; k + 16 <= c->cols_b; k += 16) vst1q_f32_x4(db + k, vld1q_f32_x4(srb + k));
            for (; k < c->cols_b; k++) db[k] = srb[k];
        }
    }
}

void tripi_v2_moe_dense_attn_cpu(int layer, int n, int pos0, int attn_npu) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(layer);
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);
    if (L->is_conv == 2) {
        // GDN: NPU runs attn_gate[6144] (+ optional tail of attn_qkv when attn_npu > 6144) concurrently!
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        const int extra_qkv = (attn_npu > gdn_z) ? (attn_npu - gdn_z) : 0;
        const int cpu_qkv = gdn_c - extra_qkv;
        const uint8_t *wqkv = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const float *h_qkv = (lmask & TRIPI_HDMD_WQ) ? M.hdmd_buf : M.h_buf;
        v2_linear_batch(wqkv, tqkv, cpu_qkv, H, n, h_qkv, M.gdn_qkv, gdn_c);
        v2_linear_batch(L->ssm_alpha_w, L->t_alpha, NV, H, n, M.h_buf, M.gdn_alpha, NV);
        v2_linear_batch(L->ssm_beta_w,  L->t_beta,  NV, H, n, M.h_buf, M.gdn_beta,  NV);
        if (extra_qkv > 0) return; // conv1d + L2-norm + recurrence run right after NPU splices tail qkv!
        if (M.spec_capture && n <= M.spec_cap && M.spec_conv_in && M.spec_conv_in[layer]) {
            memcpy(M.spec_conv_in[layer], M.gdn_qkv, (size_t)n * gdn_c * sizeof(float));
        }
        v2_gdn_run_conv_silu(L, layer, n, gdn_c);
        const int do_gdn_ov = v2_gdn_overlap_enabled();
        const int share_kq = (do_gdn_ov && NK <= H);
        for (int t = 0; t < n; t++) {
            float *qt = M.gdn_qkv + (size_t)t * gdn_c;
            float *kt = qt + (size_t)NK * DK;
            for (int hk = 0; hk < NK; hk++) {
                float *qh = qt + (size_t)hk * DK;
                float *kh = kt + (size_t)hk * DK;
                float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
                for (int i = 0; i < DK; i += 4) {
                    float32x4_t vq = vld1q_f32(qh + i), vk = vld1q_f32(kh + i);
                    sq = vfmaq_f32(sq, vq, vq); sk = vfmaq_f32(sk, vk, vk);
                }
                float32x4_t iq = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sq) + s->eps));
                float32x4_t ik = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sk) + s->eps));
                for (int i = 0; i < DK; i += 4) {
                    vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), iq));
                    vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), ik));
                }
                if (share_kq) M.o_buf[(size_t)t * NK + hk] = v2_gdn_kq(kh, qh, DK);
            }
        }
        if (M.spec_capture && n <= M.spec_cap && M.spec_gdn_qkv && M.spec_gdn_qkv[layer]) {
            memcpy(M.spec_gdn_qkv[layer],   M.gdn_qkv,   (size_t)n * gdn_c * sizeof(float));
            memcpy(M.spec_gdn_alpha[layer], M.gdn_alpha, (size_t)n * NV    * sizeof(float));
            memcpy(M.spec_gdn_beta[layer],  M.gdn_beta,  (size_t)n * NV    * sizeof(float));
        }
        if (do_gdn_ov) {
            v2_gdn_run_recurrence_impl(L, layer, n, NK, NV, DK, DV, gdn_c, 1, share_kq ? M.o_buf : NULL);
        }
    } else {
        // Full Gated Attn: NPU runs attn_q[0..attn_npu) concurrently; CPU runs attn_q[attn_npu..2*q_dim) + K + V + KV cache!
        const int tot_q = (s->attn_q_gated == 1) ? (2 * q_dim) : q_dim;
        const int rem_q = tot_q - attn_npu;
        const uint8_t *wq = (n > 1 && L->wq_pf && (attn_npu & 3) == 0) ? L->wq_pf : L->wq;
        const int      tq = (n > 1 && L->wq_pf && (attn_npu & 3) == 0) ? L->tq_pf : L->tq;
        const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        int attn_fused_done = 0;
        if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            if (rem_q == 0 && tg_a == tk && tk == tv && !(lmask & (TRIPI_HDMD_WK | TRIPI_HDMD_WV))) {
                const uint8_t *ws[3] = { wg_a, wk, wv };
                float         *ys[3] = { M.gdn_z, M.k_buf, M.v_buf };
                const int      ns[3] = { q_dim, kv_dim, kv_dim };
                const int      ss[3] = { q_dim, kv_dim, kv_dim };
                v2_linear_multi_batch(3, ws, ys, ns, ss, tg_a, H, n, M.h_buf);
                attn_fused_done = 1;
            } else if (rem_q > 0 && tq == tg_a && tg_a == tk && tk == tv &&
                       !(lmask & (TRIPI_HDMD_WQ | TRIPI_HDMD_WK | TRIPI_HDMD_WV))) {
                float *dst_q = M.q_buf + attn_npu;
                const size_t q_off_b = v2_fmt_is_packed4(tq)
                    ? ((size_t)(attn_npu / 4) * v2_packed4_quad_bytes(tq, H))
                    : ((size_t)attn_npu * tripi_ggml_row_bytes(tq, H));
                const uint8_t *ws[4] = { wq + q_off_b, wg_a, wk, wv };
                float         *ys[4] = { dst_q, M.gdn_z, M.k_buf, M.v_buf };
                const int      ns[4] = { rem_q, q_dim, kv_dim, kv_dim };
                const int      ss[4] = { tot_q, q_dim, kv_dim, kv_dim };
                v2_linear_multi_batch(4, ws, ys, ns, ss, tg_a, H, n, M.h_buf);
                attn_fused_done = 1;
            }
        }
        if (!attn_fused_done) {
            if (rem_q > 0) {
                float *dst_q = (s->attn_q_gated == 1) ? (M.qg_buf + attn_npu) : (M.q_buf + attn_npu);
                const size_t q_off_b = v2_fmt_is_packed4(tq)
                    ? ((size_t)(attn_npu / 4) * v2_packed4_quad_bytes(tq, H))
                    : ((size_t)attn_npu * tripi_ggml_row_bytes(tq, H));
                v2_linear_batch(wq + q_off_b, tq, rem_q, H, n,
                                (lmask & TRIPI_HDMD_WQ) ? M.hdmd_buf : M.h_buf, dst_q, tot_q);
            }
            if (s->attn_q_gated == 2 && L->wattn_gate) {
                const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
                const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
                v2_linear_batch(wg_a, tg_a, q_dim, H, n, M.h_buf, M.gdn_z, q_dim);
            }
            const int hk = (lmask & TRIPI_HDMD_WK) != 0;
            const int hv = (lmask & TRIPI_HDMD_WV) != 0;
            if (tk == tv && hk == hv) {
                const uint8_t *ws[2] = { wk, wv };
                float         *ys[2] = { M.k_buf, M.v_buf };
                const int      ns[2] = { kv_dim, kv_dim };
                const int      ss[2] = { kv_dim, kv_dim };
                v2_linear_multi_batch(2, ws, ys, ns, ss, tk, H, n, hk ? M.hdmd_buf : M.h_buf);
            } else {
                v2_linear_batch(wk, tk, kv_dim, H, n, hk ? M.hdmd_buf : M.h_buf, M.k_buf, kv_dim);
                v2_linear_batch(wv, tv, kv_dim, H, n, hv ? M.hdmd_buf : M.h_buf, M.v_buf, kv_dim);
            }
        }
        const float *rc = (L->is_swa && M.rope_cos_swa) ? M.rope_cos_swa : M.rope_cos;
        const float *rs = (L->is_swa && M.rope_sin_swa) ? M.rope_sin_swa : M.rope_sin;
        const int rcap = L->is_swa ? 0 : M.kv_ring_cap;
        const int rsinks = L->is_swa ? 0 : M.kv_ring_sinks;
        for (int t = 0; t < n; t++) {
            float *kt = M.k_buf + (size_t)t * kv_dim;
            float *vt = M.v_buf + (size_t)t * kv_dim;
            if (L->k_norm) for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + h * HD, L->k_norm, HD, s->eps, kt + h * HD);
            if (L->use_rope) v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, v2_ss_rope_pos(pos0, t), s->rope_type, rc, rs);
            const int pk = v2_kv_phys_pos(pos0 + t, rcap, rsinks);
            v2_kv_store_row(M.k_cache[layer], M.v_cache[layer], pk, kt, vt, NKV, HD, M.kv_type);
        }
        if (__builtin_expect(M.kv_page.mode != V2_KV_PAGE_MODE_OFF, 0)) {
            v2_moe_kv_page_note_kv_write(layer, pos0, n);
        }
    }
}

static void v2_dense_attn_post_npu(
    int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, int run_full_wo, float *npu_hin_va
) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(layer);
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD;
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);
    const int do_inval = v2_npu_nc_maint_enabled();
    const float *o_in = NULL;
    int wo_k = 0;

    if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        const int extra_qkv = (attn_npu > gdn_z) ? (attn_npu - gdn_z) : 0;
        if (extra_qkv > 0) {
            const int cpu_qkv = gdn_c - extra_qkv;
            V2BurstSplitCtx sc = { M.gdn_z, gdn_z, gdn_z, M.gdn_qkv + cpu_qkv, gdn_c, extra_qkv, npu_aout_va, attn_npu, n, do_inval };
            if (n > 1 && P.nt > 1) v2_parallel(v2_burst_split_task, &sc);
            else v2_burst_split_task(0, 1, &sc);
            if (M.spec_capture && n <= M.spec_cap && M.spec_conv_in && M.spec_conv_in[layer]) {
                memcpy(M.spec_conv_in[layer], M.gdn_qkv, (size_t)n * gdn_c * sizeof(float));
            }
            v2_gdn_run_conv_silu(L, layer, n, gdn_c);
            const int share_kq = (NK <= H);
            for (int t = 0; t < n; t++) {
                float *qt = M.gdn_qkv + (size_t)t * gdn_c;
                float *kt = qt + (size_t)NK * DK;
                for (int hk = 0; hk < NK; hk++) {
                    float *qh = qt + (size_t)hk * DK;
                    float *kh = kt + (size_t)hk * DK;
                    float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
                    for (int i = 0; i < DK; i += 4) {
                        float32x4_t vq = vld1q_f32(qh + i), vk = vld1q_f32(kh + i);
                        sq = vfmaq_f32(sq, vq, vq); sk = vfmaq_f32(sk, vk, vk);
                    }
                    float32x4_t iq = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sq) + s->eps));
                    float32x4_t ik = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sk) + s->eps));
                    for (int i = 0; i < DK; i += 4) {
                        vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), iq));
                        vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), ik));
                    }
                    if (share_kq) M.o_buf[(size_t)t * NK + hk] = v2_gdn_kq(kh, qh, DK);
                }
            }
            if (M.spec_capture && n <= M.spec_cap && M.spec_gdn_qkv && M.spec_gdn_qkv[layer]) {
                memcpy(M.spec_gdn_qkv[layer],   M.gdn_qkv,   (size_t)n * gdn_c * sizeof(float));
                memcpy(M.spec_gdn_alpha[layer], M.gdn_alpha, (size_t)n * NV    * sizeof(float));
                memcpy(M.spec_gdn_beta[layer],  M.gdn_beta,  (size_t)n * NV    * sizeof(float));
            }
            v2_gdn_run_recurrence_impl(L, layer, n, NK, NV, DK, DV, gdn_c, 0, share_kq ? M.o_buf : NULL);
        } else {
            V2BurstReadCtx bc = { M.gdn_z, npu_aout_va, n, gdn_z, gdn_z, do_inval };
            if (n * gdn_z >= 4096 && P.nt > 1) v2_parallel(v2_burst_read_task, &bc);
            else v2_burst_read_task(0, 1, &bc);
            if (v2_gdn_overlap_enabled()) {
                int gate_cnt = n * gdn_z;
                if (gate_cnt >= 4096 && P.nt > 1) v2_parallel(v2_gdn_gate_task, &gate_cnt);
                else v2_gdn_gate_task(0, 1, &gate_cnt);
            } else {
                v2_gdn_run_recurrence(L, layer, n, NK, NV, DK, DV, gdn_c);
            }
        }
        o_in = M.gdn_out;
        if (lmask & TRIPI_HDMD_WO) {
            const int rep = (M.hdmd_gdn_v_grouped && NK > 0 && NV > NK) ? (NV / NK) : 1;
            v2_hdmd_transform_batch(M.gdn_out, M.hdmd_buf, n, gdn_z, DV, NK, rep);
            o_in = M.hdmd_buf;
        }
        wo_k = gdn_z;
    } else {
        const int tot_q = (s->attn_q_gated == 1) ? (2 * q_dim) : q_dim;
        float *dst_q = (s->attn_q_gated == 1) ? M.qg_buf : M.q_buf;
        V2BurstReadCtx bc = { dst_q, npu_aout_va, n, attn_npu, tot_q, do_inval };
        if (n * attn_npu >= 4096 && P.nt > 1) v2_parallel(v2_burst_read_task, &bc);
        else v2_burst_read_task(0, 1, &bc);
        if (s->attn_q_gated == 1) {
            for (int t = 0; t < n; t++) {
                const float *qg = M.qg_buf + (size_t)t * (2 * q_dim);
                float *qt = M.q_buf + (size_t)t * q_dim;
                float *gt = M.gdn_z + (size_t)t * q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * HD, qg + (size_t)h * (2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * HD, qg + (size_t)h * (2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        }
        const float *rc = (L->is_swa && M.rope_cos_swa) ? M.rope_cos_swa : M.rope_cos;
        const float *rs = (L->is_swa && M.rope_sin_swa) ? M.rope_sin_swa : M.rope_sin;
        for (int t = 0; t < n; t++) {
            float *qt = M.q_buf + (size_t)t * q_dim;
            if (L->q_norm) for (int h = 0; h < NH; h++) v2_rmsnorm(qt + h * HD, L->q_norm, HD, s->eps, qt + h * HD);
            if (L->use_rope) v2_rope_apply_partial(qt, NH, HD, s->rope_dim, v2_ss_rope_pos(pos0, t), s->rope_type, rc, rs);
        }
        const int eff_win = L->is_swa ? s->swa_window : M.kv_window;
        const int eff_sinks = L->is_swa ? 0 : M.kv_sinks;
        const int rcap = L->is_swa ? 0 : M.kv_ring_cap;
        const int rsinks = L->is_swa ? 0 : M.kv_ring_sinks;
        const int ss_mode = (M.ss_attn_mode != 0 && n == M.ss_n_rows) ? M.ss_attn_mode : 0;
        V2AttnCtx ac = {
            M.q_buf, M.k_cache[layer], M.v_cache[layer], M.attn_buf,
            NH, NKV, HD, n, pos0, eff_win, 1.0f / sqrtf((float)HD), eff_sinks, 0,
            ss_mode, (ss_mode == 2) ? M.ss_block_mask : NULL, (ss_mode == 2) ? n : 0,
            M.kv_type, rcap, rsinks
        };
        v2_run_attn(&ac);
        if (s->attn_q_gated) {
            const float32x4_t one = vdupq_n_f32(1.0f);
            const int tot = n * q_dim;
            for (int i = 0; i < tot; i += 4) {
                float32x4_t g = vld1q_f32(M.gdn_z + i);
                float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
                vst1q_f32(M.attn_buf + i, vmulq_f32(vld1q_f32(M.attn_buf + i), sig));
            }
        }
        o_in = M.attn_buf;
        if (lmask & TRIPI_HDMD_WO) {
            v2_hdmd_transform_batch(M.attn_buf, M.hdmd_buf, n, q_dim, 0, 0, 0);
            o_in = M.hdmd_buf;
        }
        wo_k = q_dim;
    }

    if (!run_full_wo) {
        if (npu_hin_va) {
            V2DenseCopyCtx cc = { npu_hin_va, o_in, n * wo_k, do_inval };
            if (n * wo_k >= 8192 && P.nt > 1) v2_parallel(v2_dense_copy_task, &cc);
            else v2_dense_copy_task(0, 1, &cc);
        }
        return;
    }

    const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
    const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
    v2_linear_batch(wo, to, H, wo_k, n, o_in, M.o_buf, H);
    v2_moe_apply_solospec_lora(l_w, o_in, wo_k, n, M.o_buf, H);
    if (L->post_attn_norm) {
        const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
        for (int t = 0; t < n; t++) {
            v2_rmsnorm(M.o_buf + (size_t)t * H, L->post_attn_norm, H, pn_eps, M.o_buf + (size_t)t * H);
        }
    }
    const int do_hdmd = (lmask & (TRIPI_HDMD_GATE | TRIPI_HDMD_UP)) ? 1 : 0;
    V2DenseNormHdmdCopyCtx nc = {
        M.x_buf, M.o_buf, NULL, 0, 1, L->ffn_norm, M.h_buf, M.hdmd_buf,
        do_hdmd ? v2_hdmd_find_signs(H) : NULL, M.hdmd_block_size, do_hdmd, do_hdmd,
        npu_hin_va, n, H, s->eps, do_inval
    };
    if (n >= 4 && P.nt > 1) v2_parallel(v2_dense_norm_hdmd_copy_task, &nc);
    else                    v2_dense_norm_hdmd_copy_task(0, 1, &nc);
}

void tripi_v2_moe_dense_attn_finish_prep(int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va) {
    v2_dense_attn_post_npu(layer, n, pos0, attn_npu, npu_aout_va, 1, npu_hin_va);
}

void tripi_v2_moe_dense_attn_finish_pre_wo(int layer, int n, int pos0, int attn_npu, const float *npu_aout_va, float *npu_hin_va) {
    v2_dense_attn_post_npu(layer, n, pos0, attn_npu, npu_aout_va, 0, npu_hin_va);
}

void tripi_v2_moe_dense_attn_wo_cpu(int layer, int n, int wo_npu) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(layer);
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int H = s->H;
    const int wo_k = (L->is_conv == 2) ? (s->gdn_nv * s->gdn_dv) : (s->NH * s->HD);
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);
    const float *o_in = (lmask & TRIPI_HDMD_WO) ? M.hdmd_buf : ((L->is_conv == 2) ? M.gdn_out : M.attn_buf);
    const int rem = H - wo_npu;
    if (rem > 0) {
        const uint8_t *wo = (n > 1 && L->wo_pf && (wo_npu & 3) == 0) ? L->wo_pf : L->wo;
        const int      to = (n > 1 && L->wo_pf && (wo_npu & 3) == 0) ? L->to_pf : L->to;
        const size_t wo_off_b = v2_fmt_is_packed4(to)
            ? ((size_t)(wo_npu / 4) * v2_packed4_quad_bytes(to, wo_k))
            : ((size_t)wo_npu * tripi_ggml_row_bytes(to, wo_k));
        v2_linear_batch(wo + wo_off_b, to, rem, wo_k, n, o_in, M.o_buf + wo_npu, H);
    }
    // Overlapped with NPU wo_npu: add full-width LoRA delta directly into M.x_buf before wo_merge_prep.
    v2_moe_apply_solospec_lora(l_w, o_in, wo_k, n, M.x_buf, H);
}

void tripi_v2_moe_dense_attn_wo_merge_prep(int layer, int n, int wo_npu, const float *npu_wo_va, float *npu_hin_va) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(layer);
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int H = s->H;
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);
    const int do_hdmd = (lmask & (TRIPI_HDMD_GATE | TRIPI_HDMD_UP)) ? 1 : 0;
    const int do_inval = v2_npu_nc_maint_enabled();
    if (L->post_attn_norm) {
        if (wo_npu > 0 && npu_wo_va) {
            V2BurstReadCtx bc = { M.o_buf, npu_wo_va, n, wo_npu, H, do_inval };
            if (n * wo_npu >= 4096 && P.nt > 1) v2_parallel(v2_burst_read_task, &bc);
            else v2_burst_read_task(0, 1, &bc);
        }
        const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
        for (int t = 0; t < n; t++) {
            v2_rmsnorm(M.o_buf + (size_t)t * H, L->post_attn_norm, H, pn_eps, M.o_buf + (size_t)t * H);
        }
        wo_npu = 0;
        npu_wo_va = NULL;
    }
    V2DenseNormHdmdCopyCtx nc = {
        M.x_buf, M.o_buf, (wo_npu > 0) ? npu_wo_va : NULL, wo_npu, 1, L->ffn_norm, M.h_buf, M.hdmd_buf,
        do_hdmd ? v2_hdmd_find_signs(H) : NULL, M.hdmd_block_size, do_hdmd, do_hdmd,
        npu_hin_va, n, H, s->eps, do_inval
    };
    if (n >= 4 && P.nt > 1) v2_parallel(v2_dense_norm_hdmd_copy_task, &nc);
    else                    v2_dense_norm_hdmd_copy_task(0, 1, &nc);
}

typedef struct {
    const uint8_t *wg, *wu;
    float         *yg, *yu;
    int            fmt, N, K, m_rows, y_stride;
} V2LinPairCtx;

static void v2_lin_pair_task(int tid, int nt, void *p) {
    V2LinPairCtx *c = (V2LinPairCtx *)p;
    int r0, r1;
    v2_split_range(tid, nt, c->N, 4, &r0, &r1);
    (void)nt;
    v2_matmul_rows_s(c->wg, c->fmt, c->N, c->K, c->m_rows, c->yg, c->y_stride, r0, r1, 0);
    v2_matmul_rows_s(c->wu, c->fmt, c->N, c->K, c->m_rows, c->yu, c->y_stride, r0, r1, 0);
}

void tripi_v2_moe_dense_ffn_slice(int layer, int n, int ff_lo, int ff_hi) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(layer);
    const TriPiMoeLayer *L = &M.layers[l_w];
    const int H = s->H, dff = L->ff_exp;
    if (ff_lo < 0) ff_lo = 0;
    if (ff_hi > dff) ff_hi = dff;
    if (ff_lo >= ff_hi) {
        memset(M.o_buf, 0, (size_t)n * H * sizeof(float));
        return;
    }
    const int sub_ff = ff_hi - ff_lo;
    const uint32_t lmask = v2_hdmd_layer_mask(l_w);
    const float *x_g = (lmask & TRIPI_HDMD_GATE) ? M.hdmd_buf : M.h_buf;
    const float *x_u = (lmask & TRIPI_HDMD_UP)   ? M.hdmd_buf : M.h_buf;
    const size_t rb_g = tripi_ggml_row_bytes(L->tgate, H);
    const size_t rb_u = tripi_ggml_row_bytes(L->tup,   H);
    const uint8_t *wg = L->wgate_exps + (size_t)ff_lo * rb_g;
    const uint8_t *wu = L->wup_exps   + (size_t)ff_lo * rb_u;
    const int rblk48 = v2_pq48_block_rows();
    if (rblk48 > 0 && n == 48 && L->tgate == TRIPI_GGML_PQ2_0 && L->tup == TRIPI_GGML_PQ2_0 &&
        x_g == x_u && H <= 9216 && (H % 256) == 0 && (sub_ff % 16) == 0) {
        V2PQ48Ctx pc = { { wg, wu }, { M.dense_gate, M.dense_up }, sub_ff, H, sub_ff, 2, rblk48, rb_g };
        v2_pq48_run(x_g, &pc);
    } else if (L->tgate == L->tup && x_g == x_u) {
        // Shared activation quant+pack ONCE + fused gate|up single barrier!
        const int fmt = L->tgate;
        const int tile = (fmt == TRIPI_FMT_Q4_G32) ? 4 :
                         ((fmt == TRIPI_GGML_Q4_K || fmt == TRIPI_GGML_Q5_K || v2_fmt_uses_m16_q8k_smmla(fmt, H)) ? 16 : V2_MAX_M_TILE);
        for (int m0 = 0; m0 < n; m0 += tile) {
            int mc = (n - m0 < tile) ? (n - m0) : tile;
            v2_quant_act_for_fmt(x_g + (size_t)m0 * H, mc, H, fmt);
            V2LinPairCtx pc = { wg, wu, M.dense_gate + (size_t)m0 * sub_ff, M.dense_up + (size_t)m0 * sub_ff, fmt, sub_ff, H, mc, sub_ff };
            v2_parallel(v2_lin_pair_task, &pc);
        }
    } else {
        v2_linear_batch(wg, L->tgate, sub_ff, H, n, x_g, M.dense_gate, sub_ff);
        v2_linear_batch(wu, L->tup,   sub_ff, H, n, x_u, M.dense_up,   sub_ff);
    }
    const size_t down_full_rb = tripi_ggml_row_bytes(L->tdown, dff);
    const size_t down_col_off = (ff_lo > 0)
        ? (v2_fmt_is_packed4(L->tdown) ? (4u * tripi_ggml_row_bytes(L->tdown, ff_lo))
                                       : tripi_ggml_row_bytes(L->tdown, ff_lo))
        : 0;
    const int do_down_hdmd = (lmask & TRIPI_HDMD_DOWN) ? 1 : 0;
    if (rblk48 > 0 && v2_pq48_fuse_sw_enabled() && n == 48 && L->tdown == TRIPI_GGML_PQ2_0 &&
        sub_ff <= 9216 && (sub_ff % 1024) == 0 && (H % 16) == 0 &&
        (!do_down_hdmd || M.hdmd_block_size == 1024)) {
        const float *full_s = do_down_hdmd ? v2_hdmd_find_signs(dff) : NULL;
        V2PQ48SwHdmdPackCtx spc = { M.dense_gate, M.dense_up, full_s ? (full_s + ff_lo) : NULL, sub_ff, do_down_hdmd };
        v2_parallel(v2_pq48_swiglu_hdmd_pack_task, &spc);
        V2PQ48Ctx dpc = { { L->wdown_exps + down_col_off, NULL }, { M.o_buf, NULL }, H, sub_ff, H, 1, rblk48, down_full_rb };
        v2_parallel(v2_pq48_rows_task, &dpc);
        return;
    }
    V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, n, sub_ff, 0 };
    if (n == 1) v2_swiglu_task(0, 1, &sc);
    else        v2_parallel(v2_swiglu_task, &sc);
    if (do_down_hdmd) {
        v2_hdmd_transform_slice_batch(M.dense_gate, M.dense_gate, n, ff_lo, sub_ff, dff);
    }
    v2_linear_batch_s(L->wdown_exps + down_col_off, L->tdown, H, sub_ff, n, M.dense_gate, M.o_buf, H, down_full_rb);
}

typedef struct {
    float       *x_dst;
    const float *cpu_o;
    const float *npu_d;
    const float *gpu_d;
    int          n_elems;
    int          do_inval;
} V2DenseMergeCtx;

static void v2_dense_merge_task(int tid, int nt, void *p) {
    V2DenseMergeCtx *c = (V2DenseMergeCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    if (c->npu_d) {
        if (c->do_inval) {
            uintptr_t a = (uintptr_t)(c->npu_d + i0) & ~(uintptr_t)63;
            uintptr_t end = ((uintptr_t)(c->npu_d + i1) + 63) & ~(uintptr_t)63;
            for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
        }
        __asm__ volatile("dsb sy" ::: "memory");
    }
    float * restrict xd = c->x_dst;
    const float * restrict co = c->cpu_o;
    const float * restrict nd = c->npu_d;
    const float * restrict gd = c->gpu_d;
    int i = i0;
    if (nd && gd) {
        for (; i + 16 <= i1; i += 16) {
            float32x4x4_t n4 = vld1q_f32_x4(nd + i);
            float32x4x4_t g4 = vld1q_f32_x4(gd + i);
            float32x4x4_t o4 = vld1q_f32_x4(co + i);
            float32x4x4_t x4 = vld1q_f32_x4(xd + i);
            x4.val[0] = vaddq_f32(vaddq_f32(x4.val[0], o4.val[0]), vaddq_f32(n4.val[0], g4.val[0]));
            x4.val[1] = vaddq_f32(vaddq_f32(x4.val[1], o4.val[1]), vaddq_f32(n4.val[1], g4.val[1]));
            x4.val[2] = vaddq_f32(vaddq_f32(x4.val[2], o4.val[2]), vaddq_f32(n4.val[2], g4.val[2]));
            x4.val[3] = vaddq_f32(vaddq_f32(x4.val[3], o4.val[3]), vaddq_f32(n4.val[3], g4.val[3]));
            vst1q_f32_x4(xd + i, x4);
        }
        for (; i < i1; i++) xd[i] += co[i] + nd[i] + gd[i];
    } else if (nd) {
        for (; i + 16 <= i1; i += 16) {
            float32x4x4_t n4 = vld1q_f32_x4(nd + i);
            float32x4x4_t o4 = vld1q_f32_x4(co + i);
            float32x4x4_t x4 = vld1q_f32_x4(xd + i);
            x4.val[0] = vaddq_f32(x4.val[0], vaddq_f32(o4.val[0], n4.val[0]));
            x4.val[1] = vaddq_f32(x4.val[1], vaddq_f32(o4.val[1], n4.val[1]));
            x4.val[2] = vaddq_f32(x4.val[2], vaddq_f32(o4.val[2], n4.val[2]));
            x4.val[3] = vaddq_f32(x4.val[3], vaddq_f32(o4.val[3], n4.val[3]));
            vst1q_f32_x4(xd + i, x4);
        }
        for (; i < i1; i++) xd[i] += co[i] + nd[i];
    } else if (gd) {
        for (; i + 16 <= i1; i += 16) {
            float32x4x4_t g4 = vld1q_f32_x4(gd + i);
            float32x4x4_t o4 = vld1q_f32_x4(co + i);
            float32x4x4_t x4 = vld1q_f32_x4(xd + i);
            x4.val[0] = vaddq_f32(x4.val[0], vaddq_f32(o4.val[0], g4.val[0]));
            x4.val[1] = vaddq_f32(x4.val[1], vaddq_f32(o4.val[1], g4.val[1]));
            x4.val[2] = vaddq_f32(x4.val[2], vaddq_f32(o4.val[2], g4.val[2]));
            x4.val[3] = vaddq_f32(x4.val[3], vaddq_f32(o4.val[3], g4.val[3]));
            vst1q_f32_x4(xd + i, x4);
        }
        for (; i < i1; i++) xd[i] += co[i] + gd[i];
    } else {
        for (; i + 16 <= i1; i += 16) {
            float32x4x4_t o4 = vld1q_f32_x4(co + i);
            float32x4x4_t x4 = vld1q_f32_x4(xd + i);
            x4.val[0] = vaddq_f32(x4.val[0], o4.val[0]);
            x4.val[1] = vaddq_f32(x4.val[1], o4.val[1]);
            x4.val[2] = vaddq_f32(x4.val[2], o4.val[2]);
            x4.val[3] = vaddq_f32(x4.val[3], o4.val[3]);
            vst1q_f32_x4(xd + i, x4);
        }
        for (; i < i1; i++) xd[i] += co[i];
    }
}

void tripi_v2_moe_dense_merge(int n, const float *npu_dout_va, const float *gpu_dout_opt) {
    const int tot = n * M.spec.H;
    V2DenseMergeCtx mc = { M.x_buf, M.o_buf, npu_dout_va, gpu_dout_opt, tot, v2_npu_nc_maint_enabled() };
    if (tot >= 4096 && P.nt > 1) v2_parallel(v2_dense_merge_task, &mc);
    else v2_dense_merge_task(0, 1, &mc);
}

void tripi_v2_moe_dense_merge_layer(int layer, int n, const float *npu_dout_va, const float *gpu_dout_opt) {
    const TriPiMoeSpec *s = &M.spec;
    const int l_w = v2_moe_phys_layer(layer);
    const TriPiMoeLayer *L = &M.layers[l_w];
    if (!L->post_ffw_norm) {
        tripi_v2_moe_dense_merge(n, npu_dout_va, gpu_dout_opt);
        return;
    }
    const int H = s->H;
    const int tot = n * H;
    const int do_inval = v2_npu_nc_maint_enabled();
    if (npu_dout_va && do_inval) {
        uintptr_t a = (uintptr_t)npu_dout_va & ~(uintptr_t)63;
        uintptr_t end = ((uintptr_t)(npu_dout_va + tot) + 63) & ~(uintptr_t)63;
        for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
    if (npu_dout_va && gpu_dout_opt) {
        for (int i = 0; i < tot; i++) M.o_buf[i] += npu_dout_va[i] + gpu_dout_opt[i];
    } else if (npu_dout_va) {
        for (int i = 0; i < tot; i++) M.o_buf[i] += npu_dout_va[i];
    } else if (gpu_dout_opt) {
        for (int i = 0; i < tot; i++) M.o_buf[i] += gpu_dout_opt[i];
    }
    const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
    for (int t = 0; t < n; t++) {
        v2_rmsnorm(M.o_buf + (size_t)t * H, L->post_ffw_norm, H, pn_eps, M.o_buf + (size_t)t * H);
    }
    for (int i = 0; i < tot; i += 4) {
        vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.o_buf + i)));
    }
}

void tripi_v2_moe_capture_final_aux(int n) {
    const TriPiMoeSpec *s = &M.spec;
    const int nl_end = v2_moe_nl_mem();
    if (M.n_aux > 0 && M.aux_buf) {
        for (int ai = 0; ai < M.n_aux; ai++) {
            if (M.aux_layers[ai] == nl_end) {
                for (int t = 0; t < n; t++) {
                    memcpy(M.aux_buf + ((size_t)t * M.n_aux + ai) * s->H,
                           M.x_buf + (size_t)t * s->H, (size_t)s->H * sizeof(float));
                }
            }
        }
    }
}

void tripi_v2_moe_get_all_h_norm(int n, float *out_h_norm) {
    const TriPiMoeSpec *s = &M.spec;
    for (int t = 0; t < n; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * s->H, s->out_norm, s->H, s->eps, out_h_norm + (size_t)t * s->H);
    }
}

typedef struct {
    float       *npu_dst;
    const float *x_src;
    const float *ffn_norm;
    float       *h_dst;
    int          n, H, copy_normed;
    float        eps;
} V2CopyNormCtx;

static void v2_copy_clean_norm_task(int tid, int nt, void *p) {
    V2CopyNormCtx *c = (V2CopyNormCtx *)p;
    const int H = c->H;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    if (t0 >= t1) return;
    for (int t = t0; t < t1; t++) {
        v2_rmsnorm(c->x_src + (size_t)t * H, c->ffn_norm, H, c->eps, c->h_dst + (size_t)t * H);
    }
    if (c->npu_dst) {
        size_t nb = (size_t)(t1 - t0) * H * sizeof(float);
        float *dst = c->npu_dst + (size_t)t0 * H;
        const float *src = c->copy_normed ? (c->h_dst + (size_t)t0 * H) : (c->x_src + (size_t)t0 * H);
        memcpy(dst, src, nb);
        uintptr_t a = (uintptr_t)dst & ~(uintptr_t)63;
        uintptr_t end = ((uintptr_t)dst + nb + 63) & ~(uintptr_t)63;
        for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
    }
}

typedef struct {
    const TriPiMoeLayer *L;
    int                  layer, n, pos0;
} V2RopeKvCtx;

static void v2_moe_rope_kv_task(int tid, int nt, void *p) {
    V2RopeKvCtx *c = (V2RopeKvCtx *)p;
    const TriPiMoeSpec *s = &M.spec;
    const TriPiMoeLayer *L = c->L;
    const int NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const float *rc = (L->is_swa && M.rope_cos_swa) ? M.rope_cos_swa : M.rope_cos;
    const float *rs = (L->is_swa && M.rope_sin_swa) ? M.rope_sin_swa : M.rope_sin;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    const int rcap = v2_moe_layer_rcap(L);
    const int rsinks = v2_moe_layer_rsinks(L);
    for (int t = t0; t < t1; t++) {
        float *qt = M.q_buf + (size_t)t * q_dim;
        float *kt = M.k_buf + (size_t)t * kv_dim;
        float *vt = M.v_buf + (size_t)t * kv_dim;
        if (L->q_norm) for (int h = 0; h < NH;  h++) v2_rmsnorm(qt + h * HD, L->q_norm, HD, s->eps, qt + h * HD);
        if (L->k_norm) for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + h * HD, L->k_norm, HD, s->eps, kt + h * HD);
        if (L->use_rope) {
            const int rpos = v2_ss_rope_pos(c->pos0, t);
            v2_rope_apply_partial(qt, NH,  HD, s->rope_dim, rpos, s->rope_type, rc, rs);
            v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, rpos, s->rope_type, rc, rs);
        }
        const int pk = v2_kv_phys_pos(c->pos0 + t, rcap, rsinks);
        v2_kv_store_row(M.k_cache[c->layer], M.v_cache[c->layer], pk, kt, vt, NKV, HD, M.kv_type);
    }
}

typedef struct {
    const float *x_src;
    const float *w_norm;
    float       *h_dst;
    int          n, H;
    float        eps;
} V2NormOnlyCtx;

static void v2_norm_only_task(int tid, int nt, void *p) {
    V2NormOnlyCtx *c = (V2NormOnlyCtx *)p;
    int t0 = (c->n * tid) / nt;
    int t1 = (c->n * (tid + 1)) / nt;
    for (int t = t0; t < t1; t++) {
        v2_rmsnorm(c->x_src + (size_t)t * c->H, c->w_norm, c->H, c->eps, c->h_dst + (size_t)t * c->H);
    }
}

typedef struct {
    float       *dst;
    const float *src;
    int          n, H;
} V2CopyCleanOnlyCtx;

static void v2_copy_clean_only_task(int tid, int nt, void *p) {
    V2CopyCleanOnlyCtx *c = (V2CopyCleanOnlyCtx *)p;
    int r0 = (c->n * tid) / nt;
    int r1 = (c->n * (tid + 1)) / nt;
    if (r1 <= r0) return;
    size_t off = (size_t)r0 * (size_t)c->H;
    size_t nb  = (size_t)(r1 - r0) * (size_t)c->H * sizeof(float);
    float *dst = c->dst + off;
    memcpy(dst, c->src + off, nb);
    uintptr_t a = (uintptr_t)dst & ~(uintptr_t)63;
    uintptr_t end = ((uintptr_t)dst + nb + 63) & ~(uintptr_t)63;
    for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc cvac, %0" :: "r"(p0) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

static int v2_pick_ladder_bucket(const int32_t *s_ladder, int n_ladder, int s_run, int SMAX) {
    if (!s_ladder || n_ladder <= 0) return SMAX;
    for (int i = 0; i < n_ladder; i++) {
        if (s_ladder[i] >= s_run && s_ladder[i] <= SMAX) return s_ladder[i];
    }
    return -1;
}

int tripi_v2_moe_cpu_layer_prep_npu_ex(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, const int32_t *s_ladder, int n_ladder,
    float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts,
    TriPiNpuPrepTelemetry *tel_out
) {
    if (tel_out) memset(tel_out, 0, sizeof(*tel_out));
    if (!M.active || M.loopres_active || layer < 0 || layer >= M.spec.nl) return -1;
    const TriPiMoeSpec *s = &M.spec;
    const TriPiMoeLayer *L = &M.layers[layer];
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD, TOPK = v2_active_topk();
    const int q_dim = NH * HD, kv_dim = NKV * HD;

    // 0. Optional DSpark/DFlash aux hidden-state capture (exact HF hidden_states[layer]!)
    if (M.n_aux > 0 && M.aux_buf) {
        for (int ai = 0; ai < M.n_aux; ai++) {
            if (M.aux_layers[ai] == layer) {
                for (int t = 0; t < n; t++) {
                    memcpy(M.aux_buf + ((size_t)t * M.n_aux + ai) * H,
                           M.x_buf + (size_t)t * H, (size_t)H * sizeof(float));
                }
            }
        }
    }

    // 1. Parallel Attention/GDN RMSNorm + Mixer (GQA / Gated-GQA / GDN) + residual
    {
        V2NormOnlyCtx nc = { M.x_buf, L->attn_norm, M.h_buf, n, H, s->eps };
        if (n >= 16 && P.nt > 1) v2_parallel(v2_norm_only_task, &nc);
        else v2_norm_only_task(0, 1, &nc);
    }
    if (L->is_conv == 3) {
        v2_zaya_cca_run(L, layer, layer, n, pos0);
    } else if (L->is_conv == 2) {
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = 2 * NK * DK + NV * DV;
        const int gdn_z = NV * DV;
        if (pos0 == 0) {
            memset(M.conv_state[layer], 0, (size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float));
            memset(M.gdn_state[layer],  0, (size_t)NV * DK * DV * sizeof(float));
        }
        const uint8_t *wqkv = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tqkv = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wz   = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tz   = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wo   = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to   = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        v2_linear_batch(wqkv, tqkv, gdn_c, H, n, M.h_buf, M.gdn_qkv,   gdn_c);
        v2_linear_batch(wz,   tz,   gdn_z, H, n, M.h_buf, M.gdn_z,     gdn_z);
        v2_linear_batch(L->ssm_alpha_w, L->t_alpha, NV, H, n, M.h_buf, M.gdn_alpha, NV);
        v2_linear_batch(L->ssm_beta_w,  L->t_beta,  NV, H, n, M.h_buf, M.gdn_beta,  NV);

        v2_gdn_run_conv_silu(L, layer, n, gdn_c);

        for (int t = 0; t < n; t++) {
            float *qt = M.gdn_qkv + (size_t)t * gdn_c;
            float *kt = qt + (size_t)NK * DK;
            for (int hk = 0; hk < NK; hk++) {
                float *qh = qt + (size_t)hk * DK;
                float *kh = kt + (size_t)hk * DK;
                float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
                for (int i = 0; i < DK; i += 4) {
                    float32x4_t vq = vld1q_f32(qh + i), vk = vld1q_f32(kh + i);
                    sq = vfmaq_f32(sq, vq, vq);
                    sk = vfmaq_f32(sk, vk, vk);
                }
                float32x4_t iq = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sq) + s->eps));
                float32x4_t ik = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(sk) + s->eps));
                for (int i = 0; i < DK; i += 4) {
                    vst1q_f32(qh + i, vmulq_f32(vld1q_f32(qh + i), iq));
                    vst1q_f32(kh + i, vmulq_f32(vld1q_f32(kh + i), ik));
                }
            }
        }
        v2_gdn_run_recurrence(L, layer, n, NK, NV, DK, DV, gdn_c);
        v2_linear_batch(wo, to, H, gdn_z, n, M.gdn_out, M.o_buf, H);
        v2_moe_apply_solospec_lora(layer, M.gdn_out, gdn_z, n, M.o_buf, H);
    } else {
        const uint8_t *wq = (n > 1 && L->wq_pf) ? L->wq_pf : L->wq;
        const int      tq = (n > 1 && L->wq_pf) ? L->tq_pf : L->tq;
        const uint8_t *wk = (n > 1 && L->wk_pf) ? L->wk_pf : L->wk;
        const int      tk = (n > 1 && L->wk_pf) ? L->tk_pf : L->tk;
        const uint8_t *wv = (n > 1 && L->wv_pf) ? L->wv_pf : L->wv;
        const int      tv = (n > 1 && L->wv_pf) ? L->tv_pf : L->tv;
        const uint8_t *wo = (n > 1 && L->wo_pf) ? L->wo_pf : L->wo;
        const int      to = (n > 1 && L->wo_pf) ? L->to_pf : L->to;
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v2_linear_batch(wq,   tq,   q_dim, H, n, M.h_buf, M.q_buf, q_dim);
            v2_linear_batch(wg_a, tg_a, NH,    H, n, M.h_buf, M.gdn_z, NH);
            v2_moe_apply_lora_slot(layer, TRIPI_LORA_ATTN_GATE, M.h_buf, H, n, M.gdn_z, NH);
        } else if (s->attn_q_gated == 2 && L->wattn_gate) {
            const uint8_t *wg_a = (n > 1 && L->wattn_gate_pf) ? L->wattn_gate_pf : L->wattn_gate;
            const int      tg_a = (n > 1 && L->wattn_gate_pf) ? L->tattn_gate_pf : L->tattn_gate;
            v2_linear_batch(wq,   tq,   q_dim, H, n, M.h_buf, M.q_buf, q_dim);
            v2_linear_batch(wg_a, tg_a, q_dim, H, n, M.h_buf, M.gdn_z, q_dim);
        } else if (s->attn_q_gated == 1) {
            v2_linear_batch(wq, tq, 2 * q_dim, H, n, M.h_buf, M.qg_buf, 2 * q_dim);
            for (int t = 0; t < n; t++) {
                const float *qg = M.qg_buf + (size_t)t * (2 * q_dim);
                float *qt = M.q_buf + (size_t)t * q_dim;
                float *gt = M.gdn_z + (size_t)t * q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * HD, qg + (size_t)h * (2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * HD, qg + (size_t)h * (2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            v2_linear_batch(wq, tq, q_dim, H, n, M.h_buf, M.q_buf, q_dim);
        }
        v2_linear_batch(wk, tk, kv_dim, H, n, M.h_buf, M.k_buf, kv_dim);
        v2_linear_batch(wv, tv, kv_dim, H, n, M.h_buf, M.v_buf, kv_dim);

        {
            V2RopeKvCtx rkc = { L, layer, n, pos0 };
            if (n >= 16 && P.nt > 1) v2_parallel(v2_moe_rope_kv_task, &rkc);
            else v2_moe_rope_kv_task(0, 1, &rkc);
        }
        if (__builtin_expect(M.kv_page.mode != V2_KV_PAGE_MODE_OFF, 0)) {
            v2_moe_kv_page_note_kv_write(layer, pos0, n);
        }
        const int eff_win = L->is_swa ? s->swa_window : M.kv_window;
        const int eff_sinks = L->is_swa ? 0 : M.kv_sinks;
        const int rcap = v2_moe_layer_rcap(L);
        const int rsinks = v2_moe_layer_rsinks(L);
        const int ss_mode = (M.ss_attn_mode != 0 && n == M.ss_n_rows) ? M.ss_attn_mode : 0;
        V2AttnCtx ac = {
            M.q_buf, M.k_cache[layer], M.v_cache[layer], M.attn_buf,
            NH, NKV, HD, n, pos0, eff_win, 1.0f / sqrtf((float)HD), eff_sinks, 0,
            ss_mode, (ss_mode == 2) ? M.ss_block_mask : NULL, (ss_mode == 2) ? n : 0,
            M.kv_type, rcap, rsinks
        };
        v2_run_attn(&ac);
        if (s->attn_q_gated == 3 && L->wattn_gate) {
            for (int t = 0; t < n; t++) {
                const float *gt = M.gdn_z + (size_t)t * NH;
                float *at = M.attn_buf + (size_t)t * q_dim;
                for (int h = 0; h < NH; h++) {
                    float sig = 1.0f / (1.0f + expf(-gt[h]));
                    float32x4_t vs = vdupq_n_f32(sig);
                    float *ah = at + (size_t)h * HD;
                    for (int d = 0; d < HD; d += 4) vst1q_f32(ah + d, vmulq_f32(vld1q_f32(ah + d), vs));
                }
            }
        } else if (s->attn_q_gated) {
            const float32x4_t one = vdupq_n_f32(1.0f);
            const int tot = n * q_dim;
            for (int i = 0; i < tot; i += 4) {
                float32x4_t g = vld1q_f32(M.gdn_z + i);
                float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
                vst1q_f32(M.attn_buf + i, vmulq_f32(vld1q_f32(M.attn_buf + i), sig));
            }
        }
        v2_linear_batch(wo, to, H, q_dim, n, M.attn_buf, M.o_buf, H);
        v2_moe_apply_solospec_lora(layer, M.attn_buf, q_dim, n, M.o_buf, H);
    }
    if (L->attn_res_hs && L->attn_res_s) {
        for (int t = 0; t < n; t++) {
            float *xt = M.x_buf + (size_t)t * H;
            const float *ot = M.o_buf + (size_t)t * H;
            for (int i = 0; i < H; i += 4) {
                float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(ot + i), vld1q_f32(L->attn_res_hs + i)),
                                          vld1q_f32(xt + i), vld1q_f32(L->attn_res_s + i));
                if (L->attn_res_b) v = vaddq_f32(v, vld1q_f32(L->attn_res_b + i));
                vst1q_f32(xt + i, v);
            }
        }
    } else {
        if (L->post_attn_norm) {
            const float pn_eps = (s->post_norm_eps > 0.0f) ? s->post_norm_eps : s->eps;
            for (int t = 0; t < n; t++) {
                v2_rmsnorm(M.o_buf + (size_t)t * H, L->post_attn_norm, H, pn_eps, M.o_buf + (size_t)t * H);
            }
        }
        for (int i = 0; i < n * H; i += 4) {
            vst1q_f32(M.x_buf + i, vaddq_f32(vld1q_f32(M.x_buf + i), vld1q_f32(M.o_buf + i)));
        }
    }

    // 2. Parallel RMSNorm(M.x_buf, L->ffn_norm) -> M.h_buf (defer DMA copy until break-even passes!)
    V2CopyNormCtx cnc = { NULL, M.x_buf, L->ffn_norm, M.h_buf, n, H, 0, s->eps };
    if (n >= 16 && P.nt > 1) v2_parallel(v2_copy_clean_norm_task, &cnc);
    else v2_copy_clean_norm_task(0, 1, &cnc);
    if (L->is_dense_ffn) return 0;

    // 3. Exact FP32 router on M.h_buf -> out_top_ids, out_top_wts
    v2_moe_route_tokens(L, M.h_buf, n, out_top_ids, out_top_wts);
    if (split_e <= 0) return 0;

    // 4. Two-pass NPU slot capacity + early break-even gate BEFORE DMA copy or descriptor writes!
    if (split_e > s->NE || s->NE > 512 || ER <= 0 || SMAX < 0) return -1;
    int32_t counts[512] = {0};
    for (int i = 0; i < n * TOPK; i++) {
        int e = out_top_ids[i];
        if (e >= 0 && e < split_e) counts[e]++;
    }
    int req_slots = 0, distinct_e = 0, tot_npu = 0;
    for (int e = 0; e < split_e; e++) {
        if (counts[e] > 0) {
            distinct_e++;
            tot_npu += counts[e];
            req_slots += (counts[e] + ER - 1) / ER;
        }
    }
    const int sub16_ladder = (n_ladder > 0 && s_ladder && s_ladder[0] < 16);
    int s_run = sub16_ladder ? req_slots : (((req_slots + 15) / 16) * 16);
    if (!sub16_ladder && s_run < 16) s_run = 16;
    if (s_run < 1) s_run = 1;
    int s_bucket = v2_pick_ladder_bucket(s_ladder, n_ladder, s_run, SMAX);
    if (tel_out) {
        tel_out->distinct_npu_experts   = distinct_e;
        tel_out->npu_assignments        = tot_npu;
        tel_out->s_run                  = s_run;
        tel_out->s_bucket               = s_bucket;
        tel_out->assignment_utilization = (s_bucket > 0 && ER > 0)
                                        ? ((float)tot_npu / (float)(s_bucket * ER)) : 0.0f;
    }
    if (tot_npu == 0 || (n < 16 && tot_npu < 16)) {
        return 0; /* Break-even skip BEFORE DMA copy */
    }
    if (req_slots > SMAX || s_run > SMAX || s_bucket <= 0 || zero_row < 0) {
        return -(req_slots > s_run ? req_slots : s_run);
    }

    // 5. DMA copy + clean ONLY now that NPU execution is guaranteed!
    if (npu_in_va) {
        V2CopyCleanOnlyCtx ccc = { npu_in_va, copy_normed ? M.h_buf : M.x_buf, n, H };
        if (n >= 16 && P.nt > 1) v2_parallel(v2_copy_clean_only_task, &ccc);
        else v2_copy_clean_only_task(0, 1, &ccc);
    }

    int32_t off[513];
    off[0] = 0;
    for (int e = 0; e < split_e; e++) off[e + 1] = off[e] + counts[e];
    int32_t cur[512];
    memcpy(cur, off, (size_t)split_e * sizeof(int32_t));
    int32_t *etok = M.npu_etok;
    int32_t *ek   = M.npu_ek;
    float   *ewt  = M.npu_ewt;
    if (!etok || !ek || !ewt || tot_npu > M.max_pf * 32) return -1;

    const int npu_k = (TOPK > 8 && (TOPK % 8) == 0) ? 8 : TOPK;
    for (int t = 0; t < n; t++) {
        for (int k = 0; k < TOPK; k++) {
            int e = out_top_ids[t * TOPK + k];
            int vr = t + (k / npu_k) * n;
            int vm = k % npu_k;
            if (e >= 0 && e < split_e) {
                int p = cur[e]++;
                etok[p] = t; ek[p] = k; ewt[p] = out_top_wts[t * TOPK + k];
            } else {
                npu_ent_va[vr * npu_k + vm] = zero_row;
            }
        }
    }
    int slot = 0;
    for (int e = 0; e < split_e; e++) {
        int a = off[e], b = off[e + 1];
        for (int i0 = a; i0 < b; i0 += ER) {
            int cnt = (b - i0 < ER) ? (b - i0) : ER;
            int32_t *st = npu_tok_va  + (size_t)slot * ER;
            float   *sw = npu_wrow_va + (size_t)slot * ER;
            for (int j = 0; j < cnt; j++) {
                int t = etok[i0 + j], k = ek[i0 + j];
                int vr = t + (k / npu_k) * n;
                int vm = k % npu_k;
                st[j] = t; sw[j] = ewt[i0 + j];
                npu_ent_va[vr * npu_k + vm] = slot * ER + j;
            }
            for (int j = cnt; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
            npu_sg_va[slot] = e * Sg;
            npu_sd_va[slot] = e * Sd;
            slot++;
        }
    }
    const int s_clean = (s_bucket > 0 && s_bucket <= SMAX) ? s_bucket : SMAX;
    for (int s2 = slot; s2 < s_clean; s2++) {
        int32_t *st = npu_tok_va  + (size_t)s2 * ER;
        float   *sw = npu_wrow_va + (size_t)s2 * ER;
        for (int j = 0; j < ER; j++) { st[j] = -1; sw[j] = 0.0f; }
        npu_sg_va[s2] = 0; npu_sd_va[s2] = 0;
    }
    tripi_v2_npu_clean(npu_tok_va,  (size_t)s_clean * ER * sizeof(int32_t));
    tripi_v2_npu_clean(npu_wrow_va, (size_t)s_clean * ER * sizeof(float));
    tripi_v2_npu_clean(npu_sg_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v2_npu_clean(npu_sd_va,   (size_t)s_clean * sizeof(int32_t));
    tripi_v2_npu_clean(npu_ent_va,  (size_t)n * TOPK * sizeof(int32_t));
    return s_run;
}

int tripi_v2_moe_cpu_layer_prep_npu(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    int copy_normed, float *npu_in_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
) {
    return tripi_v2_moe_cpu_layer_prep_npu_ex(
        layer, n, pos0, split_e, ER, SMAX, Sg, Sd, zero_row,
        copy_normed, NULL, 0, npu_in_va,
        npu_tok_va, npu_sg_va, npu_sd_va, npu_ent_va, npu_wrow_va,
        out_top_ids, out_top_wts, NULL
    );
}

int tripi_v2_moe_cpu_attn_prep_npu(
    int layer, int n, int pos0, int split_e, int ER, int SMAX, int Sg, int Sd, int zero_row,
    float *npu_x1_va,
    int32_t *npu_tok_va, int32_t *npu_sg_va, int32_t *npu_sd_va,
    int32_t *npu_ent_va, float *npu_wrow_va,
    int32_t *out_top_ids, float *out_top_wts
) {
    return tripi_v2_moe_cpu_layer_prep_npu(
        layer, n, pos0, split_e, ER, SMAX, Sg, Sd, zero_row,
        0, npu_x1_va, npu_tok_va, npu_sg_va, npu_sd_va, npu_ent_va, npu_wrow_va,
        out_top_ids, out_top_wts
    );
}

void tripi_v2_moe_run_cpu_exps_cur(int layer, int n, const int32_t *top_ids, const float *top_wts, int exp_lo, int exp_hi) {
    const TriPiMoeLayer *L = &M.layers[layer];
    const int H = M.spec.H;
    if (!L->is_dense_ffn && (M_STREAM_STORE != NULL || !L->wgate_exps || !L->wup_exps || !L->wdown_exps)) {
        M_STREAM_LAST_ERR = -7;
        memset(M.moe_out, 0, (size_t)n * H * sizeof(float));
        return;
    }
    if (L->is_dense_ffn) {
        const int ff = L->ff_exp;
        const uint8_t *wg = (n > 1 && L->wgate_pf_exps) ? L->wgate_pf_exps : L->wgate_exps;
        const int      tg = (n > 1 && L->wgate_pf_exps) ? L->tgate_pf      : L->tgate;
        const uint8_t *wu = (n > 1 && L->wup_pf_exps)   ? L->wup_pf_exps   : L->wup_exps;
        const int      tu = (n > 1 && L->wup_pf_exps)   ? L->tup_pf        : L->tup;
        const uint8_t *wd = (n > 1 && L->wdown_pf_exps) ? L->wdown_pf_exps : L->wdown_exps;
        const int      td = (n > 1 && L->wdown_pf_exps) ? L->tdown_pf      : L->tdown;
        v2_linear_batch(wg, tg, ff, H, n, M.h_buf, M.dense_gate, ff);
        v2_linear_batch(wu, tu, ff, H, n, M.h_buf, M.dense_up,   ff);
        V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, n, ff, M.spec.act_type };
        if (n == 1) v2_swiglu_task(0, 1, &sc);
        else        v2_parallel(v2_swiglu_task, &sc);
        v2_linear_batch(wd, td, H, ff, n, M.dense_gate, M.moe_out, H);
        return;
    }
    int gpu_sh = (M.gpu_sh_submit && M.gpu_sh_wait_add && L->shexp_ff > 0 &&
                  n >= M.gpu_sh_min_m && n <= M.gpu_sh_max_m &&
                  M.gpu_sh_submit(layer, M.h_buf, n) == 0);
    memset(M.moe_out, 0, (size_t)n * H * sizeof(float));
    if (exp_lo < exp_hi) {
        tripi_v2_moe_run_experts_batch(layer, M.h_buf, n, top_ids, top_wts, exp_lo, exp_hi, M.moe_out);
    }
    int gpu_sh_ok = 0;
    if (gpu_sh) {
        if (M.gpu_sh_wait_add(n, M.moe_out) == 0) {
            gpu_sh_ok = 1;
        } else {
            fprintf(stderr,
                    "tripi_v2: GPU shared-expert wait failed on hybrid layer %d; disabling GPU shared-expert and falling back to CPU\n",
                    layer);
            M.gpu_sh_submit = NULL;
            M.gpu_sh_wait_add = NULL;
            M.gpu_sh_min_m = 0;
            M.gpu_sh_max_m = 0;
        }
    }
    if (!gpu_sh_ok && L->shexp_ff > 0) {
        const int sff = L->shexp_ff;
        const uint8_t *wg = (n > 1 && L->wshexp_gate_pf) ? L->wshexp_gate_pf : L->wshexp_gate;
        const int      tg = (n > 1 && L->wshexp_gate_pf) ? L->tshexp_gate_pf : L->tshexp_gate;
        const uint8_t *wu = (n > 1 && L->wshexp_up_pf)   ? L->wshexp_up_pf   : L->wshexp_up;
        const int      tu = (n > 1 && L->wshexp_up_pf)   ? L->tshexp_up_pf   : L->tshexp_up;
        const uint8_t *wd = (n > 1 && L->wshexp_down_pf) ? L->wshexp_down_pf : L->wshexp_down;
        const int      td = (n > 1 && L->wshexp_down_pf) ? L->tshexp_down_pf : L->tshexp_down;
        v2_linear_batch(wg, tg, sff, H,   n, M.h_buf,      M.dense_gate, sff);
        v2_linear_batch(wu, tu, sff, H,   n, M.h_buf,      M.dense_up,   sff);
        v2_moe_apply_lora_slot(layer, TRIPI_LORA_SHEXP_GATE, M.h_buf, H, n, M.dense_gate, sff);
        v2_moe_apply_lora_slot(layer, TRIPI_LORA_SHEXP_UP,   M.h_buf, H, n, M.dense_up,   sff);
        V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, n, sff, 0 };
        if (n == 1) v2_swiglu_task(0, 1, &sc);
        else        v2_parallel(v2_swiglu_task, &sc);
        v2_linear_batch(wd, td, H,   sff, n, M.dense_gate, M.o_buf,      H);
        v2_moe_apply_lora_slot(layer, TRIPI_LORA_SHEXP_DOWN, M.dense_gate, sff, n, M.o_buf, H);
        for (int t = 0; t < n; t++) {
            const float *ht = M.h_buf + (size_t)t * H;
            float sg = 1.0f;
            if (L->shexp_gate_inp) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < H; i += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(ht + i),     vld1q_f32(L->shexp_gate_inp + i));
                    a1 = vfmaq_f32(a1, vld1q_f32(ht + i + 4), vld1q_f32(L->shexp_gate_inp + i + 4));
                }
                sg = 1.0f / (1.0f + expf(-vaddvq_f32(vaddq_f32(a0, a1))));
            }
            float32x4_t vsg = vdupq_n_f32(sg);
            float *mt = M.moe_out + (size_t)t * H;
            const float *ot = M.o_buf + (size_t)t * H;
            for (int i = 0; i < H; i += 4) {
                vst1q_f32(mt + i, vfmaq_f32(vld1q_f32(mt + i), vld1q_f32(ot + i), vsg));
            }
        }
    }
}

typedef struct {
    float       *x_dst;
    const float *npu_xb;
    const float *cpu_moe;
    int          n_elems;
    int          delta_mode; // 0: x_dst = npu_xb + cpu_moe; 1: x_dst += npu_xb + cpu_moe
} V2MergeCtx;

static void v2_merge_npu_task(int tid, int nt, void *p) {
    V2MergeCtx *c = (V2MergeCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    if (c->npu_xb) {
        uintptr_t a = (uintptr_t)(c->npu_xb + i0) & ~(uintptr_t)63;
        uintptr_t end = ((uintptr_t)(c->npu_xb + i1) + 63) & ~(uintptr_t)63;
        for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
        __asm__ volatile("dsb sy" ::: "memory");
        int i = i0;
        if (c->delta_mode) {
            for (; i + 4 <= i1; i += 4) {
                float32x4_t sum = vaddq_f32(vld1q_f32(c->npu_xb + i), vld1q_f32(c->cpu_moe + i));
                vst1q_f32(c->x_dst + i, vaddq_f32(vld1q_f32(c->x_dst + i), sum));
            }
            for (; i < i1; i++) c->x_dst[i] += c->npu_xb[i] + c->cpu_moe[i];
        } else {
            for (; i + 4 <= i1; i += 4) {
                vst1q_f32(c->x_dst + i, vaddq_f32(vld1q_f32(c->npu_xb + i), vld1q_f32(c->cpu_moe + i)));
            }
            for (; i < i1; i++) c->x_dst[i] = c->npu_xb[i] + c->cpu_moe[i];
        }
    } else {
        int i = i0;
        for (; i + 4 <= i1; i += 4) {
            vst1q_f32(c->x_dst + i, vaddq_f32(vld1q_f32(c->x_dst + i), vld1q_f32(c->cpu_moe + i)));
        }
        for (; i < i1; i++) c->x_dst[i] += c->cpu_moe[i];
    }
}

void tripi_v2_moe_merge_npu_xb(int n, const float *npu_xb_va) {
    V2MergeCtx c = { M.x_buf, npu_xb_va, M.moe_out, n * M.spec.H, 0 };
    if (c.n_elems >= 4096 && P.nt > 1) v2_parallel(v2_merge_npu_task, &c);
    else v2_merge_npu_task(0, 1, &c);
}

void tripi_v2_moe_merge_npu_delta(int n, const float *npu_delta_va) {
    V2MergeCtx c = { M.x_buf, npu_delta_va, M.moe_out, n * M.spec.H, 1 };
    if (c.n_elems >= 4096 && P.nt > 1) v2_parallel(v2_merge_npu_task, &c);
    else v2_merge_npu_task(0, 1, &c);
}

void tripi_v2_moe_merge_npu_delta_layer(int layer, int n, const float *npu_delta_va) {
    if (!M.active || layer < 0 || layer >= M.spec.nl || n <= 0) return;
    const TriPiMoeLayer *L = &M.layers[layer];
    if (!L->ffn_res_hs || !L->ffn_res_s) {
        tripi_v2_moe_merge_npu_delta(n, npu_delta_va);
        return;
    }
    const int H = M.spec.H;
    const int n_elems = n * H;
    if (npu_delta_va) {
        tripi_v2_npu_inval((void *)npu_delta_va, (size_t)n_elems * sizeof(float));
    }
    for (int t = 0; t < n; t++) {
        float *xt = M.x_buf + (size_t)t * H;
        const float *mt = M.moe_out + (size_t)t * H;
        const float *nt = npu_delta_va ? (npu_delta_va + (size_t)t * H) : NULL;
        for (int i = 0; i < H; i += 4) {
            float32x4_t m = nt ? vaddq_f32(vld1q_f32(mt + i), vld1q_f32(nt + i)) : vld1q_f32(mt + i);
            float32x4_t v = vfmaq_f32(vmulq_f32(m, vld1q_f32(L->ffn_res_hs + i)),
                                      vld1q_f32(xt + i), vld1q_f32(L->ffn_res_s + i));
            if (L->ffn_res_b) v = vaddq_f32(v, vld1q_f32(L->ffn_res_b + i));
            vst1q_f32(xt + i, v);
        }
    }
}

typedef struct {
    float       *x_dst;
    const float *npu_delta;
    const float *cpu_moe;
    int          n_elems;
    int          g_fold;
} V2MergeFoldedCtx;

static void v2_merge_npu_folded_task(int tid, int nt, void *p) {
    V2MergeFoldedCtx *c = (V2MergeFoldedCtx *)p;
    int i0 = (((c->n_elems / 16) * tid) / nt) * 16;
    int i1 = (tid == nt - 1) ? c->n_elems : ((((c->n_elems / 16) * (tid + 1)) / nt) * 16);
    if (i0 >= i1) return;
    for (int g = 0; g < c->g_fold; g++) {
        const float *bank = c->npu_delta + (size_t)g * (size_t)c->n_elems;
        uintptr_t a   = (uintptr_t)(bank + i0) & ~(uintptr_t)63;
        uintptr_t end = ((uintptr_t)(bank + i1) + 63) & ~(uintptr_t)63;
        for (uintptr_t p0 = a; p0 < end; p0 += 64) __asm__ volatile("dc civac, %0" :: "r"(p0) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
    int i = i0;
    for (; i + 4 <= i1; i += 4) {
        float32x4_t acc = vaddq_f32(vld1q_f32(c->x_dst + i), vld1q_f32(c->cpu_moe + i));
        for (int g = 0; g < c->g_fold; g++) {
            acc = vaddq_f32(acc, vld1q_f32(c->npu_delta + (size_t)g * (size_t)c->n_elems + i));
        }
        vst1q_f32(c->x_dst + i, acc);
    }
    for (; i < i1; i++) {
        float acc = c->x_dst[i] + c->cpu_moe[i];
        for (int g = 0; g < c->g_fold; g++) acc += c->npu_delta[(size_t)g * (size_t)c->n_elems + i];
        c->x_dst[i] = acc;
    }
}

void tripi_v2_moe_merge_npu_delta_folded(int n, int g_fold, const float *npu_delta_va) {
    if (!npu_delta_va || g_fold <= 1) {
        tripi_v2_moe_merge_npu_delta(n, npu_delta_va);
        return;
    }
    V2MergeFoldedCtx c = { M.x_buf, npu_delta_va, M.moe_out, n * M.spec.H, g_fold };
    if (c.n_elems >= 4096 && P.nt > 1) v2_parallel(v2_merge_npu_folded_task, &c);
    else v2_merge_npu_folded_task(0, 1, &c);
}

void tripi_v2_moe_get_last_x(int n, float *out_x_raw, float *out_h_norm) {
    if (!M.active || !M.x_buf) return;
    int eff_n = (M.last_chunk_n > 0 && (n <= 0 || n > M.last_chunk_n)) ? M.last_chunk_n : n;
    if (eff_n < 1) eff_n = 1;
    if (eff_n > M.max_pf) eff_n = M.max_pf;
    const TriPiMoeSpec *s = &M.spec;
    const float *xl = M.x_buf + (size_t)(eff_n - 1) * s->H;
    if (out_x_raw) memcpy(out_x_raw, xl, (size_t)s->H * sizeof(float));
    if (out_h_norm) v2_rmsnorm(xl, s->out_norm, s->H, s->eps, out_h_norm);
}

// ============================================================================
// Track 2A / Watch Your Norms / SoloSpec / Bounded-KV / Multi-Row Verify APIs
// ============================================================================
void tripi_v2_moe_set_routing(int topk_override, int wyn_mode, float global_alpha,
                              int shared_block_routing, int skip_stride) {
    M.topk_override = topk_override;
    M.wyn_mode = wyn_mode;
    M.global_alpha = global_alpha;
    M.shared_block_routing = shared_block_routing;
    M.skip_stride = skip_stride;
}

void tripi_v2_moe_set_bounded_kv(int window, int sinks) {
    if (!M.active) {
        V2_MOE_NEXT_KV_WIN   = (window > 0) ? window : 0;
        V2_MOE_NEXT_KV_SINKS = (sinks > 0 && sinks < window) ? sinks : 0;
        return;
    }
    const int eff_win   = (window > 0) ? window : 0;
    const int eff_sinks = (sinks > 0 && sinks < eff_win) ? sinks : 0;
    int new_phys = M.spec.tmax, new_ring = 0, new_rsinks = 0;
    v2_moe_compute_kv_layout(M.spec.tmax, M.max_pf, eff_win, eff_sinks, &new_phys, &new_ring, &new_rsinks);
    if (new_phys != M.kv_phys_cap || new_ring != M.kv_ring_cap || new_rsinks != M.kv_ring_sinks) {
        (void)v2_moe_realloc_kv_caches(M.kv_type, eff_win, eff_sinks);
    } else {
        M.kv_window = eff_win;
        M.kv_sinks  = eff_sinks;
        v2_moe_kv_page_invalidate_all();
        if (M.kv_page.mode != V2_KV_PAGE_MODE_OFF) {
            M.kv_page.model_eligible = v2_moe_kv_page_check_model_eligible();
        }
    }
}

void tripi_v2_moe_set_gpu_shexp(TriPiGpuShexpSubmitFn submit_fn, TriPiGpuShexpWaitAddFn wait_add_fn, int min_m, int max_m) {
    M.gpu_sh_submit = submit_fn;
    M.gpu_sh_wait_add = wait_add_fn;
    M.gpu_sh_min_m = (min_m > 0) ? min_m : 1;
    M.gpu_sh_max_m = (max_m > 0) ? max_m : 512;
}

void tripi_v2_moe_reset_prof(void) {
    memset(&M.prof, 0, sizeof(M.prof));
}

void tripi_v2_moe_get_prof(TriPiMoeProf *out) {
    if (out) *out = M.prof;
}

void tripi_v2_moe_set_aux_layers(const int32_t *layer_ids, int n_aux) {
    if (!M.active) return;
    if (n_aux < 0) n_aux = 0;
    if (n_aux > 16) n_aux = 16;
    M.n_aux = n_aux;
    for (int i = 0; i < n_aux; i++) M.aux_layers[i] = layer_ids[i];
    if (n_aux > 0 && !M.aux_buf) {
        M.aux_buf = (float *)v2_aligned_alloc((size_t)M.max_pf * 16 * M.spec.H * sizeof(float));
    }
}

int tripi_v2_moe_get_aux(float *out_aux, int n_rows) {
    if (!M.active || M.n_aux <= 0 || !M.aux_buf || n_rows <= 0) return 0;
    if (n_rows > M.max_pf) n_rows = M.max_pf;
    memcpy(out_aux, M.aux_buf, (size_t)n_rows * M.n_aux * M.spec.H * sizeof(float));
    return n_rows;
}

void tripi_v2_moe_snapshot_state(void) {
    if (!M.active) return;
    const TriPiMoeSpec *s = &M.spec;
    const int nl_mem = v2_moe_nl_mem();
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)M.shortconv_k_state * (size_t)s->H * sizeof(float);
    const size_t conv3_sz = (size_t)M.cca_state_floats * sizeof(float);
    if (!M.conv_snap) M.conv_snap = (float **)calloc((size_t)nl_mem, sizeof(float *));
    if (!M.gdn_snap)  M.gdn_snap  = (float **)calloc((size_t)nl_mem, sizeof(float *));
    if (!M.conv_snap || !M.gdn_snap) {
        M_STREAM_LAST_ERR = -12;
        return;
    }
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (M.layers[pl].is_conv == 1 && M.conv_state[l]) {
            if (!M.conv_snap[l]) M.conv_snap[l] = (float *)v2_aligned_alloc(conv1_sz);
            if (!M.conv_snap[l]) { M_STREAM_LAST_ERR = -12; return; }
            memcpy(M.conv_snap[l], M.conv_state[l], conv1_sz);
        } else if (M.layers[pl].is_conv == 3 && M.conv_state[l]) {
            if (!M.conv_snap[l]) M.conv_snap[l] = (float *)v2_aligned_alloc(conv3_sz);
            if (!M.conv_snap[l]) { M_STREAM_LAST_ERR = -12; return; }
            memcpy(M.conv_snap[l], M.conv_state[l], conv3_sz);
        } else if (M.layers[pl].is_conv == 2) {
            if (M.conv_state[l] && conv2_sz > 0) {
                if (!M.conv_snap[l]) M.conv_snap[l] = (float *)v2_aligned_alloc(conv2_sz);
                if (!M.conv_snap[l]) { M_STREAM_LAST_ERR = -12; return; }
                memcpy(M.conv_snap[l], M.conv_state[l], conv2_sz);
            }
            if (M.gdn_state[l] && gdn_sz > 0) {
                // Zero-copy double-buffering: allocate & fault gdn_snap ONCE, keep gdn_state immutable during verify!
                if (!M.gdn_snap[l]) {
                    M.gdn_snap[l] = (float *)v2_aligned_alloc(gdn_sz);
                    if (!M.gdn_snap[l]) { M_STREAM_LAST_ERR = -12; return; }
                    memset(M.gdn_snap[l], 0, gdn_sz);
                }
            }
        }
    }
    M.gdn_spec_active = 1;
    M.gdn_spec_written = 0;
    M.next_verify_keep_rows = 0;
    M.spec_keep_rows = 0;
    M.spec_exact_replay = 0;
    v2_moe_kv_page_invalidate_all();
}

void tripi_v2_moe_restore_state(void) {
    if (!M.active) return;
    const TriPiMoeSpec *s = &M.spec;
    const int nl_mem = v2_moe_nl_mem();
    const int gdn_c = (s->gdn_nv > 0) ? (2 * s->gdn_nk * s->gdn_dk + s->gdn_nv * s->gdn_dv) : 0;
    const size_t gdn_sz = (s->gdn_nv > 0) ? ((size_t)s->gdn_nv * s->gdn_dk * s->gdn_dv * sizeof(float)) : 0;
    const size_t conv2_sz = (s->gdn_nv > 0 && s->gdn_dconv > 1) ? ((size_t)(s->gdn_dconv - 1) * gdn_c * sizeof(float)) : 0;
    const size_t conv1_sz = (size_t)M.shortconv_k_state * (size_t)s->H * sizeof(float);
    const size_t conv3_sz = (size_t)M.cca_state_floats * sizeof(float);
    for (int l = 0; l < nl_mem; l++) {
        const int pl = v2_moe_phys_layer(l);
        if (M.layers[pl].is_conv == 1 && M.conv_state[l] && M.conv_snap && M.conv_snap[l]) {
            memcpy(M.conv_state[l], M.conv_snap[l], conv1_sz);
        } else if (M.layers[pl].is_conv == 3 && M.conv_state[l] && M.conv_snap && M.conv_snap[l]) {
            memcpy(M.conv_state[l], M.conv_snap[l], conv3_sz);
        } else if (M.layers[pl].is_conv == 2) {
            if (M.conv_state[l] && M.conv_snap && M.conv_snap[l]) memcpy(M.conv_state[l], M.conv_snap[l], conv2_sz);
            if (!M.gdn_spec_active && M.gdn_state[l] && M.gdn_snap && M.gdn_snap[l]) {
                memcpy(M.gdn_state[l], M.gdn_snap[l], gdn_sz);
            }
        }
    }
    M.gdn_spec_written = 0;
    M.next_verify_keep_rows = 0;
    M.spec_keep_rows = 0;
    M.spec_exact_replay = 0;
    v2_moe_kv_page_invalidate_all();
}

typedef struct {
    const TriPiMoeLayer *L;
    int                  layer, n, NK, NV, DK, DV, C;
    const float         *qkv, *alpha, *beta;
    const int32_t       *node_path; // optional [n] tree node indices; NULL => 0..n-1
    _Atomic int          next_hv;
} V2GdnReplayCtx;

static void v2_gdn_state_replay_task(int tid, int nt, void *p) {
    (void)tid; (void)nt;
    V2GdnReplayCtx *c = (V2GdnReplayCtx *)p;
    const TriPiMoeLayer *L = c->L;
    const int NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C, n = c->n;
    float *S_base = M.gdn_state[c->layer];
    while (1) {
        int hv = atomic_fetch_add_explicit(&c->next_hv, 1, memory_order_relaxed);
        if (hv >= NV) break;
        const int hk = hv % NK;
        float *S = S_base + (size_t)hv * DK * DV;
        const float ssm_a = L->ssm_a[hv];
        const float dt_b  = L->ssm_dt_bias[hv];
        for (int s_idx = 0; s_idx < n; s_idx++) {
            const int t = c->node_path ? c->node_path[s_idx] : s_idx;
            const float *k = c->qkv + (size_t)t * C + (size_t)(NK + hk) * DK;
            const float *v = c->qkv + (size_t)t * C + (size_t)(2 * NK) * DK + (size_t)hv * DV;
            float a_in = c->alpha[(size_t)t * NV + hv] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
            float decay = expf(ssm_a * sp);
            float beta = 1.0f / (1.0f + expf(-c->beta[(size_t)t * NV + hv]));
            float32x4_t vdec = vdupq_n_f32(decay);
            for (int r = 0; r < DV; r++) {
                float *Sr = S + (size_t)r * DK;
                float32x4_t sk = vdupq_n_f32(0.0f);
                for (int j = 0; j < DK; j += 4) {
                    sk = vfmaq_f32(sk, vld1q_f32(Sr + j), vld1q_f32(k + j));
                }
                const float delta = (v[r] - decay * vaddvq_f32(sk)) * beta;
                const float32x4_t vd = vdupq_n_f32(delta);
                for (int j = 0; j < DK; j += 4) {
                    vst1q_f32(Sr + j, vfmaq_f32(vmulq_f32(vld1q_f32(Sr + j), vdec), vd, vld1q_f32(k + j)));
                }
            }
        }
    }
}

void tripi_v2_moe_set_next_verify_keep_rows(int keep_rows) {
    if (!M.active) return;
    if (keep_rows >= 2) {
        M.next_verify_keep_rows = keep_rows;
    } else if (keep_rows < 0) {
        M.next_verify_keep_rows = TRIPI_SPEC_MOE_KEEP_EXACT_REPLAY;
    } else {
        M.next_verify_keep_rows = 0;
    }
}

void tripi_v2_moe_verify_batch(const int32_t *ids, int M_tok, int pos0,
                               int32_t *out_argmax, float *out_h_norm_opt) {
    const TriPiMoeSpec *s = &M.spec;
    int req_keep = M.next_verify_keep_rows;
    M.next_verify_keep_rows = 0;
    if (!M.active || M_tok <= 0) {
        M.spec_keep_rows = 0;
        M.spec_exact_replay = 0;
        return;
    }
    if (M_tok > M.max_pf) M_tok = M.max_pf;
    int sc_rc = v2_ensure_spec_capture(M_tok);
    if (sc_rc < 0) {
        M_STREAM_LAST_ERR = -12;
        M.spec_keep_rows = 0;
        M.spec_exact_replay = 0;
        return;
    }
    M.spec_capture = (sc_rc > 0) ? 1 : 0;
    M.in_verify = 1;
    M.spec_exact_replay = (req_keep < 0) ? 1 : 0;
    M.spec_keep_rows = (s->NE > 0 && req_keep >= 2 && req_keep < M_tok) ? req_keep : 0;
    double t_vb0 = v2_now_ms();
    v2_moe_forward_chunk(ids, M_tok, pos0);
    M.prof.verify_body_s += (v2_now_ms() - t_vb0) * 1e-3;
    M.spec_keep_rows = 0;
    M.spec_exact_replay = 0;
    M.in_verify = 0;
    M.spec_capture = 0;
    if (M_STREAM_LAST_ERR != 0) {
        if (out_argmax) {
            for (int i = 0; i < M_tok; i++) out_argmax[i] = -1;
        }
        return;
    }
    // Capture post-last-layer aux if requested (l == nl_mem; LoopRes already captured inside v2_moe_forward_chunk)
    if (!M.loopres_active && M.n_aux > 0 && M.aux_buf) {
        const int nl_end = v2_moe_nl_mem();
        for (int ai = 0; ai < M.n_aux; ai++) {
            if (M.aux_layers[ai] == nl_end) {
                for (int t = 0; t < M_tok; t++) {
                    memcpy(M.aux_buf + ((size_t)t * M.n_aux + ai) * s->H,
                           M.x_buf + (size_t)t * s->H, (size_t)s->H * sizeof(float));
                }
            }
        }
    }
    // Norm all M_tok output rows into M.h_buf
    for (int t = 0; t < M_tok; t++) {
        v2_rmsnorm(M.x_buf + (size_t)t * s->H, s->out_norm, s->H, s->eps, M.h_buf + (size_t)t * s->H);
    }
    if (out_h_norm_opt) {
        memcpy(out_h_norm_opt, M.h_buf, (size_t)M_tok * s->H * sizeof(float));
    }
    if (out_argmax) {
        double t_vh0 = v2_now_ms();
        const float *h_in = M.h_buf;
        if (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_OUTPUT)) {
            v2_hdmd_transform_batch(M.h_buf, M.hdmd_buf, M_tok, s->H, 0, 0, 0);
            h_in = M.hdmd_buf;
        }
        v2_run_head_batch_argmax(s->output_w, s->output_type, s->vocab, s->H, h_in, M_tok, out_argmax);
        M.prof.verify_head_s += (v2_now_ms() - t_vh0) * 1e-3;
    }
}

void tripi_v2_moe_commit_spec_state(const int32_t *accepted_ids, int pos0, int n_acc, int M_verified) {
    if (!M.active) return;
    v2_moe_kv_page_invalidate_all();
    const TriPiMoeSpec *s = &M.spec;
    const int nl_mem = v2_moe_nl_mem();
    if (n_acc >= M_verified) {
        M.prof.commit_full_accept++;
        // Full acceptance: O(1) swap committed <-> speculative GDN buffers (0 bytes copied!)
        if (M.gdn_spec_active && M.gdn_spec_written && M.gdn_snap) {
            for (int l = 0; l < nl_mem; l++) {
                const int pl = v2_moe_phys_layer(l);
                if (M.layers[pl].is_conv == 2 && M.gdn_state[l] && M.gdn_snap[l]) {
                    float *tmp = M.gdn_state[l];
                    M.gdn_state[l] = M.gdn_snap[l];
                    M.gdn_snap[l] = tmp;
                }
            }
        }
        M.gdn_spec_active = 0;
        M.gdn_spec_written = 0;
        return;
    }
    int has_rec = 0;
    for (int l = 0; l < s->nl; l++) if (M.layers[l].is_conv >= 1) { has_rec = 1; break; }
    if (!has_rec) {
        M.gdn_spec_active = 0;
        M.gdn_spec_written = 0;
        return; // Pure GQA models (Qwen3-30B-A3B, SmallThinker) need ZERO rollback work!
    }
    tripi_v2_moe_restore_state();
    M.gdn_spec_active = 0;
    M.gdn_spec_written = 0;
    if (n_acc <= 0) return;
    if (M_verified <= M.spec_cap && M.spec_conv_in) {
        M.prof.commit_fast_replay++;
        // Ultra-fast (~1.5 ms) exact state-only replay using cached pre-recurrence projections!
        const int H = s->H;
        const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
        const int gdn_c = (NV > 0) ? (2 * NK * DK + NV * DV) : 0;
        for (int l = 0; l < nl_mem; l++) {
            const TriPiMoeLayer *L = &M.layers[v2_moe_phys_layer(l)];
            if (L->is_conv == 1 && M.spec_conv_in[l]) {
                const int k_st = M.shortconv_k_state;
                for (int t = 0; t < n_acc; t++) {
                    const float *bcg = M.spec_conv_in[l] + (size_t)t * (3 * H);
                    const float *bv = bcg, *gv = bcg + 2 * H;
                    for (int k = 0; k + 1 < k_st; k++) {
                        memcpy(M.conv_state[l] + (size_t)k * H, M.conv_state[l] + (size_t)(k + 1) * H, (size_t)H * sizeof(float));
                    }
                    float *st_last = M.conv_state[l] + (size_t)(k_st - 1) * H;
                    for (int d = 0; d < H; d += 4) {
                        vst1q_f32(st_last + d, vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d)));
                    }
                }
            } else if (L->is_conv == 3 && M.zaya_spec_qk && M.zaya_spec_qk[l]) {
                const int n_qk = M.cca_qk_dim, v_half = M.cca_v_half;
                float *hist0 = M.conv_state[l];
                float *hist1 = hist0 + n_qk;
                float *v_st  = hist1 + n_qk;
                if (n_acc >= 2) {
                    memcpy(hist0, M.zaya_spec_qk[l] + (size_t)(n_acc - 2) * n_qk, (size_t)n_qk * sizeof(float));
                    memcpy(hist1, M.zaya_spec_qk[l] + (size_t)(n_acc - 1) * n_qk, (size_t)n_qk * sizeof(float));
                } else {
                    memcpy(hist0, hist1, (size_t)n_qk * sizeof(float));
                    memcpy(hist1, M.zaya_spec_qk[l], (size_t)n_qk * sizeof(float));
                }
                memcpy(v_st, M.zaya_spec_vdel[l] + (size_t)(n_acc - 1) * v_half, (size_t)v_half * sizeof(float));
            } else if (L->is_conv == 2 && M.spec_conv_in[l] && M.spec_gdn_qkv[l]) {
                // Shift 3-row conv_state by n_acc raw rows
                float *cs0 = M.conv_state[l];
                float *cs1 = cs0 + gdn_c;
                float *cs2 = cs1 + gdn_c;
                for (int t = 0; t < n_acc; t++) {
                    const float *raw = M.spec_conv_in[l] + (size_t)t * gdn_c;
                    memcpy(cs0, cs1, (size_t)gdn_c * sizeof(float));
                    memcpy(cs1, cs2, (size_t)gdn_c * sizeof(float));
                    memcpy(cs2, raw, (size_t)gdn_c * sizeof(float));
                }
                // Replay ONLY the exact GDN state recurrence across 8x A720 threads!
                V2GdnReplayCtx rc;
                rc.L = L; rc.layer = l; rc.n = n_acc; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
                rc.qkv = M.spec_gdn_qkv[l]; rc.alpha = M.spec_gdn_alpha[l]; rc.beta = M.spec_gdn_beta[l];
                rc.node_path = NULL;
                atomic_store(&rc.next_hv, 0);
                v2_parallel(v2_gdn_state_replay_task, &rc);
            }
        }
        return;
    }
    M.prof.commit_full_fallback++;
    if (accepted_ids) v2_moe_forward_chunk(accepted_ids, n_acc, pos0);
}

void tripi_v2_moe_commit_spec_path(const int32_t *node_path, int pos0, int path_len) {
    if (!M.active || !node_path || path_len <= 0) return;
    v2_moe_kv_page_invalidate_all();
    const TriPiMoeSpec *s = &M.spec;
    const int nl_mem = v2_moe_nl_mem();
    const size_t kv_rb = v2_kv_row_bytes(s->NKV, s->HD, M.kv_type);
    const int NK = s->gdn_nk, NV = s->gdn_nv, DK = s->gdn_dk, DV = s->gdn_dv;
    const int gdn_c = (NV > 0) ? (2 * NK * DK + NV * DV) : 0;

    // Verify if node_path[j] >= j for safe in-place KV compaction.
    int safe_inplace = 1;
    for (int j = 0; j < path_len; j++) {
        if (node_path[j] < j) { safe_inplace = 0; break; }
    }
    uint8_t *kv_tmp = NULL;
    if (!safe_inplace) {
        kv_tmp = (uint8_t *)v2_aligned_alloc((size_t)2 * (size_t)path_len * kv_rb);
        if (!kv_tmp) {
            M_STREAM_LAST_ERR = -12;
            return;
        }
    }

    // Restore conv_state from snapshot only if an active snapshot exists; tree verify leaves conv_state/gdn_state immutable.
    if (M.gdn_spec_active) {
        tripi_v2_moe_restore_state();
        M.gdn_spec_active = 0;
        M.gdn_spec_written = 0;
    }

    for (int l = 0; l < nl_mem; l++) {
        const TriPiMoeLayer *L = &M.layers[v2_moe_phys_layer(l)];
        if (v2_moe_layer_has_kv(L->is_conv) && M.k_cache[l] && M.v_cache[l]) {
            const int rcap = v2_moe_layer_rcap(L);
            const int rsinks = v2_moe_layer_rsinks(L);
            if (safe_inplace) {
                for (int j = 0; j < path_len; j++) {
                    const int src = node_path[j];
                    if (src == j) continue;
                    const int pd = v2_kv_phys_pos(pos0 + j, rcap, rsinks);
                    const int ps = v2_kv_phys_pos(pos0 + src, rcap, rsinks);
                    memcpy(M.k_cache[l] + (size_t)pd * kv_rb, M.k_cache[l] + (size_t)ps * kv_rb, kv_rb);
                    memcpy(M.v_cache[l] + (size_t)pd * kv_rb, M.v_cache[l] + (size_t)ps * kv_rb, kv_rb);
                }
            } else if (kv_tmp) {
                uint8_t *ktmp = kv_tmp;
                uint8_t *vtmp = kv_tmp + (size_t)path_len * kv_rb;
                for (int j = 0; j < path_len; j++) {
                    const int src = node_path[j];
                    const int ps = v2_kv_phys_pos(pos0 + src, rcap, rsinks);
                    memcpy(ktmp + (size_t)j * kv_rb, M.k_cache[l] + (size_t)ps * kv_rb, kv_rb);
                    memcpy(vtmp + (size_t)j * kv_rb, M.v_cache[l] + (size_t)ps * kv_rb, kv_rb);
                }
                for (int j = 0; j < path_len; j++) {
                    const int pd = v2_kv_phys_pos(pos0 + j, rcap, rsinks);
                    memcpy(M.k_cache[l] + (size_t)pd * kv_rb, ktmp + (size_t)j * kv_rb, kv_rb);
                    memcpy(M.v_cache[l] + (size_t)pd * kv_rb, vtmp + (size_t)j * kv_rb, kv_rb);
                }
            }
            if (L->is_conv == 3 && M.zaya_spec_qk && M.zaya_spec_qk[l]) {
                const int n_qk = M.cca_qk_dim, v_half = M.cca_v_half;
                float *hist0 = M.conv_state[l];
                float *hist1 = hist0 + n_qk;
                float *v_st  = hist1 + n_qk;
                for (int j = 0; j < path_len; j++) {
                    const int u = node_path[j];
                    if (u < 0 || u >= V2_SPEC_MAX_M) continue;
                    memcpy(hist0, hist1, (size_t)n_qk * sizeof(float));
                    memcpy(hist1, M.zaya_spec_qk[l] + (size_t)u * n_qk, (size_t)n_qk * sizeof(float));
                    memcpy(v_st,  M.zaya_spec_vdel[l] + (size_t)u * v_half, (size_t)v_half * sizeof(float));
                }
            }
        } else if (L->is_conv == 1 && M.spec_conv_in && M.spec_conv_in[l]) {
            const int H = s->H, k_st = M.shortconv_k_state;
            for (int j = 0; j < path_len; j++) {
                const int u = node_path[j];
                if (u < 0 || u >= M.spec_cap) continue;
                const float *bcg = M.spec_conv_in[l] + (size_t)u * (3 * H);
                const float *bv = bcg, *gv = bcg + 2 * H;
                for (int k = 0; k + 1 < k_st; k++) {
                    memcpy(M.conv_state[l] + (size_t)k * H, M.conv_state[l] + (size_t)(k + 1) * H, (size_t)H * sizeof(float));
                }
                float *st_last = M.conv_state[l] + (size_t)(k_st - 1) * H;
                for (int d = 0; d < H; d += 4) {
                    vst1q_f32(st_last + d, vmulq_f32(vld1q_f32(bv + d), vld1q_f32(gv + d)));
                }
            }
        } else if (L->is_conv == 2 && M.spec_conv_in && M.spec_conv_in[l] && M.spec_gdn_qkv && M.spec_gdn_qkv[l]) {
            float *cs0 = M.conv_state[l];
            float *cs1 = cs0 + gdn_c;
            float *cs2 = cs1 + gdn_c;
            for (int j = 0; j < path_len; j++) {
                const int u = node_path[j];
                if (u < 0 || u >= M.spec_cap) continue;
                const float *raw = M.spec_conv_in[l] + (size_t)u * gdn_c;
                memcpy(cs0, cs1, (size_t)gdn_c * sizeof(float));
                memcpy(cs1, cs2, (size_t)gdn_c * sizeof(float));
                memcpy(cs2, raw, (size_t)gdn_c * sizeof(float));
            }
            V2GdnReplayCtx rc;
            rc.L = L; rc.layer = l; rc.n = path_len; rc.NK = NK; rc.NV = NV; rc.DK = DK; rc.DV = DV; rc.C = gdn_c;
            rc.qkv = M.spec_gdn_qkv[l]; rc.alpha = M.spec_gdn_alpha[l]; rc.beta = M.spec_gdn_beta[l];
            rc.node_path = node_path;
            atomic_store(&rc.next_hv, 0);
            if (P.initialized && P.nt > 1) v2_parallel(v2_gdn_state_replay_task, &rc);
            else                           v2_gdn_state_replay_task(0, 1, &rc);
        }
    }
    free(kv_tmp);
}

// ============================================================================
// Fast 8-Core NEON Row Dequant / BF16 -> Q8_0 Utilities
// ============================================================================
static inline void v2_f32_row_to_q8_0(const float *x, int K, int8_t *q_out, uint16_t *d_out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32;
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xb + i)));
        }
        float amax = vmaxvq_f32(vm);
        __fp16 dh = (__fp16)(amax / 127.0f);
        float df = (float)dh;
        float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        uint16_t du;
        memcpy(&du, &dh, 2);
        d_out[b] = du;
        int8_t *qb = q_out + (size_t)b * 32;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * inv);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
    }
}

static inline void v2_f32_row_to_q8_0_f32s(const float *x, int K, int8_t *q_out, float *d_out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32;
        float32x4_t vm = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            vm = vmaxq_f32(vm, vabsq_f32(vld1q_f32(xb + i)));
        }
        float amax = vmaxvq_f32(vm);
        float df = amax / 127.0f;
        float inv = (df > 1e-30f) ? (1.0f / df) : 0.0f;
        d_out[b] = df;
        int8_t *qb = q_out + (size_t)b * 32;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * inv);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            qb[i] = (int8_t)v;
        }
    }
}

typedef struct {
    const uint8_t  *src;
    const uint16_t *bf16_src;
    const int32_t  *row_ids;
    int             type, n_rows, K, mode; // 0=f32, 1=ggml->q8(f16s), 2=bf16->q8(f16s), 3=ggml->q8(f32s)
    size_t          rb;
    float          *out_f32;
    int8_t         *out_q;
    uint16_t       *out_d;
    float          *out_d_f32;
    _Atomic int     err;
} V2RowConvCtx;

static void v2_row_conv_task(int tid, int nt, void *p) {
    V2RowConvCtx *c = (V2RowConvCtx *)p;
    const int K = c->K, nb = K / 32;
    int r0 = (int)(((int64_t)c->n_rows * tid) / nt);
    int r1 = (int)(((int64_t)c->n_rows * (tid + 1)) / nt);
    if (r0 >= r1) return;
    float stk_tmp[4096];
    float *heap_tmp = NULL;
    float *tmp = NULL;
    if (c->mode != 0) {
        if (K <= 4096) {
            tmp = stk_tmp;
        } else {
            heap_tmp = (float *)malloc((size_t)K * sizeof(float));
            if (!heap_tmp) {
                atomic_store(&c->err, -1);
                return;
            }
            tmp = heap_tmp;
        }
    }
    for (int i = r0; i < r1; i++) {
        int sr = c->row_ids ? c->row_ids[i] : i;
        if (c->mode == 0) {
            tripi_dequant_row(c->src + (size_t)sr * c->rb, c->type, K, c->out_f32 + (size_t)i * K);
        } else if (c->mode == 1) {
            tripi_dequant_row(c->src + (size_t)sr * c->rb, c->type, K, tmp);
            v2_f32_row_to_q8_0(tmp, K, c->out_q + (size_t)i * K, c->out_d + (size_t)i * nb);
        } else if (c->mode == 3) {
            tripi_dequant_row(c->src + (size_t)sr * c->rb, c->type, K, tmp);
            v2_f32_row_to_q8_0_f32s(tmp, K, c->out_q + (size_t)i * K, c->out_d_f32 + (size_t)i * nb);
        } else {
            const uint16_t *bs = c->bf16_src + (size_t)sr * K;
            for (int j = 0; j < K; j++) {
                uint32_t u = ((uint32_t)bs[j]) << 16;
                memcpy(&tmp[j], &u, 4);
            }
            v2_f32_row_to_q8_0(tmp, K, c->out_q + (size_t)i * K, c->out_d + (size_t)i * nb);
        }
    }
    free(heap_tmp);
}

int tripi_v2_row_type_supported(int ggml_type, int K) {
    return tripi_ggml_row_type_supported(ggml_type, K);
}

void tripi_v2_dequant_rows_f32(const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, float *out_f32) {
    V2RowConvCtx c = { src, NULL, row_ids, type, n_rows, K, 0, tripi_ggml_row_bytes(type, K), out_f32, NULL, NULL, NULL, 0 };
    if (n_rows >= 32 && P.nt > 1) v2_parallel(v2_row_conv_task, &c);
    else v2_row_conv_task(0, 1, &c);
}

int tripi_v2_dequant_rows_to_q8(const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d) {
    if (!src || !out_q || !out_d || n_rows <= 0 || K <= 0 || (K % 32) != 0 ||
        !tripi_ggml_row_type_supported(type, K)) return -1;
    V2RowConvCtx c = { src, NULL, row_ids, type, n_rows, K, 1, tripi_ggml_row_bytes(type, K), NULL, out_q, out_d, NULL, 0 };
    if (n_rows >= 32 && P.nt > 1) v2_parallel(v2_row_conv_task, &c);
    else v2_row_conv_task(0, 1, &c);
    return atomic_load(&c.err);
}

int tripi_v2_dequant_rows_to_q8_f32s(const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, int8_t *out_q, float *out_d) {
    if (!src || !out_q || !out_d || n_rows <= 0 || K <= 0 || (K % 32) != 0 ||
        !tripi_ggml_row_type_supported(type, K)) return -1;
    V2RowConvCtx c = { src, NULL, row_ids, type, n_rows, K, 3, tripi_ggml_row_bytes(type, K), NULL, out_q, NULL, out_d, 0 };
    if (n_rows >= 32 && P.nt > 1) v2_parallel(v2_row_conv_task, &c);
    else v2_row_conv_task(0, 1, &c);
    return atomic_load(&c.err);
}

int tripi_v2_bf16_to_q8(const uint16_t *src, const int32_t *row_ids, int n_rows, int K, int8_t *out_q, uint16_t *out_d) {
    if (!src || !out_q || !out_d || n_rows <= 0 || K <= 0 || (K % 32) != 0) return -1;
    V2RowConvCtx c = { NULL, src, row_ids, 0, n_rows, K, 2, 0, NULL, out_q, out_d, NULL, 0 };
    if (n_rows >= 32 && P.nt > 1) v2_parallel(v2_row_conv_task, &c);
    else v2_row_conv_task(0, 1, &c);
    return atomic_load(&c.err);
}

// ============================================================================
// Native 1-Layer Qwen3.5 / Qwen3.8 / Ternary-Bonsai-2.5 MTP Drafter
// Exact match to llama.cpp qwen35.cpp::graph_mtp (100% lossless with target verify!)
// ============================================================================
typedef struct {
    int             active;
    TriPiMoeMtpSpec spec;
    __fp16         *k_cache;
    __fp16         *v_cache;
    float          *eh_in;   // [max_pf, 2*H]
    float          *x;       // [max_pf, H]
    float          *e_tmp;   // [H]
    float          *h_last;  // [H]
    float          *h_rot;   // [H]
} V2MoeMtp;

static V2MoeMtp g_default_moe_mtp;
static _Thread_local V2MoeMtp *g_cur_moe_mtp = &g_default_moe_mtp;
#define MTP (*g_cur_moe_mtp)

static void v2_moe_mtp_free_partial(void) {
    free(MTP.k_cache);
    free(MTP.v_cache);
    free(MTP.eh_in);
    free(MTP.x);
    free(MTP.e_tmp);
    free(MTP.h_last);
    free(MTP.h_rot);
    memset(&MTP, 0, sizeof(MTP));
}

void tripi_v2_moe_mtp_free(void) {
    if (!MTP.active) return;
    v2_moe_mtp_free_partial();
}

int tripi_v2_moe_mtp_init(const TriPiMoeMtpSpec *spec) {
    tripi_v2_moe_mtp_free();
    if (!M.active || !spec || M.spec.attn_q_gated == 2) return -1;
    if (spec->ff <= 0 || spec->ff > V2_MAX_K) return -1;
    if (spec->ff > M.max_dense_ff) {
        float *ng = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)spec->ff * sizeof(float));
        float *nu = (float *)v2_aligned_alloc((size_t)M.max_pf * (size_t)spec->ff * sizeof(float));
        if (!ng || !nu) { free(ng); free(nu); return -1; }
        free(M.dense_gate); free(M.dense_up);
        M.dense_gate = ng;  M.dense_up = nu;
        M.max_dense_ff = spec->ff;
    }
    if ((size_t)M.spec.tmax > SIZE_MAX / ((size_t)M.spec.NKV * (size_t)M.spec.HD * sizeof(__fp16))) return -1;
    MTP.spec = *spec;
    const size_t kv_elems = (size_t)M.spec.tmax * (size_t)M.spec.NKV * (size_t)M.spec.HD;
    MTP.k_cache = (__fp16 *)v2_aligned_alloc(kv_elems * sizeof(__fp16));
    MTP.v_cache = (__fp16 *)v2_aligned_alloc(kv_elems * sizeof(__fp16));
    MTP.eh_in   = (float  *)v2_aligned_alloc((size_t)M.max_pf * 2u * (size_t)M.spec.H * sizeof(float));
    MTP.x       = (float  *)v2_aligned_alloc((size_t)M.max_pf * (size_t)M.spec.H * sizeof(float));
    MTP.e_tmp   = (float  *)v2_aligned_alloc((size_t)M.spec.H * sizeof(float));
    MTP.h_last  = (float  *)v2_aligned_alloc((size_t)M.spec.H * sizeof(float));
    MTP.h_rot   = (float  *)v2_aligned_alloc((size_t)M.spec.H * sizeof(float));
    if (!MTP.k_cache || !MTP.v_cache || !MTP.eh_in || !MTP.x ||
        !MTP.e_tmp || !MTP.h_last || !MTP.h_rot) {
        v2_moe_mtp_free_partial();
        return -1;
    }
    MTP.active = 1;
    return 0;
}

void tripi_v2_moe_mtp_reset_kv(void) {
    if (!MTP.active) return;
    const size_t kv_elems = (size_t)M.spec.tmax * M.spec.NKV * M.spec.HD;
    memset(MTP.k_cache, 0, kv_elems * sizeof(__fp16));
    memset(MTP.v_cache, 0, kv_elems * sizeof(__fp16));
}

int32_t tripi_v2_moe_mtp_step(const int32_t *toks, const float *h_in, int n, int pos0, int do_head, float *out_h_opt) {
    if (!MTP.active || !M.active || !toks || !h_in || n <= 0) return -1;
    const TriPiMoeSpec *s = &M.spec;
    if (pos0 < 0 || n > s->tmax - pos0) return -1;
    for (int i = 0; i < n; i++) {
        if (toks[i] < 0 || toks[i] >= s->vocab) return -1;
    }
    const TriPiMoeMtpSpec *ms = &MTP.spec;
    const int H = s->H, NH = s->NH, NKV = s->NKV, HD = s->HD;
    const int q_dim = NH * HD, kv_dim = NKV * HD, dff = ms->ff;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    const int inv_emb = (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_EMBD));

    // Process in chunks <= M.max_pf
    float *e_tmp = MTP.e_tmp;
    int done = 0, last_n = 0;
    while (done < n) {
        int cur = (n - done < M.max_pf) ? (n - done) : M.max_pf;
        for (int t = 0; t < cur; t++) {
            tripi_dequant_row(s->tok_embd + (size_t)toks[done + t] * emb_rb, s->tok_embd_type, H, e_tmp);
            if (inv_emb) v2_hdmd_inverse_row(e_tmp, H);
            float *dst = MTP.eh_in + (size_t)t * (2 * H);
            v2_rmsnorm(e_tmp, ms->enorm, H, s->eps, dst);
            v2_rmsnorm(h_in + (size_t)(done + t) * H, ms->hnorm, H, s->eps, dst + H);
        }
        v2_linear_batch(ms->eh_proj, ms->t_eh_proj, H, 2 * H, cur, MTP.eh_in, MTP.x, H);

        // Full Gated Attention (identical to Qwen3.5 full-attention block)
        for (int t = 0; t < cur; t++) {
            v2_rmsnorm(MTP.x + (size_t)t * H, ms->attn_norm, H, s->eps, M.h_buf + (size_t)t * H);
        }
        if (s->attn_q_gated == 1) {
            v2_linear_batch(ms->wq, ms->tq, 2 * q_dim, H, cur, M.h_buf, M.qg_buf, 2 * q_dim);
            for (int t = 0; t < cur; t++) {
                const float *qg = M.qg_buf + (size_t)t * (2 * q_dim);
                float *qt = M.q_buf + (size_t)t * q_dim;
                float *gt = M.gdn_z + (size_t)t * q_dim;
                for (int h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * HD, qg + (size_t)h * (2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * HD, qg + (size_t)h * (2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            v2_linear_batch(ms->wq, ms->tq, q_dim, H, cur, M.h_buf, M.q_buf, q_dim);
        }
        v2_linear_batch(ms->wk, ms->tk, kv_dim, H, cur, M.h_buf, M.k_buf, kv_dim);
        v2_linear_batch(ms->wv, ms->tv, kv_dim, H, cur, M.h_buf, M.v_buf, kv_dim);
        for (int t = 0; t < cur; t++) {
            float *qt = M.q_buf + (size_t)t * q_dim;
            float *kt = M.k_buf + (size_t)t * kv_dim;
            float *vt = M.v_buf + (size_t)t * kv_dim;
            if (ms->q_norm) for (int h = 0; h < NH;  h++) v2_rmsnorm(qt + h * HD, ms->q_norm, HD, s->eps, qt + h * HD);
            if (ms->k_norm) for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + h * HD, ms->k_norm, HD, s->eps, kt + h * HD);
            v2_rope_apply_partial(qt, NH,  HD, s->rope_dim, pos0 + done + t, s->rope_type, M.rope_cos, M.rope_sin);
            v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + done + t, s->rope_type, M.rope_cos, M.rope_sin);
            v2_f32_to_f16_vec(kt, MTP.k_cache + (size_t)(pos0 + done + t) * kv_dim, kv_dim);
            v2_f32_to_f16_vec(vt, MTP.v_cache + (size_t)(pos0 + done + t) * kv_dim, kv_dim);
        }
        V2AttnCtx ac = {
            M.q_buf, MTP.k_cache, MTP.v_cache, M.attn_buf,
            NH, NKV, HD, cur, pos0 + done, 0, 1.0f / sqrtf((float)HD), 0, 0, 0, NULL, 0,
            0, 0, 0
        };
        v2_run_attn(&ac);
        if (s->attn_q_gated) {
            const float32x4_t one = vdupq_n_f32(1.0f);
            const int tot = cur * q_dim;
            for (int i = 0; i < tot; i += 4) {
                float32x4_t g = vld1q_f32(M.gdn_z + i);
                float32x4_t sig = vdivq_f32(one, vaddq_f32(one, v2_fast_exp_f32x4(vnegq_f32(g))));
                vst1q_f32(M.attn_buf + i, vmulq_f32(vld1q_f32(M.attn_buf + i), sig));
            }
        }
        v2_linear_batch(ms->wo, ms->to, H, q_dim, cur, M.attn_buf, M.o_buf, H);
        for (int i = 0; i < cur * H; i += 4) {
            vst1q_f32(MTP.x + i, vaddq_f32(vld1q_f32(MTP.x + i), vld1q_f32(M.o_buf + i)));
        }

        // Dense SwiGLU FFN
        for (int t = 0; t < cur; t++) {
            v2_rmsnorm(MTP.x + (size_t)t * H, ms->ffn_norm, H, s->eps, M.h_buf + (size_t)t * H);
        }
        v2_linear_batch(ms->wgate, ms->tgate, dff, H, cur, M.h_buf, M.dense_gate, dff);
        v2_linear_batch(ms->wup,   ms->tup,   dff, H, cur, M.h_buf, M.dense_up,   dff);
        V2SwiGluCtx sc = { NULL, M.dense_gate, M.dense_up, M.dense_gate, cur, dff, 0 };
        if (cur == 1) v2_swiglu_task(0, 1, &sc);
        else          v2_parallel(v2_swiglu_task, &sc);
        v2_linear_batch(ms->wdown, ms->tdown, H, dff, cur, M.dense_gate, M.o_buf, H);
        for (int i = 0; i < cur * H; i += 4) {
            vst1q_f32(MTP.x + i, vaddq_f32(vld1q_f32(MTP.x + i), vld1q_f32(M.o_buf + i)));
        }
        done += cur;
        last_n = cur;
    }

    float *h_last = MTP.h_last;
    float *h_rot  = MTP.h_rot;
    const float *sh_norm = ms->shared_head_norm ? ms->shared_head_norm : s->out_norm;
    v2_rmsnorm(MTP.x + (size_t)(last_n - 1) * H, sh_norm, H, s->eps, h_last);
    if (out_h_opt) memcpy(out_h_opt, h_last, (size_t)H * sizeof(float));
    if (!do_head) return -1;
    const uint8_t *hw = ms->head_w_opt ? ms->head_w_opt : s->output_w;
    const int      ht = ms->head_w_opt ? ms->head_type_opt : s->output_type;
    const float *h_in_head = h_last;
    if (ms->head_use_hdmd && M.hdmd_block_size > 0) {
        v2_hdmd_transform_batch(h_last, h_rot, 1, H, 0, 0, 0);
        h_in_head = h_rot;
    }
    return v2_run_head_slice(hw, ht, s->vocab, H, h_in_head, 0, s->vocab, NULL, NULL);
}

// KV-only MTP cache refresh (prompt priming & accepted-token KV update).
// Skips unused Q, attention, sigmoid gate, O-proj, SwiGLU FFN, and output norm -> byte-identical MTP KV cache!
void tripi_v2_moe_mtp_append_kv(const int32_t *toks, const float *h_in, int n, int pos0) {
    if (!MTP.active || !M.active || !toks || !h_in || n <= 0) return;
    const TriPiMoeSpec *s = &M.spec;
    if (pos0 < 0 || n > s->tmax - pos0) return;
    for (int i = 0; i < n; i++) {
        if (toks[i] < 0 || toks[i] >= s->vocab) return;
    }
    const TriPiMoeMtpSpec *ms = &MTP.spec;
    const int H = s->H, NKV = s->NKV, HD = s->HD;
    const int kv_dim = NKV * HD;
    const size_t emb_rb = tripi_ggml_row_bytes(s->tok_embd_type, H);
    const int inv_emb = (M.hdmd_block_size > 0 && (M.hdmd_global_mask & TRIPI_HDMD_EMBD));

    float *e_tmp = MTP.e_tmp;
    int done = 0;
    while (done < n) {
        int cur = (n - done < M.max_pf) ? (n - done) : M.max_pf;
        for (int t = 0; t < cur; t++) {
            tripi_dequant_row(s->tok_embd + (size_t)toks[done + t] * emb_rb, s->tok_embd_type, H, e_tmp);
            if (inv_emb) v2_hdmd_inverse_row(e_tmp, H);
            float *dst = MTP.eh_in + (size_t)t * (2 * H);
            v2_rmsnorm(e_tmp, ms->enorm, H, s->eps, dst);
            v2_rmsnorm(h_in + (size_t)(done + t) * H, ms->hnorm, H, s->eps, dst + H);
        }
        v2_linear_batch(ms->eh_proj, ms->t_eh_proj, H, 2 * H, cur, MTP.eh_in, MTP.x, H);
        for (int t = 0; t < cur; t++) {
            v2_rmsnorm(MTP.x + (size_t)t * H, ms->attn_norm, H, s->eps, M.h_buf + (size_t)t * H);
        }
        v2_linear_batch(ms->wk, ms->tk, kv_dim, H, cur, M.h_buf, M.k_buf, kv_dim);
        v2_linear_batch(ms->wv, ms->tv, kv_dim, H, cur, M.h_buf, M.v_buf, kv_dim);
        for (int t = 0; t < cur; t++) {
            float *kt = M.k_buf + (size_t)t * kv_dim;
            float *vt = M.v_buf + (size_t)t * kv_dim;
            if (ms->k_norm) for (int h = 0; h < NKV; h++) v2_rmsnorm(kt + h * HD, ms->k_norm, HD, s->eps, kt + h * HD);
            v2_rope_apply_partial(kt, NKV, HD, s->rope_dim, pos0 + done + t, s->rope_type, M.rope_cos, M.rope_sin);
            v2_f32_to_f16_vec(kt, MTP.k_cache + (size_t)(pos0 + done + t) * kv_dim, kv_dim);
            v2_f32_to_f16_vec(vt, MTP.v_cache + (size_t)(pos0 + done + t) * kv_dim, kv_dim);
        }
        done += cur;
    }
}

#undef D
#include "tripi_qwen4.inc"
#undef M
#include "tripi_gptoss.inc"
#define M (g_cur_moe_ctx->moe)
#include "tripi_moe_batch.inc"

static void v2_tls_capture_to_pool(void) {
    P.active_abuf      = g_cur_ABUF;
    P.active_dense     = g_cur_dense_ctx;
    P.active_moe       = g_cur_moe_ctx;
    P.active_moe_slots = g_cur_moe_slots;
    P.active_moe_mtp   = g_cur_moe_mtp;
    P.active_q4        = g_cur_q4_ctx;
    P.active_q4_slots  = g_cur_q4_slots;
    P.active_go        = g_cur_go_ctx;
    P.active_e3        = g_cur_e3_state;
}

static void v2_tls_restore_from_pool(void) {
    if (P.active_abuf)      g_cur_ABUF      = (V2ActBuf *)P.active_abuf;
    if (P.active_dense)     g_cur_dense_ctx = (struct TriPiV2DenseCtx *)P.active_dense;
    if (P.active_moe)       g_cur_moe_ctx   = (struct TriPiV2MoeCtx *)P.active_moe;
    if (P.active_moe_slots) g_cur_moe_slots = (V2MoeStateSlot *)P.active_moe_slots;
    if (P.active_moe_mtp)   g_cur_moe_mtp   = (V2MoeMtp *)P.active_moe_mtp;
    if (P.active_q4)        g_cur_q4_ctx    = (struct TriPiV2Q4Ctx *)P.active_q4;
    if (P.active_q4_slots)  g_cur_q4_slots  = (Q4StateSlot *)P.active_q4_slots;
    if (P.active_go)        g_cur_go_ctx    = (struct TriPiV2GptOssCtx *)P.active_go;
    if (P.active_e3)        g_cur_e3_state  = (TriPiEagle3State *)P.active_e3;
}
