/*
 * tripi_flung.c - Pure-C11 FLUNG-8B Continuous-Latent Semi-AR Block-Diffusion Engine.
 *
 * Implements TextDiT block-diffusion inference with:
 *   - One-time batched precomputation of Q2_0 adaLN modulations in FP16
 *   - Weight-stationary M=128 ARMv9.2 USMMLA (Q4_G32) and SMMLA (Q8_I8MM4) GEMM
 *     plus portable C11 fallback
 *   - Head-major Q8_0 (default) or FP16 clean KV cache + FlashAttention-style tiled
 *     bidirectional block attention
 *   - Optional Zhouyi V3 NPU (TNPU0002) and Mali-G720 GPU head cooperative split hooks
 *   - Exact semi-AR block-diffusion sampler with sparse nucleus clean_estimate and
 *     direct-mapped FP16 normalized embedding cache
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "tripi_flung.h"
#include "tripi_lora.h"
#include "tripi_cpu_topo.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ============================================================================
 * Constants & GGML Type IDs
 * ============================================================================ */
#define FLUNG_MAX_THREADS     8
#define FLUNG_KV_TILE         64
#define FLUNG_Q_TILE          16
#define FLUNG_EMB_CACHE_BITS  9
#define FLUNG_EMB_CACHE_SLOTS (1 << FLUNG_EMB_CACHE_BITS) /* 512 slots / thread */
#define FLUNG_EMB_CACHE_MASK  (FLUNG_EMB_CACHE_SLOTS - 1)
#define FLUNG_NOISE_CHUNKS    16

enum {
    FLUNG_GGML_F32     = 0,
    FLUNG_GGML_F16     = 1,
    FLUNG_GGML_Q4_0    = 2,
    FLUNG_GGML_Q4_1    = 3,
    FLUNG_GGML_Q5_0    = 6,
    FLUNG_GGML_Q5_1    = 7,
    FLUNG_GGML_Q8_0    = 8,
    FLUNG_GGML_Q2_K    = 10,
    FLUNG_GGML_Q3_K    = 11,
    FLUNG_GGML_Q4_K    = 12,
    FLUNG_GGML_Q5_K    = 13,
    FLUNG_GGML_Q6_K    = 14,
    FLUNG_GGML_IQ4_NL  = 20,
    FLUNG_GGML_IQ4_XS  = 23,
    FLUNG_GGML_BF16    = 30,
    FLUNG_GGML_TQ1_0   = 34,
    FLUNG_GGML_MXFP4   = 39,
    FLUNG_GGML_Q2_0    = 42,
    FLUNG_GGML_PQ2_0   = 142,
};

enum {
    FLUNG_MAT_RAW      = 0,
    FLUNG_MAT_Q4_G32   = 1, /* [N/4, K/64, 160B] USMMLA affine 4-bit group-32 */
    FLUNG_MAT_Q8_I8MM4 = 2, /* [N/4, K/64, 272B] SMMLA symmetric 8-bit group-32 */
};

static const int8_t FLUNG_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static const int8_t FLUNG_MXFP4_LUT[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

/* ============================================================================
 * Portable Utilities, FP16/BF16 Conversions, Cache Maintenance
 * ============================================================================ */
static double flung_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void flung_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *flung_aligned_alloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

static inline void flung_cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    sched_yield();
#endif
}

static inline float flung_fp16_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float)f;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
#endif
}

static inline uint16_t flung_f32_to_fp16(float x) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 f = (__fp16)x;
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
#else
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t r = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        r++;
        if (r == 0x0400u) {
            r = 0u;
            e++;
            if (e >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | r);
#endif
}

static inline float flung_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float flung_e8m0_to_f32_half(uint8_t x) {
    uint32_t bits;
    if (x == 255u) return 0.0f;
    if (x < 2u) bits = 0x00200000u << x;
    else bits = ((uint32_t)(x - 1u)) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float flung_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

#if defined(__ARM_NEON)
static inline float32x4_t flung_fast_exp_f32x4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-88.0f));
    x = vminq_f32(x, vdupq_n_f32(88.0f));
    const float32x4_t log2e  = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndaq_f32(vmulq_f32(x, log2e));
    float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p  = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    int32x4_t emm = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm, 23));
    return vmulq_f32(p, pow2n);
}
#endif

static void flung_madvise_dontneed_interior(const void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return;
    uintptr_t page = (uintptr_t)ps;
    uintptr_t start = ((uintptr_t)ptr + page - 1u) & ~(page - 1u);
    uintptr_t end   = ((uintptr_t)ptr + nbytes) & ~(page - 1u);
    if (end > start) {
        (void)madvise((void *)start, (size_t)(end - start), MADV_DONTNEED);
    }
}

static inline void flung_npu_clean(void *ptr, size_t nbytes) {
    (void)ptr;
    (void)nbytes;
#if defined(__aarch64__)
    /* /dev/aipu DMA buffers are Normal-NC (write-combining); flush WC stores before submit. */
    __asm__ volatile("dsb st" ::: "memory");
#endif
}

static inline void flung_npu_inval(void *ptr, size_t nbytes) {
    (void)ptr;
    (void)nbytes;
#if defined(__aarch64__)
    /* dense_run_graph already issues AIPU_IOCTL_BUF_CACHE_INVALID on output DMA buffers. */
    __asm__ volatile("dsb ld" ::: "memory");
#endif
}

/* ============================================================================
 * Persistent Clock-Weighted Spin-Barrier Thread Pool
 * ============================================================================ */
typedef void (*FlungTaskFn)(int tid, int nt, void *ctx);

typedef struct {
    int             initialized;
    int             nt;
    int             n_spawned;
    int             pin_cores;
    int             cpu_ids[FLUNG_MAX_THREADS];
    double          cpu_ws[FLUNG_MAX_THREADS];
    double          w_pref[FLUNG_MAX_THREADS + 1];
    pthread_t       threads[FLUNG_MAX_THREADS];

    _Atomic int     gen;
    _Atomic int     done_cnt;
    _Atomic int     stop;
    _Atomic int     active_nt;
    _Atomic int     resume_gen;
    int             worker_parked[FLUNG_MAX_THREADS];
    FlungTaskFn     fn;
    void           *ctx;

    pthread_mutex_t mu;
    pthread_cond_t  cv;
    pthread_cond_t  cv_state;
    _Atomic int     sleeping;
} FlungPool;

static _Thread_local int g_flung_in_par = 0;

static void flung_pin_cpu(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static double flung_cpu_weight(int cpu) {
    if (cpu < 0) return 1.0;
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    FILE *f = fopen(path, "r");
    double mhz = 2300.0;
    if (f) {
        long khz = 0;
        if (fscanf(f, "%ld", &khz) == 1 && khz > 0) mhz = (double)khz / 1000.0;
        fclose(f);
    }
    if (mhz >= 2450.0) mhz *= 1.025;
    return mhz;
}

static void flung_pool_recompute_weights(FlungPool *p, int n_active) {
    double wsum = 0.0;
    for (int i = 0; i < n_active; i++) wsum += p->cpu_ws[i];
    if (wsum <= 0.0) wsum = 1.0;
    p->w_pref[0] = 0.0;
    double acc = 0.0;
    for (int i = 0; i < n_active; i++) {
        acc += p->cpu_ws[i];
        p->w_pref[i + 1] = acc / wsum;
    }
    p->w_pref[n_active] = 1.0;
}

typedef struct {
    FlungPool *pool;
    int        tid;
} FlungWorkerArg;

static void *flung_worker_main(void *arg) {
    FlungWorkerArg wa = *(const FlungWorkerArg *)arg;
    free(arg);
    FlungPool *p = wa.pool;
    const int tid = wa.tid;
    if (p->pin_cores && p->cpu_ids[tid] >= 0) flung_pin_cpu(p->cpu_ids[tid]);
    int my_gen = 0;
    while (!atomic_load_explicit(&p->stop, memory_order_acquire)) {
        if (tid >= atomic_load_explicit(&p->active_nt, memory_order_acquire)) {
            pthread_mutex_lock(&p->mu);
            p->worker_parked[tid] = 1;
            pthread_cond_broadcast(&p->cv_state);
            while (tid >= atomic_load_explicit(&p->active_nt, memory_order_acquire) &&
                   !atomic_load_explicit(&p->stop, memory_order_acquire)) {
                pthread_cond_wait(&p->cv, &p->mu);
            }
            if (atomic_load_explicit(&p->stop, memory_order_acquire)) {
                p->worker_parked[tid] = 0;
                pthread_cond_broadcast(&p->cv_state);
                pthread_mutex_unlock(&p->mu);
                return NULL;
            }
            my_gen = atomic_load_explicit(&p->resume_gen, memory_order_acquire);
            p->worker_parked[tid] = 0;
            pthread_cond_broadcast(&p->cv_state);
            pthread_mutex_unlock(&p->mu);
            continue;
        }
        int spins = 0;
        int parked_req = 0;
        while (atomic_load_explicit(&p->gen, memory_order_acquire) == my_gen) {
            if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
            if (tid >= atomic_load_explicit(&p->active_nt, memory_order_acquire)) {
                parked_req = 1;
                break;
            }
            if (++spins < 400000) {
                flung_cpu_relax();
            } else {
                pthread_mutex_lock(&p->mu);
                atomic_fetch_add_explicit(&p->sleeping, 1, memory_order_seq_cst);
                while (atomic_load_explicit(&p->gen, memory_order_seq_cst) == my_gen &&
                       !atomic_load_explicit(&p->stop, memory_order_acquire) &&
                       tid < atomic_load_explicit(&p->active_nt, memory_order_acquire)) {
                    pthread_cond_wait(&p->cv, &p->mu);
                }
                atomic_fetch_sub_explicit(&p->sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&p->mu);
                spins = 0;
            }
        }
        if (parked_req) continue;
        my_gen = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
        g_flung_in_par = 1;
        p->fn(tid, p->nt, p->ctx);
        g_flung_in_par = 0;
        atomic_fetch_add_explicit(&p->done_cnt, 1, memory_order_release);
    }
    return NULL;
}

static int flung_pool_init(FlungPool *p, int req_threads) {
    memset(p, 0, sizeof(*p));
    const TriPiCpuTopo *topo = tripi_cpu_topo();
    int n_threads = req_threads;
    if (n_threads <= 0) {
        if (topo->valid) {
            n_threads = FLUNG_MAX_THREADS;
        } else {
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpu < 1) ncpu = 1;
            if (ncpu > FLUNG_MAX_THREADS) ncpu = FLUNG_MAX_THREADS;
            n_threads = (int)ncpu;
        }
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > FLUNG_MAX_THREADS) n_threads = FLUNG_MAX_THREADS;

    p->nt = n_threads;
    p->n_spawned = n_threads;
    p->pin_cores = topo->valid ? 1 : 0;
    for (int i = 0; i < n_threads; i++) {
        if (topo->valid) {
            p->cpu_ids[i] = (i == 0) ? topo->host : topo->workers[i - 1];
            p->cpu_ws[i] = flung_cpu_weight(p->cpu_ids[i]);
        } else {
            p->cpu_ids[i] = -1;
            p->cpu_ws[i] = 1.0;
        }
    }
    flung_pool_recompute_weights(p, n_threads);

    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    pthread_cond_init(&p->cv_state, NULL);
    atomic_store(&p->gen, 0);
    atomic_store(&p->done_cnt, 0);
    atomic_store(&p->stop, 0);
    atomic_store(&p->active_nt, n_threads);
    atomic_store(&p->resume_gen, 0);
    atomic_store(&p->sleeping, 0);

    for (int i = 1; i < n_threads; i++) {
        FlungWorkerArg *wa = (FlungWorkerArg *)malloc(sizeof(FlungWorkerArg));
        if (!wa) {
            p->n_spawned = i;
            p->nt = i;
            atomic_store(&p->active_nt, i);
            flung_pool_recompute_weights(p, i);
            break;
        }
        wa->pool = p;
        wa->tid  = i;
        if (pthread_create(&p->threads[i], NULL, flung_worker_main, wa) != 0) {
            free(wa);
            p->n_spawned = i;
            p->nt = i;
            atomic_store(&p->active_nt, i);
            flung_pool_recompute_weights(p, i);
            break;
        }
    }
    p->initialized = 1;
    return 0;
}

static void flung_pool_destroy(FlungPool *p) {
    if (!p || !p->initialized) return;
    pthread_mutex_lock(&p->mu);
    atomic_store_explicit(&p->stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    for (int i = 1; i < p->n_spawned; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_state);
    pthread_cond_destroy(&p->cv);
    pthread_mutex_destroy(&p->mu);
    memset(p, 0, sizeof(*p));
}

static int flung_pool_set_active(FlungPool *p, int n_active) {
    if (!p || !p->initialized) return -1;
    if (n_active < 1) n_active = 1;
    if (n_active > p->n_spawned) n_active = p->n_spawned;
    if (n_active == p->nt) return p->nt;

    pthread_mutex_lock(&p->mu);
    atomic_store_explicit(&p->resume_gen, atomic_load_explicit(&p->gen, memory_order_acquire),
                          memory_order_release);
    atomic_store_explicit(&p->active_nt, n_active, memory_order_seq_cst);
    pthread_cond_broadcast(&p->cv);
    for (;;) {
        int ready = 1;
        for (int i = 1; i < p->n_spawned; i++) {
            int want_parked = (i >= n_active) ? 1 : 0;
            if (p->worker_parked[i] != want_parked) {
                ready = 0;
                break;
            }
        }
        if (ready) break;
        pthread_cond_wait(&p->cv_state, &p->mu);
    }
    p->nt = n_active;
    flung_pool_recompute_weights(p, n_active);
    pthread_mutex_unlock(&p->mu);
    return p->nt;
}

static void flung_parallel(FlungPool *p, FlungTaskFn fn, void *ctx) {
    if (!p || !p->initialized || p->nt <= 1 || g_flung_in_par) {
        fn(0, 1, ctx);
        return;
    }
    p->fn  = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->done_cnt, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    g_flung_in_par = 1;
    fn(0, p->nt, ctx);
    g_flung_in_par = 0;
    const int need = p->nt - 1;
    int wspins = 0;
    while (atomic_load_explicit(&p->done_cnt, memory_order_acquire) < need) {
        if (++wspins >= 40000) {
            if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) > 0) {
                pthread_mutex_lock(&p->mu);
                pthread_cond_broadcast(&p->cv);
                pthread_mutex_unlock(&p->mu);
            }
            wspins = 0;
        }
        flung_cpu_relax();
    }
}

static inline void flung_split_range(const FlungPool *p, int tid, int nt, int total, int align, int *lo, int *hi) {
    if (nt <= 1 || total <= 0) {
        *lo = 0;
        *hi = total;
        return;
    }
    int units = total / align;
    int u0 = (int)((double)units * p->w_pref[tid] + 0.5);
    int u1 = (int)((double)units * p->w_pref[tid + 1] + 0.5);
    if (tid == 0) u0 = 0;
    if (tid == nt - 1) u1 = units;
    *lo = u0 * align;
    *hi = (tid == nt - 1) ? total : (u1 * align);
}

/* ============================================================================
 * Self-Contained GGML Row Geometry & Dequantizer (All Standard Types + Q2_0)
 * ============================================================================ */
static size_t flung_ggml_row_bytes(int ggml_type, int K) {
    switch (ggml_type) {
        case FLUNG_GGML_F32:    return (size_t)K * 4u;
        case FLUNG_GGML_F16:    return (size_t)K * 2u;
        case FLUNG_GGML_BF16:   return (size_t)K * 2u;
        case FLUNG_GGML_Q4_0:   return (size_t)(K / 32) * 18u;
        case FLUNG_GGML_Q4_1:   return (size_t)(K / 32) * 20u;
        case FLUNG_GGML_Q5_0:   return (size_t)(K / 32) * 22u;
        case FLUNG_GGML_Q5_1:   return (size_t)(K / 32) * 24u;
        case FLUNG_GGML_Q8_0:   return (size_t)(K / 32) * 34u;
        case FLUNG_GGML_Q2_K:   return (size_t)(K / 256) * 84u;
        case FLUNG_GGML_Q3_K:   return (size_t)(K / 256) * 110u;
        case FLUNG_GGML_Q4_K:   return (size_t)(K / 256) * 144u;
        case FLUNG_GGML_Q5_K:   return (size_t)(K / 256) * 176u;
        case FLUNG_GGML_Q6_K:   return (size_t)(K / 256) * 210u;
        case FLUNG_GGML_IQ4_NL: return (size_t)(K / 32) * 18u;
        case FLUNG_GGML_IQ4_XS: return (size_t)(K / 256) * 136u;
        case FLUNG_GGML_TQ1_0:  return (size_t)(K / 256) * 54u;
        case FLUNG_GGML_MXFP4:  return (size_t)(K / 32) * 17u;
        case FLUNG_GGML_Q2_0:   return (size_t)(K / 64) * 18u;
        case FLUNG_GGML_PQ2_0:  return (size_t)(K / 128) * 34u;
        default:                return 0;
    }
}

static inline void flung_q4k_unpack_sc(const uint8_t *sc, uint8_t s[8], uint8_t m[8]) {
    s[0] = (uint8_t)(sc[0] & 63u); m[0] = (uint8_t)(sc[4] & 63u);
    s[1] = (uint8_t)(sc[1] & 63u); m[1] = (uint8_t)(sc[5] & 63u);
    s[2] = (uint8_t)(sc[2] & 63u); m[2] = (uint8_t)(sc[6] & 63u);
    s[3] = (uint8_t)(sc[3] & 63u); m[3] = (uint8_t)(sc[7] & 63u);
    s[4] = (uint8_t)((sc[8]  & 0x0Fu) | ((sc[0] >> 6) << 4));
    m[4] = (uint8_t)((sc[8]  >> 4)    | ((sc[4] >> 6) << 4));
    s[5] = (uint8_t)((sc[9]  & 0x0Fu) | ((sc[1] >> 6) << 4));
    m[5] = (uint8_t)((sc[9]  >> 4)    | ((sc[5] >> 6) << 4));
    s[6] = (uint8_t)((sc[10] & 0x0Fu) | ((sc[2] >> 6) << 4));
    m[6] = (uint8_t)((sc[10] >> 4)    | ((sc[6] >> 6) << 4));
    s[7] = (uint8_t)((sc[11] & 0x0Fu) | ((sc[3] >> 6) << 4));
    m[7] = (uint8_t)((sc[11] >> 4)    | ((sc[7] >> 6) << 4));
}

static inline void flung_q3k_unpack_sc(const uint8_t *sc_raw, int8_t scales[16]) {
    uint32_t aux[4];
    memcpy(aux, sc_raw, 12);
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    memcpy(scales, aux, 16);
}

static int flung_dequant_row_f32(const uint8_t *w_row, int ggml_type, int K, float *out) {
    switch (ggml_type) {
        case FLUNG_GGML_F32:
            memcpy(out, w_row, (size_t)K * sizeof(float));
            return 0;
        case FLUNG_GGML_F16: {
            const uint16_t *h = (const uint16_t *)w_row;
            for (int i = 0; i < K; i++) out[i] = flung_fp16_to_f32(h[i]);
            return 0;
        }
        case FLUNG_GGML_BF16: {
            const uint16_t *h = (const uint16_t *)w_row;
            for (int i = 0; i < K; i++) out[i] = flung_bf16_to_f32(h[i]);
            return 0;
        }
        case FLUNG_GGML_Q8_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 34u;
                uint16_t hd;
                memcpy(&hd, wb, 2);
                const float d = flung_fp16_to_f32(hd);
                const int8_t *qs = (const int8_t *)(wb + 2);
                float *y = out + (size_t)b * 32u;
                for (int i = 0; i < 32; i++) y[i] = d * (float)qs[i];
            }
            return 0;
        }
        case FLUNG_GGML_Q4_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 18u;
                uint16_t hd;
                memcpy(&hd, wb, 2);
                const float d = flung_fp16_to_f32(hd);
                const uint8_t *qs = wb + 2;
                float *y = out + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    y[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
                    y[j + 16] = d * (float)((int)(qs[j] >> 4)    - 8);
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q4_1: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 20u;
                uint16_t hd, hm;
                memcpy(&hd, wb, 2);
                memcpy(&hm, wb + 2, 2);
                const float d = flung_fp16_to_f32(hd);
                const float m = flung_fp16_to_f32(hm);
                const uint8_t *qs = wb + 4;
                float *y = out + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    y[j]      = d * (float)(qs[j] & 0x0Fu) + m;
                    y[j + 16] = d * (float)(qs[j] >> 4)    + m;
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q5_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 22u;
                uint16_t hd;
                uint32_t qh;
                memcpy(&hd, wb, 2);
                memcpy(&qh, wb + 2, 4);
                const float d = flung_fp16_to_f32(hd);
                const uint8_t *qs = wb + 6;
                float *y = out + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                    const uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                    y[j]      = d * (float)((int)((qs[j] & 0x0Fu) | xh0) - 16);
                    y[j + 16] = d * (float)((int)((qs[j] >> 4)    | xh1) - 16);
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q5_1: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 24u;
                uint16_t hd, hm;
                uint32_t qh;
                memcpy(&hd, wb, 2);
                memcpy(&hm, wb + 2, 2);
                memcpy(&qh, wb + 4, 4);
                const float d = flung_fp16_to_f32(hd);
                const float m = flung_fp16_to_f32(hm);
                const uint8_t *qs = wb + 8;
                float *y = out + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                    const uint8_t xh1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                    y[j]      = d * (float)((qs[j] & 0x0Fu) | xh0) + m;
                    y[j + 16] = d * (float)((qs[j] >> 4)    | xh1) + m;
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q4_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 144u;
                uint16_t hd, hdm;
                memcpy(&hd, wb, 2);
                memcpy(&hdm, wb + 2, 2);
                const float d = flung_fp16_to_f32(hd);
                const float dm = flung_fp16_to_f32(hdm);
                uint8_t sc[8], mn[8];
                flung_q4k_unpack_sc(wb + 4, sc, mn);
                const uint8_t *qs = wb + 16;
                float *y = out + (size_t)b * 256u;
                for (int g = 0; g < 4; g++) {
                    const float d1 = d * (float)sc[2 * g];
                    const float m1 = dm * (float)mn[2 * g];
                    const float d2 = d * (float)sc[2 * g + 1];
                    const float m2 = dm * (float)mn[2 * g + 1];
                    for (int i = 0; i < 32; i++) {
                        uint8_t q = qs[g * 32 + i];
                        y[g * 64 + i]      = d1 * (float)(q & 0x0Fu) - m1;
                        y[g * 64 + 32 + i] = d2 * (float)(q >> 4)    - m2;
                    }
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q5_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 176u;
                uint16_t hd, hdm;
                memcpy(&hd, wb, 2);
                memcpy(&hdm, wb + 2, 2);
                const float d = flung_fp16_to_f32(hd);
                const float dm = flung_fp16_to_f32(hdm);
                uint8_t sc[8], mn[8];
                flung_q4k_unpack_sc(wb + 4, sc, mn);
                const uint8_t *qh = wb + 16;
                const uint8_t *qs = wb + 48;
                float *y = out + (size_t)b * 256u;
                uint8_t u1 = 1u, u2 = 2u;
                for (int g = 0; g < 4; g++) {
                    const float d1 = d * (float)sc[2 * g];
                    const float m1 = dm * (float)mn[2 * g];
                    const float d2 = d * (float)sc[2 * g + 1];
                    const float m2 = dm * (float)mn[2 * g + 1];
                    for (int i = 0; i < 32; i++) {
                        uint8_t q = qs[g * 32 + i];
                        int q1 = (int)(q & 0x0Fu) + ((qh[i] & u1) ? 16 : 0);
                        int q2 = (int)(q >> 4)    + ((qh[i] & u2) ? 16 : 0);
                        y[g * 64 + i]      = d1 * (float)q1 - m1;
                        y[g * 64 + 32 + i] = d2 * (float)q2 - m2;
                    }
                    u1 = (uint8_t)(u1 << 2);
                    u2 = (uint8_t)(u2 << 2);
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q6_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 210u;
                const uint8_t *ql = wb;
                const uint8_t *qh = wb + 128;
                const int8_t  *sc = (const int8_t *)(wb + 192);
                uint16_t hd;
                memcpy(&hd, wb + 208, 2);
                const float d = flung_fp16_to_f32(hd);
                for (int n = 0; n < 2; n++) {
                    const uint8_t *qln = ql + n * 64;
                    const uint8_t *qhn = qh + n * 32;
                    const int8_t  *scn = sc + n * 8;
                    float *y = out + (size_t)b * 256u + n * 128;
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((qln[l]      & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
                        int q2 = (int)((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                        int q3 = (int)((qln[l]      >> 4)    | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                        int q4 = (int)((qln[l + 32] >> 4)    | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * (float)scn[is + 0] * (float)q1;
                        y[l + 32] = d * (float)scn[is + 2] * (float)q2;
                        y[l + 64] = d * (float)scn[is + 4] * (float)q3;
                        y[l + 96] = d * (float)scn[is + 6] * (float)q4;
                    }
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q3_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 110u;
                const uint8_t *hm = wb;
                const uint8_t *qs = wb + 32;
                uint16_t hd;
                memcpy(&hd, wb + 108, 2);
                const float d = flung_fp16_to_f32(hd);
                int8_t scales[16];
                flung_q3k_unpack_sc(wb + 96, scales);
                int is = 0;
                uint8_t mbit = 1u;
                for (int n = 0; n < 2; n++) {
                    const uint8_t *qsn = qs + n * 32;
                    float *yn = out + (size_t)b * 256u + n * 128;
                    int shift = 0;
                    for (int j = 0; j < 4; j++) {
                        for (int half = 0; half < 2; half++) {
                            const float dl = d * (float)((int)scales[is++] - 32);
                            for (int l = 0; l < 16; l++) {
                                int idx = half * 16 + l;
                                int q = (int)((qsn[idx] >> shift) & 3u) - ((hm[idx] & mbit) ? 0 : 4);
                                yn[j * 32 + idx] = dl * (float)q;
                            }
                        }
                        shift += 2;
                        mbit = (uint8_t)(mbit << 1);
                    }
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q2_K: {
            const int nb = K / 256;
            float *y = out;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 84u;
                const uint8_t *scales = wb;
                const uint8_t *q = wb + 16;
                uint16_t hd, hm;
                memcpy(&hd, wb + 80, 2);
                memcpy(&hm, wb + 82, 2);
                const float d = flung_fp16_to_f32(hd);
                const float dmin = flung_fp16_to_f32(hm);
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; j++) {
                        uint8_t sc = scales[is++];
                        float dl = d * (float)(sc & 0x0Fu);
                        float ml = dmin * (float)(sc >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                        sc = scales[is++];
                        dl = d * (float)(sc & 0x0Fu);
                        ml = dmin * (float)(sc >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return 0;
        }
        case FLUNG_GGML_IQ4_NL: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 18u;
                uint16_t hd;
                memcpy(&hd, wb, 2);
                const float d = flung_fp16_to_f32(hd);
                float *y = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    uint8_t q = wb[2 + i];
                    y[i]      = d * (float)FLUNG_IQ4NL_LUT[q & 0x0Fu];
                    y[16 + i] = d * (float)FLUNG_IQ4NL_LUT[q >> 4];
                }
            }
            return 0;
        }
        case FLUNG_GGML_IQ4_XS: {
            const int nb = K / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 136u;
                uint16_t hd, sh;
                memcpy(&hd, wb, 2);
                memcpy(&sh, wb + 2, 2);
                const float d = flung_fp16_to_f32(hd);
                const uint8_t *sl = wb + 4;
                const uint8_t *qs = wb + 8;
                for (int g = 0; g < 8; g++) {
                    int sc = ((sl[g >> 1] >> (4 * (g & 1))) & 0x0Fu) | (((sh >> (2 * g)) & 3u) << 4);
                    const float dl = d * (float)(sc - 32);
                    const uint8_t *qg = qs + g * 16;
                    float *yg = out + (size_t)b * 256u + g * 32;
                    for (int i = 0; i < 16; i++) {
                        uint8_t q = qg[i];
                        yg[i]      = dl * (float)FLUNG_IQ4NL_LUT[q & 0x0Fu];
                        yg[16 + i] = dl * (float)FLUNG_IQ4NL_LUT[q >> 4];
                    }
                }
            }
            return 0;
        }
        case FLUNG_GGML_MXFP4: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 17u;
                const float d = flung_e8m0_to_f32_half(wb[0]);
                const uint8_t *qs = wb + 1;
                float *y = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    y[i]      = d * (float)FLUNG_MXFP4_LUT[qs[i] & 0x0Fu];
                    y[16 + i] = d * (float)FLUNG_MXFP4_LUT[qs[i] >> 4];
                }
            }
            return 0;
        }
        case FLUNG_GGML_TQ1_0: {
            static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
            const int nb = K / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * 54u;
                const uint8_t *qs = wb;
                const uint8_t *qh = wb + 48;
                uint16_t hd;
                memcpy(&hd, wb + 52, 2);
                const float d = flung_fp16_to_f32(hd);
                float *y = out + (size_t)b * 256u;
                for (int r = 0; r < 160; r++) {
                    uint8_t q = (uint8_t)(qs[r & 31] * pow3[r >> 5]);
                    y[r] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 80; s++) {
                    uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                    y[160 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 16; s++) {
                    uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                    y[240 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
            }
            return 0;
        }
        case FLUNG_GGML_Q2_0:
        case FLUNG_GGML_PQ2_0: {
            const int qk = (ggml_type == FLUNG_GGML_PQ2_0) ? 128 : 64;
            const int bb = 2 + qk / 4;
            const int nb = K / qk;
            for (int b = 0; b < nb; b++) {
                const uint8_t *wb = w_row + (size_t)b * (size_t)bb;
                uint16_t hd;
                memcpy(&hd, wb, 2);
                const float d = flung_fp16_to_f32(hd);
                const uint8_t *qs = wb + 2;
                float *y = out + (size_t)b * (size_t)qk;
                for (int j = 0; j < qk / 4; j++) {
                    uint8_t v = qs[j];
                    y[j * 4 + 0] = d * (float)((int)(v & 3u) - 1);
                    y[j * 4 + 1] = d * (float)((int)((v >> 2) & 3u) - 1);
                    y[j * 4 + 2] = d * (float)((int)((v >> 4) & 3u) - 1);
                    y[j * 4 + 3] = d * (float)((int)(v >> 6) - 1);
                }
            }
            return 0;
        }
        default:
            return -1;
    }
}

/* ============================================================================
 * Prepacked Matrix Representation & Parallel Packers (Q4_G32 & Q8_I8MM4)
 * ============================================================================ */
typedef struct {
    int            kind; /* FLUNG_MAT_RAW / Q4_G32 / Q8_I8MM4 */
    int            N;
    int            K;
    int            raw_type;
    size_t         raw_row_bytes;
    const uint8_t *raw_ptr;
    uint8_t       *packed;
    size_t         packed_bytes;
} FlungMatrix;

static void flung_matrix_free(FlungMatrix *m) {
    if (!m) return;
    free(m->packed);
    memset(m, 0, sizeof(*m));
}

static inline void flung_pack_q4_4rows_b2(
    const uint8_t u4[4][64],
    const uint16_t a16[4][2],
    const uint16_t b16[4][2],
    uint8_t *out
) {
    for (int sub = 0; sub < 2; sub++) {
        uint8_t *po = out + sub * 64;
        const int k0 = sub * 32;
        for (int pair = 0; pair < 2; pair++) {
            const uint8_t *ra = u4[pair * 2] + k0;
            const uint8_t *rb = u4[pair * 2 + 1] + k0;
            uint8_t *pp = po + pair * 32;
            for (int k = 0; k < 8; k++) {
                pp[0  + k] = (uint8_t)((ra[0  + k] & 0x0Fu) | ((ra[8  + k] & 0x0Fu) << 4));
                pp[8  + k] = (uint8_t)((rb[0  + k] & 0x0Fu) | ((rb[8  + k] & 0x0Fu) << 4));
                pp[16 + k] = (uint8_t)((ra[16 + k] & 0x0Fu) | ((ra[24 + k] & 0x0Fu) << 4));
                pp[24 + k] = (uint8_t)((rb[16 + k] & 0x0Fu) | ((rb[24 + k] & 0x0Fu) << 4));
            }
        }
    }
    uint16_t pa[8], pb[8];
    for (int r = 0; r < 4; r++) {
        pa[r]     = a16[r][0];
        pa[4 + r] = a16[r][1];
        pb[r]     = b16[r][0];
        pb[4 + r] = b16[r][1];
    }
    memcpy(out + 128, pa, 16);
    memcpy(out + 144, pb, 16);
}

static inline void flung_pack_q8_4rows_b2(
    const int8_t q4[4][64],
    const uint16_t s4[4][2],
    uint8_t *out
) {
    for (int sub = 0; sub < 2; sub++) {
        for (int pair = 0; pair < 2; pair++) {
            int8_t *dst = (int8_t *)(out + sub * 128 + pair * 64);
            const int8_t *ra = q4[pair * 2] + sub * 32;
            const int8_t *rb = q4[pair * 2 + 1] + sub * 32;
            for (int c = 0; c < 4; c++) {
                memcpy(dst + c * 16 + 0, ra + c * 8, 8);
                memcpy(dst + c * 16 + 8, rb + c * 8, 8);
            }
        }
    }
    uint16_t ps[8];
    for (int r = 0; r < 4; r++) {
        ps[r]     = s4[r][0];
        ps[4 + r] = s4[r][1];
    }
    memcpy(out + 256, ps, 16);
}

typedef struct {
    FlungPool     *pool;
    const uint8_t *src;
    uint8_t       *dst;
    int            ggml_type;
    int            target_kind;
    int            N;
    int            K;
    size_t         row_bytes;
    _Atomic int    err;
} FlungPackCtx;

static void flung_pack_task(int tid, int nt, void *arg) {
    FlungPackCtx *c = (FlungPackCtx *)arg;
    const int n_quads = c->N / 4;
    const int n_b2    = c->K / 64;
    int q0, q1;
    flung_split_range(c->pool, tid, nt, n_quads, 1, &q0, &q1);
    if (q0 >= q1) return;

    if (c->target_kind == FLUNG_MAT_Q4_G32 && c->ggml_type == FLUNG_GGML_Q4_K) {
        const int nb256 = c->K / 256;
        uint8_t u4[4][256];
        uint16_t a16[4][8], b16[4][8];
        for (int q = q0; q < q1; q++) {
            uint8_t *dp = c->dst + (size_t)q * (size_t)n_b2 * 160u;
            for (int blk = 0; blk < nb256; blk++) {
                for (int r = 0; r < 4; r++) {
                    const uint8_t *wb = c->src + (size_t)(q * 4 + r) * c->row_bytes + (size_t)blk * 144u;
                    uint16_t hd, hdm;
                    memcpy(&hd, wb, 2);
                    memcpy(&hdm, wb + 2, 2);
                    const float d = flung_fp16_to_f32(hd);
                    const float dm = flung_fp16_to_f32(hdm);
                    uint8_t sc[8], mn[8];
                    flung_q4k_unpack_sc(wb + 4, sc, mn);
                    for (int g = 0; g < 8; g++) {
                        a16[r][g] = flung_f32_to_fp16(d * (float)sc[g]);
                        b16[r][g] = flung_f32_to_fp16(-dm * (float)mn[g]);
                    }
                    const uint8_t *qs = wb + 16;
                    for (int g = 0; g < 4; g++) {
                        for (int i = 0; i < 32; i++) {
                            uint8_t byte = qs[g * 32 + i];
                            u4[r][g * 64 + i]      = (uint8_t)(byte & 0x0Fu);
                            u4[r][g * 64 + 32 + i] = (uint8_t)(byte >> 4);
                        }
                    }
                }
                for (int g = 0; g < 4; g++) {
                    uint8_t u64[4][64];
                    uint16_t ag[4][2], bg[4][2];
                    for (int r = 0; r < 4; r++) {
                        memcpy(u64[r], u4[r] + g * 64, 64);
                        ag[r][0] = a16[r][2 * g];
                        ag[r][1] = a16[r][2 * g + 1];
                        bg[r][0] = b16[r][2 * g];
                        bg[r][1] = b16[r][2 * g + 1];
                    }
                    flung_pack_q4_4rows_b2(u64, ag, bg, dp + (size_t)(blk * 4 + g) * 160u);
                }
            }
        }
        return;
    }

    if (c->target_kind == FLUNG_MAT_Q4_G32 && c->ggml_type == FLUNG_GGML_Q4_0) {
        uint8_t u64[4][64];
        uint16_t a16[4][2], b16[4][2];
        for (int q = q0; q < q1; q++) {
            uint8_t *dp = c->dst + (size_t)q * (size_t)n_b2 * 160u;
            for (int b2 = 0; b2 < n_b2; b2++) {
                for (int r = 0; r < 4; r++) {
                    const uint8_t *wrow = c->src + (size_t)(q * 4 + r) * c->row_bytes;
                    for (int sub = 0; sub < 2; sub++) {
                        const uint8_t *wb = wrow + (size_t)(b2 * 2 + sub) * 18u;
                        uint16_t hd;
                        memcpy(&hd, wb, 2);
                        const float d = flung_fp16_to_f32(hd);
                        a16[r][sub] = hd;
                        b16[r][sub] = flung_f32_to_fp16(-8.0f * d);
                        const uint8_t *qs = wb + 2;
                        uint8_t *ud = u64[r] + sub * 32;
                        for (int j = 0; j < 16; j++) {
                            ud[j]      = (uint8_t)(qs[j] & 0x0Fu);
                            ud[j + 16] = (uint8_t)(qs[j] >> 4);
                        }
                    }
                }
                flung_pack_q4_4rows_b2(u64, a16, b16, dp + (size_t)b2 * 160u);
            }
        }
        return;
    }

    if (c->target_kind == FLUNG_MAT_Q8_I8MM4 && c->ggml_type == FLUNG_GGML_Q8_0) {
        int8_t q4[4][64];
        uint16_t s4[4][2];
        for (int q = q0; q < q1; q++) {
            uint8_t *dp = c->dst + (size_t)q * (size_t)n_b2 * 272u;
            for (int b2 = 0; b2 < n_b2; b2++) {
                for (int r = 0; r < 4; r++) {
                    const uint8_t *w0 = c->src + (size_t)(q * 4 + r) * c->row_bytes + (size_t)(b2 * 2) * 34u;
                    const uint8_t *w1 = w0 + 34u;
                    memcpy(&s4[r][0], w0, 2);
                    memcpy(&s4[r][1], w1, 2);
                    memcpy(q4[r] + 0,  w0 + 2, 32);
                    memcpy(q4[r] + 32, w1 + 2, 32);
                }
                flung_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272u);
            }
        }
        return;
    }

    /* Generic GGML -> Q8_I8MM4 */
    float *tmp = (float *)flung_aligned_alloc(4u * (size_t)c->K * sizeof(float));
    if (!tmp) {
        atomic_store(&c->err, -1);
        return;
    }
    int8_t q4[4][64];
    uint16_t s4[4][2];
    for (int q = q0; q < q1; q++) {
        for (int r = 0; r < 4; r++) {
            if (flung_dequant_row_f32(c->src + (size_t)(q * 4 + r) * c->row_bytes,
                                      c->ggml_type, c->K, tmp + (size_t)r * (size_t)c->K) != 0) {
                atomic_store(&c->err, -1);
                free(tmp);
                return;
            }
        }
        uint8_t *dp = c->dst + (size_t)q * (size_t)n_b2 * 272u;
        for (int b2 = 0; b2 < n_b2; b2++) {
            for (int r = 0; r < 4; r++) {
                const float *row = tmp + (size_t)r * (size_t)c->K + (size_t)b2 * 64u;
                for (int sub = 0; sub < 2; sub++) {
                    const float *x = row + sub * 32;
                    float amax = 0.0f;
                    for (int i = 0; i < 32; i++) {
                        float a = fabsf(x[i]);
                        if (a > amax) amax = a;
                    }
                    float d  = amax / 127.0f;
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    s4[r][sub] = flung_f32_to_fp16(d);
                    for (int i = 0; i < 32; i++) {
                        long v = lrintf(x[i] * id);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        q4[r][sub * 32 + i] = (int8_t)v;
                    }
                }
            }
            flung_pack_q8_4rows_b2(q4, s4, dp + (size_t)b2 * 272u);
        }
    }
    free(tmp);
}

static int flung_matrix_init(
    FlungPool *pool,
    const TriPiFlungTensor *src,
    int N,
    int K,
    int allow_prepack,
    int release_raw_mmap,
    FlungMatrix *out
) {
    memset(out, 0, sizeof(*out));
    if (!src || !src->ptr || N <= 0 || K <= 0) return -1;
    size_t rb = flung_ggml_row_bytes(src->ggml_type, K);
    if (rb == 0) return -1;

    out->N = N;
    out->K = K;
    out->raw_type = src->ggml_type;
    out->raw_row_bytes = rb;
    out->raw_ptr = src->ptr;
    out->kind = FLUNG_MAT_RAW;

    int target = FLUNG_MAT_RAW;
    if (allow_prepack && (N % 4) == 0 && (K % 64) == 0 && src->ggml_type != FLUNG_GGML_F32) {
        if ((src->ggml_type == FLUNG_GGML_Q4_K && (K % 256) == 0) ||
            src->ggml_type == FLUNG_GGML_Q4_0) {
            target = FLUNG_MAT_Q4_G32;
        } else {
            target = FLUNG_MAT_Q8_I8MM4;
        }
    }
    if (target == FLUNG_MAT_RAW) return 0;

    size_t bbytes = (target == FLUNG_MAT_Q4_G32) ? 160u : 272u;
    size_t total_bytes = (size_t)(N / 4) * (size_t)(K / 64) * bbytes;
    uint8_t *dst = (uint8_t *)flung_aligned_alloc(total_bytes);
    if (!dst) return -1;

    FlungPackCtx pc;
    pc.pool        = pool;
    pc.src         = src->ptr;
    pc.dst         = dst;
    pc.ggml_type   = src->ggml_type;
    pc.target_kind = target;
    pc.N           = N;
    pc.K           = K;
    pc.row_bytes   = rb;
    atomic_store(&pc.err, 0);

    flung_parallel(pool, flung_pack_task, &pc);
    if (atomic_load(&pc.err) != 0) {
        free(dst);
        return -1;
    }

    out->kind = target;
    out->packed = dst;
    out->packed_bytes = total_bytes;
    if (release_raw_mmap && src->nbytes > 0) {
        flung_madvise_dontneed_interior(src->ptr, (size_t)src->nbytes);
    }
    return 0;
}

/* ============================================================================
 * Weight-Stationary M=128 USMMLA (Q4_G32) & SMMLA (Q8_I8MM4) GEMM Engine
 * ============================================================================ */
typedef struct {
    int8_t *xq;    /* [max_mpairs, max_nb32, 64] pair-interleaved int8 activations */
    float  *xs;    /* [max_M, max_nb32] activation block scales */
    float  *xsum;  /* [max_M, max_nb32] exact FP32 block sums (for affine Q4_G32) */
    int     max_M;
    int     max_nb32;
} FlungActBuf;

typedef struct {
    const float *x;
    int          M;
    int          K;
    int          need_sum;
    FlungActBuf *ab;
} FlungQuantActCtx;

static void flung_quant_act_task(int tid, int nt, void *arg) {
    const FlungQuantActCtx *c = (const FlungQuantActCtx *)arg;
    const int M = c->M;
    const int K = c->K;
    const int nb32 = K / 32;
    const int mpairs = (M + 1) / 2;
    const int need_sum = c->need_sum;
    FlungActBuf *ab = c->ab;

    for (int mp = tid; mp < mpairs; mp += nt) {
        const int m0 = mp * 2;
        const int m1 = m0 + 1;
        const float *x0 = c->x + (size_t)m0 * (size_t)K;
        const float *x1 = (m1 < M) ? (c->x + (size_t)m1 * (size_t)K) : NULL;
        int8_t *qdst_base = ab->xq + (size_t)mp * (size_t)nb32 * 64u;
        float *s0_arr = ab->xs + (size_t)m0 * (size_t)nb32;
        float *s1_arr = (m1 < M) ? (ab->xs + (size_t)m1 * (size_t)nb32) : NULL;
        float *sum0_arr = need_sum ? (ab->xsum + (size_t)m0 * (size_t)nb32) : NULL;
        float *sum1_arr = (need_sum && m1 < M) ? (ab->xsum + (size_t)m1 * (size_t)nb32) : NULL;

        for (int b = 0; b < nb32; b++) {
            const float *p0 = x0 + (size_t)b * 32u;
            int8_t r0[32];
            int8_t r1[32];
            float am0 = 0.0f;
            float sum0 = 0.0f;

#if defined(__ARM_NEON)
            float32x4_t v0 = vld1q_f32(p0 +  0), v1 = vld1q_f32(p0 +  4);
            float32x4_t v2 = vld1q_f32(p0 +  8), v3 = vld1q_f32(p0 + 12);
            float32x4_t v4 = vld1q_f32(p0 + 16), v5 = vld1q_f32(p0 + 20);
            float32x4_t v6 = vld1q_f32(p0 + 24), v7 = vld1q_f32(p0 + 28);
            float32x4_t m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            float32x4_t m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            float32x4_t m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            float32x4_t m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            am0 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
            if (need_sum) {
                float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)),
                                          vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7)));
                sum0 = vaddvq_f32(s);
            }
            float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
            float32x4_t vid0 = vdupq_n_f32(id0);
            int16x8_t h0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v0, vid0))),
                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v1, vid0))));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v2, vid0))),
                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v3, vid0))));
            int16x8_t h2 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v4, vid0))),
                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v5, vid0))));
            int16x8_t h3 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v6, vid0))),
                                        vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(v7, vid0))));
            vst1q_s8(r0 +  0, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
            vst1q_s8(r0 + 16, vcombine_s8(vqmovn_s16(h2), vqmovn_s16(h3)));
#else
            for (int i = 0; i < 32; i++) {
                float a = fabsf(p0[i]);
                if (a > am0) am0 = a;
                sum0 += p0[i];
            }
            float id0 = (am0 > 0.0f) ? (127.0f / am0) : 0.0f;
            for (int i = 0; i < 32; i++) {
                long v = lrintf(p0[i] * id0);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                r0[i] = (int8_t)v;
            }
#endif
            s0_arr[b] = am0 / 127.0f;
            if (need_sum) sum0_arr[b] = sum0;

            if (x1) {
                const float *p1 = x1 + (size_t)b * 32u;
                float am1 = 0.0f;
                float sum1 = 0.0f;
#if defined(__ARM_NEON)
                float32x4_t u0 = vld1q_f32(p1 +  0), u1 = vld1q_f32(p1 +  4);
                float32x4_t u2 = vld1q_f32(p1 +  8), u3 = vld1q_f32(p1 + 12);
                float32x4_t u4 = vld1q_f32(p1 + 16), u5 = vld1q_f32(p1 + 20);
                float32x4_t u6 = vld1q_f32(p1 + 24), u7 = vld1q_f32(p1 + 28);
                float32x4_t n01 = vmaxq_f32(vabsq_f32(u0), vabsq_f32(u1));
                float32x4_t n23 = vmaxq_f32(vabsq_f32(u2), vabsq_f32(u3));
                float32x4_t n45 = vmaxq_f32(vabsq_f32(u4), vabsq_f32(u5));
                float32x4_t n67 = vmaxq_f32(vabsq_f32(u6), vabsq_f32(u7));
                am1 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(n01, n23), vmaxq_f32(n45, n67)));
                if (need_sum) {
                    float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(u0, u1), vaddq_f32(u2, u3)),
                                              vaddq_f32(vaddq_f32(u4, u5), vaddq_f32(u6, u7)));
                    sum1 = vaddvq_f32(s);
                }
                float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                float32x4_t vid1 = vdupq_n_f32(id1);
                int16x8_t k0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u0, vid1))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u1, vid1))));
                int16x8_t k1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u2, vid1))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u3, vid1))));
                int16x8_t k2 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u4, vid1))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u5, vid1))));
                int16x8_t k3 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u6, vid1))),
                                            vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(u7, vid1))));
                vst1q_s8(r1 +  0, vcombine_s8(vqmovn_s16(k0), vqmovn_s16(k1)));
                vst1q_s8(r1 + 16, vcombine_s8(vqmovn_s16(k2), vqmovn_s16(k3)));
#else
                for (int i = 0; i < 32; i++) {
                    float a = fabsf(p1[i]);
                    if (a > am1) am1 = a;
                    sum1 += p1[i];
                }
                float id1 = (am1 > 0.0f) ? (127.0f / am1) : 0.0f;
                for (int i = 0; i < 32; i++) {
                    long v = lrintf(p1[i] * id1);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    r1[i] = (int8_t)v;
                }
#endif
                s1_arr[b] = am1 / 127.0f;
                if (need_sum) sum1_arr[b] = sum1;
            } else {
                memset(r1, 0, 32);
            }

            int8_t *qd = qdst_base + (size_t)b * 64u;
            for (int ch = 0; ch < 4; ch++) {
                memcpy(qd + ch * 16 + 0, r0 + ch * 8, 8);
                memcpy(qd + ch * 16 + 8, r1 + ch * 8, 8);
            }
        }
    }
}

/* Weight-stationary 1-quad (4 output rows) x up to 8 tokens (4 mpairs) Q4_G32 kernel */
static inline void flung_q4g32_1quad_tile(
    const uint8_t *w_quad,
    int b2_start,
    int n_b2_slice,
    const FlungActBuf *ab,
    int mp0,
    int n_mp, /* 1..4 */
    int mc,   /* 1..8 */
    int nb32_act,
    float out4[4][8]
) {
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_NEON)
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    float32x4_t fa[4], fb[4];
    for (int p = 0; p < 4; p++) {
        fa[p] = vdupq_n_f32(0.0f);
        fb[p] = vdupq_n_f32(0.0f);
    }

    const int8_t *xq_p[4];
    const float  *xs0_p[4], *xs1_p[4], *xsum0_p[4], *xsum1_p[4];
    for (int p = 0; p < n_mp; p++) {
        int mp = mp0 + p;
        int m0 = mp * 2;
        int m1 = m0 + 1;
        xq_p[p]    = ab->xq + (size_t)mp * (size_t)nb32_act * 64u;
        xs0_p[p]   = ab->xs + (size_t)m0 * (size_t)nb32_act;
        xs1_p[p]   = (m1 < mp0 * 2 + mc) ? (ab->xs + (size_t)m1 * (size_t)nb32_act) : xs0_p[p];
        xsum0_p[p] = ab->xsum + (size_t)m0 * (size_t)nb32_act;
        xsum1_p[p] = (m1 < mp0 * 2 + mc) ? (ab->xsum + (size_t)m1 * (size_t)nb32_act) : xsum0_p[p];
    }

    for (int i = 0; i < n_b2_slice; i++) {
        const uint8_t *blk = w_quad + (size_t)(b2_start + i) * 160u;
        __builtin_prefetch(blk + 320, 0, 1);
#if defined(__ARM_FP16_FORMAT_IEEE)
        float16x8_t va_h = vld1q_f16((const __fp16 *)(blk + 128));
        float16x8_t vb_h = vld1q_f16((const __fp16 *)(blk + 144));
#else
        uint16_t pa16[8], pb16[8];
        memcpy(pa16, blk + 128, 16);
        memcpy(pb16, blk + 144, 16);
#endif

        for (int sub = 0; sub < 2; sub++) {
            const int b32 = i * 2 + sub;
            const uint8_t *sp = blk + sub * 64;

            /* Pair 0: rows (0, 1) */
            uint8x16_t raw0 = vld1q_u8(sp + 0);
            uint8x16_t raw1 = vld1q_u8(sp + 16);
            uint8x16_t u0 = vandq_u8(raw0, mask0f);
            uint8x16_t u1 = vshrq_n_u8(raw0, 4);
            uint8x16_t u2 = vandq_u8(raw1, mask0f);
            uint8x16_t u3 = vshrq_n_u8(raw1, 4);

            /* Pair 1: rows (2, 3) */
            uint8x16_t raw2 = vld1q_u8(sp + 32);
            uint8x16_t raw3 = vld1q_u8(sp + 48);
            uint8x16_t v0 = vandq_u8(raw2, mask0f);
            uint8x16_t v1 = vshrq_n_u8(raw2, 4);
            uint8x16_t v2 = vandq_u8(raw3, mask0f);
            uint8x16_t v3 = vshrq_n_u8(raw3, 4);

#if defined(__ARM_FP16_FORMAT_IEEE)
            float32x4_t va_s = vcvt_f32_f16(sub == 0 ? vget_low_f16(va_h) : vget_high_f16(va_h));
            float32x4_t vb_s = vcvt_f32_f16(sub == 0 ? vget_low_f16(vb_h) : vget_high_f16(vb_h));
            const float32x4_t va01 = vzip1q_f32(va_s, va_s);
            const float32x4_t va23 = vzip2q_f32(va_s, va_s);
            const float32x4_t vb01 = vzip1q_f32(vb_s, vb_s);
            const float32x4_t vb23 = vzip2q_f32(vb_s, vb_s);
#else
            float ta_s[4] = {
                flung_fp16_to_f32(pa16[sub * 4 + 0]), flung_fp16_to_f32(pa16[sub * 4 + 1]),
                flung_fp16_to_f32(pa16[sub * 4 + 2]), flung_fp16_to_f32(pa16[sub * 4 + 3])
            };
            float tb_s[4] = {
                flung_fp16_to_f32(pb16[sub * 4 + 0]), flung_fp16_to_f32(pb16[sub * 4 + 1]),
                flung_fp16_to_f32(pb16[sub * 4 + 2]), flung_fp16_to_f32(pb16[sub * 4 + 3])
            };
            float32x4_t va_s = vld1q_f32(ta_s);
            float32x4_t vb_s = vld1q_f32(tb_s);
            const float32x4_t va01 = vzip1q_f32(va_s, va_s);
            const float32x4_t va23 = vzip2q_f32(va_s, va_s);
            const float32x4_t vb01 = vzip1q_f32(vb_s, vb_s);
            const float32x4_t vb23 = vzip2q_f32(vb_s, vb_s);
#endif

            for (int p = 0; p < n_mp; p++) {
                const int8_t *xp = xq_p[p] + (size_t)b32 * 64u;
                int8x16_t x0 = vld1q_s8(xp + 0);
                int8x16_t x1 = vld1q_s8(xp + 16);
                int8x16_t x2 = vld1q_s8(xp + 32);
                int8x16_t x3 = vld1q_s8(xp + 48);

                int32x4_t ia = vdupq_n_s32(0);
                ia = vusmmlaq_s32(ia, u0, x0);
                ia = vusmmlaq_s32(ia, u1, x1);
                ia = vusmmlaq_s32(ia, u2, x2);
                ia = vusmmlaq_s32(ia, u3, x3);

                int32x4_t ib = vdupq_n_s32(0);
                ib = vusmmlaq_s32(ib, v0, x0);
                ib = vusmmlaq_s32(ib, v1, x1);
                ib = vusmmlaq_s32(ib, v2, x2);
                ib = vusmmlaq_s32(ib, v3, x3);

                float32x2_t vs2  = vset_lane_f32(xs1_p[p][b32],   vdup_n_f32(xs0_p[p][b32]),   1);
                float32x2_t vsm2 = vset_lane_f32(xsum1_p[p][b32], vdup_n_f32(xsum0_p[p][b32]), 1);
                const float32x4_t vs  = vcombine_f32(vs2, vs2);
                const float32x4_t vsm = vcombine_f32(vsm2, vsm2);

                fa[p] = vfmaq_f32(vfmaq_f32(fa[p], vb01, vsm), vcvtq_f32_s32(ia), vmulq_f32(va01, vs));
                fb[p] = vfmaq_f32(vfmaq_f32(fb[p], vb23, vsm), vcvtq_f32_s32(ib), vmulq_f32(va23, vs));
            }
        }
    }

    for (int p = 0; p < n_mp; p++) {
        float ta[4], tb[4];
        vst1q_f32(ta, fa[p]);
        vst1q_f32(tb, fb[p]);
        out4[0][p * 2 + 0] = ta[0];
        out4[0][p * 2 + 1] = ta[1];
        out4[1][p * 2 + 0] = ta[2];
        out4[1][p * 2 + 1] = ta[3];
        out4[2][p * 2 + 0] = tb[0];
        out4[2][p * 2 + 1] = tb[1];
        out4[3][p * 2 + 0] = tb[2];
        out4[3][p * 2 + 1] = tb[3];
    }
#else
    for (int r = 0; r < 4; r++) {
        for (int t = 0; t < mc; t++) out4[r][t] = 0.0f;
    }
    for (int i = 0; i < n_b2_slice; i++) {
        const uint8_t *blk = w_quad + (size_t)(b2_start + i) * 160u;
        uint16_t pa16[8], pb16[8];
        memcpy(pa16, blk + 128, 16);
        memcpy(pb16, blk + 144, 16);
        for (int sub = 0; sub < 2; sub++) {
            const int b32 = i * 2 + sub;
            const uint8_t *sp = blk + sub * 64;
            uint8_t u[4][32];
            for (int pair = 0; pair < 2; pair++) {
                const uint8_t *pp = sp + pair * 32;
                uint8_t *ra = u[pair * 2];
                uint8_t *rb = u[pair * 2 + 1];
                for (int k = 0; k < 8; k++) {
                    ra[0  + k] = (uint8_t)(pp[0  + k] & 0x0Fu);
                    ra[8  + k] = (uint8_t)(pp[0  + k] >> 4);
                    rb[0  + k] = (uint8_t)(pp[8  + k] & 0x0Fu);
                    rb[8  + k] = (uint8_t)(pp[8  + k] >> 4);
                    ra[16 + k] = (uint8_t)(pp[16 + k] & 0x0Fu);
                    ra[24 + k] = (uint8_t)(pp[16 + k] >> 4);
                    rb[16 + k] = (uint8_t)(pp[24 + k] & 0x0Fu);
                    rb[24 + k] = (uint8_t)(pp[24 + k] >> 4);
                }
            }
            float af[4], bf[4];
            for (int r = 0; r < 4; r++) {
                af[r] = flung_fp16_to_f32(pa16[sub * 4 + r]);
                bf[r] = flung_fp16_to_f32(pb16[sub * 4 + r]);
            }
            for (int p = 0; p < n_mp; p++) {
                const int mp = mp0 + p;
                const int t0 = p * 2;
                const int t1 = t0 + 1;
                const int m0 = mp * 2;
                const int m1 = m0 + 1;
                const int8_t *xp = ab->xq + ((size_t)mp * (size_t)nb32_act + (size_t)b32) * 64u;
                const float s0 = ab->xs[(size_t)m0 * (size_t)nb32_act + (size_t)b32];
                const float sm0 = ab->xsum[(size_t)m0 * (size_t)nb32_act + (size_t)b32];
                const float s1 = (t1 < mc) ? ab->xs[(size_t)m1 * (size_t)nb32_act + (size_t)b32] : 0.0f;
                const float sm1 = (t1 < mc) ? ab->xsum[(size_t)m1 * (size_t)nb32_act + (size_t)b32] : 0.0f;
                for (int r = 0; r < 4; r++) {
                    int32_t d0 = 0, d1 = 0;
                    for (int ch = 0; ch < 4; ch++) {
                        const int8_t *xc = xp + ch * 16;
                        const uint8_t *ur = u[r] + ch * 8;
                        for (int k = 0; k < 8; k++) {
                            d0 += (int32_t)ur[k] * (int32_t)xc[k];
                            d1 += (int32_t)ur[k] * (int32_t)xc[8 + k];
                        }
                    }
                    out4[r][t0] += af[r] * s0 * (float)d0 + bf[r] * sm0;
                    if (t1 < mc) out4[r][t1] += af[r] * s1 * (float)d1 + bf[r] * sm1;
                }
            }
        }
    }
#endif
}

/* Weight-stationary 1-quad (4 output rows) x up to 8 tokens (4 mpairs) Q8_I8MM4 kernel */
static inline void flung_q8i8mm4_1quad_tile(
    const uint8_t *w_quad,
    int b2_start,
    int n_b2_slice,
    const FlungActBuf *ab,
    int mp0,
    int n_mp, /* 1..4 */
    int mc,   /* 1..8 */
    int nb32_act,
    float out4[4][8]
) {
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_NEON)
    float32x4_t fa[4], fb[4];
    for (int p = 0; p < 4; p++) {
        fa[p] = vdupq_n_f32(0.0f);
        fb[p] = vdupq_n_f32(0.0f);
    }

    const int8_t *xq_p[4];
    const float  *xs0_p[4], *xs1_p[4];
    for (int p = 0; p < n_mp; p++) {
        int mp = mp0 + p;
        int m0 = mp * 2;
        int m1 = m0 + 1;
        xq_p[p]  = ab->xq + (size_t)mp * (size_t)nb32_act * 64u;
        xs0_p[p] = ab->xs + (size_t)m0 * (size_t)nb32_act;
        xs1_p[p] = (m1 < mp0 * 2 + mc) ? (ab->xs + (size_t)m1 * (size_t)nb32_act) : xs0_p[p];
    }

    for (int i = 0; i < n_b2_slice; i++) {
        const uint8_t *blk = w_quad + (size_t)(b2_start + i) * 272u;
        __builtin_prefetch(blk + 544, 0, 1);
#if defined(__ARM_FP16_FORMAT_IEEE)
        float16x8_t vs_h = vld1q_f16((const __fp16 *)(blk + 256));
#else
        uint16_t ps16[8];
        memcpy(ps16, blk + 256, 16);
#endif

        for (int sub = 0; sub < 2; sub++) {
            const int b32 = i * 2 + sub;
            const int8_t *wp0 = (const int8_t *)(blk + sub * 128);
            const int8_t *wp1 = wp0 + 64;

            int8x16_t u0 = vld1q_s8(wp0 + 0),  u1 = vld1q_s8(wp0 + 16);
            int8x16_t u2 = vld1q_s8(wp0 + 32), u3 = vld1q_s8(wp0 + 48);
            int8x16_t v0 = vld1q_s8(wp1 + 0),  v1 = vld1q_s8(wp1 + 16);
            int8x16_t v2 = vld1q_s8(wp1 + 32), v3 = vld1q_s8(wp1 + 48);

#if defined(__ARM_FP16_FORMAT_IEEE)
            float32x4_t va_s = vcvt_f32_f16(sub == 0 ? vget_low_f16(vs_h) : vget_high_f16(vs_h));
#else
            float ta_s[4] = {
                flung_fp16_to_f32(ps16[sub * 4 + 0]), flung_fp16_to_f32(ps16[sub * 4 + 1]),
                flung_fp16_to_f32(ps16[sub * 4 + 2]), flung_fp16_to_f32(ps16[sub * 4 + 3])
            };
            float32x4_t va_s = vld1q_f32(ta_s);
#endif
            const float32x4_t va01 = vzip1q_f32(va_s, va_s);
            const float32x4_t va23 = vzip2q_f32(va_s, va_s);

            for (int p = 0; p < n_mp; p++) {
                const int8_t *xp = xq_p[p] + (size_t)b32 * 64u;
                int8x16_t x0 = vld1q_s8(xp + 0);
                int8x16_t x1 = vld1q_s8(xp + 16);
                int8x16_t x2 = vld1q_s8(xp + 32);
                int8x16_t x3 = vld1q_s8(xp + 48);

                int32x4_t ia = vdupq_n_s32(0);
                ia = vmmlaq_s32(ia, u0, x0);
                ia = vmmlaq_s32(ia, u1, x1);
                ia = vmmlaq_s32(ia, u2, x2);
                ia = vmmlaq_s32(ia, u3, x3);

                int32x4_t ib = vdupq_n_s32(0);
                ib = vmmlaq_s32(ib, v0, x0);
                ib = vmmlaq_s32(ib, v1, x1);
                ib = vmmlaq_s32(ib, v2, x2);
                ib = vmmlaq_s32(ib, v3, x3);

                float32x2_t vs2 = vset_lane_f32(xs1_p[p][b32], vdup_n_f32(xs0_p[p][b32]), 1);
                const float32x4_t vs = vcombine_f32(vs2, vs2);

                fa[p] = vfmaq_f32(fa[p], vcvtq_f32_s32(ia), vmulq_f32(va01, vs));
                fb[p] = vfmaq_f32(fb[p], vcvtq_f32_s32(ib), vmulq_f32(va23, vs));
            }
        }
    }

    for (int p = 0; p < n_mp; p++) {
        float ta[4], tb[4];
        vst1q_f32(ta, fa[p]);
        vst1q_f32(tb, fb[p]);
        out4[0][p * 2 + 0] = ta[0];
        out4[0][p * 2 + 1] = ta[1];
        out4[1][p * 2 + 0] = ta[2];
        out4[1][p * 2 + 1] = ta[3];
        out4[2][p * 2 + 0] = tb[0];
        out4[2][p * 2 + 1] = tb[1];
        out4[3][p * 2 + 0] = tb[2];
        out4[3][p * 2 + 1] = tb[3];
    }
#else
    for (int r = 0; r < 4; r++) {
        for (int t = 0; t < mc; t++) out4[r][t] = 0.0f;
    }
    for (int i = 0; i < n_b2_slice; i++) {
        const uint8_t *blk = w_quad + (size_t)(b2_start + i) * 272u;
        uint16_t ps16[8];
        memcpy(ps16, blk + 256, 16);
        for (int sub = 0; sub < 2; sub++) {
            const int b32 = i * 2 + sub;
            float af[4];
            for (int r = 0; r < 4; r++) af[r] = flung_fp16_to_f32(ps16[sub * 4 + r]);
            for (int p = 0; p < n_mp; p++) {
                const int mp = mp0 + p;
                const int t0 = p * 2;
                const int t1 = t0 + 1;
                const int m0 = mp * 2;
                const int m1 = m0 + 1;
                const int8_t *xp = ab->xq + ((size_t)mp * (size_t)nb32_act + (size_t)b32) * 64u;
                const float s0 = ab->xs[(size_t)m0 * (size_t)nb32_act + (size_t)b32];
                const float s1 = (t1 < mc) ? ab->xs[(size_t)m1 * (size_t)nb32_act + (size_t)b32] : 0.0f;
                for (int pair = 0; pair < 2; pair++) {
                    const int8_t *wp = (const int8_t *)(blk + sub * 128 + pair * 64);
                    int32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
                    for (int ch = 0; ch < 4; ch++) {
                        const int8_t *wc = wp + ch * 16;
                        const int8_t *xc = xp + ch * 16;
                        for (int k = 0; k < 8; k++) {
                            d00 += (int32_t)wc[k]     * (int32_t)xc[k];
                            d01 += (int32_t)wc[k]     * (int32_t)xc[8 + k];
                            d10 += (int32_t)wc[8 + k] * (int32_t)xc[k];
                            d11 += (int32_t)wc[8 + k] * (int32_t)xc[8 + k];
                        }
                    }
                    int ra = pair * 2;
                    int rb = ra + 1;
                    out4[ra][t0] += af[ra] * s0 * (float)d00;
                    out4[rb][t0] += af[rb] * s0 * (float)d10;
                    if (t1 < mc) {
                        out4[ra][t1] += af[ra] * s1 * (float)d01;
                        out4[rb][t1] += af[rb] * s1 * (float)d11;
                    }
                }
            }
        }
    }
#endif
}

typedef struct {
    FlungPool         *pool;
    const FlungMatrix *mat;
    const FlungActBuf *ab;
    const float       *x_f32;
    const float       *bias_opt;
    float             *y;
    int                M;
    int                y_stride;
    int                y_col_off;
    int                r0;
    int                r1;
    int                k0;
    int                k1;
    int                x_stride;
} FlungGemmCtx;

static inline float flung_dot_f32(const float *a, const float *b, int n) {
#if defined(__ARM_NEON)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= n; i += 4) {
        s = vfmaq_f32(s, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float acc = vaddvq_f32(s);
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
#endif
}

static void flung_gemm_task(int tid, int nt, void *arg) {
    const FlungGemmCtx *c = (const FlungGemmCtx *)arg;
    const FlungMatrix *m = c->mat;
    const int n_rows = c->r1 - c->r0;
    const int M = c->M;
    const int k_slice = c->k1 - c->k0;

    if (m->kind == FLUNG_MAT_Q4_G32 || m->kind == FLUNG_MAT_Q8_I8MM4) {
        const int n_quads = n_rows / 4;
        int q_lo, q_hi;
        flung_split_range(c->pool, tid, nt, n_quads, 1, &q_lo, &q_hi);
        if (q_lo >= q_hi) return;

        const int q_base = c->r0 / 4;
        const int b2_full = m->K / 64;
        const int b2_start = c->k0 / 64;
        const int n_b2_slice = k_slice / 64;
        const int nb32_act = k_slice / 32;
        const size_t blk_bytes = (m->kind == FLUNG_MAT_Q4_G32) ? 160u : 272u;
        const size_t quad_bytes = (size_t)b2_full * blk_bytes;
        const int qb = (k_slice <= 4096) ? 8 : 4; /* ~70-160 KiB L2 weight-stationary tile */

        for (int qb0 = q_lo; qb0 < q_hi; qb0 += qb) {
            int qb1 = (qb0 + qb < q_hi) ? (qb0 + qb) : q_hi;
            for (int m0 = 0; m0 < M; m0 += 8) {
                int mc = (M - m0 < 8) ? (M - m0) : 8;
                int mp0 = m0 / 2;
                int n_mp = (mc + 1) / 2;
                for (int qi = qb0; qi < qb1; qi++) {
                    const int q_abs = q_base + qi;
                    const uint8_t *wq = m->packed + (size_t)q_abs * quad_bytes;
                    float out4[4][8];
                    if (m->kind == FLUNG_MAT_Q4_G32) {
                        flung_q4g32_1quad_tile(wq, b2_start, n_b2_slice, c->ab, mp0, n_mp, mc, nb32_act, out4);
                    } else {
                        flung_q8i8mm4_1quad_tile(wq, b2_start, n_b2_slice, c->ab, mp0, n_mp, mc, nb32_act, out4);
                    }
                    const int row_abs = q_abs * 4;
                    const int col_dst = c->y_col_off + (row_abs - c->r0);
                    if (c->bias_opt) {
                        const float b0 = c->bias_opt[row_abs + 0];
                        const float b1 = c->bias_opt[row_abs + 1];
                        const float b2 = c->bias_opt[row_abs + 2];
                        const float b3 = c->bias_opt[row_abs + 3];
                        for (int t = 0; t < mc; t++) {
                            float *yt = c->y + (size_t)(m0 + t) * (size_t)c->y_stride + col_dst;
                            yt[0] = out4[0][t] + b0;
                            yt[1] = out4[1][t] + b1;
                            yt[2] = out4[2][t] + b2;
                            yt[3] = out4[3][t] + b3;
                        }
                    } else {
                        for (int t = 0; t < mc; t++) {
                            float *yt = c->y + (size_t)(m0 + t) * (size_t)c->y_stride + col_dst;
                            yt[0] = out4[0][t];
                            yt[1] = out4[1][t];
                            yt[2] = out4[2][t];
                            yt[3] = out4[3][t];
                        }
                    }
                }
            }
        }
        return;
    }

    /* Raw fallback (F32 exact or unprepacked GGML) */
    int lo, hi;
    flung_split_range(c->pool, tid, nt, n_rows, 1, &lo, &hi);
    if (lo >= hi) return;

    float *w_tmp = NULL;
    if (m->raw_type != FLUNG_GGML_F32) {
        w_tmp = (float *)flung_aligned_alloc((size_t)m->K * sizeof(float));
        if (!w_tmp) return;
    }
    for (int ri = lo; ri < hi; ri++) {
        const int r = c->r0 + ri;
        const float *wrow = NULL;
        if (m->raw_type == FLUNG_GGML_F32) {
            wrow = (const float *)(m->raw_ptr + (size_t)r * m->raw_row_bytes);
        } else {
            (void)flung_dequant_row_f32(m->raw_ptr + (size_t)r * m->raw_row_bytes,
                                        m->raw_type, m->K, w_tmp);
            wrow = w_tmp;
        }
        const float *wslice = wrow + c->k0;
        const float bv = c->bias_opt ? c->bias_opt[r] : 0.0f;
        const int col_dst = c->y_col_off + ri;
        for (int t = 0; t < M; t++) {
            const float *xt = c->x_f32 + (size_t)t * (size_t)c->x_stride;
            c->y[(size_t)t * (size_t)c->y_stride + col_dst] = flung_dot_f32(wslice, xt, k_slice) + bv;
        }
    }
    free(w_tmp);
}

static void flung_gemm_slice(
    FlungPool *pool,
    FlungActBuf *ab,
    const FlungMatrix *mat,
    const float *x,
    int x_stride,
    int M,
    int r0,
    int r1,
    int k0,
    int k1,
    const float *bias_opt,
    float *y,
    int y_stride,
    int y_col_off,
    int reuse_quant_act
) {
    if (M <= 0 || r0 >= r1 || k0 >= k1) return;
    const int k_slice = k1 - k0;
    if ((mat->kind == FLUNG_MAT_Q4_G32 || mat->kind == FLUNG_MAT_Q8_I8MM4) && !reuse_quant_act) {
        /* When x_stride == k_slice (the standard contiguous case), quantize x directly. */
        FlungQuantActCtx qc;
        qc.x        = x;
        qc.M        = M;
        qc.K        = k_slice;
        qc.need_sum = (mat->kind == FLUNG_MAT_Q4_G32) ? 1 : 0;
        qc.ab       = ab;
        flung_parallel(pool, flung_quant_act_task, &qc);
    }

    FlungGemmCtx gc;
    gc.pool      = pool;
    gc.mat       = mat;
    gc.ab        = ab;
    gc.x_f32     = x;
    gc.bias_opt  = bias_opt;
    gc.y         = y;
    gc.M         = M;
    gc.y_stride  = y_stride;
    gc.y_col_off = y_col_off;
    gc.r0        = r0;
    gc.r1        = r1;
    gc.k0        = k0;
    gc.k1        = k1;
    gc.x_stride  = x_stride;
    flung_parallel(pool, flung_gemm_task, &gc);
}

/* ============================================================================
 * Core Runtime Struct Definition
 * ============================================================================ */
typedef struct {
    FlungMatrix attn_qkv;
    FlungMatrix attn_output;
    FlungMatrix ffn_up;
    FlungMatrix ffn_down;

    /* Raw pointers for modulation recomputation on steps change or uncached (t, t_ref) */
    TriPiFlungTensor attn_mod_raw;
    TriPiFlungTensor ffn_mod_raw;

    const float *q_norm;
    const float *k_norm;
    const float *attn_edit_a;
    const float *attn_edit_b;
    const float *ffn_edit_a;
    const float *ffn_edit_b;
} FlungLayerRt;

typedef struct {
    float   p;
    int32_t id;
} FlungCand;

typedef struct {
    int32_t  *tags; /* [FLUNG_EMB_CACHE_SLOTS] */
    uint16_t *vecs; /* [FLUNG_EMB_CACHE_SLOTS * H] FP16 unit-normalized embeddings */
} FlungEmbCache;

typedef struct {
    float  **ptrs;
    size_t   count;
    size_t   cap;
} FlungOwnedF32;

static int flung_owned_push(FlungOwnedF32 *o, float *p) {
    if (!p) return 0;
    if (o->count == o->cap) {
        size_t ncap = o->cap ? o->cap * 2u : 64u;
        float **np = (float **)realloc(o->ptrs, ncap * sizeof(float *));
        if (!np) return -1;
        o->ptrs = np;
        o->cap  = ncap;
    }
    o->ptrs[o->count++] = p;
    return 0;
}

static void flung_owned_free(FlungOwnedF32 *o) {
    for (size_t i = 0; i < o->count; i++) free(o->ptrs[i]);
    free(o->ptrs);
    o->ptrs = NULL;
    o->count = 0;
    o->cap = 0;
}

struct TriPiFlung {
    TriPiFlungSpec spec;
    FlungPool      pool;
    int            full_threads;
    int            coop_threads;

    /* Global prepacked / raw matrices */
    FlungMatrix    self_cond;
    FlungMatrix    flow_head;
    FlungMatrix    output;
    FlungLayerRt  *layers;

    /* Owned FP32 arrays when opened via tripi_flung_open_gguf */
    FlungOwnedF32  owned_f32;
    TriPiFlungLayerSpec *owned_layer_specs;

    /* Precomputed FP16 modulation cache: [nl][mod_slots][2][3*H] */
    int            mod_steps;
    int            mod_slots; /* mod_steps + 1 */
    float         *mod_t;
    float         *mod_tref;
    uint16_t      *mod_cache;
    uint64_t       mod_cache_bytes;
    double         mod_precompute_s;

    /* Head-major clean KV cache per layer */
    int            max_kv;
    int            kv_len;
    int            kv_type;
    size_t         kv_head_bytes; /* per head per token */
    uint8_t      **k_cache;       /* [nl][NKV * max_kv * kv_head_bytes] */
    uint8_t      **v_cache;       /* [nl][NKV * max_kv * kv_head_bytes] */
    uint64_t       kv_bytes;

    /* Precomputed NORM RoPE cos/sin table [rope_cap, HD/2] */
    int            rope_cap;
    float         *rope_cos;
    float         *rope_sin;
    double        *rope_omega;    /* [HD/2] for dynamic positions >= rope_cap */

    /* Forward scratch buffers (sized for block_size) */
    float         *concat_buf;    /* [L, 2*H] */
    float         *h_buf;         /* [L, H] */
    float         *u_buf;         /* [L, H] */
    float         *qkv_buf;       /* [L, 3*H] */
    float         *q_head;        /* [NH, L, HD] */
    float         *k_head;        /* [NKV, L, HD] */
    float         *v_head;        /* [NKV, L, HD] */
    float         *attn_out;      /* [L, H] */
    float         *o_buf;         /* [L, H] */
    float         *gu_buf;        /* [L, 2*FF] */
    float         *act_buf;       /* [L, FF] */
    float         *edit_tmp;      /* [L, edit_rank] (NULL if edit_rank == 0) */
    float         *h1_buf;        /* [L, H] */
    float         *h2_buf;        /* [L, H] */
    float         *mod_tmp;       /* [2 * 3 * H] fallback for uncached (t, t_ref) */
    FlungActBuf    act_q;

    /* Lazy-allocated sampler scratch */
    int            sampler_ready;
    float         *gen_logits;    /* [L, vocab] */
    float         *gen_flow;      /* [L, H] */
    float         *gen_x;         /* [L, H] */
    float         *gen_hint;      /* [L, H] */
    float         *gen_x0;        /* [L, H] */
    float         *gen_noise;     /* [L, H] */
    FlungCand     *cand_bufs[FLUNG_MAX_THREADS];
    float         *erow_bufs[FLUNG_MAX_THREADS];
    FlungEmbCache  emb_cache[FLUNG_MAX_THREADS];

    /* Optional Zhouyi V3 NPU (TNPU0002) cooperative runner */
    TriPiNpuDense27B  *npu;
    int                own_npu;
    TriPiNpuDenseInfo  npu_info;
    int                npu_geoms_asc[TRIPI_NPU_MAX_GEOMS];
    int                npu_n_geoms;
    double             npu_exec_s_acc;
    uint64_t           npu_jobs_acc;

    /* Optional Mali-G720 GPU head split hooks */
    TriPiFlungGpuHeadHooks gpu_head;
    int                    has_gpu_head;
    double                 gpu_head_s_acc;

    /* Optional runtime LoRA adapter (borrowed a/b ptrs; must outlive tripi_flung_destroy) */
    int             lora_active;
    int             lora_nl;
    int             lora_max_rank;
    float           lora_scale_mult;
    TriPiLoraLayer *lora_layers;
    float          *lora_mid;

    /* Telemetry */
    uint64_t       prepack_bytes;
    double         load_s;
};

/* ============================================================================
 * Time Conditioning & Zero-Cost Batched Modulation Precomputation
 * ============================================================================ */
static void flung_sinusoidal_time_emb(float t, int dim, float *out) {
    const int half = dim / 2;
    const double log10k = log(10000.0);
    for (int k = 0; k < half; k++) {
        double freq = exp(-log10k * (double)k / (double)half);
        double arg  = (double)t * freq;
        out[k]        = (float)cos(arg);
        out[k + half] = (float)sin(arg);
    }
    if (dim & 1) out[dim - 1] = 0.0f;
}

static int flung_matvec_raw_f32(
    const TriPiFlungTensor *w,
    const float *bias_opt,
    int N,
    int K,
    const float *x,
    float *y
) {
    if (!w || !w->ptr) return -1;
    size_t rb = flung_ggml_row_bytes(w->ggml_type, K);
    if (rb == 0) return -1;
    float *wtmp = NULL;
    if (w->ggml_type != FLUNG_GGML_F32) {
        wtmp = (float *)flung_aligned_alloc((size_t)K * sizeof(float));
        if (!wtmp) return -1;
    }
    for (int r = 0; r < N; r++) {
        const float *wr;
        if (w->ggml_type == FLUNG_GGML_F32) {
            wr = (const float *)(w->ptr + (size_t)r * rb);
        } else {
            if (flung_dequant_row_f32(w->ptr + (size_t)r * rb, w->ggml_type, K, wtmp) != 0) {
                free(wtmp);
                return -1;
            }
            wr = wtmp;
        }
        float v = flung_dot_f32(wr, x, K);
        if (bias_opt) v += bias_opt[r];
        y[r] = v;
    }
    free(wtmp);
    return 0;
}

static int flung_compute_c_act(const TriPiFlung *f, float t, float t_ref, float *out_c_act) {
    const int H    = f->spec.H;
    const int tdim = f->spec.time_embed_dim;
    float *emb  = (float *)flung_aligned_alloc((size_t)tdim * sizeof(float));
    float *h1   = (float *)flung_aligned_alloc((size_t)H * sizeof(float));
    float *c    = (float *)flung_aligned_alloc((size_t)H * sizeof(float));
    float *cref = (float *)flung_aligned_alloc((size_t)H * sizeof(float));
    if (!emb || !h1 || !c || !cref) {
        free(emb); free(h1); free(c); free(cref);
        return -1;
    }

    flung_sinusoidal_time_emb(t, tdim, emb);
    if (flung_matvec_raw_f32(&f->spec.time_in_w, f->spec.time_in_b, H, tdim, emb, h1) != 0) goto fail;
    for (int i = 0; i < H; i++) h1[i] = flung_silu_f32(h1[i]);
    if (flung_matvec_raw_f32(&f->spec.time_out_w, f->spec.time_out_b, H, H, h1, c) != 0) goto fail;

    if (t != 0.0f) {
        flung_sinusoidal_time_emb(t_ref, tdim, emb);
        if (flung_matvec_raw_f32(&f->spec.time_ref_in_w, f->spec.time_ref_in_b, H, tdim, emb, h1) != 0) goto fail;
        for (int i = 0; i < H; i++) h1[i] = flung_silu_f32(h1[i]);
        if (flung_matvec_raw_f32(&f->spec.time_ref_out_w, f->spec.time_ref_out_b, H, H, h1, cref) != 0) goto fail;
        for (int i = 0; i < H; i++) c[i] += cref[i];
    }

    for (int i = 0; i < H; i++) out_c_act[i] = flung_silu_f32(c[i]);

    free(emb); free(h1); free(c); free(cref);
    return 0;
fail:
    free(emb); free(h1); free(c); free(cref);
    return -1;
}

typedef struct {
    FlungPool              *pool;
    const TriPiFlungTensor *w;
    int                     N;      /* 3 * H */
    int                     K;      /* H */
    int                     S;      /* steps + 1 */
    const float            *c_act;  /* [S, K] FP32 */
    const int8_t           *cq;     /* [S, K] Q8_0 quants (when Q2_0 fast path active) */
    const float            *cd;     /* [S, K/32] Q8_0 scales */
    uint16_t               *dst;    /* base for this (layer, which): stride = 2 * N between slots */
    size_t                  slot_stride; /* 2 * 3 * H */
    _Atomic int             err;
} FlungModPrecompCtx;

static inline uint16_t flung_f32_to_fp16_clamped(float v) {
    if (v > 65504.0f) v = 65504.0f;
    else if (v < -65504.0f) v = -65504.0f;
    return flung_f32_to_fp16(v);
}

static void flung_mod_precomp_task(int tid, int nt, void *arg) {
    FlungModPrecompCtx *c = (FlungModPrecompCtx *)arg;
    const int N = c->N;
    const int K = c->K;
    const int S = c->S;
    int r0, r1;
    flung_split_range(c->pool, tid, nt, N, 1, &r0, &r1);
    if (r0 >= r1) return;

    const size_t rb = flung_ggml_row_bytes(c->w->ggml_type, K);
    if (rb == 0) {
        atomic_store(&c->err, -1);
        return;
    }

#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
    if (c->w->ggml_type == FLUNG_GGML_Q2_0 && (K % 64) == 0 && c->cq && c->cd) {
        const int nb64 = K / 64;
        const int nb32 = K / 32;
        int8_t *w_q = (int8_t *)flung_aligned_alloc((size_t)K);
        float  *w_d = (float  *)flung_aligned_alloc((size_t)nb64 * sizeof(float));
        if (!w_q || !w_d) {
            free(w_q); free(w_d);
            atomic_store(&c->err, -1);
            return;
        }
        for (int r = r0; r < r1; r++) {
            const uint8_t *wrow = c->w->ptr + (size_t)r * rb;
            for (int b = 0; b < nb64; b++) {
                const uint8_t *wb = wrow + (size_t)b * 18u;
                uint16_t hd;
                memcpy(&hd, wb, 2);
                w_d[b] = flung_fp16_to_f32(hd);
                const uint8_t *qs = wb + 2;
                int8_t *wdst = w_q + (size_t)b * 64u;
                for (int j = 0; j < 16; j++) {
                    uint8_t v = qs[j];
                    wdst[j * 4 + 0] = (int8_t)((int)(v & 3u) - 1);
                    wdst[j * 4 + 1] = (int8_t)((int)((v >> 2) & 3u) - 1);
                    wdst[j * 4 + 2] = (int8_t)((int)((v >> 4) & 3u) - 1);
                    wdst[j * 4 + 3] = (int8_t)((int)(v >> 6) - 1);
                }
            }
            for (int s = 0; s < S; s++) {
                const int8_t *xq = c->cq + (size_t)s * (size_t)K;
                const float  *xd = c->cd + (size_t)s * (size_t)nb32;
                float sumf = 0.0f;
                for (int b = 0; b < nb64; b++) {
                    const int8_t *wb = w_q + (size_t)b * 64u;
                    const int8_t *xb = xq  + (size_t)b * 64u;
                    int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wb + 0),  vld1q_s8(xb + 0)),
                                             vld1q_s8(wb + 16), vld1q_s8(xb + 16));
                    int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(wb + 32), vld1q_s8(xb + 32)),
                                             vld1q_s8(wb + 48), vld1q_s8(xb + 48));
                    sumf += w_d[b] * (xd[b * 2] * (float)vaddvq_s32(a0) + xd[b * 2 + 1] * (float)vaddvq_s32(a1));
                }
                c->dst[(size_t)s * c->slot_stride + (size_t)r] = flung_f32_to_fp16_clamped(sumf);
            }
        }
        free(w_q);
        free(w_d);
        return;
    }
#endif

    float *w_row = (float *)flung_aligned_alloc((size_t)K * sizeof(float));
    if (!w_row) {
        atomic_store(&c->err, -1);
        return;
    }
    for (int r = r0; r < r1; r++) {
        if (flung_dequant_row_f32(c->w->ptr + (size_t)r * rb, c->w->ggml_type, K, w_row) != 0) {
            atomic_store(&c->err, -1);
            free(w_row);
            return;
        }
        for (int s = 0; s < S; s++) {
            float v = flung_dot_f32(w_row, c->c_act + (size_t)s * (size_t)K, K);
            c->dst[(size_t)s * c->slot_stride + (size_t)r] = flung_f32_to_fp16_clamped(v);
        }
    }
    free(w_row);
}

static void flung_compute_schedule_times(const TriPiFlungSpec *spec, int steps, float *out_t, float *out_tref) {
    out_t[0]    = 0.0f;
    out_tref[0] = 0.0f;
    for (int i = 0; i < steps; i++) {
        float t  = 1.0f + (spec->t_min - 1.0f) * (float)i / (float)steps;
        float tn = 1.0f + (spec->t_min - 1.0f) * (float)(i + 1) / (float)steps;
        if (t > spec->eps_min) {
            double dt = (double)t - (double)tn;
            if (dt < 0.0) dt = 0.0;
            double a = 1.0 - (double)spec->sde_gamma * dt;
            if (a < 0.0) a = 0.0;
            if (a > 1.0) a = 1.0;
            double s = 1.0 - a * (1.0 - (double)t);
            t = (float)s;
        }
        out_t[i + 1]    = t;
        out_tref[i + 1] = tn;
    }
}

int tripi_flung_precompute_mods(TriPiFlung *f, int steps) {
    if (!f || steps < 2) return -1;
    if (f->mod_cache && f->mod_steps == steps) return 0;

    double t0 = flung_now_sec();
    const int nl = f->spec.nl;
    const int H  = f->spec.H;
    const int S  = steps + 1;
    const size_t n_mod = (size_t)3 * (size_t)H;
    const size_t slot_stride = 2u * n_mod;
    const size_t total_elems = (size_t)nl * (size_t)S * slot_stride;
    const size_t total_bytes = total_elems * sizeof(uint16_t);

    float    *ts    = (float *)malloc((size_t)S * sizeof(float));
    float    *trefs = (float *)malloc((size_t)S * sizeof(float));
    float    *c_act = (float *)flung_aligned_alloc((size_t)S * (size_t)H * sizeof(float));
    uint16_t *cache = (uint16_t *)flung_aligned_alloc(total_bytes);
    if (!ts || !trefs || !c_act || !cache) {
        free(ts); free(trefs); free(c_act); free(cache);
        return -1;
    }

    flung_compute_schedule_times(&f->spec, steps, ts, trefs);
    for (int s = 0; s < S; s++) {
        if (flung_compute_c_act(f, ts[s], trefs[s], c_act + (size_t)s * (size_t)H) != 0) {
            free(ts); free(trefs); free(c_act); free(cache);
            return -1;
        }
    }

    /* Pre-quantize c_act to Q8_0 once for fast Q2_0 dotprod on ARM64 */
    int8_t *cq = NULL;
    float  *cd = NULL;
    if ((H % 64) == 0) {
        const int nb32 = H / 32;
        cq = (int8_t *)flung_aligned_alloc((size_t)S * (size_t)H);
        cd = (float  *)flung_aligned_alloc((size_t)S * (size_t)nb32 * sizeof(float));
        if (cq && cd) {
            for (int s = 0; s < S; s++) {
                const float *row = c_act + (size_t)s * (size_t)H;
                int8_t *qr = cq + (size_t)s * (size_t)H;
                float  *dr = cd + (size_t)s * (size_t)nb32;
                for (int b = 0; b < nb32; b++) {
                    const float *xb = row + b * 32;
                    float amax = 0.0f;
                    for (int i = 0; i < 32; i++) {
                        float a = fabsf(xb[i]);
                        if (a > amax) amax = a;
                    }
                    float d = amax / 127.0f;
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    dr[b] = d;
                    for (int i = 0; i < 32; i++) {
                        long v = lrintf(xb[i] * id);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        qr[b * 32 + i] = (int8_t)v;
                    }
                }
            }
        } else {
            free(cq); free(cd);
            cq = NULL; cd = NULL;
        }
    }

    for (int l = 0; l < nl; l++) {
        uint16_t *layer_base = cache + (size_t)l * (size_t)S * slot_stride;
        for (int which = 0; which < 2; which++) {
            const TriPiFlungTensor *wt = (which == 0) ? &f->layers[l].attn_mod_raw : &f->layers[l].ffn_mod_raw;
            FlungModPrecompCtx mc;
            mc.pool        = &f->pool;
            mc.w           = wt;
            mc.N           = 3 * H;
            mc.K           = H;
            mc.S           = S;
            mc.c_act       = c_act;
            mc.cq          = cq;
            mc.cd          = cd;
            mc.dst         = layer_base + (size_t)which * n_mod;
            mc.slot_stride = slot_stride;
            atomic_store(&mc.err, 0);
            flung_parallel(&f->pool, flung_mod_precomp_task, &mc);
            if (atomic_load(&mc.err) != 0) {
                free(cq); free(cd);
                free(ts); free(trefs); free(c_act); free(cache);
                return -1;
            }
            if (f->spec.mod_is_file_mmap && wt->ptr && wt->nbytes > 0) {
                flung_madvise_dontneed_interior(wt->ptr, (size_t)wt->nbytes);
            }
        }
    }

    free(cq);
    free(cd);
    free(c_act);

    free(f->mod_t);
    free(f->mod_tref);
    free(f->mod_cache);
    f->mod_steps        = steps;
    f->mod_slots        = S;
    f->mod_t            = ts;
    f->mod_tref         = trefs;
    f->mod_cache        = cache;
    f->mod_cache_bytes  = (uint64_t)total_bytes;
    f->mod_precompute_s = flung_now_sec() - t0;
    return 0;
}

/* ============================================================================
 * Vector Primitives: Non-Affine LayerNorm + Modulation, SwiGLU, Gate+Edit+Res
 * ============================================================================ */
typedef struct {
    const float    *x;
    const uint16_t *mod_f16; /* [3*H] or NULL if mod_f32 != NULL or plain LN */
    const float    *mod_f32; /* [3*H] or NULL */
    float          *out;
    int             n;
    int             H;
    float           eps;
} FlungLnModCtx;

static void flung_ln_mod_task(int tid, int nt, void *arg) {
    const FlungLnModCtx *c = (const FlungLnModCtx *)arg;
    const int H = c->H;
    const float eps = c->eps;
    const uint16_t *mf16 = c->mod_f16;
    const float *mf32 = c->mod_f32;

    for (int r = tid; r < c->n; r += nt) {
        const float *xr = c->x + (size_t)r * (size_t)H;
        float *yr = c->out + (size_t)r * (size_t)H;
        double sum = 0.0;
        for (int i = 0; i < H; i++) sum += (double)xr[i];
        double mean = sum / (double)H;
        double var = 0.0;
        for (int i = 0; i < H; i++) {
            double d = (double)xr[i] - mean;
            var += d * d;
        }
        const float fmean = (float)mean;
        const float inv = 1.0f / sqrtf((float)(var / (double)H) + eps);
        if (mf16) {
            const uint16_t *shift = mf16;
            const uint16_t *scale = mf16 + H;
            for (int i = 0; i < H; i++) {
                float xn = (xr[i] - fmean) * inv;
                yr[i] = (1.0f + flung_fp16_to_f32(scale[i])) * xn + flung_fp16_to_f32(shift[i]);
            }
        } else if (mf32) {
            const float *shift = mf32;
            const float *scale = mf32 + H;
            for (int i = 0; i < H; i++) {
                float xn = (xr[i] - fmean) * inv;
                yr[i] = (1.0f + scale[i]) * xn + shift[i];
            }
        } else {
            for (int i = 0; i < H; i++) {
                yr[i] = (xr[i] - fmean) * inv;
            }
        }
    }
}

typedef struct {
    const float *gu;
    float       *act;
    int          n;
    int          FF;
    int          gu_stride;
    int          act_stride;
    int          ff_width;
} FlungSwiGluCtx;

static void flung_swiglu_task(int tid, int nt, void *arg) {
    const FlungSwiGluCtx *c = (const FlungSwiGluCtx *)arg;
    const int W = c->ff_width;
    for (int r = tid; r < c->n; r += nt) {
        const float *gt = c->gu + (size_t)r * (size_t)c->gu_stride;
        const float *ut = gt + c->FF;
        float *dst = c->act + (size_t)r * (size_t)c->act_stride;
        int i = 0;
#if defined(__ARM_NEON)
        const float32x4_t one = vdupq_n_f32(1.0f);
        for (; i + 4 <= W; i += 4) {
            float32x4_t g = vld1q_f32(gt + i);
            float32x4_t u = vld1q_f32(ut + i);
            float32x4_t sig = vdivq_f32(g, vaddq_f32(one, flung_fast_exp_f32x4(vnegq_f32(g))));
            vst1q_f32(dst + i, vmulq_f32(sig, u));
        }
#endif
        for (; i < W; i++) {
            dst[i] = flung_silu_f32(gt[i]) * ut[i];
        }
    }
}

typedef struct {
    float          *h;
    float          *y;
    const uint16_t *gate_f16;
    const float    *gate_f32;
    const float    *edit_a;   /* [R, H] or NULL */
    const float    *edit_b;   /* [H, R] or NULL */
    float          *edit_tmp; /* [n, R] */
    int             n;
    int             H;
    int             R;
} FlungGateEditResCtx;

static void flung_gate_edit_res_task(int tid, int nt, void *arg) {
    const FlungGateEditResCtx *c = (const FlungGateEditResCtx *)arg;
    const int H = c->H;
    const int R = c->R;
    for (int r = tid; r < c->n; r += nt) {
        float *hr = c->h + (size_t)r * (size_t)H;
        float *yr = c->y + (size_t)r * (size_t)H;
        if (c->gate_f16) {
            for (int i = 0; i < H; i++) yr[i] *= flung_fp16_to_f32(c->gate_f16[i]);
        } else if (c->gate_f32) {
            for (int i = 0; i < H; i++) yr[i] *= c->gate_f32[i];
        }
        if (R > 0 && c->edit_a && c->edit_b && c->edit_tmp) {
            float *er = c->edit_tmp + (size_t)r * (size_t)R;
            for (int k = 0; k < R; k++) {
                er[k] = flung_dot_f32(c->edit_a + (size_t)k * (size_t)H, yr, H);
            }
            for (int i = 0; i < H; i++) {
                float delta = flung_dot_f32(c->edit_b + (size_t)i * (size_t)R, er, R);
                hr[i] += yr[i] + delta;
            }
        } else {
            int i = 0;
#if defined(__ARM_NEON)
            for (; i + 4 <= H; i += 4) {
                vst1q_f32(hr + i, vaddq_f32(vld1q_f32(hr + i), vld1q_f32(yr + i)));
            }
#endif
            for (; i < H; i++) hr[i] += yr[i];
        }
    }
}

/* ============================================================================
 * QKV Split, Per-Head QK-RMSNorm, Exact NORM RoPE & Head-Major KV Store
 * ============================================================================ */
typedef struct {
    const TriPiFlung *f;
    const float      *qkv;
    const int32_t    *positions;
    const float      *q_norm;
    const float      *k_norm;
    float            *q_head; /* [NH, n, HD] */
    float            *k_head; /* [NKV, n, HD] */
    float            *v_head; /* [NKV, n, HD] */
    int               n;
} FlungQkvPrepCtx;

static inline void flung_rmsnorm_head(float *v, const float *w, int HD, float eps) {
    float ss = 0.0f;
#if defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    int d = 0;
    for (; d + 4 <= HD; d += 4) {
        float32x4_t x = vld1q_f32(v + d);
        acc = vfmaq_f32(acc, x, x);
    }
    ss = vaddvq_f32(acc);
    for (; d < HD; d++) ss += v[d] * v[d];
#else
    for (int d = 0; d < HD; d++) ss += v[d] * v[d];
#endif
    const float inv = 1.0f / sqrtf(ss / (float)HD + eps);
    for (int d = 0; d < HD; d++) {
        v[d] = (v[d] * inv) * w[d];
    }
}

static inline void flung_apply_rope_norm_head(float *v, const float *cs, const float *sn, int HD) {
    const int half = HD / 2;
    for (int k = 0; k < half; k++) {
        float x0 = v[2 * k];
        float x1 = v[2 * k + 1];
        float c  = cs[k];
        float s  = sn[k];
        v[2 * k]     = x0 * c - x1 * s;
        v[2 * k + 1] = x0 * s + x1 * c;
    }
}

static void flung_qkv_prep_task(int tid, int nt, void *arg) {
    const FlungQkvPrepCtx *c = (const FlungQkvPrepCtx *)arg;
    const TriPiFlung *f = c->f;
    const int H   = f->spec.H;
    const int NH  = f->spec.NH;
    const int NKV = f->spec.NKV;
    const int HD  = f->spec.HD;
    const int half = HD / 2;
    const int n   = c->n;
    const float rms_eps = f->spec.rms_eps;

    float cs_dyn[256];
    float sn_dyn[256];

    for (int r = tid; r < n; r += nt) {
        const float *row = c->qkv + (size_t)r * (size_t)(3 * H);
        const float *qr  = row;
        const float *kr  = row + H;
        const float *vr  = row + 2 * H;

        const int pos = c->positions[r];
        const float *cs, *sn;
        if (pos >= 0 && pos < f->rope_cap) {
            cs = f->rope_cos + (size_t)pos * (size_t)half;
            sn = f->rope_sin + (size_t)pos * (size_t)half;
        } else {
            for (int k = 0; k < half && k < 256; k++) {
                double ang = (double)pos * f->rope_omega[k];
                cs_dyn[k] = (float)cos(ang);
                sn_dyn[k] = (float)sin(ang);
            }
            cs = cs_dyn;
            sn = sn_dyn;
        }

        for (int h = 0; h < NH; h++) {
            float *dst = c->q_head + ((size_t)h * (size_t)n + (size_t)r) * (size_t)HD;
            memcpy(dst, qr + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
            flung_rmsnorm_head(dst, c->q_norm, HD, rms_eps);
            flung_apply_rope_norm_head(dst, cs, sn, HD);
        }
        for (int h = 0; h < NKV; h++) {
            float *dk = c->k_head + ((size_t)h * (size_t)n + (size_t)r) * (size_t)HD;
            float *dv = c->v_head + ((size_t)h * (size_t)n + (size_t)r) * (size_t)HD;
            memcpy(dk, kr + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
            memcpy(dv, vr + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
            flung_rmsnorm_head(dk, c->k_norm, HD, rms_eps);
            flung_apply_rope_norm_head(dk, cs, sn, HD);
        }
    }
}

static inline void flung_quant_q8_0_vec(const float *src, int len, uint8_t *dst) {
    const int nb = len / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + b * 32;
        float amax = 0.0f;
#if defined(__ARM_NEON)
        float32x4_t v0 = vabsq_f32(vld1q_f32(x +  0)), v1 = vabsq_f32(vld1q_f32(x +  4));
        float32x4_t v2 = vabsq_f32(vld1q_f32(x +  8)), v3 = vabsq_f32(vld1q_f32(x + 12));
        float32x4_t v4 = vabsq_f32(vld1q_f32(x + 16)), v5 = vabsq_f32(vld1q_f32(x + 20));
        float32x4_t v6 = vabsq_f32(vld1q_f32(x + 24)), v7 = vabsq_f32(vld1q_f32(x + 28));
        amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)),
                                    vmaxq_f32(vmaxq_f32(v4, v5), vmaxq_f32(v6, v7))));
#else
        for (int i = 0; i < 32; i++) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
#endif
        float d  = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint16_t dh = flung_f32_to_fp16(d);
        uint8_t *blk = dst + (size_t)b * 34u;
        memcpy(blk, &dh, 2);
        int8_t *qs = (int8_t *)(blk + 2);
        for (int i = 0; i < 32; i++) {
            long v = lrintf(x[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qs[i] = (int8_t)v;
        }
    }
}

typedef struct {
    const TriPiFlung *f;
    int               layer;
    int               kv_pos0;
    int               n;
    const float      *k_head;
    const float      *v_head;
} FlungKvCommitCtx;

static void flung_kv_commit_task(int tid, int nt, void *arg) {
    const FlungKvCommitCtx *c = (const FlungKvCommitCtx *)arg;
    const TriPiFlung *f = c->f;
    const int NKV = f->spec.NKV;
    const int HD  = f->spec.HD;
    const int n   = c->n;
    const size_t hb = f->kv_head_bytes;
    const size_t head_stride = (size_t)f->max_kv * hb;
    uint8_t *kc = f->k_cache[c->layer];
    uint8_t *vc = f->v_cache[c->layer];

    for (int h = tid; h < NKV; h += nt) {
        const float *ks = c->k_head + (size_t)h * (size_t)n * (size_t)HD;
        const float *vs = c->v_head + (size_t)h * (size_t)n * (size_t)HD;
        uint8_t *kd = kc + (size_t)h * head_stride + (size_t)c->kv_pos0 * hb;
        uint8_t *vd = vc + (size_t)h * head_stride + (size_t)c->kv_pos0 * hb;
        if (f->kv_type == TRIPI_FLUNG_KV_Q8_0) {
            for (int r = 0; r < n; r++) {
                flung_quant_q8_0_vec(ks + (size_t)r * (size_t)HD, HD, kd + (size_t)r * hb);
                flung_quant_q8_0_vec(vs + (size_t)r * (size_t)HD, HD, vd + (size_t)r * hb);
            }
        } else {
            for (int r = 0; r < n; r++) {
                const float *kr = ks + (size_t)r * (size_t)HD;
                const float *vr = vs + (size_t)r * (size_t)HD;
                uint16_t *k16 = (uint16_t *)(kd + (size_t)r * hb);
                uint16_t *v16 = (uint16_t *)(vd + (size_t)r * hb);
                for (int d = 0; d < HD; d++) {
                    k16[d] = flung_f32_to_fp16(kr[d]);
                    v16[d] = flung_f32_to_fp16(vr[d]);
                }
            }
        }
    }
}

/* ============================================================================
 * Bidirectional Non-Causal Block FlashAttention (Q8_0 / FP16 Cache + FP32 Cur)
 * ============================================================================ */
static inline float flung_dot_f32_q8_0(const float *q, const uint8_t *k_q8, int HD) {
    const int nb = HD / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = k_q8 + (size_t)b * 34u;
        uint16_t hd;
        memcpy(&hd, blk, 2);
        const float d = flung_fp16_to_f32(hd);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *qb = q + b * 32;
#if defined(__ARM_NEON)
        int8x16_t k0 = vld1q_s8(qs + 0), k1 = vld1q_s8(qs + 16);
        int16x8_t l0 = vmovl_s8(vget_low_s8(k0)),  l1 = vmovl_s8(vget_high_s8(k0));
        int16x8_t h0 = vmovl_s8(vget_low_s8(k1)),  h1 = vmovl_s8(vget_high_s8(k1));
        float32x4_t a0 = vmulq_f32(vld1q_f32(qb +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))));
        float32x4_t a1 = vmulq_f32(vld1q_f32(qb +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))));
        a0 = vfmaq_f32(a0, vld1q_f32(qb +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))));
        a1 = vfmaq_f32(a1, vld1q_f32(qb + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))));
        a0 = vfmaq_f32(a0, vld1q_f32(qb + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))));
        a1 = vfmaq_f32(a1, vld1q_f32(qb + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))));
        a0 = vfmaq_f32(a0, vld1q_f32(qb + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))));
        a1 = vfmaq_f32(a1, vld1q_f32(qb + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))));
        sum += d * vaddvq_f32(vaddq_f32(a0, a1));
#else
        float bsum = 0.0f;
        for (int i = 0; i < 32; i++) bsum += qb[i] * (float)qs[i];
        sum += d * bsum;
#endif
    }
    return sum;
}

#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
static inline float flung_dot_q8_0_q8_0(const uint8_t *q_q8, const uint8_t *k_q8, int HD) {
    const int nb = HD / 32;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *qb = q_q8 + (size_t)b * 34u;
        const uint8_t *kb = k_q8 + (size_t)b * 34u;
        uint16_t hq, hk;
        memcpy(&hq, qb, 2);
        memcpy(&hk, kb, 2);
        const int8_t *qq = (const int8_t *)(qb + 2);
        const int8_t *kq = (const int8_t *)(kb + 2);
        int32x4_t acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qq), vld1q_s8(kq)),
                                  vld1q_s8(qq + 16), vld1q_s8(kq + 16));
        sum += flung_fp16_to_f32(hq) * flung_fp16_to_f32(hk) * (float)vaddvq_s32(acc);
    }
    return sum;
}
#endif

static inline void flung_axpy_f32_q8_0(float *dst, const uint8_t *v_q8, float w, int HD) {
    const int nb = HD / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = v_q8 + (size_t)b * 34u;
        uint16_t hd;
        memcpy(&hd, blk, 2);
        const float wd = w * flung_fp16_to_f32(hd);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *o = dst + b * 32;
#if defined(__ARM_NEON)
        const float32x4_t vw = vdupq_n_f32(wd);
        int8x16_t v0 = vld1q_s8(qs + 0), v1 = vld1q_s8(qs + 16);
        int16x8_t l0 = vmovl_s8(vget_low_s8(v0)),  l1 = vmovl_s8(vget_high_s8(v0));
        int16x8_t h0 = vmovl_s8(vget_low_s8(v1)),  h1 = vmovl_s8(vget_high_s8(v1));
        vst1q_f32(o +  0, vfmaq_f32(vld1q_f32(o +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vw));
        vst1q_f32(o +  4, vfmaq_f32(vld1q_f32(o +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vw));
        vst1q_f32(o +  8, vfmaq_f32(vld1q_f32(o +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vw));
        vst1q_f32(o + 12, vfmaq_f32(vld1q_f32(o + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vw));
        vst1q_f32(o + 16, vfmaq_f32(vld1q_f32(o + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vw));
        vst1q_f32(o + 20, vfmaq_f32(vld1q_f32(o + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vw));
        vst1q_f32(o + 24, vfmaq_f32(vld1q_f32(o + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vw));
        vst1q_f32(o + 28, vfmaq_f32(vld1q_f32(o + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vw));
#else
        for (int i = 0; i < 32; i++) o[i] += wd * (float)qs[i];
#endif
    }
}

static inline float flung_dot_f32_f16(const float *q, const uint16_t *k_f16, int HD) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        float16x8_t kh = vld1q_f16((const __fp16 *)(k_f16 + d));
        s0 = vfmaq_f32(s0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(kh)));
        s1 = vfmaq_f32(s1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(kh)));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; d < HD; d++) sum += q[d] * flung_fp16_to_f32(k_f16[d]);
    return sum;
#else
    float sum = 0.0f;
    for (int d = 0; d < HD; d++) sum += q[d] * flung_fp16_to_f32(k_f16[d]);
    return sum;
#endif
}

static inline void flung_axpy_f32_f16(float *dst, const uint16_t *v_f16, float w, int HD) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    const float32x4_t vw = vdupq_n_f32(w);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        float16x8_t vh = vld1q_f16((const __fp16 *)(v_f16 + d));
        vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vcvt_f32_f16(vget_low_f16(vh)),  vw));
        vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vcvt_f32_f16(vget_high_f16(vh)), vw));
    }
    for (; d < HD; d++) dst[d] += w * flung_fp16_to_f32(v_f16[d]);
#else
    for (int d = 0; d < HD; d++) dst[d] += w * flung_fp16_to_f32(v_f16[d]);
#endif
}

static inline void flung_axpy_f32_f32(float *dst, const float *v, float w, int HD) {
#if defined(__ARM_NEON)
    const float32x4_t vw = vdupq_n_f32(w);
    int d = 0;
    for (; d + 8 <= HD; d += 8) {
        vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vld1q_f32(v + d),     vw));
        vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(v + d + 4), vw));
    }
    for (; d < HD; d++) dst[d] += w * v[d];
#else
    for (int d = 0; d < HD; d++) dst[d] += w * v[d];
#endif
}

static inline void flung_scale_f32(float *dst, float s, int n) {
#if defined(__ARM_NEON)
    const float32x4_t vs = vdupq_n_f32(s);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vs));
    for (; i < n; i++) dst[i] *= s;
#else
    for (int i = 0; i < n; i++) dst[i] *= s;
#endif
}

typedef struct {
    const TriPiFlung *f;
    int               layer;
    int               n;
    int               kv_len;
    float             scale;
    const float      *q_head;   /* [NH, n, HD] */
    const float      *k_head;   /* [NKV, n, HD] */
    const float      *v_head;   /* [NKV, n, HD] */
    float            *attn_out; /* [n, H] */
} FlungAttnCtx;

static void flung_attn_task(int tid, int nt, void *arg) {
    const FlungAttnCtx *c = (const FlungAttnCtx *)arg;
    const TriPiFlung *f = c->f;
    const int NH     = f->spec.NH;
    const int NKV    = f->spec.NKV;
    const int HD     = f->spec.HD;
    const int H      = f->spec.H;
    const int gqa    = NH / NKV;
    const int n      = c->n;
    const int kv_len = c->kv_len;
    const float scale = c->scale;
    const size_t hb  = f->kv_head_bytes;
    const size_t head_stride = (size_t)f->max_kv * hb;
    const uint8_t *kc_layer = f->k_cache[c->layer];
    const uint8_t *vc_layer = f->v_cache[c->layer];

    const int n_qtiles = (n + FLUNG_Q_TILE - 1) / FLUNG_Q_TILE;
    const int total_jobs = NH * n_qtiles;

    float scores[FLUNG_Q_TILE][FLUNG_KV_TILE];
    float o_acc[FLUNG_Q_TILE][256];
    float m_run[FLUNG_Q_TILE];
    float l_run[FLUNG_Q_TILE];
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
    uint8_t q_q8[FLUNG_Q_TILE][8 * 34]; /* up to HD = 256 */
    const int use_q8_dot = (f->kv_type == TRIPI_FLUNG_KV_Q8_0 && kv_len > 0 && (HD % 32) == 0 && HD <= 256);
#endif

    for (int job = tid; job < total_jobs; job += nt) {
        const int h   = job / n_qtiles;
        const int qt  = job % n_qtiles;
        const int kvh = h / gqa;
        const int r0  = qt * FLUNG_Q_TILE;
        const int rq  = (n - r0 < FLUNG_Q_TILE) ? (n - r0) : FLUNG_Q_TILE;

        const float *qh_base = c->q_head + ((size_t)h * (size_t)n + (size_t)r0) * (size_t)HD;
        const float *kh_cur  = c->k_head + (size_t)kvh * (size_t)n * (size_t)HD;
        const float *vh_cur  = c->v_head + (size_t)kvh * (size_t)n * (size_t)HD;
        const uint8_t *kh_cache = kc_layer + (size_t)kvh * head_stride;
        const uint8_t *vh_cache = vc_layer + (size_t)kvh * head_stride;

        for (int q = 0; q < rq; q++) {
            memset(o_acc[q], 0, (size_t)HD * sizeof(float));
            m_run[q] = -1e30f;
            l_run[q] = 0.0f;
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
            if (use_q8_dot) {
                flung_quant_q8_0_vec(qh_base + (size_t)q * (size_t)HD, HD, q_q8[q]);
            }
#endif
        }

        /* Pass 1: committed clean KV prefix [0 .. kv_len) */
        for (int kb = 0; kb < kv_len; kb += FLUNG_KV_TILE) {
            const int tlen = (kv_len - kb < FLUNG_KV_TILE) ? (kv_len - kb) : FLUNG_KV_TILE;
            for (int q = 0; q < rq; q++) {
                const float *qp = qh_base + (size_t)q * (size_t)HD;
                float tmx = -1e30f;
                for (int i = 0; i < tlen; i++) {
                    const uint8_t *kp = kh_cache + (size_t)(kb + i) * hb;
                    float s;
                    if (f->kv_type == TRIPI_FLUNG_KV_Q8_0) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_NEON)
                        if (use_q8_dot) s = flung_dot_q8_0_q8_0(q_q8[q], kp, HD) * scale;
                        else            s = flung_dot_f32_q8_0(qp, kp, HD) * scale;
#else
                        s = flung_dot_f32_q8_0(qp, kp, HD) * scale;
#endif
                    } else {
                        s = flung_dot_f32_f16(qp, (const uint16_t *)kp, HD) * scale;
                    }
                    scores[q][i] = s;
                    if (s > tmx) tmx = s;
                }
                float new_m = (tmx > m_run[q]) ? tmx : m_run[q];
                if (m_run[q] > -1e29f && new_m > m_run[q]) {
                    float alpha = expf(m_run[q] - new_m);
                    flung_scale_f32(o_acc[q], alpha, HD);
                    l_run[q] *= alpha;
                }
                float tsum = 0.0f;
                int i = 0;
#if defined(__ARM_NEON)
                float32x4_t vmx = vdupq_n_f32(new_m);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                for (; i + 4 <= tlen; i += 4) {
                    float32x4_t e = flung_fast_exp_f32x4(vsubq_f32(vld1q_f32(&scores[q][i]), vmx));
                    vst1q_f32(&scores[q][i], e);
                    vsum = vaddq_f32(vsum, e);
                }
                tsum = vaddvq_f32(vsum);
#endif
                for (; i < tlen; i++) {
                    float e = expf(scores[q][i] - new_m);
                    scores[q][i] = e;
                    tsum += e;
                }
                m_run[q] = new_m;
                l_run[q] += tsum;

                for (int i2 = 0; i2 < tlen; i2++) {
                    float w = scores[q][i2];
                    if (w < 1e-12f) continue;
                    const uint8_t *vp = vh_cache + (size_t)(kb + i2) * hb;
                    if (f->kv_type == TRIPI_FLUNG_KV_Q8_0) {
                        flung_axpy_f32_q8_0(o_acc[q], vp, w, HD);
                    } else {
                        flung_axpy_f32_f16(o_acc[q], (const uint16_t *)vp, w, HD);
                    }
                }
            }
        }

        /* Pass 2: current block ephemeral K/V [0 .. n) (non-causal bidirectional!) */
        for (int kb = 0; kb < n; kb += FLUNG_KV_TILE) {
            const int tlen = (n - kb < FLUNG_KV_TILE) ? (n - kb) : FLUNG_KV_TILE;
            for (int q = 0; q < rq; q++) {
                const float *qp = qh_base + (size_t)q * (size_t)HD;
                float tmx = -1e30f;
                for (int i = 0; i < tlen; i++) {
                    float s = flung_dot_f32(qp, kh_cur + (size_t)(kb + i) * (size_t)HD, HD) * scale;
                    scores[q][i] = s;
                    if (s > tmx) tmx = s;
                }
                float new_m = (tmx > m_run[q]) ? tmx : m_run[q];
                if (m_run[q] > -1e29f && new_m > m_run[q]) {
                    float alpha = expf(m_run[q] - new_m);
                    flung_scale_f32(o_acc[q], alpha, HD);
                    l_run[q] *= alpha;
                }
                float tsum = 0.0f;
                int i = 0;
#if defined(__ARM_NEON)
                float32x4_t vmx = vdupq_n_f32(new_m);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                for (; i + 4 <= tlen; i += 4) {
                    float32x4_t e = flung_fast_exp_f32x4(vsubq_f32(vld1q_f32(&scores[q][i]), vmx));
                    vst1q_f32(&scores[q][i], e);
                    vsum = vaddq_f32(vsum, e);
                }
                tsum = vaddvq_f32(vsum);
#endif
                for (; i < tlen; i++) {
                    float e = expf(scores[q][i] - new_m);
                    scores[q][i] = e;
                    tsum += e;
                }
                m_run[q] = new_m;
                l_run[q] += tsum;

                for (int i2 = 0; i2 < tlen; i2++) {
                    float w = scores[q][i2];
                    if (w < 1e-12f) continue;
                    flung_axpy_f32_f32(o_acc[q], vh_cur + (size_t)(kb + i2) * (size_t)HD, w, HD);
                }
            }
        }

        for (int q = 0; q < rq; q++) {
            const float inv = (l_run[q] > 0.0f) ? (1.0f / l_run[q]) : 0.0f;
            flung_scale_f32(o_acc[q], inv, HD);
            float *dst = c->attn_out + (size_t)(r0 + q) * (size_t)H + (size_t)h * (size_t)HD;
            memcpy(dst, o_acc[q], (size_t)HD * sizeof(float));
        }
    }
}

/* ============================================================================
 * Optional NPU (TNPU0002) Geometry Helpers
 * ============================================================================ */
static int flung_cmp_int_asc(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

static int flung_npu_pick_geom(const TriPiFlung *f, int n) {
    if (!f->npu || f->npu_n_geoms <= 0 || n <= 0) return -1;
    for (int i = 0; i < f->npu_n_geoms; i++) {
        if (f->npu_geoms_asc[i] >= n) return f->npu_geoms_asc[i];
    }
    /* Chunking fallback: return largest supported geometry */
    return f->npu_geoms_asc[f->npu_n_geoms - 1];
}

typedef struct {
    FlungPool   *pool;
    float       *dst;
    const float *src;
    int          mc;
    int          m_geom;
    int          dst_stride;
    int          src_stride;
    int          cols;
} FlungDmaCopyCtx;

static void flung_dma_stage_task(int tid, int nt, void *arg) {
    const FlungDmaCopyCtx *c = (const FlungDmaCopyCtx *)arg;
    int r0, r1;
    flung_split_range(c->pool, tid, nt, c->m_geom, 1, &r0, &r1);
    const size_t row_b = (size_t)c->cols * sizeof(float);
    for (int r = r0; r < r1; r++) {
        float *dr = c->dst + (size_t)r * (size_t)c->cols;
        if (r < c->mc) memcpy(dr, c->src + (size_t)r * (size_t)c->cols, row_b);
        else           memset(dr, 0, row_b);
    }
}

static void flung_dma_copy_out_task(int tid, int nt, void *arg) {
    const FlungDmaCopyCtx *c = (const FlungDmaCopyCtx *)arg;
    int r0, r1;
    flung_split_range(c->pool, tid, nt, c->mc, 1, &r0, &r1);
    const size_t row_b = (size_t)c->cols * sizeof(float);
    for (int r = r0; r < r1; r++) {
        memcpy(c->dst + (size_t)r * (size_t)c->dst_stride,
               c->src + (size_t)r * (size_t)c->src_stride, row_b);
    }
}

static void flung_dma_add_out_task(int tid, int nt, void *arg) {
    const FlungDmaCopyCtx *c = (const FlungDmaCopyCtx *)arg;
    int r0, r1;
    flung_split_range(c->pool, tid, nt, c->mc, 1, &r0, &r1);
    const int cols = c->cols;
    for (int r = r0; r < r1; r++) {
        float *dr = c->dst + (size_t)r * (size_t)c->dst_stride;
        const float *sr = c->src + (size_t)r * (size_t)c->src_stride;
        int i = 0;
#if defined(__aarch64__)
        for (; i + 8 <= cols; i += 8) {
            vst1q_f32(dr + i,     vaddq_f32(vld1q_f32(dr + i),     vld1q_f32(sr + i)));
            vst1q_f32(dr + i + 4, vaddq_f32(vld1q_f32(dr + i + 4), vld1q_f32(sr + i + 4)));
        }
#endif
        for (; i < cols; i++) dr[i] += sr[i];
    }
}

static void flung_npu_stage_hin(FlungPool *pool, float *va_hin, const float *src, int mc, int m_geom, int K) {
    if (pool && pool->initialized && pool->nt > 1 && m_geom >= 16) {
        FlungDmaCopyCtx dc = { pool, va_hin, src, mc, m_geom, K, K, K };
        flung_parallel(pool, flung_dma_stage_task, &dc);
    } else {
        size_t copy_bytes = (size_t)mc * (size_t)K * sizeof(float);
        memcpy(va_hin, src, copy_bytes);
        if (mc < m_geom) {
            size_t pad_bytes = (size_t)(m_geom - mc) * (size_t)K * sizeof(float);
            memset(va_hin + (size_t)mc * (size_t)K, 0, pad_bytes);
        }
    }
    flung_npu_clean(va_hin, (size_t)m_geom * (size_t)K * sizeof(float));
}

/* ============================================================================
 * Default Initializers & Lifecycle
 * ============================================================================ */
void tripi_flung_spec_default(TriPiFlungSpec *spec) {
    if (!spec) return;
    memset(spec, 0, sizeof(*spec));
    spec->nl                  = TRIPI_FLUNG_DEFAULT_NL;
    spec->H                   = TRIPI_FLUNG_DEFAULT_H;
    spec->FF                  = TRIPI_FLUNG_DEFAULT_FF;
    spec->NH                  = TRIPI_FLUNG_DEFAULT_NH;
    spec->NKV                 = TRIPI_FLUNG_DEFAULT_NKV;
    spec->HD                  = TRIPI_FLUNG_DEFAULT_HD;
    spec->vocab               = TRIPI_FLUNG_DEFAULT_VOCAB;
    spec->max_context         = TRIPI_FLUNG_DEFAULT_MAX_CONTEXT;
    spec->time_embed_dim      = TRIPI_FLUNG_DEFAULT_TIME_DIM;
    spec->block_size          = TRIPI_FLUNG_DEFAULT_BLOCK_SIZE;
    spec->edit_rank           = 0;
    spec->default_steps       = TRIPI_FLUNG_DEFAULT_STEPS;
    spec->default_stable_stop = TRIPI_FLUNG_DEFAULT_STABLE_STOP;
    spec->eos_id              = TRIPI_FLUNG_DEFAULT_EOS_ID;
    spec->eot_id              = TRIPI_FLUNG_DEFAULT_EOT_ID;
    spec->rope_theta          = TRIPI_FLUNG_DEFAULT_ROPE_THETA;
    spec->ln_eps              = TRIPI_FLUNG_DEFAULT_LN_EPS;
    spec->rms_eps             = TRIPI_FLUNG_DEFAULT_RMS_EPS;
    spec->embed_scale         = TRIPI_FLUNG_DEFAULT_EMBED_SCALE;
    spec->sde_gamma           = TRIPI_FLUNG_DEFAULT_SDE_GAMMA;
    spec->t_min               = TRIPI_FLUNG_DEFAULT_T_MIN;
    spec->eps_min             = TRIPI_FLUNG_DEFAULT_EPS_MIN;
    spec->flow_residual_scale = TRIPI_FLUNG_DEFAULT_FLOW_SCALE;
    spec->default_temp        = TRIPI_FLUNG_DEFAULT_TEMP;
    spec->default_top_p       = TRIPI_FLUNG_DEFAULT_TOP_P;
    spec->max_kv              = 4096;
    spec->kv_type             = TRIPI_FLUNG_KV_Q8_0;
    spec->n_threads           = 0;
    spec->prepack_weights     = 1;
    spec->mod_is_file_mmap    = 0;
}

void tripi_flung_config_default(TriPiFlungConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_kv           = 4096;
    cfg->kv_type          = TRIPI_FLUNG_KV_Q8_0;
    cfg->n_threads        = 0;
    cfg->prepack_weights  = 1;
    cfg->precompute_steps = 0;
}

void tripi_flung_gen_params_default(TriPiFlungGenParams *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->max_new_tokens = 2048;
    p->steps          = 0;
    p->stable_stop    = -1;
    p->temperature    = 0.0f;
    p->top_p          = 0.0f;
    p->seed           = TRIPI_FLUNG_DEFAULT_SEED;
    p->stop_id        = -1;
}

static void flung_free_sampler_buffers(TriPiFlung *f) {
    free(f->gen_logits); f->gen_logits = NULL;
    free(f->gen_flow);   f->gen_flow   = NULL;
    free(f->gen_x);      f->gen_x      = NULL;
    free(f->gen_hint);   f->gen_hint   = NULL;
    free(f->gen_x0);     f->gen_x0     = NULL;
    free(f->gen_noise);  f->gen_noise  = NULL;
    for (int i = 0; i < FLUNG_MAX_THREADS; i++) {
        free(f->cand_bufs[i]); f->cand_bufs[i] = NULL;
        free(f->erow_bufs[i]); f->erow_bufs[i] = NULL;
        free(f->emb_cache[i].tags); f->emb_cache[i].tags = NULL;
        free(f->emb_cache[i].vecs); f->emb_cache[i].vecs = NULL;
    }
    f->sampler_ready = 0;
}

void tripi_flung_destroy(TriPiFlung *f) {
    if (!f) return;
    tripi_flung_detach_npu(f);
    flung_pool_destroy(&f->pool);

    flung_matrix_free(&f->self_cond);
    flung_matrix_free(&f->flow_head);
    flung_matrix_free(&f->output);
    if (f->layers) {
        for (int l = 0; l < f->spec.nl; l++) {
            flung_matrix_free(&f->layers[l].attn_qkv);
            flung_matrix_free(&f->layers[l].attn_output);
            flung_matrix_free(&f->layers[l].ffn_up);
            flung_matrix_free(&f->layers[l].ffn_down);
        }
        free(f->layers);
    }

    if (f->k_cache) {
        for (int l = 0; l < f->spec.nl; l++) free(f->k_cache[l]);
        free(f->k_cache);
    }
    if (f->v_cache) {
        for (int l = 0; l < f->spec.nl; l++) free(f->v_cache[l]);
        free(f->v_cache);
    }

    free(f->mod_t);
    free(f->mod_tref);
    free(f->mod_cache);
    free(f->rope_cos);
    free(f->rope_sin);
    free(f->rope_omega);

    free(f->concat_buf);
    free(f->h_buf);
    free(f->u_buf);
    free(f->qkv_buf);
    free(f->q_head);
    free(f->lora_layers);
    free(f->lora_mid);
    free(f->k_head);
    free(f->v_head);
    free(f->attn_out);
    free(f->o_buf);
    free(f->gu_buf);
    free(f->act_buf);
    free(f->edit_tmp);
    free(f->h1_buf);
    free(f->h2_buf);
    free(f->mod_tmp);
    free(f->act_q.xq);
    free(f->act_q.xs);
    free(f->act_q.xsum);

    flung_free_sampler_buffers(f);
    flung_owned_free(&f->owned_f32);
    free(f->owned_layer_specs);
    free(f);
}

int tripi_flung_set_lora(TriPiFlung *f, const TriPiLoraSpec *spec) {
    if (!f) return -1;
    free(f->lora_layers); f->lora_layers = NULL;
    free(f->lora_mid);    f->lora_mid    = NULL;
    f->lora_active     = 0;
    f->lora_nl         = 0;
    f->lora_max_rank   = 0;
    f->lora_scale_mult = 1.0f;
    if (!spec || spec->nl <= 0 || !spec->layers) return 0;
    if (spec->nl > f->spec.nl) return -1;

    const int H = f->spec.H, FF = f->spec.FF;
    int max_r = 0, active_cnt = 0;
    for (int l = 0; l < spec->nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            const TriPiLoraMatrix *lm = &spec->layers[l].slot[s];
            if (lm->rank <= 0) continue;
            if (!lm->a || !lm->b || lm->fmt != 0) return -1;
            int exp_in = 0, exp_out = 0;
            switch (s) {
                case TRIPI_LORA_Q:           exp_in = H;  exp_out = H;      break;
                case TRIPI_LORA_K:           exp_in = H;  exp_out = H;      break;
                case TRIPI_LORA_V:           exp_in = H;  exp_out = H;      break;
                case TRIPI_LORA_QKV:         exp_in = H;  exp_out = 3 * H;  break;
                case TRIPI_LORA_O:           exp_in = H;  exp_out = H;      break;
                case TRIPI_LORA_FFN_GATE:    exp_in = H;  exp_out = FF;     break;
                case TRIPI_LORA_FFN_UP:      exp_in = H;  exp_out = FF;     break;
                case TRIPI_LORA_FFN_GATE_UP: exp_in = H;  exp_out = 2 * FF; break;
                case TRIPI_LORA_FFN_DOWN:    exp_in = FF; exp_out = H;      break;
                default: return -1;
            }
            if (lm->in_dim != exp_in || lm->out_dim != exp_out) return -1;
            if (lm->rank > max_r) max_r = lm->rank;
            active_cnt++;
        }
    }
    if (active_cnt == 0) return 0;

    f->lora_layers = (TriPiLoraLayer *)calloc((size_t)spec->nl, sizeof(TriPiLoraLayer));
    f->lora_mid    = (float *)flung_aligned_alloc((size_t)max_r * sizeof(float));
    if (!f->lora_layers || !f->lora_mid) {
        free(f->lora_layers); f->lora_layers = NULL;
        free(f->lora_mid);    f->lora_mid    = NULL;
        return -1;
    }
    memcpy(f->lora_layers, spec->layers, (size_t)spec->nl * sizeof(TriPiLoraLayer));
    f->lora_nl         = spec->nl;
    f->lora_max_rank   = max_r;
    f->lora_scale_mult = 1.0f;
    f->lora_active     = 1;
    return 0;
}

int tripi_flung_set_lora_scale(TriPiFlung *f, float scale_mult) {
    if (!f || !f->lora_active) return -1;
    if (!isfinite(scale_mult) || scale_mult < 0.0f || scale_mult > 16.0f) return -1;
    f->lora_scale_mult = scale_mult;
    return 0;
}

TriPiFlung *tripi_flung_create(const TriPiFlungSpec *spec, char *err_buf, size_t err_cap) {
    double t0 = flung_now_sec();
    if (!spec || !spec->layers) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: NULL spec or layers");
        return NULL;
    }
    if (spec->nl <= 0 || spec->H <= 0 || spec->FF <= 0 || spec->NH <= 0 || spec->NKV <= 0 ||
        spec->HD <= 0 || (spec->HD & 1) != 0 || spec->HD > 256 ||
        spec->NH * spec->HD != spec->H || (spec->NH % spec->NKV) != 0 ||
        spec->vocab <= 0 || spec->block_size <= 0 || spec->time_embed_dim <= 0) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: invalid geometry");
        return NULL;
    }
    if (spec->kv_type == TRIPI_FLUNG_KV_Q8_0 && (spec->HD % 32) != 0) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: Q8_0 KV requires HD multiple of 32");
        return NULL;
    }

    TriPiFlung *f = (TriPiFlung *)calloc(1, sizeof(TriPiFlung));
    if (!f) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: out of memory");
        return NULL;
    }
    f->spec = *spec;
    if (f->spec.max_context <= 0) f->spec.max_context = TRIPI_FLUNG_DEFAULT_MAX_CONTEXT;
    if (f->spec.max_kv <= 0) f->spec.max_kv = 4096;
    if (f->spec.max_kv > f->spec.max_context) f->spec.max_kv = f->spec.max_context;
    if (f->spec.ln_eps <= 0.0f) f->spec.ln_eps = TRIPI_FLUNG_DEFAULT_LN_EPS;
    if (f->spec.rms_eps <= 0.0f) f->spec.rms_eps = TRIPI_FLUNG_DEFAULT_RMS_EPS;
    if (f->spec.rope_theta <= 0.0f) f->spec.rope_theta = TRIPI_FLUNG_DEFAULT_ROPE_THETA;
    if (f->spec.embed_scale <= 0.0f) f->spec.embed_scale = TRIPI_FLUNG_DEFAULT_EMBED_SCALE;
    if (f->spec.default_steps < 2) f->spec.default_steps = TRIPI_FLUNG_DEFAULT_STEPS;
    if (f->spec.default_temp <= 0.0f) f->spec.default_temp = TRIPI_FLUNG_DEFAULT_TEMP;
    if (f->spec.default_top_p <= 0.0f || f->spec.default_top_p > 1.0f) {
        f->spec.default_top_p = TRIPI_FLUNG_DEFAULT_TOP_P;
    }

    f->max_kv  = f->spec.max_kv;
    f->kv_type = (f->spec.kv_type == TRIPI_FLUNG_KV_F16) ? TRIPI_FLUNG_KV_F16 : TRIPI_FLUNG_KV_Q8_0;
    f->kv_head_bytes = (f->kv_type == TRIPI_FLUNG_KV_Q8_0)
                     ? ((size_t)(f->spec.HD / 32) * 34u)
                     : ((size_t)f->spec.HD * sizeof(uint16_t));

    flung_pool_init(&f->pool, f->spec.n_threads);
    f->full_threads = f->pool.n_spawned;
    f->coop_threads = f->full_threads;

    const int nl = f->spec.nl;
    const int H  = f->spec.H;
    const int FF = f->spec.FF;
    const int NH = f->spec.NH;
    const int NKV = f->spec.NKV;
    const int HD = f->spec.HD;
    const int V  = f->spec.vocab;
    const int L  = f->spec.block_size;
    const int pack = f->spec.prepack_weights ? 1 : 0;
    const int rel_mmap = f->spec.mod_is_file_mmap ? 1 : 0;

    /* Prepack global weights */
    if (flung_matrix_init(&f->pool, &f->spec.self_cond_w, H, 2 * H, pack, rel_mmap, &f->self_cond) != 0 ||
        flung_matrix_init(&f->pool, &f->spec.flow_head_w, H, H,     pack, rel_mmap, &f->flow_head) != 0 ||
        flung_matrix_init(&f->pool, &f->spec.output_w,    V, H,     pack, rel_mmap, &f->output) != 0) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: failed to initialize global weights");
        tripi_flung_destroy(f);
        return NULL;
    }
    f->prepack_bytes += f->self_cond.packed_bytes + f->flow_head.packed_bytes + f->output.packed_bytes;

    /* Prepack per-layer weights */
    f->layers = (FlungLayerRt *)calloc((size_t)nl, sizeof(FlungLayerRt));
    if (!f->layers) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: OOM layers");
        tripi_flung_destroy(f);
        return NULL;
    }
    for (int l = 0; l < nl; l++) {
        const TriPiFlungLayerSpec *ls = &spec->layers[l];
        FlungLayerRt *lr = &f->layers[l];
        lr->attn_mod_raw = ls->attn_mod;
        lr->ffn_mod_raw  = ls->ffn_mod;
        lr->q_norm       = ls->q_norm;
        lr->k_norm       = ls->k_norm;
        lr->attn_edit_a  = ls->attn_edit_a;
        lr->attn_edit_b  = ls->attn_edit_b;
        lr->ffn_edit_a   = ls->ffn_edit_a;
        lr->ffn_edit_b   = ls->ffn_edit_b;
        if (!lr->q_norm || !lr->k_norm || !lr->attn_mod_raw.ptr || !lr->ffn_mod_raw.ptr) {
            flung_set_err(err_buf, err_cap, "tripi_flung_create: missing norm or mod weight at layer %d", l);
            tripi_flung_destroy(f);
            return NULL;
        }
        if (flung_matrix_init(&f->pool, &ls->attn_qkv,    3 * H, H,  pack, rel_mmap, &lr->attn_qkv) != 0 ||
            flung_matrix_init(&f->pool, &ls->attn_output, H,     H,  pack, rel_mmap, &lr->attn_output) != 0 ||
            flung_matrix_init(&f->pool, &ls->ffn_up,      2 * FF, H, pack, rel_mmap, &lr->ffn_up) != 0 ||
            flung_matrix_init(&f->pool, &ls->ffn_down,    H,     FF, pack, rel_mmap, &lr->ffn_down) != 0) {
            flung_set_err(err_buf, err_cap, "tripi_flung_create: failed to pack layer %d", l);
            tripi_flung_destroy(f);
            return NULL;
        }
        f->prepack_bytes += lr->attn_qkv.packed_bytes + lr->attn_output.packed_bytes +
                            lr->ffn_up.packed_bytes + lr->ffn_down.packed_bytes;
    }

    /* Allocate head-major clean KV cache */
    f->k_cache = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
    f->v_cache = (uint8_t **)calloc((size_t)nl, sizeof(uint8_t *));
    if (!f->k_cache || !f->v_cache) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: OOM kv arrays");
        tripi_flung_destroy(f);
        return NULL;
    }
    const size_t layer_kv_bytes = (size_t)NKV * (size_t)f->max_kv * f->kv_head_bytes;
    for (int l = 0; l < nl; l++) {
        f->k_cache[l] = (uint8_t *)flung_aligned_alloc(layer_kv_bytes);
        f->v_cache[l] = (uint8_t *)flung_aligned_alloc(layer_kv_bytes);
        if (!f->k_cache[l] || !f->v_cache[l]) {
            flung_set_err(err_buf, err_cap, "tripi_flung_create: OOM kv cache at layer %d", l);
            tripi_flung_destroy(f);
            return NULL;
        }
    }
    f->kv_bytes = (uint64_t)nl * 2u * (uint64_t)layer_kv_bytes;

    /* Precompute exact double-precision NORM RoPE table */
    f->rope_cap = f->max_kv + L + 16;
    const int half = HD / 2;
    f->rope_omega = (double *)malloc((size_t)half * sizeof(double));
    f->rope_cos   = (float *)flung_aligned_alloc((size_t)f->rope_cap * (size_t)half * sizeof(float));
    f->rope_sin   = (float *)flung_aligned_alloc((size_t)f->rope_cap * (size_t)half * sizeof(float));
    if (!f->rope_omega || !f->rope_cos || !f->rope_sin) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: OOM rope table");
        tripi_flung_destroy(f);
        return NULL;
    }
    for (int k = 0; k < half; k++) {
        f->rope_omega[k] = pow((double)f->spec.rope_theta, -2.0 * (double)k / (double)HD);
    }
    for (int pos = 0; pos < f->rope_cap; pos++) {
        float *cp = f->rope_cos + (size_t)pos * (size_t)half;
        float *sp = f->rope_sin + (size_t)pos * (size_t)half;
        for (int k = 0; k < half; k++) {
            double ang = (double)pos * f->rope_omega[k];
            cp[k] = (float)cos(ang);
            sp[k] = (float)sin(ang);
        }
    }

    /* Forward scratch buffers */
    const int max_K = (2 * H > FF) ? (2 * H) : FF;
    const int max_nb32 = (max_K + 31) / 32;
    const int max_mpairs = (L + 1) / 2;
    f->concat_buf = (float *)flung_aligned_alloc((size_t)L * (size_t)(2 * H) * sizeof(float));
    f->h_buf      = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->u_buf      = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->qkv_buf    = (float *)flung_aligned_alloc((size_t)L * (size_t)(3 * H) * sizeof(float));
    f->q_head     = (float *)flung_aligned_alloc((size_t)NH  * (size_t)L * (size_t)HD * sizeof(float));
    f->k_head     = (float *)flung_aligned_alloc((size_t)NKV * (size_t)L * (size_t)HD * sizeof(float));
    f->v_head     = (float *)flung_aligned_alloc((size_t)NKV * (size_t)L * (size_t)HD * sizeof(float));
    f->attn_out   = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->o_buf      = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->gu_buf     = (float *)flung_aligned_alloc((size_t)L * (size_t)(2 * FF) * sizeof(float));
    f->act_buf    = (float *)flung_aligned_alloc((size_t)L * (size_t)FF * sizeof(float));
    f->h1_buf     = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->h2_buf     = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->mod_tmp    = (float *)flung_aligned_alloc((size_t)(6 * H) * sizeof(float));
    if (f->spec.edit_rank > 0) {
        f->edit_tmp = (float *)flung_aligned_alloc((size_t)L * (size_t)f->spec.edit_rank * sizeof(float));
    }
    f->act_q.max_M    = L;
    f->act_q.max_nb32 = max_nb32;
    f->act_q.xq       = (int8_t *)flung_aligned_alloc((size_t)max_mpairs * (size_t)max_nb32 * 64u);
    f->act_q.xs       = (float  *)flung_aligned_alloc((size_t)L * (size_t)max_nb32 * sizeof(float));
    f->act_q.xsum     = (float  *)flung_aligned_alloc((size_t)L * (size_t)max_nb32 * sizeof(float));

    if (!f->concat_buf || !f->h_buf || !f->u_buf || !f->qkv_buf ||
        !f->q_head || !f->k_head || !f->v_head || !f->attn_out || !f->o_buf ||
        !f->gu_buf || !f->act_buf || !f->h1_buf || !f->h2_buf || !f->mod_tmp ||
        (f->spec.edit_rank > 0 && !f->edit_tmp) ||
        !f->act_q.xq || !f->act_q.xs || !f->act_q.xsum) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: OOM scratch buffers");
        tripi_flung_destroy(f);
        return NULL;
    }

    /* Precompute modulations for default_steps once at startup */
    if (tripi_flung_precompute_mods(f, f->spec.default_steps) != 0) {
        flung_set_err(err_buf, err_cap, "tripi_flung_create: modulation precomputation failed");
        tripi_flung_destroy(f);
        return NULL;
    }

    f->load_s = flung_now_sec() - t0;
    return f;
}

static int flung_tensor_from_gguf(const TriPiGguf *g, const char *name, TriPiFlungTensor *out) {
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || !t->ptr) return -1;
    out->ptr       = t->ptr;
    out->nbytes    = t->nbytes;
    out->ggml_type = t->ggml_type;
    return 0;
}

static int flung_tensor_from_gguf_fmt(const TriPiGguf *g, TriPiFlungTensor *out, const char *fmt, int idx) {
    char name[128];
    snprintf(name, sizeof(name), fmt, idx);
    return flung_tensor_from_gguf(g, name, out);
}

TriPiFlung *tripi_flung_open_gguf(
    const TriPiGguf        *gguf,
    const TriPiFlungConfig *cfg_opt,
    char                   *err_buf,
    size_t                  err_cap
) {
    if (!gguf) {
        flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: NULL gguf");
        return NULL;
    }
    const char *arch = tripi_gguf_arch(gguf);
    if (!arch || strcmp(arch, "flung") != 0) {
        flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: expected arch 'flung', got '%s'",
                      arch ? arch : "(null)");
        return NULL;
    }

    TriPiFlungConfig cfg;
    if (cfg_opt) cfg = *cfg_opt;
    else         tripi_flung_config_default(&cfg);

    TriPiFlungSpec spec;
    tripi_flung_spec_default(&spec);

    spec.nl                  = (int32_t)tripi_gguf_arch_i64(gguf, "block_count", TRIPI_FLUNG_DEFAULT_NL);
    spec.H                   = (int32_t)tripi_gguf_arch_i64(gguf, "embedding_length", TRIPI_FLUNG_DEFAULT_H);
    spec.FF                  = (int32_t)tripi_gguf_arch_i64(gguf, "feed_forward_length", TRIPI_FLUNG_DEFAULT_FF);
    spec.NH                  = (int32_t)tripi_gguf_arch_i64(gguf, "attention.head_count", TRIPI_FLUNG_DEFAULT_NH);
    spec.NKV                 = (int32_t)tripi_gguf_arch_i64(gguf, "attention.head_count_kv", spec.NH);
    spec.HD                  = (int32_t)tripi_gguf_arch_i64(gguf, "rope.dimension_count",
                                                            spec.NH > 0 ? (spec.H / spec.NH) : TRIPI_FLUNG_DEFAULT_HD);
    spec.max_context         = (int32_t)tripi_gguf_arch_i64(gguf, "context_length", TRIPI_FLUNG_DEFAULT_MAX_CONTEXT);
    spec.rope_theta          = (float)tripi_gguf_arch_f64(gguf, "rope.freq_base", TRIPI_FLUNG_DEFAULT_ROPE_THETA);
    spec.ln_eps              = (float)tripi_gguf_arch_f64(gguf, "attention.layer_norm_epsilon", TRIPI_FLUNG_DEFAULT_LN_EPS);
    spec.rms_eps             = (float)tripi_gguf_arch_f64(gguf, "attention.layer_norm_rms_epsilon", TRIPI_FLUNG_DEFAULT_RMS_EPS);
    spec.embed_scale         = (float)tripi_gguf_arch_f64(gguf, "embed_scale", TRIPI_FLUNG_DEFAULT_EMBED_SCALE);
    spec.time_embed_dim      = (int32_t)tripi_gguf_arch_i64(gguf, "time_embed_dim", TRIPI_FLUNG_DEFAULT_TIME_DIM);
    spec.block_size          = (int32_t)tripi_gguf_arch_i64(gguf, "block_size", TRIPI_FLUNG_DEFAULT_BLOCK_SIZE);
    spec.edit_rank           = (int32_t)tripi_gguf_arch_i64(gguf, "edit_rank", 0);
    spec.sde_gamma           = (float)tripi_gguf_arch_f64(gguf, "sampler.sde_gamma", TRIPI_FLUNG_DEFAULT_SDE_GAMMA);
    spec.t_min               = (float)tripi_gguf_arch_f64(gguf, "sampler.t_min", TRIPI_FLUNG_DEFAULT_T_MIN);
    spec.eps_min             = (float)tripi_gguf_arch_f64(gguf, "sampler.eps_min", TRIPI_FLUNG_DEFAULT_EPS_MIN);
    spec.flow_residual_scale = (float)tripi_gguf_arch_f64(gguf, "sampler.flow_residual_scale", TRIPI_FLUNG_DEFAULT_FLOW_SCALE);
    spec.default_steps       = (int32_t)tripi_gguf_arch_i64(gguf, "sampler.steps", TRIPI_FLUNG_DEFAULT_STEPS);
    spec.default_stable_stop = (int32_t)tripi_gguf_arch_i64(gguf, "sampler.stable_stop", TRIPI_FLUNG_DEFAULT_STABLE_STOP);
    spec.default_temp        = (float)tripi_gguf_arch_f64(gguf, "sampler.temperature", TRIPI_FLUNG_DEFAULT_TEMP);
    spec.default_top_p       = (float)tripi_gguf_arch_f64(gguf, "sampler.top_p", TRIPI_FLUNG_DEFAULT_TOP_P);
    spec.eos_id              = (int32_t)tripi_gguf_get_i64(gguf, "tokenizer.ggml.eos_token_id", TRIPI_FLUNG_DEFAULT_EOS_ID);
    spec.eot_id              = TRIPI_FLUNG_DEFAULT_EOT_ID;

    if (cfg.precompute_steps >= 2) spec.default_steps = cfg.precompute_steps;
    spec.max_kv           = (cfg.max_kv > 0) ? cfg.max_kv : 4096;
    spec.kv_type          = cfg.kv_type;
    spec.n_threads        = cfg.n_threads;
    spec.prepack_weights  = (cfg.prepack_weights == 0) ? 0 : 1;
    spec.mod_is_file_mmap = 1;

    const TriPiGgufTensor *te = tripi_gguf_find_tensor(gguf, "token_embd.weight");
    if (!te || te->ndims < 2) {
        flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: missing token_embd.weight");
        return NULL;
    }
    spec.vocab = (int32_t)te->dims[1];

    FlungOwnedF32 owned;
    memset(&owned, 0, sizeof(owned));
    TriPiFlungLayerSpec *lspecs = (TriPiFlungLayerSpec *)calloc((size_t)spec.nl, sizeof(TriPiFlungLayerSpec));
    if (!lspecs) {
        flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: OOM layer specs");
        return NULL;
    }

    if (flung_tensor_from_gguf(gguf, "token_embd.weight", &spec.tok_embd) != 0 ||
        flung_tensor_from_gguf(gguf, "self_cond_proj.weight", &spec.self_cond_w) != 0 ||
        flung_tensor_from_gguf(gguf, "time_embd_in.weight", &spec.time_in_w) != 0 ||
        flung_tensor_from_gguf(gguf, "time_embd_out.weight", &spec.time_out_w) != 0 ||
        flung_tensor_from_gguf(gguf, "time_ref_embd_in.weight", &spec.time_ref_in_w) != 0 ||
        flung_tensor_from_gguf(gguf, "time_ref_embd_out.weight", &spec.time_ref_out_w) != 0 ||
        flung_tensor_from_gguf(gguf, "flow_head.weight", &spec.flow_head_w) != 0 ||
        flung_tensor_from_gguf(gguf, "output.weight", &spec.output_w) != 0) {
        flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: missing required global weight tensor");
        free(lspecs);
        return NULL;
    }

    #define LOAD_F32(dst_field, tname) do { \
        float *p_ = tripi_gguf_alloc_f32(gguf, (tname), NULL); \
        if (!p_ || flung_owned_push(&owned, p_) != 0) { \
            free(p_); \
            flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: failed to load %s", (tname)); \
            flung_owned_free(&owned); \
            free(lspecs); \
            return NULL; \
        } \
        (dst_field) = p_; \
    } while (0)

    LOAD_F32(spec.self_cond_b,    "self_cond_proj.bias");
    LOAD_F32(spec.time_in_b,      "time_embd_in.bias");
    LOAD_F32(spec.time_out_b,     "time_embd_out.bias");
    LOAD_F32(spec.time_ref_in_b,  "time_ref_embd_in.bias");
    LOAD_F32(spec.time_ref_out_b, "time_ref_embd_out.bias");
    LOAD_F32(spec.flow_head_b,    "flow_head.bias");
    LOAD_F32(spec.output_b,       "output.bias");
    #undef LOAD_F32

    for (int l = 0; l < spec.nl; l++) {
        TriPiFlungLayerSpec *ls = &lspecs[l];
        if (flung_tensor_from_gguf_fmt(gguf, &ls->attn_mod,    "blk.%d.attn_mod.weight",    l) != 0 ||
            flung_tensor_from_gguf_fmt(gguf, &ls->ffn_mod,     "blk.%d.ffn_mod.weight",     l) != 0 ||
            flung_tensor_from_gguf_fmt(gguf, &ls->attn_qkv,    "blk.%d.attn_qkv.weight",    l) != 0 ||
            flung_tensor_from_gguf_fmt(gguf, &ls->attn_output, "blk.%d.attn_output.weight", l) != 0 ||
            flung_tensor_from_gguf_fmt(gguf, &ls->ffn_up,      "blk.%d.ffn_up.weight",      l) != 0 ||
            flung_tensor_from_gguf_fmt(gguf, &ls->ffn_down,    "blk.%d.ffn_down.weight",    l) != 0) {
            flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: missing weight tensor at layer %d", l);
            flung_owned_free(&owned);
            free(lspecs);
            return NULL;
        }
        float *qn = tripi_gguf_alloc_f32_fmt(gguf, NULL, "blk.%d.attn_q_norm.weight", l);
        float *kn = tripi_gguf_alloc_f32_fmt(gguf, NULL, "blk.%d.attn_k_norm.weight", l);
        if (!qn || !kn || flung_owned_push(&owned, qn) != 0 || flung_owned_push(&owned, kn) != 0) {
            free(qn); free(kn);
            flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: failed to load QK norms at layer %d", l);
            flung_owned_free(&owned);
            free(lspecs);
            return NULL;
        }
        ls->q_norm = qn;
        ls->k_norm = kn;

        if (spec.edit_rank > 0) {
            float *aa = tripi_gguf_alloc_f32_fmt(gguf, NULL, "blk.%d.attn_edit_a.weight", l);
            float *ab = tripi_gguf_alloc_f32_fmt(gguf, NULL, "blk.%d.attn_edit_b.weight", l);
            float *fa = tripi_gguf_alloc_f32_fmt(gguf, NULL, "blk.%d.ffn_edit_a.weight",  l);
            float *fb = tripi_gguf_alloc_f32_fmt(gguf, NULL, "blk.%d.ffn_edit_b.weight",  l);
            if (!aa || !ab || !fa || !fb ||
                flung_owned_push(&owned, aa) != 0 || flung_owned_push(&owned, ab) != 0 ||
                flung_owned_push(&owned, fa) != 0 || flung_owned_push(&owned, fb) != 0) {
                free(aa); free(ab); free(fa); free(fb);
                flung_set_err(err_buf, err_cap, "tripi_flung_open_gguf: missing edit tensors at layer %d", l);
                flung_owned_free(&owned);
                free(lspecs);
                return NULL;
            }
            ls->attn_edit_a = aa;
            ls->attn_edit_b = ab;
            ls->ffn_edit_a  = fa;
            ls->ffn_edit_b  = fb;
        }
    }

    spec.layers = lspecs;
    TriPiFlung *f = tripi_flung_create(&spec, err_buf, err_cap);
    if (!f) {
        flung_owned_free(&owned);
        free(lspecs);
        return NULL;
    }
    f->owned_f32 = owned;
    f->owned_layer_specs = lspecs;
    f->spec.layers = lspecs;
    return f;
}

void tripi_flung_reset_kv(TriPiFlung *f) {
    if (!f) return;
    f->kv_len = 0;
}

int tripi_flung_kv_len(const TriPiFlung *f) {
    return f ? f->kv_len : 0;
}

int tripi_flung_set_threads(TriPiFlung *f, int n_threads) {
    if (!f) return -1;
    int nt = flung_pool_set_active(&f->pool, n_threads);
    if (nt > 0 && !f->npu) f->full_threads = nt;
    return nt;
}

void tripi_flung_info(const TriPiFlung *f, TriPiFlungInfo *out) {
    if (!f || !out) return;
    memset(out, 0, sizeof(*out));
    out->nl               = f->spec.nl;
    out->H                = f->spec.H;
    out->FF               = f->spec.FF;
    out->NH               = f->spec.NH;
    out->NKV              = f->spec.NKV;
    out->HD               = f->spec.HD;
    out->vocab            = f->spec.vocab;
    out->max_context      = f->spec.max_context;
    out->block_size       = f->spec.block_size;
    out->edit_rank        = f->spec.edit_rank;
    out->max_kv           = f->max_kv;
    out->kv_len           = f->kv_len;
    out->kv_type          = f->kv_type;
    out->n_threads        = f->pool.nt;
    out->mod_steps_cached = f->mod_steps;
    out->prepacked        = (f->prepack_bytes > 0) ? 1 : 0;
    out->has_npu          = (f->npu != NULL) ? 1 : 0;
    out->has_gpu_head     = f->has_gpu_head;
    out->kv_bytes         = f->kv_bytes;
    out->mod_cache_bytes  = f->mod_cache_bytes;
    out->prepack_bytes    = f->prepack_bytes;
    out->load_s           = f->load_s;
    out->mod_precompute_s = f->mod_precompute_s;
}

/* ============================================================================
 * Optional NPU (TNPU0002) & Mali-G720 GPU Head Attachment
 * ============================================================================ */
int tripi_flung_attach_npu(TriPiFlung *f, TriPiNpuDense27B *npu, int take_ownership) {
    if (!f) return -1;
    if (!npu) {
        tripi_flung_detach_npu(f);
        return 0;
    }
    TriPiNpuDenseInfo info;
    tripi_npu_dense_info(npu, &info);
    if (info.nl != f->spec.nl || info.H != f->spec.H || info.FF != f->spec.FF ||
        info.n_geoms <= 0 || info.n_geoms > TRIPI_NPU_MAX_GEOMS || !info.va_hin) {
        return -1;
    }
    if ((f->spec.H % 4) != 0 || (f->spec.FF % 4) != 0 ||
        (info.attn_npu % 4) != 0 || (info.wo_npu % 4) != 0 ||
        (info.ff_npu % 64) != 0 || info.ff_npu < 0 || info.ff_npu > f->spec.FF ||
        info.attn_npu < 0 || info.attn_npu > 3 * f->spec.H ||
        info.wo_npu < 0 || info.wo_npu > f->spec.H) {
        return -1;
    }
    tripi_flung_detach_npu(f);
    f->npu         = npu;
    f->own_npu     = take_ownership ? 1 : 0;
    f->npu_info    = info;
    f->npu_n_geoms = info.n_geoms;
    for (int i = 0; i < info.n_geoms; i++) f->npu_geoms_asc[i] = info.geoms[i];
    qsort(f->npu_geoms_asc, (size_t)f->npu_n_geoms, sizeof(int), flung_cmp_int_asc);
    (void)flung_pool_set_active(&f->pool, f->coop_threads);
    return 0;
}

int tripi_flung_attach_npu_dir(TriPiFlung *f, const char *npu_cache_dir, char *err_buf, size_t err_cap) {
    if (!f || !npu_cache_dir || !npu_cache_dir[0]) {
        flung_set_err(err_buf, err_cap, "tripi_flung_attach_npu_dir: invalid args");
        return -1;
    }
    TriPiDenseBundleHeader hdr;
    if (tripi_npu_dense_validate_dir(npu_cache_dir, &hdr, err_buf, err_cap) != 0) return -1;
    if (hdr.nl != f->spec.nl || hdr.H != f->spec.H || hdr.FF != f->spec.FF) {
        flung_set_err(err_buf, err_cap,
                      "TNPU0002 shape mismatch: bundle=(%d,%d,%d) vs FLUNG=(%d,%d,%d)",
                      hdr.nl, hdr.H, hdr.FF, f->spec.nl, f->spec.H, f->spec.FF);
        return -1;
    }
    TriPiNpuDense27B *npu = tripi_npu_dense_open(npu_cache_dir, err_buf, err_cap);
    if (!npu) return -1;
    if (tripi_flung_attach_npu(f, npu, 1) != 0) {
        tripi_npu_dense_close(npu);
        flung_set_err(err_buf, err_cap, "tripi_flung_attach_npu_dir: invalid split alignment");
        return -1;
    }
    return 0;
}

void tripi_flung_detach_npu(TriPiFlung *f) {
    if (!f) return;
    if (f->npu && f->own_npu) tripi_npu_dense_close(f->npu);
    f->npu = NULL;
    f->own_npu = 0;
    f->npu_n_geoms = 0;
    if (f->pool.initialized) (void)flung_pool_set_active(&f->pool, f->full_threads);
}

int tripi_flung_attach_gpu_head(TriPiFlung *f, const TriPiFlungGpuHeadHooks *hooks) {
    if (!f) return -1;
    if (!hooks || !hooks->submit_fn || !hooks->wait_fn || hooks->gpu_N <= 0) {
        tripi_flung_detach_gpu_head(f);
        return 0;
    }
    if ((hooks->gpu_r0 % 4) != 0 || (hooks->gpu_N % 4) != 0 ||
        hooks->gpu_r0 < 0 || hooks->gpu_r0 + hooks->gpu_N > f->spec.vocab) {
        return -1;
    }
    f->gpu_head     = *hooks;
    f->has_gpu_head = 1;
    return 0;
}

void tripi_flung_detach_gpu_head(TriPiFlung *f) {
    if (!f) return;
    memset(&f->gpu_head, 0, sizeof(f->gpu_head));
    f->has_gpu_head = 0;
}

/* ============================================================================
 * Clean Embedding Lookup (L2-Normalized * embed_scale)
 * ============================================================================ */
static int flung_dequant_norm_emb_row(const TriPiFlung *f, int32_t id, float *out) {
    const int H = f->spec.H;
    if (id < 0 || id >= f->spec.vocab) return -1;
    size_t rb = flung_ggml_row_bytes(f->spec.tok_embd.ggml_type, H);
    if (rb == 0 || !f->spec.tok_embd.ptr) return -1;
    if (flung_dequant_row_f32(f->spec.tok_embd.ptr + (size_t)id * rb,
                              f->spec.tok_embd.ggml_type, H, out) != 0) {
        return -1;
    }
    double ss = 0.0;
    for (int i = 0; i < H; i++) ss += (double)out[i] * (double)out[i];
    float norm = (float)sqrt(ss);
    if (norm < 1e-12f) norm = 1e-12f;
    float inv = 1.0f / norm;
    flung_scale_f32(out, inv, H);
    return 0;
}

int tripi_flung_clean_state(TriPiFlung *f, const int32_t *ids, int n, float *out_f32) {
    if (!f || !ids || !out_f32 || n <= 0) return -1;
    const int H = f->spec.H;
    const float es = f->spec.embed_scale;
    for (int r = 0; r < n; r++) {
        float *dst = out_f32 + (size_t)r * (size_t)H;
        if (flung_dequant_norm_emb_row(f, ids[r], dst) != 0) return -1;
        if (es != 1.0f) flung_scale_f32(dst, es, H);
    }
    return 0;
}

/* ============================================================================
 * Exact Forward Pass (tripi_flung_forward_block & tripi_flung_run_clean)
 * ============================================================================ */
static int flung_find_mod_slot(const TriPiFlung *f, float t, float t_ref, int mod_slot) {
    if (!f->mod_cache || f->mod_slots <= 0) return -1;
    if (mod_slot >= 0 && mod_slot < f->mod_slots) return mod_slot;
    for (int s = 0; s < f->mod_slots; s++) {
        if (fabsf(f->mod_t[s] - t) <= 1e-7f && fabsf(f->mod_tref[s] - t_ref) <= 1e-7f) {
            return s;
        }
    }
    return -1;
}

static int flung_forward_layer_npu_qkv(TriPiFlung *f, int l, int n) {
    const TriPiNpuDenseInfo *in = &f->npu_info;
    const int H = f->spec.H;
    const int n_qkv = 3 * H;
    int m_geom = flung_npu_pick_geom(f, n);
    if (m_geom <= 0) return 0;
    int gi = tripi_npu_dense_geom_index(f->npu, m_geom);
    if (gi < 0 || !in->va_aout[gi] || in->attn_npu_m[gi] <= 0) return 0;
    const int an_m = in->attn_npu_m[gi];
    if ((an_m % 4) != 0 || an_m > n_qkv) return 0;

    float *va_hin = (float *)in->va_hin;
    const float *va_aout = (const float *)in->va_aout[gi];
    for (int m0 = 0; m0 < n; m0 += m_geom) {
        int mc = (n - m0 < m_geom) ? (n - m0) : m_geom;
        flung_npu_stage_hin(&f->pool, va_hin, f->u_buf + (size_t)m0 * (size_t)H, mc, m_geom, H);
        if (tripi_npu_dense_submit_async(f->npu, TRIPI_NPU_DENSE_PHASE_ATTN, l, m_geom) != 0) return -1;
        f->npu_jobs_acc++;
        if (an_m < n_qkv) {
            flung_gemm_slice(&f->pool, &f->act_q, &f->layers[l].attn_qkv,
                             f->u_buf + (size_t)m0 * (size_t)H, H, mc,
                             an_m, n_qkv, 0, H, NULL,
                             f->qkv_buf + (size_t)m0 * (size_t)n_qkv, n_qkv, an_m, 0);
        }
        double dt = tripi_npu_dense_wait(f->npu);
        if (dt < 0.0) return -1;
        f->npu_exec_s_acc += dt;
        flung_npu_inval((void *)va_aout, (size_t)mc * (size_t)an_m * sizeof(float));
        if (f->pool.nt > 1 && mc >= 8) {
            FlungDmaCopyCtx dc = { &f->pool, f->qkv_buf + (size_t)m0 * (size_t)n_qkv, va_aout, mc, mc, n_qkv, an_m, an_m };
            flung_parallel(&f->pool, flung_dma_copy_out_task, &dc);
        } else {
            for (int r = 0; r < mc; r++) {
                memcpy(f->qkv_buf + (size_t)(m0 + r) * (size_t)n_qkv,
                       va_aout + (size_t)r * (size_t)an_m,
                       (size_t)an_m * sizeof(float));
            }
        }
    }
    return 1;
}

static int flung_forward_layer_npu_wo(TriPiFlung *f, int l, int n) {
    const TriPiNpuDenseInfo *in = &f->npu_info;
    const int H = f->spec.H;
    int m_geom = flung_npu_pick_geom(f, n);
    if (m_geom <= 0) return 0;
    int gi = tripi_npu_dense_geom_index(f->npu, m_geom);
    if (gi < 0 || !in->va_woout[gi] || !in->wo_enabled[gi] || in->wo_npu <= 0) return 0;
    const int wo_npu = in->wo_npu;
    if ((wo_npu % 4) != 0 || wo_npu > H) return 0;

    float *va_hin = (float *)in->va_hin;
    const float *va_woout = (const float *)in->va_woout[gi];
    for (int m0 = 0; m0 < n; m0 += m_geom) {
        int mc = (n - m0 < m_geom) ? (n - m0) : m_geom;
        flung_npu_stage_hin(&f->pool, va_hin, f->attn_out + (size_t)m0 * (size_t)H, mc, m_geom, H);
        if (tripi_npu_dense_submit_async(f->npu, TRIPI_NPU_DENSE_PHASE_WO, l, m_geom) != 0) return -1;
        f->npu_jobs_acc++;
        if (wo_npu < H) {
            flung_gemm_slice(&f->pool, &f->act_q, &f->layers[l].attn_output,
                             f->attn_out + (size_t)m0 * (size_t)H, H, mc,
                             wo_npu, H, 0, H, NULL,
                             f->o_buf + (size_t)m0 * (size_t)H, H, wo_npu, 0);
        }
        double dt = tripi_npu_dense_wait(f->npu);
        if (dt < 0.0) return -1;
        f->npu_exec_s_acc += dt;
        flung_npu_inval((void *)va_woout, (size_t)mc * (size_t)wo_npu * sizeof(float));
        if (f->pool.nt > 1 && mc >= 8) {
            FlungDmaCopyCtx dc = { &f->pool, f->o_buf + (size_t)m0 * (size_t)H, va_woout, mc, mc, H, wo_npu, wo_npu };
            flung_parallel(&f->pool, flung_dma_copy_out_task, &dc);
        } else {
            for (int r = 0; r < mc; r++) {
                memcpy(f->o_buf + (size_t)(m0 + r) * (size_t)H,
                       va_woout + (size_t)r * (size_t)wo_npu,
                       (size_t)wo_npu * sizeof(float));
            }
        }
    }
    return 1;
}

static int flung_forward_layer_npu_ffn(TriPiFlung *f, int l, int n) {
    const TriPiNpuDenseInfo *in = &f->npu_info;
    const int H  = f->spec.H;
    const int FF = f->spec.FF;
    const int ff_npu = in->ff_npu;
    if (ff_npu <= 0 || ff_npu > FF || (ff_npu % 64) != 0) return 0;
    int m_geom = flung_npu_pick_geom(f, n);
    if (m_geom <= 0) return 0;
    int gi = tripi_npu_dense_geom_index(f->npu, m_geom);
    if (gi < 0 || !in->va_dout[gi]) return 0;

    float *va_hin = (float *)in->va_hin;
    const float *va_dout = (const float *)in->va_dout[gi];
    const int ff_cpu = FF - ff_npu;

    for (int m0 = 0; m0 < n; m0 += m_geom) {
        int mc = (n - m0 < m_geom) ? (n - m0) : m_geom;
        flung_npu_stage_hin(&f->pool, va_hin, f->u_buf + (size_t)m0 * (size_t)H, mc, m_geom, H);
        if (tripi_npu_dense_submit_async(f->npu, TRIPI_NPU_DENSE_PHASE_FFN, l, m_geom) != 0) return -1;
        f->npu_jobs_acc++;

        if (ff_cpu > 0) {
            /* CPU computes gate [ff_npu..FF) and up [FF+ff_npu..2*FF) -> SwiGLU -> down[:, ff_npu..FF) */
            const float *uc = f->u_buf + (size_t)m0 * (size_t)H;
            flung_gemm_slice(&f->pool, &f->act_q, &f->layers[l].ffn_up, uc, H, mc,
                             ff_npu, FF, 0, H, NULL, f->gu_buf, 2 * ff_cpu, 0, 0);
            flung_gemm_slice(&f->pool, &f->act_q, &f->layers[l].ffn_up, uc, H, mc,
                             FF + ff_npu, 2 * FF, 0, H, NULL, f->gu_buf, 2 * ff_cpu, ff_cpu, 1);
            FlungSwiGluCtx sc;
            sc.gu         = f->gu_buf;
            sc.act        = f->act_buf;
            sc.n          = mc;
            sc.FF         = ff_cpu;
            sc.gu_stride  = 2 * ff_cpu;
            sc.act_stride = ff_cpu;
            sc.ff_width   = ff_cpu;
            flung_parallel(&f->pool, flung_swiglu_task, &sc);
            flung_gemm_slice(&f->pool, &f->act_q, &f->layers[l].ffn_down, f->act_buf, ff_cpu, mc,
                             0, H, ff_npu, FF, NULL,
                             f->o_buf + (size_t)m0 * (size_t)H, H, 0, 0);
        } else {
            memset(f->o_buf + (size_t)m0 * (size_t)H, 0, (size_t)mc * (size_t)H * sizeof(float));
        }

        double dt = tripi_npu_dense_wait(f->npu);
        if (dt < 0.0) return -1;
        f->npu_exec_s_acc += dt;
        flung_npu_inval((void *)va_dout, (size_t)mc * (size_t)H * sizeof(float));
        if (f->pool.nt > 1 && mc >= 8) {
            FlungDmaCopyCtx dc = { &f->pool, f->o_buf + (size_t)m0 * (size_t)H, va_dout, mc, mc, H, H, H };
            flung_parallel(&f->pool, flung_dma_add_out_task, &dc);
        } else {
            float *od = f->o_buf + (size_t)m0 * (size_t)H;
            const size_t tot = (size_t)mc * (size_t)H;
            for (size_t i = 0; i < tot; i++) od[i] += va_dout[i];
        }
    }
    if (l + 1 < f->spec.nl) {
        (void)tripi_npu_dense_prefetch_async(f->npu, l + 1);
    }
    return 1;
}

int tripi_flung_forward_block(
    TriPiFlung    *f,
    const float   *x_t,
    const float   *hint,
    const int32_t *positions,
    int            n,
    float          t,
    float          t_ref,
    int            mod_slot,
    int            commit_kv,
    float         *out_flow_opt,
    float         *out_logits_opt
) {
    if (!f || !x_t || !positions || n <= 0 || n > f->spec.block_size) return -1;
    if (commit_kv && (f->kv_len + n > f->max_kv)) return -2;

    const int nl = f->spec.nl;
    const int H  = f->spec.H;
    const int FF = f->spec.FF;
    const int HD = f->spec.HD;
    const int V  = f->spec.vocab;
    const int R  = f->spec.edit_rank;

    /* 1. Self-conditioning input projection: h = self_cond_proj @ concat([x_t, hint]) + bias */
    for (int r = 0; r < n; r++) {
        float *dst = f->concat_buf + (size_t)r * (size_t)(2 * H);
        memcpy(dst, x_t + (size_t)r * (size_t)H, (size_t)H * sizeof(float));
        if (hint) memcpy(dst + H, hint + (size_t)r * (size_t)H, (size_t)H * sizeof(float));
        else      memset(dst + H, 0, (size_t)H * sizeof(float));
    }
    flung_gemm_slice(&f->pool, &f->act_q, &f->self_cond, f->concat_buf, 2 * H, n,
                     0, H, 0, 2 * H, f->spec.self_cond_b, f->h_buf, H, 0, 0);

    /* 2. Locate precomputed modulation slot or compute c_act on the fly */
    const int slot = flung_find_mod_slot(f, t, t_ref, mod_slot);
    float *c_act_dyn = NULL;
    if (slot < 0) {
        c_act_dyn = (float *)flung_aligned_alloc((size_t)H * sizeof(float));
        if (!c_act_dyn || flung_compute_c_act(f, t, t_ref, c_act_dyn) != 0) {
            free(c_act_dyn);
            return -1;
        }
    }

    const int use_npu = (!f->lora_active && f->npu != NULL && !tripi_npu_dense_is_quarantined(f->npu));
    if (use_npu) (void)tripi_npu_dense_prefetch_async(f->npu, 0);

    const float attn_scale = 1.0f / sqrtf((float)HD);
    const size_t n_mod = (size_t)3 * (size_t)H;
    const size_t slot_stride = 2u * n_mod;

    /* 3. TextDiT layers 0 .. nl-1 */
    for (int l = 0; l < nl; l++) {
        FlungLayerRt *lr = &f->layers[l];
        const uint16_t *mod1_f16 = NULL;
        const uint16_t *mod2_f16 = NULL;
        const float    *mod1_f32 = NULL;
        const float    *mod2_f32 = NULL;

        if (slot >= 0) {
            const uint16_t *base = f->mod_cache + ((size_t)l * (size_t)f->mod_slots + (size_t)slot) * slot_stride;
            mod1_f16 = base;
            mod2_f16 = base + n_mod;
        } else {
            if (flung_matvec_raw_f32(&lr->attn_mod_raw, NULL, 3 * H, H, c_act_dyn, f->mod_tmp) != 0 ||
                flung_matvec_raw_f32(&lr->ffn_mod_raw,  NULL, 3 * H, H, c_act_dyn, f->mod_tmp + n_mod) != 0) {
                free(c_act_dyn);
                return -1;
            }
            mod1_f32 = f->mod_tmp;
            mod2_f32 = f->mod_tmp + n_mod;
        }

        /* 3a. Attention adaLN modulation: u = (1 + scale1) * LN(h) + shift1 */
        {
            FlungLnModCtx lc = { f->h_buf, mod1_f16, mod1_f32, f->u_buf, n, H, f->spec.ln_eps };
            flung_parallel(&f->pool, flung_ln_mod_task, &lc);
        }

        /* 3b. Fused QKV projection (optional NPU split || CPU) */
        int npu_qkv_done = 0;
        if (use_npu) {
            npu_qkv_done = flung_forward_layer_npu_qkv(f, l, n);
            if (npu_qkv_done < 0) npu_qkv_done = 0;
        }
        if (!npu_qkv_done) {
            flung_gemm_slice(&f->pool, &f->act_q, &lr->attn_qkv, f->u_buf, H, n,
                             0, 3 * H, 0, H, NULL, f->qkv_buf, 3 * H, 0, 0);
            if (f->lora_active && l < f->lora_nl) {
                const TriPiLoraLayer *ll = &f->lora_layers[l];
                tripi_lora_apply_f32_scaled(&ll->slot[TRIPI_LORA_QKV], f->u_buf, n, f->qkv_buf, 3 * H, 0,     f->lora_scale_mult, f->lora_mid);
                tripi_lora_apply_f32_scaled(&ll->slot[TRIPI_LORA_Q],   f->u_buf, n, f->qkv_buf, 3 * H, 0,     f->lora_scale_mult, f->lora_mid);
                tripi_lora_apply_f32_scaled(&ll->slot[TRIPI_LORA_K],   f->u_buf, n, f->qkv_buf, 3 * H, H,     f->lora_scale_mult, f->lora_mid);
                tripi_lora_apply_f32_scaled(&ll->slot[TRIPI_LORA_V],   f->u_buf, n, f->qkv_buf, 3 * H, 2 * H, f->lora_scale_mult, f->lora_mid);
            }
        }

        /* 3c. Split Q/K/V, per-head QK-RMSNorm, exact NORM RoPE */
        {
            FlungQkvPrepCtx qc = {
                f, f->qkv_buf, positions, lr->q_norm, lr->k_norm,
                f->q_head, f->k_head, f->v_head, n
            };
            flung_parallel(&f->pool, flung_qkv_prep_task, &qc);
        }

        /* 3d. Bidirectional non-causal block attention over [0..kv_len) + current [0..n) */
        {
            FlungAttnCtx ac = {
                f, l, n, f->kv_len, attn_scale,
                f->q_head, f->k_head, f->v_head, f->attn_out
            };
            flung_parallel(&f->pool, flung_attn_task, &ac);
        }

        /* 3e. Attention output projection (optional NPU split || CPU) */
        int npu_wo_done = 0;
        if (use_npu) {
            npu_wo_done = flung_forward_layer_npu_wo(f, l, n);
            if (npu_wo_done < 0) npu_wo_done = 0;
        }
        if (!npu_wo_done) {
            flung_gemm_slice(&f->pool, &f->act_q, &lr->attn_output, f->attn_out, H, n,
                             0, H, 0, H, NULL, f->o_buf, H, 0, 0);
            if (f->lora_active && l < f->lora_nl) {
                tripi_lora_apply_f32_scaled(&f->lora_layers[l].slot[TRIPI_LORA_O],
                                            f->attn_out, n, f->o_buf, H, 0, f->lora_scale_mult, f->lora_mid);
            }
        }

        /* 3f. Post-attention gate1 + optional Heretic post-gate edit + residual */
        {
            FlungGateEditResCtx gc = {
                f->h_buf, f->o_buf,
                mod1_f16 ? (mod1_f16 + 2 * H) : NULL,
                mod1_f32 ? (mod1_f32 + 2 * H) : NULL,
                lr->attn_edit_a, lr->attn_edit_b, f->edit_tmp,
                n, H, R
            };
            flung_parallel(&f->pool, flung_gate_edit_res_task, &gc);
        }

        /* 3g. FFN adaLN modulation: u = (1 + scale2) * LN(h) + shift2 */
        {
            FlungLnModCtx lc = { f->h_buf, mod2_f16, mod2_f32, f->u_buf, n, H, f->spec.ln_eps };
            flung_parallel(&f->pool, flung_ln_mod_task, &lc);
        }

        /* 3h. FFN SwiGLU (optional NPU split || CPU) */
        int npu_ffn_done = 0;
        if (use_npu) {
            npu_ffn_done = flung_forward_layer_npu_ffn(f, l, n);
            if (npu_ffn_done < 0) npu_ffn_done = 0;
        }
        if (!npu_ffn_done) {
            flung_gemm_slice(&f->pool, &f->act_q, &lr->ffn_up, f->u_buf, H, n,
                             0, 2 * FF, 0, H, NULL, f->gu_buf, 2 * FF, 0, 0);
            if (f->lora_active && l < f->lora_nl) {
                const TriPiLoraLayer *ll = &f->lora_layers[l];
                tripi_lora_apply_f32_scaled(&ll->slot[TRIPI_LORA_FFN_GATE_UP], f->u_buf, n, f->gu_buf, 2 * FF, 0,  f->lora_scale_mult, f->lora_mid);
                tripi_lora_apply_f32_scaled(&ll->slot[TRIPI_LORA_FFN_GATE],    f->u_buf, n, f->gu_buf, 2 * FF, 0,  f->lora_scale_mult, f->lora_mid);
                tripi_lora_apply_f32_scaled(&ll->slot[TRIPI_LORA_FFN_UP],      f->u_buf, n, f->gu_buf, 2 * FF, FF, f->lora_scale_mult, f->lora_mid);
            }
            FlungSwiGluCtx sc = { f->gu_buf, f->act_buf, n, FF, 2 * FF, FF, FF };
            flung_parallel(&f->pool, flung_swiglu_task, &sc);
            flung_gemm_slice(&f->pool, &f->act_q, &lr->ffn_down, f->act_buf, FF, n,
                             0, H, 0, FF, NULL, f->o_buf, H, 0, 0);
            if (f->lora_active && l < f->lora_nl) {
                tripi_lora_apply_f32_scaled(&f->lora_layers[l].slot[TRIPI_LORA_FFN_DOWN],
                                            f->act_buf, n, f->o_buf, H, 0, f->lora_scale_mult, f->lora_mid);
            }
        }

        /* 3i. Post-FFN gate2 + optional Heretic post-gate edit + residual */
        {
            FlungGateEditResCtx gc = {
                f->h_buf, f->o_buf,
                mod2_f16 ? (mod2_f16 + 2 * H) : NULL,
                mod2_f32 ? (mod2_f32 + 2 * H) : NULL,
                lr->ffn_edit_a, lr->ffn_edit_b, f->edit_tmp,
                n, H, R
            };
            flung_parallel(&f->pool, flung_gate_edit_res_task, &gc);
        }

        /* 3j. Commit K/V into clean prefix cache ONLY when commit_kv == 1 */
        if (commit_kv) {
            FlungKvCommitCtx kc = { f, l, f->kv_len, n, f->k_head, f->v_head };
            flung_parallel(&f->pool, flung_kv_commit_task, &kc);
        }
    }

    free(c_act_dyn);
    if (commit_kv) f->kv_len += n;

    /* 4. Output heads: CRITICAL DOUBLE NON-AFFINE LAYERNORM */
    if (out_flow_opt || out_logits_opt) {
        /* First non-affine LayerNorm: h1 = LN(h) */
        FlungLnModCtx lc1 = { f->h_buf, NULL, NULL, f->h1_buf, n, H, f->spec.ln_eps };
        flung_parallel(&f->pool, flung_ln_mod_task, &lc1);

        /* Flow velocity residual (only when requested) */
        if (out_flow_opt) {
            flung_gemm_slice(&f->pool, &f->act_q, &f->flow_head, f->h1_buf, H, n,
                             0, H, 0, H, f->spec.flow_head_b, out_flow_opt, H, 0, 0);
        }

        /* Second non-affine LayerNorm: h2 = LN(h1) -> output @ h2 + output_b */
        if (out_logits_opt) {
            FlungLnModCtx lc2 = { f->h1_buf, NULL, NULL, f->h2_buf, n, H, f->spec.ln_eps };
            flung_parallel(&f->pool, flung_ln_mod_task, &lc2);

            if (f->has_gpu_head && f->gpu_head.submit_fn && f->gpu_head.wait_fn && f->gpu_head.gpu_N > 0) {
                const int gr0 = f->gpu_head.gpu_r0;
                const int gN  = f->gpu_head.gpu_N;
                const int gr1 = gr0 + gN;
                int grc = f->gpu_head.submit_fn(f->gpu_head.user, f->h2_buf, n, H,
                                                gr0, gN, out_logits_opt, V);
                if (grc == 0) {
                    int reused = 0;
                    if (gr0 > 0) {
                        flung_gemm_slice(&f->pool, &f->act_q, &f->output, f->h2_buf, H, n,
                                         0, gr0, 0, H, f->spec.output_b, out_logits_opt, V, 0, 0);
                        reused = 1;
                    }
                    if (gr1 < V) {
                        flung_gemm_slice(&f->pool, &f->act_q, &f->output, f->h2_buf, H, n,
                                         gr1, V, 0, H, f->spec.output_b, out_logits_opt, V, gr1, reused);
                    }
                    double gpu_ms = 0.0;
                    if (f->gpu_head.wait_fn(f->gpu_head.user, &gpu_ms) != 0) return -1;
                    f->gpu_head_s_acc += gpu_ms * 1e-3;
                    if (!f->gpu_head.gpu_adds_bias && f->spec.output_b) {
                        for (int r = 0; r < n; r++) {
                            float *lr = out_logits_opt + (size_t)r * (size_t)V + gr0;
                            const float *br = f->spec.output_b + gr0;
                            for (int j = 0; j < gN; j++) lr[j] += br[j];
                        }
                    }
                    return 0;
                }
                /* If GPU submit declined/failed, fall through cleanly to pure CPU */
            }

            flung_gemm_slice(&f->pool, &f->act_q, &f->output, f->h2_buf, H, n,
                             0, V, 0, H, f->spec.output_b, out_logits_opt, V, 0, 0);
        }
    }
    return 0;
}

int tripi_flung_run_clean(TriPiFlung *f, const int32_t *ids, const int32_t *positions, int n) {
    if (!f || !ids || !positions || n <= 0 || n > f->spec.block_size) return -1;
    const int H = f->spec.H;
    float *clean = (float *)flung_aligned_alloc((size_t)n * (size_t)H * sizeof(float));
    if (!clean) return -1;
    int rc = tripi_flung_clean_state(f, ids, n, clean);
    if (rc == 0) {
        rc = tripi_flung_forward_block(f, clean, clean, positions, n, 0.0f, 0.0f, 0, 1, NULL, NULL);
    }
    free(clean);
    return rc;
}

/* ============================================================================
 * Deterministic xoshiro256+ + Box-Muller Gaussian RNG (Thread-Count Invariant)
 * ============================================================================ */
typedef struct {
    uint64_t s[4];
    int      has_spare;
    float    spare;
} FlungRng;

static void flung_rng_seed(FlungRng *r, uint64_t seed) {
    r->has_spare = 0;
    r->spare     = 0.0f;
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}

static inline uint64_t flung_rng_next(FlungRng *r) {
    const uint64_t res = r->s[0] + r->s[3];
    const uint64_t t   = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = (r->s[3] << 45) | (r->s[3] >> 19);
    return res;
}

static inline double flung_rng_uniform(FlungRng *r) {
    return (double)((flung_rng_next(r) >> 11) + 1ULL) * (1.0 / 9007199254740992.0);
}

static inline float flung_rng_normal(FlungRng *r) {
    if (r->has_spare) {
        r->has_spare = 0;
        return r->spare;
    }
    const double rad = sqrt(-2.0 * log(flung_rng_uniform(r)));
    const double ang = 6.28318530717958647692 * flung_rng_uniform(r);
    r->spare     = (float)(rad * sin(ang));
    r->has_spare = 1;
    return (float)(rad * cos(ang));
}

typedef struct {
    uint64_t seeds[FLUNG_NOISE_CHUNKS];
    float   *dst;
    size_t   len;
} FlungNoiseCtx;

static void flung_noise_task(int tid, int nt, void *arg) {
    const FlungNoiseCtx *c = (const FlungNoiseCtx *)arg;
    const size_t per = (c->len + FLUNG_NOISE_CHUNKS - 1u) / FLUNG_NOISE_CHUNKS;
    for (int ch = tid; ch < FLUNG_NOISE_CHUNKS; ch += nt) {
        FlungRng lr;
        flung_rng_seed(&lr, c->seeds[ch]);
        size_t s0 = (size_t)ch * per;
        size_t s1 = s0 + per;
        if (s1 > c->len) s1 = c->len;
        for (size_t k = s0; k < s1; k++) c->dst[k] = flung_rng_normal(&lr);
    }
}

static void flung_noise_fill(TriPiFlung *f, FlungRng *rng, float *dst, size_t len) {
    FlungNoiseCtx nc;
    nc.dst = dst;
    nc.len = len;
    for (int ch = 0; ch < FLUNG_NOISE_CHUNKS; ch++) nc.seeds[ch] = flung_rng_next(rng);
    flung_parallel(&f->pool, flung_noise_task, &nc);
}

/* ============================================================================
 * Sampler: Parallel Argmax + Sparse Top-P Nucleus Clean Estimate + Emb Cache
 * ============================================================================ */
static int flung_ensure_sampler_buffers(TriPiFlung *f) {
    if (f->sampler_ready) return 0;
    const int L = f->spec.block_size;
    const int H = f->spec.H;
    const int V = f->spec.vocab;

    f->gen_logits = (float *)flung_aligned_alloc((size_t)L * (size_t)V * sizeof(float));
    f->gen_flow   = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->gen_x      = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->gen_hint   = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->gen_x0     = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    f->gen_noise  = (float *)flung_aligned_alloc((size_t)L * (size_t)H * sizeof(float));
    if (!f->gen_logits || !f->gen_flow || !f->gen_x || !f->gen_hint || !f->gen_x0 || !f->gen_noise) {
        flung_free_sampler_buffers(f);
        return -1;
    }

    const int nt = f->pool.n_spawned;
    for (int t = 0; t < nt; t++) {
        f->cand_bufs[t] = (FlungCand *)malloc((size_t)V * sizeof(FlungCand));
        f->erow_bufs[t] = (float *)flung_aligned_alloc((size_t)H * sizeof(float));
        f->emb_cache[t].tags = (int32_t *)malloc(FLUNG_EMB_CACHE_SLOTS * sizeof(int32_t));
        f->emb_cache[t].vecs = (uint16_t *)flung_aligned_alloc((size_t)FLUNG_EMB_CACHE_SLOTS * (size_t)H * sizeof(uint16_t));
        if (!f->cand_bufs[t] || !f->erow_bufs[t] || !f->emb_cache[t].tags || !f->emb_cache[t].vecs) {
            flung_free_sampler_buffers(f);
            return -1;
        }
        for (int s = 0; s < FLUNG_EMB_CACHE_SLOTS; s++) f->emb_cache[t].tags[s] = -1;
    }
    f->sampler_ready = 1;
    return 0;
}

typedef struct {
    const float *logits;
    int32_t     *ids;
    int          n;
    int          V;
} FlungArgmaxCtx;

static void flung_argmax_task(int tid, int nt, void *arg) {
    const FlungArgmaxCtx *c = (const FlungArgmaxCtx *)arg;
    const int V = c->V;
    for (int r = tid; r < c->n; r += nt) {
        const float *row = c->logits + (size_t)r * (size_t)V;
        int32_t best_i = 0;
        float best_v = row[0];
        for (int k = 1; k < V; k++) {
            if (row[k] > best_v) {
                best_v = row[k];
                best_i = k;
            }
        }
        c->ids[r] = best_i;
    }
}

static int flung_cmp_cand_desc(const void *a, const void *b) {
    float pa = ((const FlungCand *)a)->p;
    float pb = ((const FlungCand *)b)->p;
    if (pa > pb) return -1;
    if (pa < pb) return 1;
    int32_t ia = ((const FlungCand *)a)->id;
    int32_t ib = ((const FlungCand *)b)->id;
    return (ia > ib) - (ia < ib);
}

static void flung_cand_sift_down_min(FlungCand *heap, size_t n, size_t idx) {
    for (;;) {
        size_t l = idx * 2u + 1u;
        size_t r = l + 1u;
        size_t sm = idx;
        if (l < n && heap[l].p < heap[sm].p) sm = l;
        if (r < n && heap[r].p < heap[sm].p) sm = r;
        if (sm == idx) break;
        FlungCand tmp = heap[idx];
        heap[idx] = heap[sm];
        heap[sm] = tmp;
        idx = sm;
    }
}

/* Fast descending top-k selection: keeps exact top `k` candidates in `arr[0..k)` sorted descending */
static void flung_partial_sort_desc(FlungCand *arr, size_t n, size_t k) {
    if (k >= n) {
        qsort(arr, n, sizeof(FlungCand), flung_cmp_cand_desc);
        return;
    }
    /* Build min-heap of size k in arr[0..k) */
    for (size_t i = k / 2u; i > 0; i--) flung_cand_sift_down_min(arr, k, i - 1u);
    for (size_t i = k; i < n; i++) {
        if (arr[i].p > arr[0].p) {
            FlungCand tmp = arr[0];
            arr[0] = arr[i];
            arr[i] = tmp;
            flung_cand_sift_down_min(arr, k, 0);
        }
    }
    qsort(arr, k, sizeof(FlungCand), flung_cmp_cand_desc);
}

static const uint16_t *flung_emb_cache_get(const TriPiFlung *f, int tid, int32_t tok_id) {
    const int H = f->spec.H;
    FlungEmbCache *ec = (FlungEmbCache *)&f->emb_cache[tid];
    uint32_t slot = ((uint32_t)tok_id) & (uint32_t)FLUNG_EMB_CACHE_MASK;
    uint16_t *vec = ec->vecs + (size_t)slot * (size_t)H;
    if (ec->tags[slot] == tok_id) return vec;

    float *tmp = f->erow_bufs[tid];
    if (flung_dequant_norm_emb_row(f, tok_id, tmp) != 0) return NULL;
    for (int j = 0; j < H; j++) vec[j] = flung_f32_to_fp16(tmp[j]);
    ec->tags[slot] = tok_id;
    return vec;
}

typedef struct {
    TriPiFlung  *f;
    const float *logits;
    float       *x0;
    int          n;
    float        temperature;
    float        top_p;
} FlungCleanEstCtx;

static void flung_clean_est_task(int tid, int nt, void *arg) {
    const FlungCleanEstCtx *c = (const FlungCleanEstCtx *)arg;
    const TriPiFlung *f = c->f;
    const int H = f->spec.H;
    const int V = f->spec.vocab;
    const float inv_t = 1.0f / c->temperature;
    const float es = f->spec.embed_scale;
    FlungCand *cand = f->cand_bufs[tid];

    for (int r = tid; r < c->n; r += nt) {
        const float *lg = c->logits + (size_t)r * (size_t)V;
        float mx = lg[0];
        int32_t mx_id = 0;
#if defined(__ARM_NEON)
        float32x4_t vmx = vdupq_n_f32(lg[0]);
        int km = 0;
        for (; km + 4 <= V; km += 4) vmx = vmaxq_f32(vmx, vld1q_f32(lg + km));
        mx = vmaxvq_f32(vmx);
        for (; km < V; km++) {
            if (lg[km] > mx) mx = lg[km];
        }
#else
        for (int k = 1; k < V; k++) {
            if (lg[k] > mx) {
                mx = lg[k];
                mx_id = k;
            }
        }
#endif
        const float cut = mx - 30.0f / inv_t;
        size_t n_cand = 0;
        double z = 0.0;
        int k = 0;
#if defined(__ARM_NEON)
        const float32x4_t vcut = vdupq_n_f32(cut);
        for (; k + 16 <= V; k += 16) {
            uint32x4_t m0 = vcgeq_f32(vld1q_f32(lg + k +  0), vcut);
            uint32x4_t m1 = vcgeq_f32(vld1q_f32(lg + k +  4), vcut);
            uint32x4_t m2 = vcgeq_f32(vld1q_f32(lg + k +  8), vcut);
            uint32x4_t m3 = vcgeq_f32(vld1q_f32(lg + k + 12), vcut);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if (vmaxvq_u32(any) == 0u) continue;
            for (int j = k; j < k + 16; j++) {
                if (lg[j] >= cut) {
                    float p = expf((lg[j] - mx) * inv_t);
                    cand[n_cand].p  = p;
                    cand[n_cand].id = j;
                    n_cand++;
                    z += (double)p;
                    if (lg[j] == mx) mx_id = j;
                }
            }
        }
#endif
        for (; k < V; k++) {
            if (lg[k] >= cut) {
                float p = expf((lg[k] - mx) * inv_t);
                cand[n_cand].p  = p;
                cand[n_cand].id = k;
                n_cand++;
                z += (double)p;
                if (lg[k] == mx) mx_id = k;
            }
        }
        if (n_cand == 0 || z <= 0.0) {
            cand[0].p  = 1.0f;
            cand[0].id = mx_id;
            n_cand = 1;
            z = 1.0;
        }

        double p_lim = (double)c->top_p;
        if (p_lim > 1.0 - 1e-6) p_lim = 1.0 - 1e-6;
        const double p_keep = p_lim * z;

        size_t n_keep = 0;
        double kept = 0.0;
        size_t k_try = (n_cand < 64u) ? n_cand : 64u;
        for (;;) {
            flung_partial_sort_desc(cand, n_cand, k_try);
            n_keep = 0;
            kept   = 0.0;
            while (n_keep < k_try && (n_keep == 0 || kept <= p_keep)) {
                kept += (double)cand[n_keep].p;
                n_keep++;
            }
            if (n_keep < k_try || kept > p_keep || k_try == n_cand) break;
            k_try = (k_try * 4u < n_cand) ? (k_try * 4u) : n_cand;
        }

        float *out = c->x0 + (size_t)r * (size_t)H;
        memset(out, 0, (size_t)H * sizeof(float));
        const double inv_kept = (kept > 0.0) ? ((double)es / kept) : 0.0;
        for (size_t i = 0; i < n_keep; i++) {
            const float w = (float)((double)cand[i].p * inv_kept);
            const uint16_t *ev = flung_emb_cache_get(f, tid, cand[i].id);
            if (!ev) continue;
            flung_axpy_f32_f16(out, ev, w, H);
        }
    }
}

static int flung_sample_block(
    TriPiFlung *f,
    int32_t pos0,
    int n,
    int steps,
    int stable_stop,
    float temperature,
    float top_p,
    FlungRng *rng,
    int32_t *out_ids,
    int *out_n_fwd,
    double *io_decode_s,
    double *io_sampler_s
) {
    const int H = f->spec.H;
    const size_t sz = (size_t)n * (size_t)H;
    const float t_min = f->spec.t_min;
    const float eps_min = f->spec.eps_min;
    const float sde_gamma = f->spec.sde_gamma;
    const float frs = f->spec.flow_residual_scale;

    int32_t *positions = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *prev_ids  = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!positions || !prev_ids) {
        free(positions);
        free(prev_ids);
        return -1;
    }
    for (int r = 0; r < n; r++) positions[r] = pos0 + r;

    double ts0 = flung_now_sec();
    flung_noise_fill(f, rng, f->gen_x, sz);
    memset(f->gen_hint, 0, sz * sizeof(float));
    *io_sampler_s += flung_now_sec() - ts0;

    int unchanged = 0;
    int n_fwd = 0;

    for (int i = 0; i < steps; i++) {
        double th0 = flung_now_sec();
        float t  = 1.0f + (t_min - 1.0f) * (float)i / (float)steps;
        float tn = 1.0f + (t_min - 1.0f) * (float)(i + 1) / (float)steps;

        /* SDE backtrack: re-noise x_t up to s = 1 - a(1 - t), a = clip(1 - gamma*(t - t_next), 0, 1) */
        if (t > eps_min) {
            double dt = (double)t - (double)tn;
            if (dt < 0.0) dt = 0.0;
            double a = 1.0 - (double)sde_gamma * dt;
            if (a < 0.0) a = 0.0;
            if (a > 1.0) a = 1.0;
            double s = 1.0 - a * (1.0 - (double)t);
            double sd_sq = s * s - (a * (double)t) * (a * (double)t);
            double sd = sqrt(sd_sq > 0.0 ? sd_sq : 0.0);
            flung_noise_fill(f, rng, f->gen_noise, sz);
            const float af = (float)a;
            const float sdf = (float)sd;
            for (size_t k = 0; k < sz; k++) {
                f->gen_x[k] = af * f->gen_x[k] + sdf * f->gen_noise[k];
            }
            t = (float)s;
        }
        *io_sampler_s += flung_now_sec() - th0;

        /* Flow residual is only needed when Euler jump branch executes (i < steps - 1 && tn <= eps_min) */
        const int need_flow = (i < steps - 1 && tn <= eps_min) ? 1 : 0;
        double td0 = flung_now_sec();
        int rc = tripi_flung_forward_block(
            f, f->gen_x, f->gen_hint, positions, n,
            t, tn, i + 1, 0,
            need_flow ? f->gen_flow : NULL,
            f->gen_logits
        );
        *io_decode_s += flung_now_sec() - td0;
        if (rc != 0) {
            free(positions);
            free(prev_ids);
            return rc;
        }
        n_fwd++;

        double th1 = flung_now_sec();
        FlungArgmaxCtx ac = { f->gen_logits, out_ids, n, f->spec.vocab };
        flung_parallel(&f->pool, flung_argmax_task, &ac);

        if (i > 0) {
            int same = 1;
            for (int r = 0; r < n; r++) {
                if (out_ids[r] != prev_ids[r]) {
                    same = 0;
                    break;
                }
            }
            unchanged = same ? (unchanged + 1) : 0;
        }
        if (i == steps - 1) {
            *io_sampler_s += flung_now_sec() - th1;
            break;
        }
        memcpy(prev_ids, out_ids, (size_t)n * sizeof(int32_t));

        FlungCleanEstCtx cc = { f, f->gen_logits, f->gen_x0, n, temperature, top_p };
        flung_parallel(&f->pool, flung_clean_est_task, &cc);
        memcpy(f->gen_hint, f->gen_x0, sz * sizeof(float));

        if (tn > eps_min) {
            /* Fresh noise arrival (drawn before early-stop check to match reference RNG stream) */
            flung_noise_fill(f, rng, f->gen_noise, sz);
            const float om = 1.0f - tn;
            for (size_t k = 0; k < sz; k++) {
                f->gen_x[k] = om * f->gen_x0[k] + tn * f->gen_noise[k];
            }
        } else {
            const float tc = (t > eps_min) ? t : eps_min;
            const float inv_tc = 1.0f / tc;
            const float dt_step = tn - t;
            for (size_t k = 0; k < sz; k++) {
                f->gen_x[k] += ((f->gen_x[k] - f->gen_x0[k]) * inv_tc + frs * f->gen_flow[k]) * dt_step;
            }
        }
        *io_sampler_s += flung_now_sec() - th1;

        if (stable_stop > 0 && unchanged >= stable_stop) break;
    }

    free(positions);
    free(prev_ids);
    *out_n_fwd = n_fwd;
    return 0;
}

int tripi_flung_generate(
    TriPiFlung                *f,
    const int32_t             *prompt_ids,
    int                        prompt_len,
    const TriPiFlungGenParams *params_opt,
    TriPiFlungTokenCb          on_token,
    TriPiFlungBlockCb          on_block,
    void                      *cb_user,
    int32_t                   *out_tokens_opt,
    int                        max_out_tokens,
    int                       *out_n_tokens_opt,
    TriPiFlungStats           *out_stats_opt
) {
    if (!f || !prompt_ids || prompt_len <= 0) return -1;

    TriPiFlungGenParams p;
    if (params_opt) p = *params_opt;
    else            tripi_flung_gen_params_default(&p);

    const int steps       = (p.steps > 0) ? p.steps : f->spec.default_steps;
    const int stable_stop = (p.stable_stop >= 0) ? p.stable_stop : f->spec.default_stable_stop;
    const float temp      = (p.temperature > 0.0f) ? p.temperature : f->spec.default_temp;
    const float top_p     = (p.top_p > 0.0f && p.top_p <= 1.0f) ? p.top_p : f->spec.default_top_p;
    const int32_t stop_id = (p.stop_id >= 0) ? p.stop_id : f->spec.eot_id;
    const int bs          = f->spec.block_size;

    if (steps < 2 || stable_stop < 0 || stable_stop > steps || temp <= 0.0f || top_p <= 0.0f || top_p > 1.0f) {
        return -1;
    }

    const int max_ctx = (f->max_kv < f->spec.max_context) ? f->max_kv : f->spec.max_context;
    if (prompt_len >= max_ctx) return -2;
    int budget = (p.max_new_tokens > 0) ? p.max_new_tokens : 2048;
    if (budget > max_ctx - prompt_len) budget = max_ctx - prompt_len;
    if (budget <= 0) return -2;

    if (f->mod_steps != steps) {
        if (tripi_flung_precompute_mods(f, steps) != 0) return -1;
    }
    if (flung_ensure_sampler_buffers(f) != 0) return -1;

    int64_t seed_used = p.seed;
    if (seed_used < 0) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        seed_used = (int64_t)(((uint64_t)ts.tv_sec * 1000000000ULL ^ (uint64_t)ts.tv_nsec) & 0x7FFFFFFFULL);
    }
    FlungRng rng;
    flung_rng_seed(&rng, (uint64_t)seed_used);

    TriPiFlungStats st;
    memset(&st, 0, sizeof(st));
    st.prompt_tokens = prompt_len;
    st.seed_used     = seed_used;
    f->npu_exec_s_acc = 0.0;
    f->npu_jobs_acc   = 0;
    f->gpu_head_s_acc = 0.0;

    int32_t *block_ids = (int32_t *)malloc((size_t)bs * sizeof(int32_t));
    int32_t *pos_buf   = (int32_t *)malloc((size_t)bs * sizeof(int32_t));
    if (!block_ids || !pos_buf) {
        free(block_ids);
        free(pos_buf);
        return -1;
    }

    const double t_total0 = flung_now_sec();
    tripi_flung_reset_kv(f);

    /* 1. Prompt prefill on the 128-token block grid shifted by pad = (-prompt_len) % bs */
    const int pad = (bs - (prompt_len % bs)) % bs;
    const double t_pf0 = flung_now_sec();
    int pstart = 0;
    while (pstart < prompt_len) {
        int chunk = bs - ((pad + pstart) % bs);
        if (pstart + chunk > prompt_len) chunk = prompt_len - pstart;
        for (int r = 0; r < chunk; r++) pos_buf[r] = pad + pstart + r;
        int rc = tripi_flung_run_clean(f, prompt_ids + pstart, pos_buf, chunk);
        if (rc != 0) {
            free(block_ids);
            free(pos_buf);
            return rc;
        }
        st.n_clean_passes++;
        pstart += chunk;
    }
    st.prefill_s = flung_now_sec() - t_pf0;

    /* 2. Semi-AR block-diffusion loop */
    int produced = 0;
    int emitted  = 0;
    int block_idx = 0;

    while (produced < budget) {
        const double t_blk0 = flung_now_sec();
        const int32_t start_pos = (int32_t)(pad + prompt_len + produced);
        const int n = (budget - produced < bs) ? (budget - produced) : bs;
        int n_fwd = 0;
        int rc = flung_sample_block(
            f, start_pos, n, steps, stable_stop, temp, top_p,
            &rng, block_ids, &n_fwd, &st.decode_s, &st.sampler_s
        );
        if (rc != 0) {
            free(block_ids);
            free(pos_buf);
            return rc;
        }
        const double blk_s = flung_now_sec() - t_blk0;
        if (block_idx == 0) st.ttft_ms = (flung_now_sec() - t_total0) * 1e3;

        st.n_blocks++;
        st.n_forwards += n_fwd;
        st.raw_block_tokens += n;

        /* Truncate at first stop_id (<|im_end|> = 151645) */
        int emit_n = n;
        int found_eot = 0;
        for (int r = 0; r < n; r++) {
            if (block_ids[r] == stop_id) {
                emit_n = r;
                found_eot = 1;
                break;
            }
        }

        if (out_tokens_opt && max_out_tokens > emitted) {
            int copy_n = (max_out_tokens - emitted < emit_n) ? (max_out_tokens - emitted) : emit_n;
            if (copy_n > 0) memcpy(out_tokens_opt + emitted, block_ids, (size_t)copy_n * sizeof(int32_t));
        }
        emitted += emit_n;

        int cancelled = 0;
        if (on_token) {
            for (int r = 0; r < emit_n; r++) {
                if (on_token(block_ids[r], block_idx, cb_user) != 0) {
                    cancelled = 1;
                    break;
                }
            }
        }
        if (!cancelled && on_block) {
            if (on_block(block_ids, emit_n, block_idx, n_fwd, blk_s, cb_user) != 0) {
                cancelled = 1;
            }
        }

        produced += n;
        block_idx++;
        if (found_eot) st.stopped_by_eot = 1;
        if (cancelled) st.stopped_by_cb = 1;
        if (found_eot || cancelled || produced >= budget) break;

        /* Commit denoised block as clean context at t = 0 */
        for (int r = 0; r < n; r++) pos_buf[r] = start_pos + r;
        double tc0 = flung_now_sec();
        rc = tripi_flung_run_clean(f, block_ids, pos_buf, n);
        st.decode_s += flung_now_sec() - tc0;
        if (rc != 0) {
            free(block_ids);
            free(pos_buf);
            return rc;
        }
        st.n_clean_passes++;
    }

    free(block_ids);
    free(pos_buf);

    st.total_s          = flung_now_sec() - t_total0;
    st.generated_tokens = emitted;
    st.nfe_per_block    = (st.n_blocks > 0) ? ((double)st.n_forwards / (double)st.n_blocks) : 0.0;
    st.prefill_tps      = (st.prefill_s > 1e-9) ? ((double)prompt_len / st.prefill_s) : 0.0;
    double gen_wall_s   = st.total_s - st.prefill_s;
    st.decode_tps       = (gen_wall_s > 1e-9) ? ((double)emitted / gen_wall_s) : 0.0;
    st.overall_tps      = (st.total_s > 1e-9) ? ((double)emitted / st.total_s) : 0.0;
    st.npu_exec_s       = f->npu_exec_s_acc;
    st.npu_jobs         = f->npu_jobs_acc;
    st.gpu_head_s       = f->gpu_head_s_acc;

    if (out_n_tokens_opt) *out_n_tokens_opt = emitted;
    if (out_stats_opt)    *out_stats_opt    = st;
    return 0;
}
