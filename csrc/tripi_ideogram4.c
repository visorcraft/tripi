/*
 * tripi_ideogram4.c - Native C11 Inference Engine for Ideogram 4 (9.3B Single-Stream DiT).
 *
 * Implements the exact Apache 2.0 inference math from github.com/ideogram-oss/ideogram4:
 *   - modeling_ideogram4.py : Ideogram4Transformer, Ideogram4TransformerBlock,
 *                             Ideogram4Attention (QK-RMSNorm, 3D MRoPE, segment mask),
 *                             Ideogram4MLP (SwiGLU), Ideogram4EmbedScalar, Ideogram4FinalLayer
 *   - scheduler.py          : LogitNormalSchedule (Acklam ndtri), resolution-aware mean shift,
 *                             Euler flow-matching, asymmetric CFG, TeaCache step skipping
 *   - latent_norm.py        : Exact 128-channel LATENT_SHIFT / LATENT_SCALE
 *   - autoencoder.py        : FLUX.2 32-channel KL VAE Decoder + diffusers key mapper
 *   - quantized_loading.py  : FP8 E4M3FN (per-row float32 scale) & bitsandbytes NF4 loaders
 *   - GGUF v2/v3 & zero-copy Safetensors (single/sharded) weight loading
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "tripi_ideogram4.h"
#include "tripi_arm_bfmmla.h"
#include "tripi_executor.h"
#include "tripi_json.h"
#include "tripi_math_neon.h"
#include "tripi_png.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define TRIPI_I4_HAS_NEON 1
#else
#define TRIPI_I4_HAS_NEON 0
#endif

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
#define TRIPI_I4_HAS_BFMMLA 1
#else
#define TRIPI_I4_HAS_BFMMLA 0
#endif

/* =========================================================================
 * 1. Verified Upstream Constants
 * ========================================================================= */

const int TRIPI_I4_QWEN3_VL_LAYERS[TRIPI_I4_NUM_ACTIVATION_LAYERS] = {
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35
};

/* Exact 16-entry bitsandbytes NormalFloat4 (NF4) codebook. */
const float TRIPI_I4_NF4_LUT[16] = {
    -1.0000000000000000f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0000000000000000f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0000000000000000f
};

/* Exact 128-channel LATENT_SHIFT from ideogram4/latent_norm.py. */
const float TRIPI_I4_LATENT_SHIFT[128] = {
     0.01984364f,  0.10149707f,  0.29689495f,  0.27188619f,
    -0.21445648f, -0.15979549f,  0.05021099f, -0.15083604f,
    -0.15360136f, -0.20131799f,  0.01922352f,  0.06226260f,
     0.10140969f, -0.06739428f,  0.37582610f, -0.23371200f,
     0.35164491f, -0.02590912f, -0.02719350f, -0.10833897f,
    -0.14768480f, -0.01130957f, -0.22983720f,  0.23526423f,
    -0.10893522f,  0.11957631f,  0.04047799f,  0.31345890f,
    -0.17225064f, -0.18646109f, -0.34691978f, -0.03571246f,
     0.02583857f,  0.10190072f,  0.28402294f,  0.26952152f,
    -0.21634675f, -0.17938656f,  0.04358909f, -0.15007621f,
    -0.15485020f, -0.18971131f,  0.02710861f,  0.05609494f,
     0.10697846f, -0.06854968f,  0.38167698f, -0.24269937f,
     0.35705471f, -0.03063305f, -0.02946109f, -0.11244286f,
    -0.14336038f, -0.01362137f, -0.21863696f,  0.23228983f,
    -0.11739769f,  0.11693044f,  0.02563311f,  0.31356594f,
    -0.17420591f, -0.19006285f, -0.34905377f, -0.04025005f,
     0.01924137f,  0.07652984f,  0.29956080f,  0.26280570f,
    -0.22011674f, -0.12715361f,  0.04879879f, -0.14075719f,
    -0.15935895f, -0.21235840f,  0.01974813f,  0.05523547f,
     0.10011992f, -0.06428964f,  0.37781868f, -0.21491644f,
     0.34254215f, -0.03153528f, -0.03100820f, -0.10761415f,
    -0.14730405f, -0.02475182f, -0.22855880f,  0.25150810f,
    -0.10445128f,  0.12446000f,  0.07062869f,  0.30880162f,
    -0.18016875f, -0.18869164f, -0.34533499f, -0.01291770f,
     0.02578168f,  0.07993659f,  0.28642181f,  0.26038408f,
    -0.22459419f, -0.14820155f,  0.04059549f, -0.14043529f,
    -0.16111187f, -0.20203050f,  0.02602069f,  0.04852717f,
     0.10432153f, -0.06309942f,  0.38402443f, -0.22397003f,
     0.34814481f, -0.03774432f, -0.03381438f, -0.11245691f,
    -0.14128767f, -0.02853208f, -0.21752016f,  0.24872463f,
    -0.11399775f,  0.12226870f,  0.05620835f,  0.30917800f,
    -0.18065738f, -0.19401479f, -0.34495114f, -0.01760592f
};

/* Exact 128-channel LATENT_SCALE from ideogram4/latent_norm.py. */
const float TRIPI_I4_LATENT_SCALE[128] = {
    1.63933691f, 1.70204478f, 1.73642566f, 1.90004803f,
    1.66753160f, 1.69059584f, 1.56853198f, 1.62314944f,
    1.89106626f, 1.58086668f, 1.60822129f, 1.60962993f,
    1.63322129f, 1.56074359f, 1.73419528f, 1.79192650f,
    1.64040632f, 1.66802808f, 1.60390303f, 1.75480492f,
    1.63187587f, 1.64334594f, 1.61722884f, 1.60146046f,
    1.63459219f, 1.55291476f, 1.68771497f, 1.68415657f,
    1.78966054f, 1.66631641f, 1.65626686f, 1.65976433f,
    1.63487607f, 1.69513249f, 1.72933756f, 1.91310663f,
    1.67035057f, 1.72286863f, 1.56719251f, 1.61934825f,
    1.88628859f, 1.56911539f, 1.59455129f, 1.60829869f,
    1.62470611f, 1.56052853f, 1.73677003f, 1.77563606f,
    1.63732541f, 1.66370527f, 1.59508952f, 1.75153949f,
    1.63029275f, 1.64517667f, 1.61659342f, 1.59722044f,
    1.64103121f, 1.54085310f, 1.68610394f, 1.67772755f,
    1.78998563f, 1.66621713f, 1.65458955f, 1.66041308f,
    1.64710857f, 1.68163503f, 1.74000294f, 1.92784786f,
    1.67411194f, 1.67395548f, 1.57406532f, 1.62199356f,
    1.87618195f, 1.55843750f, 1.57438785f, 1.61711053f,
    1.63094305f, 1.55644029f, 1.73124302f, 1.80666627f,
    1.64636210f, 1.65932006f, 1.60816188f, 1.75682671f,
    1.64695873f, 1.63121722f, 1.61380832f, 1.60478651f,
    1.63396035f, 1.53505068f, 1.65534289f, 1.67132281f,
    1.80317197f, 1.67673140f, 1.65700938f, 1.68426259f,
    1.65339716f, 1.67540638f, 1.73298504f, 1.94067348f,
    1.67893609f, 1.70635117f, 1.57309060f, 1.61928553f,
    1.87148809f, 1.56244866f, 1.56697152f, 1.61584394f,
    1.62759496f, 1.55480378f, 1.73484107f, 1.79055143f,
    1.64688773f, 1.66121492f, 1.60135887f, 1.75254572f,
    1.64798332f, 1.62989921f, 1.61381592f, 1.60792883f,
    1.63939668f, 1.53075757f, 1.65371318f, 1.66801185f,
    1.80029087f, 1.67591476f, 1.65655173f, 1.68533454f
};

/* =========================================================================
 * 2. Helpers: Timing, Errors, Aligned Allocation, PRNG
 * ========================================================================= */

static double i4_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void i4_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static void *i4_alloc64(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t sz = (nbytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
}

static int i4_auto_threads(int req) {
    if (req > 0) return req;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    return (int)n;
}

static inline bool i4_fp32_ref_enabled(void) {
    const char *v = getenv("TRIPI_I4_FP32_REF");
    return (v && v[0] == '1' && v[1] == '\0');
}

/* =========================================================================
 * 2b. Owned TriPiExecutor Thread Pool Adapter (I4ThreadPool)
 * ========================================================================= */

typedef void (*I4PoolFn)(int tid, int n_workers, void *ctx);

typedef struct I4ThreadPool I4ThreadPool;

struct I4ThreadPool {
    int            n_threads;      /* total workers including caller (tid=0) */
    TriPiExecutor *exec;
};

static void i4_pool_destroy(I4ThreadPool *p) {
    if (!p) return;
    tripi_executor_destroy(p->exec);
    p->exec = NULL;
    free(p);
}

static I4ThreadPool *i4_pool_create(int n_threads) {
    if (n_threads <= 1) return NULL;
    if (n_threads > TRIPI_EXEC_MAX_THREADS) n_threads = TRIPI_EXEC_MAX_THREADS;
    I4ThreadPool *p = (I4ThreadPool *)calloc(1, sizeof(*p));
    if (!p) return NULL;

    TriPiExecutorConfig cfg;
    tripi_executor_config_default(&cfg);
    cfg.n_threads  = n_threads;
    cfg.pin_caller = false;

    p->exec = tripi_executor_create(&cfg);
    if (!p->exec) {
        free(p);
        return NULL;
    }
    p->n_threads = tripi_executor_get_spawned_threads(p->exec);
    if (p->n_threads <= 1) {
        i4_pool_destroy(p);
        return NULL;
    }
    return p;
}

static void i4_pool_run(I4ThreadPool *p, int req_workers, I4PoolFn fn, void *ctx) {
    if (!fn) return;
    if (!p || !p->exec || p->n_threads <= 1 || req_workers <= 1) {
        fn(0, 1, ctx);
        return;
    }
    int nw = req_workers;
    if (nw > p->n_threads) nw = p->n_threads;
    if (nw <= 1) {
        fn(0, 1, ctx);
        return;
    }
    if (tripi_executor_get_active_threads(p->exec) != nw) {
        tripi_executor_set_active_threads(p->exec, nw);
    }
    tripi_executor_dispatch(p->exec, fn, ctx);
}

/* SplitMix64 + Box-Muller deterministic Gaussian PRNG. */
typedef struct {
    uint64_t state;
    bool     has_spare;
    double   spare;
} I4Rng;

static void i4_rng_seed(I4Rng *rng, uint64_t seed) {
    rng->state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    rng->has_spare = false;
    rng->spare = 0.0;
}

static uint64_t i4_rng_u64(I4Rng *rng) {
    uint64_t z = (rng->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double i4_rng_uniform(I4Rng *rng) {
    return ((double)(i4_rng_u64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static float i4_rng_normal(I4Rng *rng) {
    if (rng->has_spare) {
        rng->has_spare = false;
        return (float)rng->spare;
    }
    double u1 = i4_rng_uniform(rng);
    double u2 = i4_rng_uniform(rng);
    if (u1 < 1e-15) u1 = 1e-15;
    double r = sqrt(-2.0 * log(u1));
    double theta = 6.28318530717958647692 * u2;
    rng->spare = r * sin(theta);
    rng->has_spare = true;
    return (float)(r * cos(theta));
}

/* =========================================================================
 * 3. Config Defaults
 * ========================================================================= */

void tripi_i4_config_default(TriPiIdeogram4Config *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->emb_dim               = TRIPI_I4_DEFAULT_EMB_DIM;
    cfg->num_layers            = TRIPI_I4_DEFAULT_NUM_LAYERS;
    cfg->num_heads             = TRIPI_I4_DEFAULT_NUM_HEADS;
    cfg->intermediate_size     = TRIPI_I4_DEFAULT_INTERMEDIATE;
    cfg->adaln_dim             = TRIPI_I4_DEFAULT_ADALN_DIM;
    cfg->ae_channels           = TRIPI_I4_DEFAULT_AE_CHANNELS;
    cfg->patch_size            = TRIPI_I4_DEFAULT_PATCH_SIZE;
    cfg->in_channels           = TRIPI_I4_DEFAULT_IN_CHANNELS;
    cfg->ae_scale_factor       = TRIPI_I4_DEFAULT_AE_SCALE;
    cfg->qwen_hidden_size      = TRIPI_I4_DEFAULT_QWEN_DIM;
    cfg->num_activation_layers = TRIPI_I4_NUM_ACTIVATION_LAYERS;
    cfg->llm_features_dim      = TRIPI_I4_DEFAULT_LLM_DIM;
    cfg->rope_theta            = TRIPI_I4_DEFAULT_ROPE_THETA;
    cfg->mrope_section[0]      = 24;
    cfg->mrope_section[1]      = 20;
    cfg->mrope_section[2]      = 20;
    cfg->norm_eps              = 1e-5f;
    cfg->max_text_tokens       = TRIPI_I4_DEFAULT_MAX_TEXT_TOKENS;
    cfg->vae_ch                = 128;
    cfg->vae_ch_mult[0]        = 1;
    cfg->vae_ch_mult[1]        = 2;
    cfg->vae_ch_mult[2]        = 4;
    cfg->vae_ch_mult[3]        = 4;
    cfg->vae_num_res_blocks    = 2;
    cfg->vae_num_groups        = 32;
}

static const float PRESET_GW_DEFAULT_20[20] = {
    3.0f, 3.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f
};
static const float PRESET_GW_QUALITY_48[48] = {
    3.0f, 3.0f, 3.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f
};
static const float PRESET_GW_TURBO_12[12] = {
    3.0f,
    7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f, 7.0f
};

void tripi_i4_gen_config_preset(TriPiIdeogram4GenConfig *gcfg, TriPiI4Preset preset) {
    if (!gcfg) return;
    memset(gcfg, 0, sizeof(*gcfg));
    gcfg->width           = 1024;
    gcfg->height          = 1024;
    gcfg->guidance_scale  = 7.0f;
    gcfg->logsnr_min      = -15.0;
    gcfg->logsnr_max      = 18.0;
    gcfg->seed            = 42;
    gcfg->teacache_thresh = 0.0f;
    gcfg->n_threads       = 0;

    switch (preset) {
        case TRIPI_I4_PRESET_QUALITY_48:
            gcfg->num_steps         = 48;
            gcfg->guidance_schedule = PRESET_GW_QUALITY_48;
            gcfg->mu                = 0.0;
            gcfg->std               = 1.5;
            break;
        case TRIPI_I4_PRESET_TURBO_12:
            gcfg->num_steps         = 12;
            gcfg->guidance_schedule = PRESET_GW_TURBO_12;
            gcfg->mu                = 0.5;
            gcfg->std               = 1.75;
            break;
        case TRIPI_I4_PRESET_DEFAULT_20:
        default:
            gcfg->num_steps         = 20;
            gcfg->guidance_schedule = PRESET_GW_DEFAULT_20;
            gcfg->mu                = 0.0;
            gcfg->std               = 1.75;
            break;
    }
}

/* =========================================================================
 * 4. Scalar & Vector Dequantization (FP8 E4M3FN, NF4, BF16, F16)
 * ========================================================================= */

static float g_fp8_e4m3fn_lut[256];
static pthread_once_t g_fp8_lut_once = PTHREAD_ONCE_INIT;

static void i4_init_fp8_lut(void) {
    for (int i = 0; i < 256; i++) {
        uint8_t b = (uint8_t)i;
        int sign = (b >> 7) & 1;
        int exp  = (b >> 3) & 0xF;
        int mant = b & 0x7;
        float val;
        if (exp == 15 && mant == 7) {
            val = NAN;
        } else if (exp == 0) {
            val = ldexpf((float)mant, -9); /* 2^-6 * (mant / 8) */
        } else {
            val = ldexpf(1.0f + (float)mant * 0.125f, exp - 7);
        }
        g_fp8_e4m3fn_lut[i] = sign ? -val : val;
    }
}

float tripi_i4_fp8_e4m3fn_to_f32(uint8_t bits) {
    pthread_once(&g_fp8_lut_once, i4_init_fp8_lut);
    return g_fp8_e4m3fn_lut[bits];
}

uint8_t tripi_i4_f32_to_fp8_e4m3fn(float x) {
    if (isnan(x)) return 0x7Fu;
    uint8_t sign = (x < 0.0f || signbit(x)) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax == 0.0f) return sign;

    pthread_once(&g_fp8_lut_once, i4_init_fp8_lut);
    /* Exact nearest-even lookup over the 127 non-negative finite E4M3FN values. */
    uint8_t best = 0;
    float best_err = ax;
    for (int i = 1; i < 127; i++) {
        float v = g_fp8_e4m3fn_lut[i];
        float err = fabsf(ax - v);
        if (err < best_err || (err == best_err && (i & 1) == 0)) {
            best_err = err;
            best = (uint8_t)i;
        }
    }
    return (uint8_t)(sign | best);
}

void tripi_i4_dequant_fp8_e4m3fn(
    const uint8_t *src,
    const float *row_scales,
    int rows,
    int cols,
    float *dst
) {
    pthread_once(&g_fp8_lut_once, i4_init_fp8_lut);
    for (int r = 0; r < rows; r++) {
        float s = row_scales ? row_scales[r] : 1.0f;
        const uint8_t *sr = src + (size_t)r * (size_t)cols;
        float *dr = dst + (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++) {
            dr[c] = g_fp8_e4m3fn_lut[sr[c]] * s;
        }
    }
}

void tripi_i4_dequant_nf4(
    const uint8_t *packed,
    const float *absmax,
    int n_elems,
    int blocksize,
    float *dst
) {
    if (blocksize <= 0) blocksize = 64;
    int n_bytes = (n_elems + 1) / 2;
    for (int bi = 0; bi < n_bytes; bi++) {
        uint8_t byte = packed[bi];
        int i0 = bi * 2;
        int i1 = i0 + 1;
        /* bitsandbytes packs high nibble = even index, low nibble = odd index. */
        uint8_t q0 = (byte >> 4) & 0x0Fu;
        uint8_t q1 = byte & 0x0Fu;
        float s0 = absmax ? absmax[i0 / blocksize] : 1.0f;
        dst[i0] = TRIPI_I4_NF4_LUT[q0] * s0;
        if (i1 < n_elems) {
            float s1 = absmax ? absmax[i1 / blocksize] : 1.0f;
            dst[i1] = TRIPI_I4_NF4_LUT[q1] * s1;
        }
    }
}

float tripi_i4_bf16_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t tripi_i4_f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

float tripi_i4_f16_to_f32(uint16_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            /* Subnormal F16 -> normal F32 */
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

uint16_t tripi_i4_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 255u) {
        if (mant != 0) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    int new_exp = (int)exp - 127 + 15;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        mant |= 0x800000u;
        int shift = 14 - new_exp;
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rounded = (mant + half_bit + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | (uint16_t)rounded);
    }
    uint32_t rounded = mant + 0x1000u + ((mant >> 13) & 1u);
    if (rounded & 0x800000u) {
        rounded = 0;
        new_exp++;
        if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint16_t)new_exp << 10) | (uint16_t)(rounded >> 13));
}

/* =========================================================================
 * 5. Text Conditioning, 3D MRoPE, Patchify/Unpatchify, Scheduler, TeaCache
 * ========================================================================= */

void tripi_i4_concat_qwen3_layers(
    const float *const *layer_states,
    int num_layers,
    int seq_len,
    int qwen_hidden,
    const int32_t *indicator,
    float *out_features
) {
    /* Matches pipeline_ideogram4.py:
     *   stacked = torch.stack(selected, dim=0)     # (K, B, L, H)
     *   stacked = torch.permute(stacked, (1,2,3,0))# (B, L, H, K)
     *   stacked = stacked.reshape(B, L, H * K) */
    int out_dim = qwen_hidden * num_layers;
    for (int l = 0; l < seq_len; l++) {
        float *dst = out_features + (size_t)l * (size_t)out_dim;
        if (indicator && indicator[l] != TRIPI_I4_INDICATOR_LLM) {
            memset(dst, 0, (size_t)out_dim * sizeof(float));
            continue;
        }
        for (int h = 0; h < qwen_hidden; h++) {
            float *dh = dst + (size_t)h * (size_t)num_layers;
            for (int k = 0; k < num_layers; k++) {
                dh[k] = layer_states[k][(size_t)l * (size_t)qwen_hidden + (size_t)h];
            }
        }
    }
}

void tripi_i4_mrope_compute(
    const int32_t *position_ids,
    int seq_len,
    int head_dim,
    double rope_theta,
    const int mrope_section[3],
    float *out_cos,
    float *out_sin
) {
    int half = head_dim / 2;
    double *inv_freq = (double *)malloc((size_t)half * sizeof(double));
    if (!inv_freq) return;
    for (int i = 0; i < half; i++) {
        inv_freq[i] = 1.0 / pow(rope_theta, (2.0 * (double)i) / (double)head_dim);
    }

    int len_h = mrope_section[1] * 3;
    int len_w = mrope_section[2] * 3;
    if (len_h > half) len_h = half;
    if (len_w > half) len_w = half;

    for (int l = 0; l < seq_len; l++) {
        double pt = (double)position_ids[l * 3 + 0];
        double ph = (double)position_ids[l * 3 + 1];
        double pw = (double)position_ids[l * 3 + 2];
        float *c_row = out_cos + (size_t)l * (size_t)head_dim;
        float *s_row = out_sin + (size_t)l * (size_t)head_dim;

        for (int i = 0; i < half; i++) {
            double p = pt;
            if ((i % 3) == 1 && i < len_h) {
                p = ph;
            } else if ((i % 3) == 2 && i < len_w) {
                p = pw;
            }
            double angle = p * inv_freq[i];
            float cv = (float)cos(angle);
            float sv = (float)sin(angle);
            c_row[i]        = cv;
            c_row[i + half] = cv;
            s_row[i]        = sv;
            s_row[i + half] = sv;
        }
    }
    free(inv_freq);
}

void tripi_i4_apply_rope_inplace(
    float *qk,
    int num_heads,
    int seq_len,
    int head_dim,
    const float *cos_tbl,
    const float *sin_tbl
) {
    if (!qk || !cos_tbl || !sin_tbl || num_heads <= 0 || seq_len <= 0 || head_dim < 2) return;
    for (int h = 0; h < num_heads; h++) {
        for (int l = 0; l < seq_len; l++) {
            float *v = qk + ((size_t)h * (size_t)seq_len + (size_t)l) * (size_t)head_dim;
            const float *c = cos_tbl + (size_t)l * (size_t)head_dim;
            const float *s = sin_tbl + (size_t)l * (size_t)head_dim;
            tripi_rope_neox_head_f32(v, c, s, (size_t)head_dim);
        }
    }
}

void tripi_i4_build_sequence_meta(
    int num_text_tokens,
    int grid_h,
    int grid_w,
    int32_t *out_position_ids,
    int32_t *out_segment_ids,
    int32_t *out_indicator
) {
    for (int i = 0; i < num_text_tokens; i++) {
        out_position_ids[i * 3 + 0] = i;
        out_position_ids[i * 3 + 1] = i;
        out_position_ids[i * 3 + 2] = i;
        out_segment_ids[i]          = 1;
        out_indicator[i]            = TRIPI_I4_INDICATOR_LLM;
    }
    int idx = num_text_tokens;
    for (int r = 0; r < grid_h; r++) {
        for (int c = 0; c < grid_w; c++) {
            out_position_ids[idx * 3 + 0] = TRIPI_I4_IMAGE_POSITION_OFFSET;
            out_position_ids[idx * 3 + 1] = r + TRIPI_I4_IMAGE_POSITION_OFFSET;
            out_position_ids[idx * 3 + 2] = c + TRIPI_I4_IMAGE_POSITION_OFFSET;
            out_segment_ids[idx]          = 1;
            out_indicator[idx]            = TRIPI_I4_INDICATOR_IMAGE;
            idx++;
        }
    }
}

void tripi_i4_latent_patchify(
    const float *latent_chw,
    int ae_ch,
    int grid_h,
    int grid_w,
    int patch_size,
    float *out_tokens
) {
    int lat_h = grid_h * patch_size;
    int lat_w = grid_w * patch_size;
    int tok_dim = ae_ch * patch_size * patch_size;
    for (int gh = 0; gh < grid_h; gh++) {
        for (int gw = 0; gw < grid_w; gw++) {
            float *tok = out_tokens + (size_t)(gh * grid_w + gw) * (size_t)tok_dim;
            for (int ph = 0; ph < patch_size; ph++) {
                for (int pw = 0; pw < patch_size; pw++) {
                    int y = gh * patch_size + ph;
                    int x = gw * patch_size + pw;
                    float *dst = tok + (size_t)(ph * patch_size + pw) * (size_t)ae_ch;
                    for (int c = 0; c < ae_ch; c++) {
                        dst[c] = latent_chw[((size_t)c * (size_t)lat_h + (size_t)y) * (size_t)lat_w + (size_t)x];
                    }
                }
            }
        }
    }
}

void tripi_i4_latent_unpatchify(
    const float *tokens,
    int ae_ch,
    int grid_h,
    int grid_w,
    int patch_size,
    bool apply_latent_norm,
    float *out_latent_chw
) {
    int lat_h = grid_h * patch_size;
    int lat_w = grid_w * patch_size;
    int tok_dim = ae_ch * patch_size * patch_size;
    bool use_norm = apply_latent_norm && (tok_dim == 128);
    for (int gh = 0; gh < grid_h; gh++) {
        for (int gw = 0; gw < grid_w; gw++) {
            const float *tok = tokens + (size_t)(gh * grid_w + gw) * (size_t)tok_dim;
            for (int ph = 0; ph < patch_size; ph++) {
                for (int pw = 0; pw < patch_size; pw++) {
                    int y = gh * patch_size + ph;
                    int x = gw * patch_size + pw;
                    int base = (ph * patch_size + pw) * ae_ch;
                    for (int c = 0; c < ae_ch; c++) {
                        float v = tok[base + c];
                        if (use_norm) {
                            v = v * TRIPI_I4_LATENT_SCALE[base + c] + TRIPI_I4_LATENT_SHIFT[base + c];
                        }
                        out_latent_chw[((size_t)c * (size_t)lat_h + (size_t)y) * (size_t)lat_w + (size_t)x] = v;
                    }
                }
            }
        }
    }
}

/* Acklam's rational approximation to the inverse normal CDF (ndtri), |err| < 1.15e-9. */
static double i4_ndtri(double p) {
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    const double p_low  = 0.02425;
    const double p_high = 1.0 - p_low;

    if (p <= 0.0) return -INFINITY;
    if (p >= 1.0) return  INFINITY;

    if (p < p_low) {
        double q = sqrt(-2.0 * log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p <= p_high) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    }
    double q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
}

TriPiI4Schedule tripi_i4_schedule_for_resolution(
    int height,
    int width,
    double known_mean,
    double std,
    double logsnr_min,
    double logsnr_max
) {
    TriPiI4Schedule s;
    double num_pixels = (double)height * (double)width;
    double known_pixels = 512.0 * 512.0;
    s.mean       = known_mean + 0.5 * log(num_pixels / known_pixels);
    s.std        = std;
    s.logsnr_min = logsnr_min;
    s.logsnr_max = logsnr_max;
    return s;
}

float tripi_i4_schedule_eval(const TriPiI4Schedule *sched, double u) {
    double t_min = 1.0 / (1.0 + exp(0.5 * sched->logsnr_max));
    double t_max = 1.0 / (1.0 + exp(0.5 * sched->logsnr_min));
    if (u <= 0.0) return (float)t_max;
    if (u >= 1.0) return (float)t_min;
    double z = i4_ndtri(u);
    double y = sched->mean + sched->std * z;
    /* 1 - sigmoid(y) = sigmoid(-y) = 1 / (1 + exp(y)) */
    double t_val;
    if (y >= 0.0) {
        double ey = exp(-y);
        t_val = ey / (1.0 + ey);
    } else {
        double ey = exp(y);
        t_val = 1.0 / (1.0 + ey);
    }
    if (t_val < t_min) t_val = t_min;
    if (t_val > t_max) t_val = t_max;
    return (float)t_val;
}

void tripi_i4_euler_cfg_step(
    float *z,
    const float *pos_v,
    const float *neg_v,
    int n_elems,
    float guidance_scale,
    float t_val,
    float s_val
) {
    float delta = s_val - t_val;
    float w_pos = guidance_scale;
    float w_neg = 1.0f - guidance_scale;
    for (int i = 0; i < n_elems; i++) {
        float v = w_pos * pos_v[i] + w_neg * neg_v[i];
        z[i] += v * delta;
    }
}

int tripi_i4_teacache_init(TriPiI4TeaCache *tc, float threshold, int sig_dim, int v_elems) {
    memset(tc, 0, sizeof(*tc));
    tc->threshold = threshold;
    tc->dim = sig_dim;
    tc->cached_v_elems = v_elems;
    if (threshold > 0.0f && sig_dim > 0 && v_elems > 0) {
        tc->prev_sig = (float *)i4_alloc64((size_t)sig_dim * sizeof(float));
        tc->cached_v = (float *)i4_alloc64((size_t)v_elems * sizeof(float));
        if (!tc->prev_sig || !tc->cached_v) {
            tripi_i4_teacache_free(tc);
            return -1;
        }
    }
    return 0;
}

void tripi_i4_teacache_free(TriPiI4TeaCache *tc) {
    if (!tc) return;
    free(tc->prev_sig);
    free(tc->cached_v);
    memset(tc, 0, sizeof(*tc));
}

void tripi_i4_teacache_reset(TriPiI4TeaCache *tc) {
    if (!tc) return;
    tc->accum_rel_l1 = 0.0f;
    tc->has_prev = false;
}

bool tripi_i4_teacache_should_skip(
    TriPiI4TeaCache *tc,
    const float *cur_sig,
    int step_idx,
    int num_steps
) {
    if (!tc || tc->threshold <= 0.0f || !tc->prev_sig || !tc->cached_v) return false;
    /* Always execute first (num_steps - 1) and last (0) denoising steps. */
    if (!tc->has_prev || step_idx == num_steps - 1 || step_idx == 0) {
        return false;
    }
    double diff_l1 = 0.0;
    double prev_l1 = 0.0;
    for (int i = 0; i < tc->dim; i++) {
        diff_l1 += fabs((double)cur_sig[i] - (double)tc->prev_sig[i]);
        prev_l1 += fabs((double)tc->prev_sig[i]);
    }
    float rel_l1 = (float)(diff_l1 / (prev_l1 + 1e-8));
    tc->accum_rel_l1 += rel_l1;
    if (tc->accum_rel_l1 < tc->threshold) {
        return true;
    }
    return false;
}

void tripi_i4_teacache_update(TriPiI4TeaCache *tc, const float *cur_sig, const float *v) {
    if (!tc || tc->threshold <= 0.0f || !tc->prev_sig || !tc->cached_v) return;
    memcpy(tc->prev_sig, cur_sig, (size_t)tc->dim * sizeof(float));
    memcpy(tc->cached_v, v, (size_t)tc->cached_v_elems * sizeof(float));
    tc->accum_rel_l1 = 0.0f;
    tc->has_prev = true;
}

/* =========================================================================
 * 6. Linear Layer Storage & Threaded CPU / NEON GEMM
 * ========================================================================= */

typedef struct {
    int                in_features;
    int                out_features;
    TriPiI4WeightDtype dtype;
    void              *weight;          /* Owned or mmap-borrowed buffer in native dtype */
    bool               borrowed_weight; /* true when weight points directly into active archive mmap */
    float             *row_scale;       /* FP8 per-row float32 scale [out_features] */
    float             *absmax;          /* NF4 blockwise absmax */
    float             *quant_map;       /* Optional 16-entry NF4 codebook from checkpoint */
    int                blocksize;       /* NF4 blocksize (default 64) */
    float             *bias;            /* Optional [out_features] */
    size_t             nbytes;          /* Memory footprint */
} I4Linear;

static void i4_linear_free(I4Linear *lin) {
    if (!lin) return;
    if (!lin->borrowed_weight) free(lin->weight);
    free(lin->row_scale);
    free(lin->absmax);
    free(lin->quant_map);
    free(lin->bias);
    memset(lin, 0, sizeof(*lin));
}

static inline float i4_dot_f32(const float *a, const float *b, int k) {
#if TRIPI_I4_HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= k; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < k; i++) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < k; i++) sum += a[i] * b[i];
    return sum;
#endif
}

static void i4_linear_dequant_row(const I4Linear *lin, int r, float *row_buf) {
    int K = lin->in_features;
    size_t row_off = (size_t)r * (size_t)K;
    switch (lin->dtype) {
        case TRIPI_I4_DTYPE_F32:
            memcpy(row_buf, (const float *)lin->weight + row_off, (size_t)K * sizeof(float));
            break;
        case TRIPI_I4_DTYPE_BF16: {
            const uint16_t *w = (const uint16_t *)lin->weight + row_off;
            for (int c = 0; c < K; c++) row_buf[c] = tripi_i4_bf16_to_f32(w[c]);
            break;
        }
        case TRIPI_I4_DTYPE_F16: {
            const uint16_t *w = (const uint16_t *)lin->weight + row_off;
            for (int c = 0; c < K; c++) row_buf[c] = tripi_i4_f16_to_f32(w[c]);
            break;
        }
        case TRIPI_I4_DTYPE_FP8_E4M3: {
            pthread_once(&g_fp8_lut_once, i4_init_fp8_lut);
            const uint8_t *w = (const uint8_t *)lin->weight + row_off;
            float s = lin->row_scale ? lin->row_scale[r] : 1.0f;
            for (int c = 0; c < K; c++) row_buf[c] = g_fp8_e4m3fn_lut[w[c]] * s;
            break;
        }
        case TRIPI_I4_DTYPE_NF4: {
            const uint8_t *packed = (const uint8_t *)lin->weight;
            const float *lut = lin->quant_map ? lin->quant_map : TRIPI_I4_NF4_LUT;
            int bs = lin->blocksize > 0 ? lin->blocksize : 64;
            size_t idx = row_off;
            size_t blk = idx / (size_t)bs;
            int blk_rem = bs - (int)(idx % (size_t)bs);
            int c = 0;
            while (c < K) {
                int chunk = K - c;
                if (chunk > blk_rem) chunk = blk_rem;
                float s = lin->absmax ? lin->absmax[blk] : 1.0f;
                float sl[16];
                for (int q = 0; q < 16; q++) sl[q] = lut[q] * s;
                int end = c + chunk;
                if ((idx & 1u) && c < end) {
                    uint8_t byte = packed[idx >> 1];
                    row_buf[c++] = sl[byte & 0x0Fu];
                    idx++;
                }
                const uint8_t *bp = packed + (idx >> 1);
                for (; c + 2 <= end; c += 2, idx += 2, bp++) {
                    uint8_t byte = *bp;
                    row_buf[c]     = sl[(byte >> 4) & 0x0Fu];
                    row_buf[c + 1] = sl[byte & 0x0Fu];
                }
                if (c < end) {
                    uint8_t byte = packed[idx >> 1];
                    row_buf[c++] = sl[(byte >> 4) & 0x0Fu];
                    idx++;
                }
                blk++;
                blk_rem = bs;
            }
            break;
        }
        case TRIPI_I4_DTYPE_Q8_0: {
            /* GGUF Q8_0: 32 elements per block = 2-byte fp16 scale + 32 int8 */
            const uint8_t *base = (const uint8_t *)lin->weight;
            size_t blocks_per_row = ((size_t)K + 31u) / 32u;
            const uint8_t *rb = base + (size_t)r * blocks_per_row * 34u;
            for (size_t b = 0; b < blocks_per_row; b++) {
                uint16_t d_bits;
                memcpy(&d_bits, rb + b * 34u, 2);
                float d = tripi_i4_f16_to_f32(d_bits);
                const int8_t *qs = (const int8_t *)(rb + b * 34u + 2u);
                int base_c = (int)(b * 32u);
                int lim = base_c + 32 <= K ? 32 : (K - base_c);
                for (int j = 0; j < lim; j++) row_buf[base_c + j] = (float)qs[j] * d;
            }
            break;
        }
        case TRIPI_I4_DTYPE_Q4_0: {
            /* GGUF Q4_0: 32 elements per block = 2-byte fp16 scale + 16 packed bytes */
            const uint8_t *base = (const uint8_t *)lin->weight;
            size_t blocks_per_row = ((size_t)K + 31u) / 32u;
            const uint8_t *rb = base + (size_t)r * blocks_per_row * 18u;
            for (size_t b = 0; b < blocks_per_row; b++) {
                uint16_t d_bits;
                memcpy(&d_bits, rb + b * 18u, 2);
                float d = tripi_i4_f16_to_f32(d_bits);
                const uint8_t *qs = rb + b * 18u + 2u;
                int base_c = (int)(b * 32u);
                for (int j = 0; j < 16; j++) {
                    int lo = (int)(qs[j] & 0x0Fu) - 8;
                    int hi = (int)((qs[j] >> 4) & 0x0Fu) - 8;
                    if (base_c + j < K)      row_buf[base_c + j]      = (float)lo * d;
                    if (base_c + j + 16 < K) row_buf[base_c + j + 16] = (float)hi * d;
                }
            }
            break;
        }
    }
}

#if TRIPI_I4_HAS_BFMMLA
static void i4_linear_dequant_row_bf16(const I4Linear *lin, int r, bfloat16_t *dst, int k_pad) {
    int K = lin->in_features;
    size_t row_off = (size_t)r * (size_t)K;
    switch (lin->dtype) {
        case TRIPI_I4_DTYPE_F32: {
            const float *src = (const float *)lin->weight + row_off;
            int c = 0;
            for (; c + 4 <= K; c += 4) {
                vst1_bf16(dst + c, vcvt_bf16_f32(vld1q_f32(src + c)));
            }
            for (; c < K; c++) {
                float t[4] = { src[c], 0.0f, 0.0f, 0.0f };
                bfloat16_t bt[4];
                vst1_bf16(bt, vcvt_bf16_f32(vld1q_f32(t)));
                dst[c] = bt[0];
            }
            break;
        }
        case TRIPI_I4_DTYPE_BF16:
            memcpy(dst, (const uint16_t *)lin->weight + row_off, (size_t)K * sizeof(bfloat16_t));
            break;
        case TRIPI_I4_DTYPE_F16: {
            const uint16_t *w = (const uint16_t *)lin->weight + row_off;
            int c = 0;
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
            for (; c + 4 <= K; c += 4) {
                float32x4_t fv = vcvt_f32_f16(vld1_f16((const __fp16 *)(w + c)));
                vst1_bf16(dst + c, vcvt_bf16_f32(fv));
            }
#else
            for (; c + 4 <= K; c += 4) {
                float t[4] = {
                    tripi_i4_f16_to_f32(w[c + 0]), tripi_i4_f16_to_f32(w[c + 1]),
                    tripi_i4_f16_to_f32(w[c + 2]), tripi_i4_f16_to_f32(w[c + 3])
                };
                vst1_bf16(dst + c, vcvt_bf16_f32(vld1q_f32(t)));
            }
#endif
            for (; c < K; c++) {
                float t[4] = { tripi_i4_f16_to_f32(w[c]), 0.0f, 0.0f, 0.0f };
                bfloat16_t bt[4];
                vst1_bf16(bt, vcvt_bf16_f32(vld1q_f32(t)));
                dst[c] = bt[0];
            }
            break;
        }
        case TRIPI_I4_DTYPE_FP8_E4M3: {
            pthread_once(&g_fp8_lut_once, i4_init_fp8_lut);
            const uint8_t *w = (const uint8_t *)lin->weight + row_off;
            float s = lin->row_scale ? lin->row_scale[r] : 1.0f;
            float32x4_t vs = vdupq_n_f32(s);
            int c = 0;
            for (; c + 4 <= K; c += 4) {
                float t[4] = {
                    g_fp8_e4m3fn_lut[w[c + 0]], g_fp8_e4m3fn_lut[w[c + 1]],
                    g_fp8_e4m3fn_lut[w[c + 2]], g_fp8_e4m3fn_lut[w[c + 3]]
                };
                vst1_bf16(dst + c, vcvt_bf16_f32(vmulq_f32(vld1q_f32(t), vs)));
            }
            for (; c < K; c++) {
                float t[4] = { g_fp8_e4m3fn_lut[w[c]] * s, 0.0f, 0.0f, 0.0f };
                bfloat16_t bt[4];
                vst1_bf16(bt, vcvt_bf16_f32(vld1q_f32(t)));
                dst[c] = bt[0];
            }
            break;
        }
        case TRIPI_I4_DTYPE_NF4: {
            const uint8_t *packed = (const uint8_t *)lin->weight;
            const float *lut = lin->quant_map ? lin->quant_map : TRIPI_I4_NF4_LUT;
            int bs = lin->blocksize > 0 ? lin->blocksize : 64;
            size_t idx = row_off;
            size_t blk = idx / (size_t)bs;
            int blk_rem = bs - (int)(idx % (size_t)bs);
            float32x4_t l0 = vld1q_f32(lut + 0);
            float32x4_t l1 = vld1q_f32(lut + 4);
            float32x4_t l2 = vld1q_f32(lut + 8);
            float32x4_t l3 = vld1q_f32(lut + 12);
            int c = 0;
            while (c < K) {
                int chunk = K - c;
                if (chunk > blk_rem) chunk = blk_rem;
                float s = lin->absmax ? lin->absmax[blk] : 1.0f;
                bfloat16_t bf_lut[16];
                vst1_bf16(bf_lut +  0, vcvt_bf16_f32(vmulq_n_f32(l0, s)));
                vst1_bf16(bf_lut +  4, vcvt_bf16_f32(vmulq_n_f32(l1, s)));
                vst1_bf16(bf_lut +  8, vcvt_bf16_f32(vmulq_n_f32(l2, s)));
                vst1_bf16(bf_lut + 12, vcvt_bf16_f32(vmulq_n_f32(l3, s)));
                int end = c + chunk;
                if ((idx & 1u) && c < end) {
                    uint8_t byte = packed[idx >> 1];
                    dst[c++] = bf_lut[byte & 0x0Fu];
                    idx++;
                }
                const uint8_t *bp = packed + (idx >> 1);
                for (; c + 2 <= end; c += 2, idx += 2, bp++) {
                    uint8_t byte = *bp;
                    dst[c]     = bf_lut[(byte >> 4) & 0x0Fu];
                    dst[c + 1] = bf_lut[byte & 0x0Fu];
                }
                if (c < end) {
                    uint8_t byte = packed[idx >> 1];
                    dst[c++] = bf_lut[(byte >> 4) & 0x0Fu];
                    idx++;
                }
                blk++;
                blk_rem = bs;
            }
            break;
        }
        case TRIPI_I4_DTYPE_Q8_0: {
            const uint8_t *base = (const uint8_t *)lin->weight;
            size_t blocks_per_row = ((size_t)K + 31u) / 32u;
            const uint8_t *rb = base + (size_t)r * blocks_per_row * 34u;
            for (size_t b = 0; b < blocks_per_row; b++) {
                uint16_t d_bits;
                memcpy(&d_bits, rb + b * 34u, 2);
                float d = tripi_i4_f16_to_f32(d_bits);
                const int8_t *qs = (const int8_t *)(rb + b * 34u + 2u);
                int base_c = (int)(b * 32u);
                int lim = base_c + 32 <= K ? 32 : (K - base_c);
                float32x4_t vd = vdupq_n_f32(d);
                int j = 0;
                for (; j + 4 <= lim; j += 4) {
                    float t[4] = { (float)qs[j + 0], (float)qs[j + 1], (float)qs[j + 2], (float)qs[j + 3] };
                    vst1_bf16(dst + base_c + j, vcvt_bf16_f32(vmulq_f32(vld1q_f32(t), vd)));
                }
                for (; j < lim; j++) {
                    float t[4] = { (float)qs[j] * d, 0.0f, 0.0f, 0.0f };
                    bfloat16_t bt[4];
                    vst1_bf16(bt, vcvt_bf16_f32(vld1q_f32(t)));
                    dst[base_c + j] = bt[0];
                }
            }
            break;
        }
        case TRIPI_I4_DTYPE_Q4_0: {
            const uint8_t *base = (const uint8_t *)lin->weight;
            size_t blocks_per_row = ((size_t)K + 31u) / 32u;
            const uint8_t *rb = base + (size_t)r * blocks_per_row * 18u;
            for (size_t b = 0; b < blocks_per_row; b++) {
                uint16_t d_bits;
                memcpy(&d_bits, rb + b * 18u, 2);
                float d = tripi_i4_f16_to_f32(d_bits);
                const uint8_t *qs = rb + b * 18u + 2u;
                int base_c = (int)(b * 32u);
                float tmp[32];
                for (int j = 0; j < 16; j++) {
                    tmp[j]      = (float)((int)(qs[j] & 0x0Fu) - 8) * d;
                    tmp[j + 16] = (float)((int)((qs[j] >> 4) & 0x0Fu) - 8) * d;
                }
                int lim = base_c + 32 <= K ? 32 : (K - base_c);
                int j = 0;
                for (; j + 4 <= lim; j += 4) {
                    vst1_bf16(dst + base_c + j, vcvt_bf16_f32(vld1q_f32(tmp + j)));
                }
                for (; j < lim; j++) {
                    float t[4] = { tmp[j], 0.0f, 0.0f, 0.0f };
                    bfloat16_t bt[4];
                    vst1_bf16(bt, vcvt_bf16_f32(vld1q_f32(t)));
                    dst[base_c + j] = bt[0];
                }
            }
            break;
        }
    }
    if (k_pad > K) {
        memset(dst + K, 0, (size_t)(k_pad - K) * sizeof(bfloat16_t));
    }
}

static void i4_pack_x_to_bf16_pairs(
    const float *x,
    int M,
    int K,
    int k_pad,
    bfloat16_t *x_pairs_all
) {
    int nk4 = k_pad / 4;
    int n_mtiles = (M + 7) / 8;
    size_t tile_stride = (size_t)4u * (size_t)nk4 * 8u;
    bfloat16x4_t z4 = vcvt_bf16_f32(vdupq_n_f32(0.0f));
    for (int mt = 0; mt < n_mtiles; mt++) {
        int m_base = mt * 8;
        int mc = M - m_base;
        if (mc > 8) mc = 8;
        int mpairs = (mc + 1) / 2;
        bfloat16_t *xp_tile = x_pairs_all + (size_t)mt * tile_stride;
        for (int p = 0; p < mpairs; p++) {
            int m0 = m_base + p * 2;
            int m1 = m0 + 1;
            const float *x0 = x + (size_t)m0 * (size_t)K;
            const float *x1 = (m1 < M) ? (x + (size_t)m1 * (size_t)K) : NULL;
            bfloat16_t *dst = xp_tile + (size_t)p * (size_t)nk4 * 8u;
            int g = 0;
            for (; g * 4 + 4 <= K; g++) {
                int k0 = g * 4;
                bfloat16x4_t b0 = vcvt_bf16_f32(vld1q_f32(x0 + k0));
                bfloat16x4_t b1 = x1 ? vcvt_bf16_f32(vld1q_f32(x1 + k0)) : z4;
                vst1q_bf16(dst + (size_t)g * 8u, vcombine_bf16(b0, b1));
            }
            for (; g < nk4; g++) {
                int k0 = g * 4;
                float t0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float t1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int j = 0; j < 4 && k0 + j < K; j++) {
                    t0[j] = x0[k0 + j];
                    if (x1) t1[j] = x1[k0 + j];
                }
                bfloat16x4_t b0 = vcvt_bf16_f32(vld1q_f32(t0));
                bfloat16x4_t b1 = vcvt_bf16_f32(vld1q_f32(t1));
                vst1q_bf16(dst + (size_t)g * 8u, vcombine_bf16(b0, b1));
            }
        }
    }
}

typedef struct {
    const I4Linear   *lin;
    const bfloat16_t *x_pairs_all;
    float            *y;
    int               M;
    int               k_pad;
    int               errs[64];
} I4LinearBf16Ctx;

static void i4_linear_bf16_worker_fn(int tid, int n_workers, void *arg) {
    I4LinearBf16Ctx *ctx = (I4LinearBf16Ctx *)arg;
    const I4Linear *lin = ctx->lin;
    int N = lin->out_features;
    int M = ctx->M;
    int k_pad = ctx->k_pad;
    int nk4 = k_pad / 4;
    int n_mtiles = (M + 7) / 8;
    size_t tile_stride = (size_t)4u * (size_t)nk4 * 8u;

    int base = N / n_workers;
    int rem_w = N % n_workers;
    int r_start = tid * base + (tid < rem_w ? tid : rem_w);
    int r_end = r_start + base + (tid < rem_w ? 1 : 0);
    if (r_start >= r_end) return;

    bfloat16_t *w_scratch = (bfloat16_t *)i4_alloc64((size_t)4u * (size_t)k_pad * sizeof(bfloat16_t));
    if (!w_scratch) {
        ctx->errs[tid] = -1;
        return;
    }
    bfloat16_t *wb0 = w_scratch + (size_t)0 * (size_t)k_pad;
    bfloat16_t *wb1 = w_scratch + (size_t)1 * (size_t)k_pad;
    bfloat16_t *wb2 = w_scratch + (size_t)2 * (size_t)k_pad;
    bfloat16_t *wb3 = w_scratch + (size_t)3 * (size_t)k_pad;

    int r = r_start;
    for (; r + 4 <= r_end; r += 4) {
        i4_linear_dequant_row_bf16(lin, r + 0, wb0, k_pad);
        i4_linear_dequant_row_bf16(lin, r + 1, wb1, k_pad);
        i4_linear_dequant_row_bf16(lin, r + 2, wb2, k_pad);
        i4_linear_dequant_row_bf16(lin, r + 3, wb3, k_pad);
        float b0 = lin->bias ? lin->bias[r + 0] : 0.0f;
        float b1 = lin->bias ? lin->bias[r + 1] : 0.0f;
        float b2 = lin->bias ? lin->bias[r + 2] : 0.0f;
        float b3 = lin->bias ? lin->bias[r + 3] : 0.0f;
        for (int mt = 0; mt < n_mtiles; mt++) {
            int m_base = mt * 8;
            int mc = M - m_base;
            if (mc > 8) mc = 8;
            int mpairs = (mc + 1) / 2;
            float o0[8], o1[8], o2[8], o3[8];
            tripi_bfmmla_4rows_m8(wb0, wb1, wb2, wb3,
                                  ctx->x_pairs_all + (size_t)mt * tile_stride,
                                  nk4, mpairs, o0, o1, o2, o3);
            for (int m = 0; m < mc; m++) {
                float *ym = ctx->y + (size_t)(m_base + m) * (size_t)N + (size_t)r;
                ym[0] = o0[m] + b0;
                ym[1] = o1[m] + b1;
                ym[2] = o2[m] + b2;
                ym[3] = o3[m] + b3;
            }
        }
    }
    if (r < r_end) {
        int rem = r_end - r;
        bfloat16_t *wbs[4] = { wb0, wb1, wb2, wb3 };
        for (int j = 0; j < rem; j++) {
            i4_linear_dequant_row_bf16(lin, r + j, wbs[j], k_pad);
        }
        const bfloat16_t *p1 = (rem > 1) ? wb1 : wb0;
        const bfloat16_t *p2 = (rem > 2) ? wb2 : wb0;
        for (int mt = 0; mt < n_mtiles; mt++) {
            int m_base = mt * 8;
            int mc = M - m_base;
            if (mc > 8) mc = 8;
            int mpairs = (mc + 1) / 2;
            float o0[8], o1[8], o2[8], o3[8];
            tripi_bfmmla_4rows_m8(wb0, p1, p2, wb0,
                                  ctx->x_pairs_all + (size_t)mt * tile_stride,
                                  nk4, mpairs, o0, o1, o2, o3);
            float *outs[3] = { o0, o1, o2 };
            for (int m = 0; m < mc; m++) {
                float *ym = ctx->y + (size_t)(m_base + m) * (size_t)N + (size_t)r;
                for (int j = 0; j < rem; j++) {
                    float bj = lin->bias ? lin->bias[r + j] : 0.0f;
                    ym[j] = outs[j][m] + bj;
                }
            }
        }
    }
    free(w_scratch);
}
#endif /* TRIPI_I4_HAS_BFMMLA */

static inline void i4_dot_4x4_f32(
    const float *w0, const float *w1, const float *w2, const float *w3,
    const float *x0, const float *x1, const float *x2, const float *x3,
    int K,
    float out[4][4]
) {
#if TRIPI_I4_HAS_NEON
    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 4 <= K; k += 4) {
        float32x4_t vx0 = vld1q_f32(x0 + k);
        float32x4_t vx1 = vld1q_f32(x1 + k);
        float32x4_t vx2 = vld1q_f32(x2 + k);
        float32x4_t vx3 = vld1q_f32(x3 + k);
        float32x4_t vw0 = vld1q_f32(w0 + k);
        c00 = vfmaq_f32(c00, vw0, vx0); c01 = vfmaq_f32(c01, vw0, vx1);
        c02 = vfmaq_f32(c02, vw0, vx2); c03 = vfmaq_f32(c03, vw0, vx3);
        float32x4_t vw1 = vld1q_f32(w1 + k);
        c10 = vfmaq_f32(c10, vw1, vx0); c11 = vfmaq_f32(c11, vw1, vx1);
        c12 = vfmaq_f32(c12, vw1, vx2); c13 = vfmaq_f32(c13, vw1, vx3);
        float32x4_t vw2 = vld1q_f32(w2 + k);
        c20 = vfmaq_f32(c20, vw2, vx0); c21 = vfmaq_f32(c21, vw2, vx1);
        c22 = vfmaq_f32(c22, vw2, vx2); c23 = vfmaq_f32(c23, vw2, vx3);
        float32x4_t vw3 = vld1q_f32(w3 + k);
        c30 = vfmaq_f32(c30, vw3, vx0); c31 = vfmaq_f32(c31, vw3, vx1);
        c32 = vfmaq_f32(c32, vw3, vx2); c33 = vfmaq_f32(c33, vw3, vx3);
    }
    out[0][0] = vaddvq_f32(c00); out[0][1] = vaddvq_f32(c01); out[0][2] = vaddvq_f32(c02); out[0][3] = vaddvq_f32(c03);
    out[1][0] = vaddvq_f32(c10); out[1][1] = vaddvq_f32(c11); out[1][2] = vaddvq_f32(c12); out[1][3] = vaddvq_f32(c13);
    out[2][0] = vaddvq_f32(c20); out[2][1] = vaddvq_f32(c21); out[2][2] = vaddvq_f32(c22); out[2][3] = vaddvq_f32(c23);
    out[3][0] = vaddvq_f32(c30); out[3][1] = vaddvq_f32(c31); out[3][2] = vaddvq_f32(c32); out[3][3] = vaddvq_f32(c33);
    for (; k < K; k++) {
        float a0 = w0[k], a1 = w1[k], a2 = w2[k], a3 = w3[k];
        float b0 = x0[k], b1 = x1[k], b2 = x2[k], b3 = x3[k];
        out[0][0] += a0 * b0; out[0][1] += a0 * b1; out[0][2] += a0 * b2; out[0][3] += a0 * b3;
        out[1][0] += a1 * b0; out[1][1] += a1 * b1; out[1][2] += a1 * b2; out[1][3] += a1 * b3;
        out[2][0] += a2 * b0; out[2][1] += a2 * b1; out[2][2] += a2 * b2; out[2][3] += a2 * b3;
        out[3][0] += a3 * b0; out[3][1] += a3 * b1; out[3][2] += a3 * b2; out[3][3] += a3 * b3;
    }
#else
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
    for (int k = 0; k < K; k++) {
        float a0 = w0[k], a1 = w1[k], a2 = w2[k], a3 = w3[k];
        float b0 = x0[k], b1 = x1[k], b2 = x2[k], b3 = x3[k];
        c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
        c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
        c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
        c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
    }
    out[0][0] = c00; out[0][1] = c01; out[0][2] = c02; out[0][3] = c03;
    out[1][0] = c10; out[1][1] = c11; out[1][2] = c12; out[1][3] = c13;
    out[2][0] = c20; out[2][1] = c21; out[2][2] = c22; out[2][3] = c23;
    out[3][0] = c30; out[3][1] = c31; out[3][2] = c32; out[3][3] = c33;
#endif
}

typedef struct {
    const I4Linear *lin;
    const float    *x;
    float          *y;
    int             M;
    bool            use_tiled_4x4;
    int             errs[64];
} I4LinearF32Ctx;

static void i4_linear_f32_worker_fn(int tid, int n_workers, void *arg) {
    I4LinearF32Ctx *ctx = (I4LinearF32Ctx *)arg;
    const I4Linear *lin = ctx->lin;
    int K = lin->in_features;
    int N = lin->out_features;
    int M = ctx->M;

    int base = N / n_workers;
    int rem_w = N % n_workers;
    int r_start = tid * base + (tid < rem_w ? tid : rem_w);
    int r_end = r_start + base + (tid < rem_w ? 1 : 0);
    if (r_start >= r_end) return;

    int n_scratch_rows = (ctx->use_tiled_4x4 && M >= 4) ? 4 : 1;
    float *row_buf = NULL;
    if (lin->dtype != TRIPI_I4_DTYPE_F32) {
        row_buf = (float *)i4_alloc64((size_t)n_scratch_rows * (size_t)K * sizeof(float));
        if (!row_buf) {
            ctx->errs[tid] = -1;
            return;
        }
    }

    int r = r_start;
    if (ctx->use_tiled_4x4 && M >= 4) {
        for (; r + 4 <= r_end; r += 4) {
            const float *w0, *w1, *w2, *w3;
            if (lin->dtype == TRIPI_I4_DTYPE_F32) {
                const float *wf = (const float *)lin->weight;
                w0 = wf + (size_t)(r + 0) * (size_t)K;
                w1 = wf + (size_t)(r + 1) * (size_t)K;
                w2 = wf + (size_t)(r + 2) * (size_t)K;
                w3 = wf + (size_t)(r + 3) * (size_t)K;
            } else {
                float *b0 = row_buf + (size_t)0 * (size_t)K;
                float *b1 = row_buf + (size_t)1 * (size_t)K;
                float *b2 = row_buf + (size_t)2 * (size_t)K;
                float *b3 = row_buf + (size_t)3 * (size_t)K;
                i4_linear_dequant_row(lin, r + 0, b0);
                i4_linear_dequant_row(lin, r + 1, b1);
                i4_linear_dequant_row(lin, r + 2, b2);
                i4_linear_dequant_row(lin, r + 3, b3);
                w0 = b0; w1 = b1; w2 = b2; w3 = b3;
            }
            float b0 = lin->bias ? lin->bias[r + 0] : 0.0f;
            float b1 = lin->bias ? lin->bias[r + 1] : 0.0f;
            float b2 = lin->bias ? lin->bias[r + 2] : 0.0f;
            float b3 = lin->bias ? lin->bias[r + 3] : 0.0f;
            int m = 0;
            for (; m + 4 <= M; m += 4) {
                const float *x0 = ctx->x + (size_t)(m + 0) * (size_t)K;
                const float *x1 = ctx->x + (size_t)(m + 1) * (size_t)K;
                const float *x2 = ctx->x + (size_t)(m + 2) * (size_t)K;
                const float *x3 = ctx->x + (size_t)(m + 3) * (size_t)K;
                float tile[4][4];
                i4_dot_4x4_f32(w0, w1, w2, w3, x0, x1, x2, x3, K, tile);
                for (int j = 0; j < 4; j++) {
                    float *ym = ctx->y + (size_t)(m + j) * (size_t)N + (size_t)r;
                    ym[0] = tile[0][j] + b0;
                    ym[1] = tile[1][j] + b1;
                    ym[2] = tile[2][j] + b2;
                    ym[3] = tile[3][j] + b3;
                }
            }
            for (; m < M; m++) {
                const float *xm = ctx->x + (size_t)m * (size_t)K;
                float *ym = ctx->y + (size_t)m * (size_t)N + (size_t)r;
                ym[0] = i4_dot_f32(xm, w0, K) + b0;
                ym[1] = i4_dot_f32(xm, w1, K) + b1;
                ym[2] = i4_dot_f32(xm, w2, K) + b2;
                ym[3] = i4_dot_f32(xm, w3, K) + b3;
            }
        }
    }
    for (; r < r_end; r++) {
        const float *wrow;
        if (lin->dtype == TRIPI_I4_DTYPE_F32) {
            wrow = (const float *)lin->weight + (size_t)r * (size_t)K;
        } else {
            i4_linear_dequant_row(lin, r, row_buf);
            wrow = row_buf;
        }
        float b = lin->bias ? lin->bias[r] : 0.0f;
        for (int m = 0; m < M; m++) {
            const float *xm = ctx->x + (size_t)m * (size_t)K;
            ctx->y[(size_t)m * (size_t)N + (size_t)r] = i4_dot_f32(xm, wrow, K) + b;
        }
    }
    free(row_buf);
}

static inline bool i4_mul_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static int i4_linear_forward(
    const I4Linear *lin,
    const float *x,
    int M,
    float *y,
    I4ThreadPool *pool
) {
    int N = lin->out_features;
    int K = lin->in_features;
    bool fp32_ref = i4_fp32_ref_enabled();

    int nt = (pool && pool->n_threads > 1) ? pool->n_threads : 1;
    if (nt > N) nt = N;
    /* Avoid pool dispatch overhead for tiny layers */
    if (nt > 1 && (size_t)M * (size_t)N * (size_t)K < 131072u) {
        nt = 1;
    }

#if TRIPI_I4_HAS_BFMMLA
    if (M >= 4 && !fp32_ref) {
        int k_pad = (K + 7) & ~7;
        int nk4 = k_pad / 4;
        int n_mtiles = (M + 7) / 8;
        size_t xp_elems = (size_t)n_mtiles * (size_t)4u * (size_t)nk4 * 8u;
        bfloat16_t *x_pairs_all = (bfloat16_t *)i4_alloc64(xp_elems * sizeof(bfloat16_t));
        if (x_pairs_all) {
            i4_pack_x_to_bf16_pairs(x, M, K, k_pad, x_pairs_all);
            I4LinearBf16Ctx bctx;
            memset(&bctx, 0, sizeof(bctx));
            bctx.lin         = lin;
            bctx.x_pairs_all = x_pairs_all;
            bctx.y           = y;
            bctx.M           = M;
            bctx.k_pad       = k_pad;
            i4_pool_run(nt > 1 ? pool : NULL, nt, i4_linear_bf16_worker_fn, &bctx);
            free(x_pairs_all);
            int rc = 0;
            for (int t = 0; t < nt; t++) {
                if (bctx.errs[t] != 0) rc = -1;
            }
            return rc;
        }
    }
#endif

    I4LinearF32Ctx fctx;
    memset(&fctx, 0, sizeof(fctx));
    fctx.lin           = lin;
    fctx.x             = x;
    fctx.y             = y;
    fctx.M             = M;
    fctx.use_tiled_4x4 = (!fp32_ref && M >= 4);
    i4_pool_run(nt > 1 ? pool : NULL, nt, i4_linear_f32_worker_fn, &fctx);
    int rc = 0;
    for (int t = 0; t < nt; t++) {
        if (fctx.errs[t] != 0) rc = -1;
    }
    return rc;
}

/* =========================================================================
 * 7. Core Math Ops: RMSNorm, LayerNorm, SiLU, Sinusoidal Embedding
 * ========================================================================= */

static void i4_rms_norm(
    const float *x,
    const float *weight,
    int rows,
    int dim,
    float eps,
    float *out
) {
    if (!x || !out || rows <= 0 || dim <= 0) return;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)dim;
        float *yr = out + (size_t)r * (size_t)dim;
        tripi_rmsnorm_f32(yr, xr, weight, (size_t)dim, eps);
    }
}

static void i4_layer_norm_no_affine(
    const float *x,
    int rows,
    int dim,
    float eps,
    float *out
) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)dim;
        float *yr = out + (size_t)r * (size_t)dim;
        double mean = 0.0;
        for (int i = 0; i < dim; i++) mean += (double)xr[i];
        mean /= (double)dim;
        double var = 0.0;
        for (int i = 0; i < dim; i++) {
            double d = (double)xr[i] - mean;
            var += d * d;
        }
        float inv = 1.0f / sqrtf((float)(var / (double)dim) + eps);
        float mf = (float)mean;
        for (int i = 0; i < dim; i++) yr[i] = (xr[i] - mf) * inv;
    }
}

static inline float i4_silu(float x) {
    return x / (1.0f + expf(-x));
}

static void i4_sinusoidal_embedding(float t_scalar, int dim, float scale, float *out) {
    int half = dim / 2;
    double freq_step = (half > 1) ? (log((double)scale) / (double)(half - 1)) : 0.0;
    for (int i = 0; i < half; i++) {
        double freq = exp(-(double)i * freq_step);
        double arg  = (double)t_scalar * freq;
        out[i]        = (float)sin(arg);
        out[i + half] = (float)cos(arg);
    }
    if (dim & 1) out[dim - 1] = 0.0f;
}

/* =========================================================================
 * 8. Self-Contained Safetensors (with F8_E4M3 / NF4) & GGUF v2/v3 Reader
 * ========================================================================= */

typedef enum {
    I4_RAW_UNKNOWN = 0,
    I4_RAW_F32,
    I4_RAW_F16,
    I4_RAW_BF16,
    I4_RAW_F8_E4M3,
    I4_RAW_U8,
    I4_RAW_I8,
    I4_RAW_I32,
    I4_RAW_I64,
    I4_RAW_BOOL,
    I4_RAW_Q8_0,
    I4_RAW_Q4_0,
} I4RawDtype;

typedef struct {
    char          *name;
    I4RawDtype     dtype;
    int            ndims;
    uint64_t       dims[8];
    uint64_t       nbytes;
    const uint8_t *ptr;
} I4RawTensor;

typedef struct {
    uint8_t *base;
    size_t   size;
    bool     is_mmap;
} I4Shard;

typedef struct {
    I4Shard     *shards;
    int          n_shards;
    I4RawTensor *tensors;
    size_t       n_tensors;
    size_t       cap_tensors;
    size_t      *hash_slots;
    size_t       hash_cap;
} I4WeightArchive;

#define I4_MAX_SHARDS         1024
#define I4_MAX_TENSORS        262144ULL
#define I4_MAX_GGUF_KV        262144ULL
#define I4_MAX_GGUF_ARRAY     16777216ULL
#define I4_MAX_GGUF_NAME_LEN  65536ULL
#define I4_MAX_GGUF_STR_LEN   (64ULL * 1024ULL * 1024ULL)
#define I4_MAX_GGUF_DEPTH     8
#define I4_MAX_JSON_DEPTH     64

static inline bool i4_u64_add_ok(uint64_t a, uint64_t b, uint64_t *out) {
    return !__builtin_add_overflow(a, b, out);
}

static inline bool i4_u64_mul_ok(uint64_t a, uint64_t b, uint64_t *out) {
    return !__builtin_mul_overflow(a, b, out);
}

static inline bool i4_sz_add_ok(size_t a, size_t b, size_t *out) {
    return !__builtin_add_overflow(a, b, out);
}

static inline bool i4_sz_mul_ok(size_t a, size_t b, size_t *out) {
    return !__builtin_mul_overflow(a, b, out);
}

static uint64_t i4_fnv1a(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int i4_archive_rehash(I4WeightArchive *ar, size_t new_cap) {
    size_t bytes = 0;
    if (!i4_sz_mul_ok(new_cap, sizeof(size_t), &bytes)) return -1;
    size_t *slots = (size_t *)malloc(bytes);
    if (!slots) return -1;
    for (size_t i = 0; i < new_cap; i++) slots[i] = SIZE_MAX;
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < ar->n_tensors; i++) {
        const char *nm = ar->tensors[i].name;
        size_t pos = (size_t)(i4_fnv1a(nm, strlen(nm)) & mask);
        while (slots[pos] != SIZE_MAX) pos = (pos + 1u) & mask;
        slots[pos] = i;
    }
    free(ar->hash_slots);
    ar->hash_slots = slots;
    ar->hash_cap   = new_cap;
    return 0;
}

static void i4_archive_close(I4WeightArchive *ar) {
    if (!ar) return;
    for (size_t i = 0; i < ar->n_tensors; i++) free(ar->tensors[i].name);
    free(ar->tensors);
    free(ar->hash_slots);
    for (int i = 0; i < ar->n_shards; i++) {
        if (ar->shards[i].is_mmap) {
            munmap(ar->shards[i].base, ar->shards[i].size);
        } else {
            free(ar->shards[i].base);
        }
    }
    free(ar->shards);
    free(ar);
}

static const I4RawTensor *i4_archive_find_len(const I4WeightArchive *ar, const char *name, size_t len) {
    if (!ar || !name || ar->hash_cap == 0u || !ar->hash_slots) return NULL;
    size_t mask = ar->hash_cap - 1u;
    size_t pos = (size_t)(i4_fnv1a(name, len) & mask);
    while (ar->hash_slots[pos] != SIZE_MAX) {
        size_t idx = ar->hash_slots[pos];
        const char *cand = ar->tensors[idx].name;
        if (strlen(cand) == len && memcmp(cand, name, len) == 0) {
            return &ar->tensors[idx];
        }
        pos = (pos + 1u) & mask;
    }
    return NULL;
}

static const I4RawTensor *i4_archive_find(const I4WeightArchive *ar, const char *name) {
    if (!ar || !name) return NULL;
    return i4_archive_find_len(ar, name, strlen(name));
}

static int i4_archive_add_tensor(I4WeightArchive *ar, const I4RawTensor *t) {
    if (!ar || !t || !t->name) return -1;
    if ((uint64_t)ar->n_tensors >= I4_MAX_TENSORS) return -1;
    size_t nlen = strlen(t->name);
    if (i4_archive_find_len(ar, t->name, nlen) != NULL) return -1;
    if (ar->n_tensors == ar->cap_tensors) {
        size_t ncap = ar->cap_tensors ? 0u : 128u;
        if (ar->cap_tensors) {
            if (!i4_sz_mul_ok(ar->cap_tensors, 2u, &ncap)) return -1;
        }
        size_t nbytes = 0;
        if (!i4_sz_mul_ok(ncap, sizeof(I4RawTensor), &nbytes)) return -1;
        I4RawTensor *nt = (I4RawTensor *)realloc(ar->tensors, nbytes);
        if (!nt) return -1;
        ar->tensors = nt;
        ar->cap_tensors = ncap;
    }
    if (ar->hash_cap == 0u || (ar->n_tensors + 1u) * 2u > ar->hash_cap) {
        size_t new_hcap = ar->hash_cap ? 0u : 256u;
        if (ar->hash_cap) {
            if (!i4_sz_mul_ok(ar->hash_cap, 2u, &new_hcap)) return -1;
        }
        if (i4_archive_rehash(ar, new_hcap) != 0) return -1;
    }
    size_t idx = ar->n_tensors++;
    ar->tensors[idx] = *t;
    size_t mask = ar->hash_cap - 1u;
    size_t pos = (size_t)(i4_fnv1a(t->name, nlen) & mask);
    while (ar->hash_slots[pos] != SIZE_MAX) pos = (pos + 1u) & mask;
    ar->hash_slots[pos] = idx;
    return 0;
}

static I4RawDtype i4_parse_st_dtype(const char *s, size_t len) {
    if (len == 3 && memcmp(s, "F32", 3) == 0) return I4_RAW_F32;
    if (len == 3 && memcmp(s, "F16", 3) == 0) return I4_RAW_F16;
    if (len == 4 && memcmp(s, "BF16", 4) == 0) return I4_RAW_BF16;
    if (len == 7 && memcmp(s, "F8_E4M3", 7) == 0) return I4_RAW_F8_E4M3;
    if (len == 2 && memcmp(s, "U8", 2) == 0) return I4_RAW_U8;
    if (len == 2 && memcmp(s, "I8", 2) == 0) return I4_RAW_I8;
    if (len == 3 && memcmp(s, "I32", 3) == 0) return I4_RAW_I32;
    if (len == 3 && memcmp(s, "I64", 3) == 0) return I4_RAW_I64;
    if (len == 4 && memcmp(s, "BOOL", 4) == 0) return I4_RAW_BOOL;
    return I4_RAW_UNKNOWN;
}

static uint64_t i4_st_dtype_elem_bytes(I4RawDtype dt) {
    switch (dt) {
        case I4_RAW_F32:
        case I4_RAW_I32:     return 4ULL;
        case I4_RAW_F16:
        case I4_RAW_BF16:    return 2ULL;
        case I4_RAW_F8_E4M3:
        case I4_RAW_U8:
        case I4_RAW_I8:
        case I4_RAW_BOOL:    return 1ULL;
        case I4_RAW_I64:     return 8ULL;
        default:             return 0ULL;
    }
}

static void i4_json_skip_ws(const char *s, size_t len, size_t *pos) {
    while (*pos < len && (s[*pos] == ' ' || s[*pos] == '\t' || s[*pos] == '\n' || s[*pos] == '\r')) {
        (*pos)++;
    }
}

static int i4_json_parse_str(const char *s, size_t len, size_t *pos, const char **out_ptr, size_t *out_len) {
    i4_json_skip_ws(s, len, pos);
    if (*pos >= len || s[*pos] != '"') return -1;
    (*pos)++;
    size_t start = *pos;
    while (*pos < len && s[*pos] != '"') {
        if (s[*pos] == '\\') {
            if (*pos + 1u >= len) return -1;
            *pos += 2u;
        } else {
            (*pos)++;
        }
    }
    if (*pos >= len) return -1;
    *out_ptr = s + start;
    *out_len = *pos - start;
    (*pos)++;
    return 0;
}

static int i4_json_parse_u64(const char *s, size_t len, size_t *pos, uint64_t *out) {
    i4_json_skip_ws(s, len, pos);
    if (*pos >= len || !isdigit((unsigned char)s[*pos])) return -1;
    uint64_t v = 0;
    while (*pos < len && isdigit((unsigned char)s[*pos])) {
        uint64_t d = (uint64_t)(s[*pos] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return -1;
        v = v * 10ULL + d;
        (*pos)++;
    }
    *out = v;
    return 0;
}

static int i4_json_skip_val(const char *s, size_t len, size_t *pos) {
    i4_json_skip_ws(s, len, pos);
    if (*pos >= len) return -1;
    char c = s[*pos];
    if (c == '"') {
        const char *p; size_t l;
        return i4_json_parse_str(s, len, pos, &p, &l);
    }
    if (c == '{' || c == '[') {
        char expect_stack[I4_MAX_JSON_DEPTH];
        int depth = 1;
        expect_stack[0] = (c == '{') ? '}' : ']';
        (*pos)++;
        while (*pos < len && depth > 0) {
            char ch = s[*pos];
            if (ch == '"') {
                const char *p; size_t l;
                if (i4_json_parse_str(s, len, pos, &p, &l) != 0) return -1;
                continue;
            }
            if (ch == '{' || ch == '[') {
                if (depth >= I4_MAX_JSON_DEPTH) return -1;
                expect_stack[depth++] = (ch == '{') ? '}' : ']';
            } else if (ch == '}' || ch == ']') {
                if (expect_stack[depth - 1] != ch) return -1;
                depth--;
            }
            (*pos)++;
        }
        return depth == 0 ? 0 : -1;
    }
    size_t start = *pos;
    while (*pos < len && s[*pos] != ',' && s[*pos] != '}' && s[*pos] != ']' &&
           !isspace((unsigned char)s[*pos])) {
        (*pos)++;
    }
    return (*pos > start) ? 0 : -1;
}

static int i4_parse_safetensors_shard(
    I4WeightArchive *ar,
    const uint8_t *base,
    size_t size,
    char *err,
    size_t err_cap
) {
    if (size < 8) {
        i4_set_err(err, err_cap, "safetensors file too small");
        return -1;
    }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, base, 8);
    if (hdr_len == 0ULL || hdr_len > 64ULL * 1024ULL * 1024ULL || hdr_len > (uint64_t)(size - 8u)) {
        i4_set_err(err, err_cap, "invalid safetensors header length");
        return -1;
    }
    const char *hdr = (const char *)(base + 8);
    size_t pos = 0;
    size_t hlen = (size_t)hdr_len;
    const uint8_t *data_base = base + 8 + hlen;
    size_t data_size = size - 8 - hlen;

    i4_json_skip_ws(hdr, hlen, &pos);
    if (pos >= hlen || hdr[pos] != '{') {
        i4_set_err(err, err_cap, "safetensors header missing '{'");
        return -1;
    }
    pos++;
    while (pos < hlen) {
        i4_json_skip_ws(hdr, hlen, &pos);
        if (pos < hlen && hdr[pos] == '}') break;
        const char *key_p; size_t key_l;
        if (i4_json_parse_str(hdr, hlen, &pos, &key_p, &key_l) != 0) return -1;
        i4_json_skip_ws(hdr, hlen, &pos);
        if (pos >= hlen || hdr[pos] != ':') return -1;
        pos++;
        if (key_l == 12 && memcmp(key_p, "__metadata__", 12) == 0) {
            if (i4_json_skip_val(hdr, hlen, &pos) != 0) return -1;
        } else {
            if (key_l == 0u || (uint64_t)key_l > I4_MAX_GGUF_NAME_LEN) {
                i4_set_err(err, err_cap, "invalid safetensors tensor name length");
                return -1;
            }
            if (i4_archive_find_len(ar, key_p, key_l) != NULL) {
                i4_set_err(err, err_cap, "duplicate safetensors tensor key");
                return -1;
            }
            i4_json_skip_ws(hdr, hlen, &pos);
            if (pos >= hlen || hdr[pos] != '{') return -1;
            pos++;
            I4RawTensor t;
            memset(&t, 0, sizeof(t));
            uint64_t off0 = 0, off1 = 0;
            bool has_dtype = false, has_shape = false, has_off = false;
            bool closed_obj = false;
            while (pos < hlen) {
                i4_json_skip_ws(hdr, hlen, &pos);
                if (pos < hlen && hdr[pos] == '}') { pos++; closed_obj = true; break; }
                const char *fk; size_t fkl;
                if (i4_json_parse_str(hdr, hlen, &pos, &fk, &fkl) != 0) return -1;
                i4_json_skip_ws(hdr, hlen, &pos);
                if (pos >= hlen || hdr[pos] != ':') return -1;
                pos++;
                if (fkl == 5 && memcmp(fk, "dtype", 5) == 0) {
                    const char *dv; size_t dvl;
                    if (i4_json_parse_str(hdr, hlen, &pos, &dv, &dvl) != 0) return -1;
                    t.dtype = i4_parse_st_dtype(dv, dvl);
                    has_dtype = true;
                } else if (fkl == 5 && memcmp(fk, "shape", 5) == 0) {
                    i4_json_skip_ws(hdr, hlen, &pos);
                    if (pos >= hlen || hdr[pos] != '[') return -1;
                    pos++;
                    t.ndims = 0;
                    bool closed_arr = false;
                    while (pos < hlen) {
                        i4_json_skip_ws(hdr, hlen, &pos);
                        if (pos < hlen && hdr[pos] == ']') { pos++; closed_arr = true; break; }
                        uint64_t dim = 0;
                        if (i4_json_parse_u64(hdr, hlen, &pos, &dim) != 0) return -1;
                        if (t.ndims >= 8) {
                            i4_set_err(err, err_cap, "safetensors tensor ndims > 8");
                            return -1;
                        }
                        t.dims[t.ndims++] = dim;
                        i4_json_skip_ws(hdr, hlen, &pos);
                        if (pos < hlen && hdr[pos] == ',') pos++;
                    }
                    if (!closed_arr) return -1;
                    has_shape = true;
                } else if (fkl == 12 && memcmp(fk, "data_offsets", 12) == 0) {
                    i4_json_skip_ws(hdr, hlen, &pos);
                    if (pos >= hlen || hdr[pos] != '[') return -1;
                    pos++;
                    if (i4_json_parse_u64(hdr, hlen, &pos, &off0) != 0) return -1;
                    i4_json_skip_ws(hdr, hlen, &pos);
                    if (pos >= hlen || hdr[pos] != ',') return -1;
                    pos++;
                    if (i4_json_parse_u64(hdr, hlen, &pos, &off1) != 0) return -1;
                    i4_json_skip_ws(hdr, hlen, &pos);
                    if (pos >= hlen || hdr[pos] != ']') return -1;
                    pos++;
                    has_off = true;
                } else {
                    if (i4_json_skip_val(hdr, hlen, &pos) != 0) return -1;
                }
                i4_json_skip_ws(hdr, hlen, &pos);
                if (pos < hlen && hdr[pos] == ',') pos++;
            }
            if (!closed_obj || !has_dtype || !has_shape || !has_off) {
                i4_set_err(err, err_cap, "safetensors tensor missing required fields");
                return -1;
            }
            uint64_t elem_b = i4_st_dtype_elem_bytes(t.dtype);
            if (elem_b == 0ULL) {
                i4_set_err(err, err_cap, "unsupported safetensors tensor dtype");
                return -1;
            }
            uint64_t nelems = 1ULL;
            for (int d = 0; d < t.ndims; d++) {
                if (!i4_u64_mul_ok(nelems, t.dims[d], &nelems)) {
                    i4_set_err(err, err_cap, "safetensors tensor shape product overflow");
                    return -1;
                }
            }
            uint64_t exp_bytes = 0ULL;
            if (!i4_u64_mul_ok(nelems, elem_b, &exp_bytes)) {
                i4_set_err(err, err_cap, "safetensors tensor byte size overflow");
                return -1;
            }
            if (off1 < off0 || off1 > (uint64_t)data_size || (off1 - off0) != exp_bytes) {
                i4_set_err(err, err_cap, "safetensors tensor offset/size mismatch");
                return -1;
            }
            size_t name_alloc = 0;
            if (!i4_sz_add_ok(key_l, 1u, &name_alloc)) return -1;
            t.name = (char *)malloc(name_alloc);
            if (!t.name) return -1;
            memcpy(t.name, key_p, key_l);
            t.name[key_l] = '\0';
            t.nbytes = exp_bytes;
            t.ptr = data_base + (size_t)off0;
            if (i4_archive_add_tensor(ar, &t) != 0) {
                free(t.name);
                i4_set_err(err, err_cap, "failed adding safetensors tensor (duplicate or cap exceeded)");
                return -1;
            }
        }
        i4_json_skip_ws(hdr, hlen, &pos);
        if (pos < hlen && hdr[pos] == ',') pos++;
    }
    return 0;
}

/* Minimal GGUF v2/v3 parser (supports F32, F16, BF16, Q8_0, Q4_0). */
static int i4_gguf_read(const uint8_t *base, size_t size, size_t *off, void *dst, size_t n) {
    if (n > size || *off > size - n) return -1;
    memcpy(dst, base + *off, n);
    *off += n;
    return 0;
}

static int i4_gguf_skip_val(const uint8_t *base, size_t size, size_t *off, uint32_t vtype, int depth) {
    if (depth > I4_MAX_GGUF_DEPTH) return -1;
    size_t step = 0;
    switch (vtype) {
        case 0: case 1: case 7:   step = 1u; break;
        case 2: case 3:           step = 2u; break;
        case 4: case 5: case 6:   step = 4u; break;
        case 10: case 11: case 12: step = 8u; break;
        case 8: {
            uint64_t slen = 0;
            if (i4_gguf_read(base, size, off, &slen, 8) != 0) return -1;
            if (slen > I4_MAX_GGUF_STR_LEN || slen > (uint64_t)(size - *off)) return -1;
            *off += (size_t)slen;
            return 0;
        }
        case 9: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (i4_gguf_read(base, size, off, &etype, 4) != 0) return -1;
            if (i4_gguf_read(base, size, off, &count, 8) != 0) return -1;
            if (count > I4_MAX_GGUF_ARRAY) return -1;
            uint64_t elem_b = 0;
            switch (etype) {
                case 0: case 1: case 7:    elem_b = 1ULL; break;
                case 2: case 3:            elem_b = 2ULL; break;
                case 4: case 5: case 6:    elem_b = 4ULL; break;
                case 10: case 11: case 12: elem_b = 8ULL; break;
                default: elem_b = 0ULL; break;
            }
            if (elem_b > 0ULL) {
                uint64_t total_b = 0;
                if (!i4_u64_mul_ok(count, elem_b, &total_b) || total_b > (uint64_t)(size - *off)) {
                    return -1;
                }
                *off += (size_t)total_b;
                return 0;
            }
            if (etype != 8u && etype != 9u) return -1;
            uint64_t min_elem = (etype == 8u) ? 8ULL : 12ULL;
            if (count > (uint64_t)(size - *off) / min_elem) return -1;
            for (uint64_t i = 0; i < count; i++) {
                if (i4_gguf_skip_val(base, size, off, etype, depth + 1) != 0) return -1;
            }
            return 0;
        }
        default: return -1;
    }
    if (step > size || *off > size - step) return -1;
    *off += step;
    return 0;
}

static int i4_parse_gguf_shard(
    I4WeightArchive *ar,
    const uint8_t *base,
    size_t size,
    char *err,
    size_t err_cap
) {
    size_t off = 0;
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (i4_gguf_read(base, size, &off, &magic, 4) != 0 || magic != 0x46554747u) {
        i4_set_err(err, err_cap, "invalid GGUF magic");
        return -1;
    }
    if (i4_gguf_read(base, size, &off, &version, 4) != 0 || (version != 2 && version != 3)) {
        i4_set_err(err, err_cap, "unsupported GGUF version %u", version);
        return -1;
    }
    if (i4_gguf_read(base, size, &off, &n_tensors, 8) != 0 ||
        i4_gguf_read(base, size, &off, &n_kv, 8) != 0) {
        return -1;
    }
    if (n_tensors > I4_MAX_TENSORS || n_kv > I4_MAX_GGUF_KV ||
        (uint64_t)ar->n_tensors > I4_MAX_TENSORS - n_tensors) {
        i4_set_err(err, err_cap, "GGUF header tensor/KV count exceeds cap");
        return -1;
    }
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t klen = 0;
        if (i4_gguf_read(base, size, &off, &klen, 8) != 0 ||
            klen > I4_MAX_GGUF_NAME_LEN || klen > (uint64_t)(size - off)) {
            return -1;
        }
        off += (size_t)klen;
        uint32_t vtype = 0;
        if (i4_gguf_read(base, size, &off, &vtype, 4) != 0) return -1;
        if (i4_gguf_skip_val(base, size, &off, vtype, 0) != 0) return -1;
    }
    size_t start_idx = ar->n_tensors;
    uint64_t rel_cnt = n_tensors ? n_tensors : 1ULL;
    size_t rel_bytes = 0;
    if (rel_cnt > (uint64_t)SIZE_MAX || !i4_sz_mul_ok((size_t)rel_cnt, sizeof(uint64_t), &rel_bytes)) {
        return -1;
    }
    uint64_t *rel_offs = (uint64_t *)malloc(rel_bytes);
    if (!rel_offs) return -1;

    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t nlen = 0;
        if (i4_gguf_read(base, size, &off, &nlen, 8) != 0 ||
            nlen == 0ULL || nlen > I4_MAX_GGUF_NAME_LEN || nlen > (uint64_t)(size - off)) {
            free(rel_offs); return -1;
        }
        size_t name_alloc = 0;
        if (!i4_sz_add_ok((size_t)nlen, 1u, &name_alloc)) {
            free(rel_offs); return -1;
        }
        I4RawTensor t;
        memset(&t, 0, sizeof(t));
        t.name = (char *)malloc(name_alloc);
        if (!t.name) { free(rel_offs); return -1; }
        memcpy(t.name, base + off, (size_t)nlen);
        t.name[nlen] = '\0';
        off += (size_t)nlen;

        uint32_t nd = 0, ggml_type = 0;
        if (i4_gguf_read(base, size, &off, &nd, 4) != 0 || nd > 8) {
            free(t.name); free(rel_offs); return -1;
        }
        t.ndims = (int)nd;
        uint64_t nelems = 1ULL;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t dv = 0;
            if (i4_gguf_read(base, size, &off, &dv, 8) != 0) {
                free(t.name); free(rel_offs); return -1;
            }
            /* GGUF stores dims reversed (innermost first); store row-major order. */
            t.dims[nd - 1 - d] = dv;
            if (!i4_u64_mul_ok(nelems, dv, &nelems)) {
                free(t.name); free(rel_offs);
                i4_set_err(err, err_cap, "GGUF tensor shape product overflow");
                return -1;
            }
        }
        if (i4_gguf_read(base, size, &off, &ggml_type, 4) != 0 ||
            i4_gguf_read(base, size, &off, &rel_offs[i], 8) != 0) {
            free(t.name); free(rel_offs); return -1;
        }
        bool sz_ok = true;
        switch (ggml_type) {
            case 0:  t.dtype = I4_RAW_F32;  sz_ok = i4_u64_mul_ok(nelems, 4ULL, &t.nbytes); break;
            case 1:  t.dtype = I4_RAW_F16;  sz_ok = i4_u64_mul_ok(nelems, 2ULL, &t.nbytes); break;
            case 2: {
                t.dtype = I4_RAW_Q4_0;
                uint64_t padded = 0;
                sz_ok = i4_u64_add_ok(nelems, 31ULL, &padded) &&
                        i4_u64_mul_ok(padded / 32ULL, 18ULL, &t.nbytes);
                break;
            }
            case 8: {
                t.dtype = I4_RAW_Q8_0;
                uint64_t padded = 0;
                sz_ok = i4_u64_add_ok(nelems, 31ULL, &padded) &&
                        i4_u64_mul_ok(padded / 32ULL, 34ULL, &t.nbytes);
                break;
            }
            case 30: t.dtype = I4_RAW_BF16; sz_ok = i4_u64_mul_ok(nelems, 2ULL, &t.nbytes); break;
            default: t.dtype = I4_RAW_UNKNOWN; t.nbytes = 0; break;
        }
        if (!sz_ok) {
            free(t.name); free(rel_offs);
            i4_set_err(err, err_cap, "GGUF tensor byte size overflow");
            return -1;
        }
        if (i4_archive_add_tensor(ar, &t) != 0) {
            free(t.name); free(rel_offs);
            i4_set_err(err, err_cap, "failed adding GGUF tensor (duplicate or cap exceeded)");
            return -1;
        }
    }
    /* Align tensor data section to 32 bytes (default GGUF alignment). */
    size_t padded_off = 0;
    if (!i4_sz_add_ok(off, 31u, &padded_off)) {
        free(rel_offs); return -1;
    }
    size_t data_off = padded_off & ~(size_t)31u;
    if (data_off > size) {
        free(rel_offs);
        i4_set_err(err, err_cap, "GGUF data section out of bounds");
        return -1;
    }
    for (uint64_t i = 0; i < n_tensors; i++) {
        I4RawTensor *t = &ar->tensors[start_idx + (size_t)i];
        uint64_t t_off = 0, t_end = 0;
        if (!i4_u64_add_ok((uint64_t)data_off, rel_offs[i], &t_off) ||
            !i4_u64_add_ok(t_off, t->nbytes, &t_end) ||
            t_end > (uint64_t)size) {
            free(rel_offs);
            i4_set_err(err, err_cap, "GGUF tensor %s out of bounds", t->name);
            return -1;
        }
        t->ptr = base + (size_t)t_off;
    }
    free(rel_offs);
    return 0;
}

static int i4_archive_add_file(I4WeightArchive *ar, const char *path, char *err, size_t err_cap) {
    if (!ar || ar->n_shards >= I4_MAX_SHARDS) {
        i4_set_err(err, err_cap, "too many archive shards");
        return -1;
    }
    int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        i4_set_err(err, err_cap, "cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (uint64_t)st.st_size > (uint64_t)SIZE_MAX) {
        close(fd);
        i4_set_err(err, err_cap, "invalid or non-regular file %s", path);
        return -1;
    }
    size_t fsz = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        i4_set_err(err, err_cap, "mmap failed for %s", path);
        return -1;
    }
    size_t shard_bytes = 0;
    if (!i4_sz_mul_ok((size_t)(ar->n_shards + 1), sizeof(I4Shard), &shard_bytes)) {
        munmap(mapped, fsz);
        return -1;
    }
    I4Shard *ns = (I4Shard *)realloc(ar->shards, shard_bytes);
    if (!ns) {
        munmap(mapped, fsz);
        return -1;
    }
    ar->shards = ns;
    ar->shards[ar->n_shards].base    = (uint8_t *)mapped;
    ar->shards[ar->n_shards].size    = fsz;
    ar->shards[ar->n_shards].is_mmap = true;
    ar->n_shards++;

    if (fsz >= 4 && memcmp(mapped, "GGUF", 4) == 0) {
        return i4_parse_gguf_shard(ar, (const uint8_t *)mapped, fsz, err, err_cap);
    }
    return i4_parse_safetensors_shard(ar, (const uint8_t *)mapped, fsz, err, err_cap);
}

static I4WeightArchive *i4_archive_open(const char *path, char *err, size_t err_cap) {
    struct stat st;
    if (stat(path, &st) != 0) {
        i4_set_err(err, err_cap, "path not found: %s", path);
        return NULL;
    }
    I4WeightArchive *ar = (I4WeightArchive *)calloc(1, sizeof(*ar));
    if (!ar) return NULL;

    if (S_ISREG(st.st_mode)) {
        if (i4_archive_add_file(ar, path, err, err_cap) != 0) {
            i4_archive_close(ar);
            return NULL;
        }
        return ar;
    }
    if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        if (!dir) {
            i4_set_err(err, err_cap, "cannot open directory %s", path);
            i4_archive_close(ar);
            return NULL;
        }
        int loaded = 0;
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            size_t nlen = strlen(ent->d_name);
            bool is_st   = (nlen > 12 && strcmp(ent->d_name + nlen - 12, ".safetensors") == 0);
            bool is_gguf = (nlen > 5  && strcmp(ent->d_name + nlen - 5, ".gguf") == 0);
            if (!is_st && !is_gguf) continue;
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", path, ent->d_name);
            if (i4_archive_add_file(ar, full, err, err_cap) != 0) {
                closedir(dir);
                i4_archive_close(ar);
                return NULL;
            }
            loaded++;
        }
        closedir(dir);
        if (loaded == 0) {
            i4_set_err(err, err_cap, "no .safetensors or .gguf files found in %s", path);
            i4_archive_close(ar);
            return NULL;
        }
        return ar;
    }
    i4_set_err(err, err_cap, "unsupported path type: %s", path);
    i4_archive_close(ar);
    return NULL;
}

static float *i4_raw_to_f32(const I4RawTensor *t, size_t expected_elems) {
    if (!t || !t->ptr) return NULL;
    size_t ne = 1;
    for (int i = 0; i < t->ndims; i++) {
        if (t->dims[i] <= 0) return NULL;
        if (ne > SIZE_MAX / (size_t)t->dims[i]) return NULL;
        ne *= (size_t)t->dims[i];
    }
    if (expected_elems > 0 && ne != expected_elems) return NULL;
    size_t elem_b = 0;
    switch (t->dtype) {
        case I4_RAW_F32:     elem_b = 4; break;
        case I4_RAW_BF16:
        case I4_RAW_F16:     elem_b = 2; break;
        case I4_RAW_F8_E4M3: elem_b = 1; break;
        default: return NULL;
    }
    if (ne > SIZE_MAX / elem_b || (uint64_t)t->nbytes < (uint64_t)(ne * elem_b)) return NULL;
    float *out = (float *)i4_alloc64(ne * sizeof(float));
    if (!out) return NULL;
    switch (t->dtype) {
        case I4_RAW_F32:
            memcpy(out, t->ptr, ne * sizeof(float));
            break;
        case I4_RAW_BF16: {
            for (size_t i = 0; i < ne; i++) {
                uint16_t raw = 0u;
                memcpy(&raw, t->ptr + i * sizeof(uint16_t), sizeof(uint16_t));
                out[i] = tripi_i4_bf16_to_f32(raw);
            }
            break;
        }
        case I4_RAW_F16: {
            for (size_t i = 0; i < ne; i++) {
                uint16_t raw = 0u;
                memcpy(&raw, t->ptr + i * sizeof(uint16_t), sizeof(uint16_t));
                out[i] = tripi_i4_f16_to_f32(raw);
            }
            break;
        }
        case I4_RAW_F8_E4M3:
            tripi_i4_dequant_fp8_e4m3fn(t->ptr, NULL, 1, (int)ne, out);
            break;
        default:
            free(out);
            return NULL;
    }
    return out;
}

static int i4_load_linear_from_archive_ex(
    const I4WeightArchive *ar,
    const char *prefix,
    int in_f,
    int out_f,
    bool has_bias,
    bool borrow_mmap,
    I4Linear *lin,
    size_t *total_bytes,
    char *err,
    size_t err_cap
) {
    char k_w[256], k_b[256], k_scale[256], k_absmax[256];
    snprintf(k_w, sizeof(k_w), "%s.weight", prefix);
    snprintf(k_b, sizeof(k_b), "%s.bias", prefix);
    snprintf(k_scale, sizeof(k_scale), "%s.weight_scale", prefix);
    snprintf(k_absmax, sizeof(k_absmax), "%s.weight.absmax", prefix);

    const I4RawTensor *tw = i4_archive_find(ar, k_w);
    if (!tw) {
        i4_set_err(err, err_cap, "missing weight tensor: %s", k_w);
        return -1;
    }
    memset(lin, 0, sizeof(*lin));
    lin->in_features  = in_f;
    lin->out_features = out_f;

    const I4RawTensor *ts  = i4_archive_find(ar, k_scale);
    const I4RawTensor *tam = i4_archive_find(ar, k_absmax);

    if (in_f <= 0 || out_f <= 0 || !tw->ptr) {
        i4_set_err(err, err_cap, "invalid linear geometry for %s (%dx%d)", k_w, in_f, out_f);
        return -1;
    }
    const size_t total_elems = (size_t)in_f * (size_t)out_f;

    if (tw->dtype == I4_RAW_F8_E4M3) {
        if ((uint64_t)tw->nbytes < (uint64_t)total_elems) {
            i4_set_err(err, err_cap, "truncated FP8 tensor %s (%llu < %zu bytes)",
                       k_w, (unsigned long long)tw->nbytes, total_elems);
            return -1;
        }
        lin->dtype = TRIPI_I4_DTYPE_FP8_E4M3;
        if (borrow_mmap) {
            lin->weight = (void *)(uintptr_t)tw->ptr;
            lin->borrowed_weight = true;
        } else {
            lin->weight = i4_alloc64(total_elems);
            if (!lin->weight) return -1;
            memcpy(lin->weight, tw->ptr, total_elems);
        }
        lin->nbytes = total_elems;
        if (ts) {
            lin->row_scale = i4_raw_to_f32(ts, (size_t)out_f);
            if (!lin->row_scale) { i4_linear_free(lin); return -1; }
            lin->nbytes += (size_t)out_f * sizeof(float);
        }
    } else if (tw->dtype == I4_RAW_U8 && tam) {
        size_t need_nf4 = (total_elems + 1u) / 2u;
        if ((uint64_t)tw->nbytes != (uint64_t)need_nf4) {
            i4_set_err(err, err_cap, "NF4 tensor %s size mismatch (%llu != %zu bytes)",
                       k_w, (unsigned long long)tw->nbytes, need_nf4);
            return -1;
        }
        /* Reject unsupported double-quantized (nested_absmax) or non-NF4 (fp4) variants */
        {
            char k_chk[256];
            snprintf(k_chk, sizeof(k_chk), "%s.weight.nested_absmax", prefix);
            if (i4_archive_find(ar, k_chk)) {
                i4_set_err(err, err_cap, "unsupported double-quantized NF4 tensor %s (nested_absmax)", k_w);
                return -1;
            }
            snprintf(k_chk, sizeof(k_chk), "%s.weight.quant_state.bitsandbytes__fp4", prefix);
            if (i4_archive_find(ar, k_chk)) {
                i4_set_err(err, err_cap, "unsupported FP4 tensor %s (only NF4 is supported)", k_w);
                return -1;
            }
        }
        size_t n_blocks = 1;
        for (int i = 0; i < tam->ndims; i++) {
            if (tam->dims[i] <= 0 || !i4_mul_sz(n_blocks, (size_t)tam->dims[i], &n_blocks)) {
                i4_set_err(err, err_cap, "invalid NF4 absmax dims for %s", k_w);
                return -1;
            }
        }
        if (n_blocks == 0 || n_blocks > total_elems) {
            i4_set_err(err, err_cap, "invalid NF4 absmax block count for %s", k_w);
            return -1;
        }
        float *loaded_qmap = NULL;
        {
            char k_qmap[256];
            snprintf(k_qmap, sizeof(k_qmap), "%s.weight.quant_map", prefix);
            const I4RawTensor *tqmap = i4_archive_find(ar, k_qmap);
            if (tqmap) {
                loaded_qmap = i4_raw_to_f32(tqmap, 16u);
                if (!loaded_qmap) {
                    i4_set_err(err, err_cap, "invalid NF4 quant_map for %s (expected 16 entries)", k_w);
                    return -1;
                }
                for (int qi = 0; qi < 16; qi++) {
                    if (!isfinite(loaded_qmap[qi])) {
                        free(loaded_qmap);
                        i4_set_err(err, err_cap, "non-finite NF4 quant_map entry %d for %s", qi, k_w);
                        return -1;
                    }
                }
            }
        }
        size_t bs_sz = (total_elems + n_blocks - 1u) / n_blocks;
        size_t covered = 0;
        if (bs_sz != 64u && (bs_sz == 0 || (bs_sz & (bs_sz - 1u)) != 0 || bs_sz > 4096u)) {
            free(loaded_qmap);
            i4_set_err(err, err_cap, "unsupported NF4 blocksize %zu for %s (expected 64 or power-of-two <= 4096)",
                       bs_sz, k_w);
            return -1;
        }
        if (!i4_mul_sz(bs_sz, n_blocks, &covered) || covered < total_elems || covered - total_elems >= bs_sz) {
            free(loaded_qmap);
            i4_set_err(err, err_cap, "invalid NF4 block geometry for %s (elems=%zu, blocks=%zu, bs=%zu)",
                       k_w, total_elems, n_blocks, bs_sz);
            return -1;
        }
        /* If quant_state.bitsandbytes__nf4 metadata tensor exists, verify declared blocksize & quant_type */
        {
            char k_qs[256];
            snprintf(k_qs, sizeof(k_qs), "%s.weight.quant_state.bitsandbytes__nf4", prefix);
            const I4RawTensor *tqs = i4_archive_find(ar, k_qs);
            if (tqs) {
                if (!tqs->ptr || tqs->nbytes == 0 || tqs->nbytes >= 65536u) {
                    free(loaded_qmap);
                    i4_set_err(err, err_cap, "invalid or oversized NF4 quant_state metadata (%llu bytes) for %s",
                               (unsigned long long)tqs->nbytes, k_w);
                    return -1;
                }
                TriPiJson *qj = tripi_json_parse((const char *)tqs->ptr, (size_t)tqs->nbytes);
                if (!qj || qj->type != TRIPI_JSON_OBJECT) {
                    tripi_json_free(qj);
                    free(loaded_qmap);
                    i4_set_err(err, err_cap, "malformed NF4 quant_state JSON for %s", k_w);
                    return -1;
                }
                const char *qt = tripi_json_get_str(qj, "quant_type", NULL);
                if (qt && strcmp(qt, "nf4") != 0) {
                    i4_set_err(err, err_cap, "unsupported quant_type '%s' for %s (expected nf4)", qt, k_w);
                    tripi_json_free(qj);
                    free(loaded_qmap);
                    return -1;
                }
                int64_t qbs = tripi_json_get_i64(qj, "blocksize", 0);
                if (qbs > 0 && (uint64_t)qbs != (uint64_t)bs_sz) {
                    i4_set_err(err, err_cap, "NF4 quant_state blocksize %lld != derived %zu for %s",
                               (long long)qbs, bs_sz, k_w);
                    tripi_json_free(qj);
                    free(loaded_qmap);
                    return -1;
                }
                tripi_json_free(qj);
            }
        }
        lin->dtype = TRIPI_I4_DTYPE_NF4;
        if (borrow_mmap) {
            lin->weight = (void *)(uintptr_t)tw->ptr;
            lin->borrowed_weight = true;
        } else {
            lin->weight = i4_alloc64(need_nf4);
            if (!lin->weight) { free(loaded_qmap); return -1; }
            memcpy(lin->weight, tw->ptr, need_nf4);
        }
        lin->nbytes = need_nf4;
        lin->absmax = i4_raw_to_f32(tam, n_blocks);
        if (!lin->absmax) { free(loaded_qmap); i4_linear_free(lin); return -1; }
        for (size_t bi = 0; bi < n_blocks; bi++) {
            if (!isfinite(lin->absmax[bi])) {
                free(loaded_qmap);
                i4_linear_free(lin);
                i4_set_err(err, err_cap, "non-finite NF4 absmax scale at block %zu for %s", bi, k_w);
                return -1;
            }
        }
        lin->quant_map = loaded_qmap;
        lin->blocksize = (int)bs_sz;
        lin->nbytes += n_blocks * sizeof(float) + (loaded_qmap ? 16u * sizeof(float) : 0u);
    } else if (tw->dtype == I4_RAW_BF16 || tw->dtype == I4_RAW_F16 ||
               tw->dtype == I4_RAW_F32  || tw->dtype == I4_RAW_Q8_0 ||
               tw->dtype == I4_RAW_Q4_0) {
        size_t need_bytes = 0;
        switch (tw->dtype) {
            case I4_RAW_F32:  lin->dtype = TRIPI_I4_DTYPE_F32;  need_bytes = total_elems * 4u; break;
            case I4_RAW_F16:  lin->dtype = TRIPI_I4_DTYPE_F16;  need_bytes = total_elems * 2u; break;
            case I4_RAW_BF16: lin->dtype = TRIPI_I4_DTYPE_BF16; need_bytes = total_elems * 2u; break;
            case I4_RAW_Q8_0:
                if ((in_f % 32) != 0) { i4_set_err(err, err_cap, "Q8_0 in_f=%d not divisible by 32 (%s)", in_f, k_w); return -1; }
                lin->dtype = TRIPI_I4_DTYPE_Q8_0;
                need_bytes = (size_t)out_f * (size_t)(in_f / 32) * 34u;
                break;
            case I4_RAW_Q4_0:
                if ((in_f % 32) != 0) { i4_set_err(err, err_cap, "Q4_0 in_f=%d not divisible by 32 (%s)", in_f, k_w); return -1; }
                lin->dtype = TRIPI_I4_DTYPE_Q4_0;
                need_bytes = (size_t)out_f * (size_t)(in_f / 32) * 18u;
                break;
            default: break;
        }
        if ((uint64_t)tw->nbytes < (uint64_t)need_bytes) {
            i4_set_err(err, err_cap, "truncated weight tensor %s (%llu < %zu bytes)",
                       k_w, (unsigned long long)tw->nbytes, need_bytes);
            return -1;
        }
        bool align_ok = true;
        if (tw->dtype == I4_RAW_F32) align_ok = (((uintptr_t)tw->ptr & 3u) == 0u);
        else if (tw->dtype == I4_RAW_BF16 || tw->dtype == I4_RAW_F16) align_ok = (((uintptr_t)tw->ptr & 1u) == 0u);
        if (borrow_mmap && align_ok) {
            lin->weight = (void *)(uintptr_t)tw->ptr;
            lin->borrowed_weight = true;
        } else {
            lin->weight = i4_alloc64(need_bytes);
            if (!lin->weight) return -1;
            memcpy(lin->weight, tw->ptr, need_bytes);
        }
        lin->nbytes = need_bytes;
    } else {
        i4_set_err(err, err_cap, "unsupported dtype for %s", k_w);
        return -1;
    }

    if (has_bias) {
        const I4RawTensor *tb = i4_archive_find(ar, k_b);
        if (tb) {
            lin->bias = i4_raw_to_f32(tb, (size_t)out_f);
            if (!lin->bias) { i4_linear_free(lin); return -1; }
            lin->nbytes += (size_t)out_f * sizeof(float);
        }
    }
    if (total_bytes) *total_bytes += lin->nbytes;
    return 0;
}

static int i4_load_linear_from_archive(
    const I4WeightArchive *ar,
    const char *prefix,
    int in_f,
    int out_f,
    bool has_bias,
    I4Linear *lin,
    size_t *total_bytes,
    char *err,
    size_t err_cap
) {
    return i4_load_linear_from_archive_ex(ar, prefix, in_f, out_f, has_bias, false,
                                          lin, total_bytes, err, err_cap);
}

static int i4_init_synthetic_linear(
    I4Linear *lin,
    int in_f,
    int out_f,
    bool has_bias,
    float scale,
    I4Rng *rng,
    size_t *total_bytes
) {
    memset(lin, 0, sizeof(*lin));
    lin->in_features  = in_f;
    lin->out_features = out_f;
    lin->dtype        = TRIPI_I4_DTYPE_F32;
    size_t n = (size_t)in_f * (size_t)out_f;
    float *w = (float *)i4_alloc64(n * sizeof(float));
    if (!w) return -1;
    for (size_t i = 0; i < n; i++) w[i] = i4_rng_normal(rng) * scale;
    lin->weight = w;
    lin->nbytes = n * sizeof(float);
    if (has_bias) {
        lin->bias = (float *)i4_alloc64((size_t)out_f * sizeof(float));
        if (!lin->bias) { i4_linear_free(lin); return -1; }
        lin->nbytes += (size_t)out_f * sizeof(float);
    }
    if (total_bytes) *total_bytes += lin->nbytes;
    return 0;
}

/* =========================================================================
 * 9. Ideogram4Transformer (Single-Stream DiT)
 * ========================================================================= */

typedef struct {
    bool     split_qkv;        /* true when diffusers to_q/to_k/to_v are loaded instead of fused qkv */
    I4Linear qkv;              /* [3*emb_dim, emb_dim], no bias (native fused layout) */
    I4Linear to_q;             /* [emb_dim, emb_dim], no bias (diffusers split layout) */
    I4Linear to_k;             /* [emb_dim, emb_dim], no bias (diffusers split layout) */
    I4Linear to_v;             /* [emb_dim, emb_dim], no bias (diffusers split layout) */
    float   *norm_q;           /* [head_dim] */
    float   *norm_k;           /* [head_dim] */
    I4Linear o;                /* [emb_dim, emb_dim], no bias (o or to_out.0) */

    I4Linear w1;               /* [intermediate, emb_dim], no bias */
    I4Linear w2;               /* [emb_dim, intermediate], no bias */
    I4Linear w3;               /* [intermediate, emb_dim], no bias */

    float   *attention_norm1;  /* [emb_dim] */
    float   *attention_norm2;  /* [emb_dim] */
    float   *ffn_norm1;        /* [emb_dim] */
    float   *ffn_norm2;        /* [emb_dim] */

    I4Linear adaln_modulation; /* [4*emb_dim, adaln_dim], bias */
} I4TransformerBlock;

struct TriPiIdeogram4Dit {
    TriPiIdeogram4Config cfg;
    int                  n_threads;
    I4ThreadPool        *pool;
    size_t               weight_bytes;

    I4Linear             input_proj;            /* [emb_dim, in_channels], bias */
    float               *llm_cond_norm;         /* [llm_features_dim] */
    I4Linear             llm_cond_proj;         /* [emb_dim, llm_features_dim], bias */
    I4Linear             t_mlp_in;              /* [emb_dim, emb_dim], bias */
    I4Linear             t_mlp_out;             /* [emb_dim, emb_dim], bias */
    I4Linear             adaln_proj;            /* [adaln_dim, emb_dim], bias */
    float               *embed_image_indicator; /* [2, emb_dim] */

    I4TransformerBlock  *layers;

    I4Linear             final_adaln;           /* [emb_dim, adaln_dim], bias */
    I4Linear             final_linear;          /* [in_channels, emb_dim], bias */
};

void tripi_i4_dit_free(TriPiIdeogram4Dit *dit) {
    if (!dit) return;
    i4_linear_free(&dit->input_proj);
    free(dit->llm_cond_norm);
    i4_linear_free(&dit->llm_cond_proj);
    i4_linear_free(&dit->t_mlp_in);
    i4_linear_free(&dit->t_mlp_out);
    i4_linear_free(&dit->adaln_proj);
    free(dit->embed_image_indicator);
    if (dit->layers) {
        for (int i = 0; i < dit->cfg.num_layers; i++) {
            I4TransformerBlock *b = &dit->layers[i];
            i4_linear_free(&b->qkv);
            i4_linear_free(&b->to_q);
            i4_linear_free(&b->to_k);
            i4_linear_free(&b->to_v);
            free(b->norm_q);
            free(b->norm_k);
            i4_linear_free(&b->o);
            i4_linear_free(&b->w1);
            i4_linear_free(&b->w2);
            i4_linear_free(&b->w3);
            free(b->attention_norm1);
            free(b->attention_norm2);
            free(b->ffn_norm1);
            free(b->ffn_norm2);
            i4_linear_free(&b->adaln_modulation);
        }
        free(dit->layers);
    }
    i4_linear_free(&dit->final_adaln);
    i4_linear_free(&dit->final_linear);
    i4_pool_destroy(dit->pool);
    dit->pool = NULL;
    free(dit);
}

static float *i4_alloc_ones(int n, size_t *total_bytes) {
    float *p = (float *)i4_alloc64((size_t)n * sizeof(float));
    if (!p) return NULL;
    for (int i = 0; i < n; i++) p[i] = 1.0f;
    if (total_bytes) *total_bytes += (size_t)n * sizeof(float);
    return p;
}

TriPiIdeogram4Dit *tripi_i4_dit_create_synthetic(
    const TriPiIdeogram4Config *cfg,
    uint64_t seed,
    int n_threads,
    char *err,
    size_t err_cap
) {
    if (!cfg || cfg->emb_dim <= 0 || cfg->num_heads <= 0 ||
        (cfg->emb_dim % cfg->num_heads) != 0 || cfg->num_layers <= 0) {
        i4_set_err(err, err_cap, "invalid Ideogram4Config");
        return NULL;
    }
    TriPiIdeogram4Dit *dit = (TriPiIdeogram4Dit *)calloc(1, sizeof(*dit));
    if (!dit) return NULL;
    dit->cfg = *cfg;
    dit->n_threads = i4_auto_threads(n_threads);

    I4Rng rng;
    i4_rng_seed(&rng, seed);

    int H = cfg->emb_dim;
    int FF = cfg->intermediate_size;
    int HD = H / cfg->num_heads;
    int AD = cfg->adaln_dim;
    float s_h  = 1.0f / sqrtf((float)H);
    float s_in = 1.0f / sqrtf((float)cfg->in_channels);
    float s_lm = 1.0f / sqrtf((float)(cfg->llm_features_dim > 0 ? cfg->llm_features_dim : 1));
    float s_ad = 1.0f / sqrtf((float)AD);
    float s_ff = 1.0f / sqrtf((float)FF);

    if (i4_init_synthetic_linear(&dit->input_proj, cfg->in_channels, H, true, s_in * 0.5f, &rng, &dit->weight_bytes) != 0 ||
        !(dit->llm_cond_norm = i4_alloc_ones(cfg->llm_features_dim, &dit->weight_bytes)) ||
        i4_init_synthetic_linear(&dit->llm_cond_proj, cfg->llm_features_dim, H, true, s_lm * 0.5f, &rng, &dit->weight_bytes) != 0 ||
        i4_init_synthetic_linear(&dit->t_mlp_in, H, H, true, s_h * 0.5f, &rng, &dit->weight_bytes) != 0 ||
        i4_init_synthetic_linear(&dit->t_mlp_out, H, H, true, s_h * 0.5f, &rng, &dit->weight_bytes) != 0 ||
        i4_init_synthetic_linear(&dit->adaln_proj, H, AD, true, s_h * 0.5f, &rng, &dit->weight_bytes) != 0 ||
        !(dit->embed_image_indicator = (float *)i4_alloc64((size_t)(2 * H) * sizeof(float)))) {
        tripi_i4_dit_free(dit);
        return NULL;
    }
    for (int i = 0; i < 2 * H; i++) dit->embed_image_indicator[i] = i4_rng_normal(&rng) * 0.02f;
    dit->weight_bytes += (size_t)(2 * H) * sizeof(float);

    dit->layers = (I4TransformerBlock *)calloc((size_t)cfg->num_layers, sizeof(I4TransformerBlock));
    if (!dit->layers) { tripi_i4_dit_free(dit); return NULL; }

    for (int i = 0; i < cfg->num_layers; i++) {
        I4TransformerBlock *b = &dit->layers[i];
        if (i4_init_synthetic_linear(&b->qkv, H, 3 * H, false, s_h * 0.5f, &rng, &dit->weight_bytes) != 0 ||
            !(b->norm_q = i4_alloc_ones(HD, &dit->weight_bytes)) ||
            !(b->norm_k = i4_alloc_ones(HD, &dit->weight_bytes)) ||
            i4_init_synthetic_linear(&b->o, H, H, false, s_h * 0.5f, &rng, &dit->weight_bytes) != 0 ||
            i4_init_synthetic_linear(&b->w1, H, FF, false, s_h * 0.5f, &rng, &dit->weight_bytes) != 0 ||
            i4_init_synthetic_linear(&b->w2, FF, H, false, s_ff * 0.5f, &rng, &dit->weight_bytes) != 0 ||
            i4_init_synthetic_linear(&b->w3, H, FF, false, s_h * 0.5f, &rng, &dit->weight_bytes) != 0 ||
            !(b->attention_norm1 = i4_alloc_ones(H, &dit->weight_bytes)) ||
            !(b->attention_norm2 = i4_alloc_ones(H, &dit->weight_bytes)) ||
            !(b->ffn_norm1 = i4_alloc_ones(H, &dit->weight_bytes)) ||
            !(b->ffn_norm2 = i4_alloc_ones(H, &dit->weight_bytes)) ||
            i4_init_synthetic_linear(&b->adaln_modulation, AD, 4 * H, true, s_ad * 0.1f, &rng, &dit->weight_bytes) != 0) {
            tripi_i4_dit_free(dit);
            return NULL;
        }
    }
    if (i4_init_synthetic_linear(&dit->final_adaln, AD, H, true, s_ad * 0.1f, &rng, &dit->weight_bytes) != 0 ||
        i4_init_synthetic_linear(&dit->final_linear, H, cfg->in_channels, true, s_h * 0.25f, &rng, &dit->weight_bytes) != 0) {
        tripi_i4_dit_free(dit);
        return NULL;
    }
    dit->pool = i4_pool_create(dit->n_threads);
    return dit;
}

static float *i4_load_vec_f32(
    const I4WeightArchive *ar,
    const char *name,
    size_t expected,
    size_t *total_bytes,
    char *err,
    size_t err_cap
) {
    const I4RawTensor *t = i4_archive_find(ar, name);
    if (!t) {
        i4_set_err(err, err_cap, "missing tensor: %s", name);
        return NULL;
    }
    float *v = i4_raw_to_f32(t, expected);
    if (!v) {
        i4_set_err(err, err_cap, "failed converting tensor %s", name);
        return NULL;
    }
    if (total_bytes) *total_bytes += expected * sizeof(float);
    return v;
}

TriPiIdeogram4Dit *tripi_i4_dit_load(
    const char *path,
    const TriPiIdeogram4Config *cfg,
    int n_threads,
    char *err,
    size_t err_cap
) {
    TriPiIdeogram4Config local_cfg;
    if (!cfg) {
        tripi_i4_config_default(&local_cfg);
        cfg = &local_cfg;
    }
    I4WeightArchive *ar = i4_archive_open(path, err, err_cap);
    if (!ar) return NULL;

    TriPiIdeogram4Dit *dit = (TriPiIdeogram4Dit *)calloc(1, sizeof(*dit));
    if (!dit) { i4_archive_close(ar); return NULL; }
    dit->cfg = *cfg;
    dit->n_threads = i4_auto_threads(n_threads);

    int H  = cfg->emb_dim;
    int FF = cfg->intermediate_size;
    int HD = H / cfg->num_heads;
    int AD = cfg->adaln_dim;

    if (i4_load_linear_from_archive(ar, "input_proj", cfg->in_channels, H, true, &dit->input_proj, &dit->weight_bytes, err, err_cap) != 0 ||
        !(dit->llm_cond_norm = i4_load_vec_f32(ar, "llm_cond_norm.weight", (size_t)cfg->llm_features_dim, &dit->weight_bytes, err, err_cap)) ||
        i4_load_linear_from_archive(ar, "llm_cond_proj", cfg->llm_features_dim, H, true, &dit->llm_cond_proj, &dit->weight_bytes, err, err_cap) != 0 ||
        i4_load_linear_from_archive(ar, "t_embedding.mlp_in", H, H, true, &dit->t_mlp_in, &dit->weight_bytes, err, err_cap) != 0 ||
        i4_load_linear_from_archive(ar, "t_embedding.mlp_out", H, H, true, &dit->t_mlp_out, &dit->weight_bytes, err, err_cap) != 0 ||
        i4_load_linear_from_archive(ar, "adaln_proj", H, AD, true, &dit->adaln_proj, &dit->weight_bytes, err, err_cap) != 0 ||
        !(dit->embed_image_indicator = i4_load_vec_f32(ar, "embed_image_indicator.weight", (size_t)(2 * H), &dit->weight_bytes, err, err_cap))) {
        i4_archive_close(ar);
        tripi_i4_dit_free(dit);
        return NULL;
    }

    dit->layers = (I4TransformerBlock *)calloc((size_t)cfg->num_layers, sizeof(I4TransformerBlock));
    if (!dit->layers) { i4_archive_close(ar); tripi_i4_dit_free(dit); return NULL; }

    char k[256], k_check[256];
    for (int i = 0; i < cfg->num_layers; i++) {
        I4TransformerBlock *b = &dit->layers[i];
        snprintf(k_check, sizeof(k_check), "layers.%d.attention.qkv.weight", i);
        if (i4_archive_find(ar, k_check)) {
            b->split_qkv = false;
            snprintf(k, sizeof(k), "layers.%d.attention.qkv", i);
            if (i4_load_linear_from_archive(ar, k, H, 3 * H, false, &b->qkv, &dit->weight_bytes, err, err_cap) != 0) goto fail;
        } else {
            b->split_qkv = true;
            snprintf(k, sizeof(k), "layers.%d.attention.to_q", i);
            if (i4_load_linear_from_archive(ar, k, H, H, false, &b->to_q, &dit->weight_bytes, err, err_cap) != 0) goto fail;
            snprintf(k, sizeof(k), "layers.%d.attention.to_k", i);
            if (i4_load_linear_from_archive(ar, k, H, H, false, &b->to_k, &dit->weight_bytes, err, err_cap) != 0) goto fail;
            snprintf(k, sizeof(k), "layers.%d.attention.to_v", i);
            if (i4_load_linear_from_archive(ar, k, H, H, false, &b->to_v, &dit->weight_bytes, err, err_cap) != 0) goto fail;
        }
        snprintf(k, sizeof(k), "layers.%d.attention.norm_q.weight", i);
        if (!(b->norm_q = i4_load_vec_f32(ar, k, (size_t)HD, &dit->weight_bytes, err, err_cap))) goto fail;
        snprintf(k, sizeof(k), "layers.%d.attention.norm_k.weight", i);
        if (!(b->norm_k = i4_load_vec_f32(ar, k, (size_t)HD, &dit->weight_bytes, err, err_cap))) goto fail;
        snprintf(k_check, sizeof(k_check), "layers.%d.attention.o.weight", i);
        if (i4_archive_find(ar, k_check)) {
            snprintf(k, sizeof(k), "layers.%d.attention.o", i);
        } else {
            snprintf(k, sizeof(k), "layers.%d.attention.to_out.0", i);
        }
        if (i4_load_linear_from_archive(ar, k, H, H, false, &b->o, &dit->weight_bytes, err, err_cap) != 0) goto fail;
        snprintf(k, sizeof(k), "layers.%d.feed_forward.w1", i);
        if (i4_load_linear_from_archive(ar, k, H, FF, false, &b->w1, &dit->weight_bytes, err, err_cap) != 0) goto fail;
        snprintf(k, sizeof(k), "layers.%d.feed_forward.w2", i);
        if (i4_load_linear_from_archive(ar, k, FF, H, false, &b->w2, &dit->weight_bytes, err, err_cap) != 0) goto fail;
        snprintf(k, sizeof(k), "layers.%d.feed_forward.w3", i);
        if (i4_load_linear_from_archive(ar, k, H, FF, false, &b->w3, &dit->weight_bytes, err, err_cap) != 0) goto fail;
        snprintf(k, sizeof(k), "layers.%d.attention_norm1.weight", i);
        if (!(b->attention_norm1 = i4_load_vec_f32(ar, k, (size_t)H, &dit->weight_bytes, err, err_cap))) goto fail;
        snprintf(k, sizeof(k), "layers.%d.attention_norm2.weight", i);
        if (!(b->attention_norm2 = i4_load_vec_f32(ar, k, (size_t)H, &dit->weight_bytes, err, err_cap))) goto fail;
        snprintf(k, sizeof(k), "layers.%d.ffn_norm1.weight", i);
        if (!(b->ffn_norm1 = i4_load_vec_f32(ar, k, (size_t)H, &dit->weight_bytes, err, err_cap))) goto fail;
        snprintf(k, sizeof(k), "layers.%d.ffn_norm2.weight", i);
        if (!(b->ffn_norm2 = i4_load_vec_f32(ar, k, (size_t)H, &dit->weight_bytes, err, err_cap))) goto fail;
        snprintf(k, sizeof(k), "layers.%d.adaln_modulation", i);
        if (i4_load_linear_from_archive(ar, k, AD, 4 * H, true, &b->adaln_modulation, &dit->weight_bytes, err, err_cap) != 0) goto fail;
    }

    if (i4_load_linear_from_archive(ar, "final_layer.adaln_modulation", AD, H, true, &dit->final_adaln, &dit->weight_bytes, err, err_cap) != 0 ||
        i4_load_linear_from_archive(ar, "final_layer.linear", H, cfg->in_channels, true, &dit->final_linear, &dit->weight_bytes, err, err_cap) != 0) {
        goto fail;
    }

    i4_archive_close(ar);
    dit->pool = i4_pool_create(dit->n_threads);
    return dit;

fail:
    i4_archive_close(ar);
    tripi_i4_dit_free(dit);
    return NULL;
}

/* Head-parallel SDPA with block-diagonal segment_ids mask. */
typedef struct {
    const float   *q;
    const float   *k;
    const float   *v;
    float         *out; /* [seq_len, num_heads * head_dim] */
    const int32_t *segment_ids;
    int            num_heads;
    int            seq_len;
    int            head_dim;
    int            errs[64];
} I4AttnCtx;

static void i4_attn_pool_fn(int tid, int n_workers, void *arg) {
    I4AttnCtx *j = (I4AttnCtx *)arg;
    int NH = j->num_heads;
    int base = NH / n_workers;
    int rem = NH % n_workers;
    int h_start = tid * base + (tid < rem ? tid : rem);
    int h_end = h_start + base + (tid < rem ? 1 : 0);
    if (h_start >= h_end) return;

    int L  = j->seq_len;
    int HD = j->head_dim;
    int H  = NH * HD;
    float scale = 1.0f / sqrtf((float)HD);
    float *scores = (float *)i4_alloc64((size_t)L * sizeof(float));
    if (!scores) {
        j->errs[tid] = -1;
        return;
    }

    for (int h = h_start; h < h_end; h++) {
        const float *qh = j->q + (size_t)h * (size_t)L * (size_t)HD;
        const float *kh = j->k + (size_t)h * (size_t)L * (size_t)HD;
        const float *vh = j->v + (size_t)h * (size_t)L * (size_t)HD;

        for (int i = 0; i < L; i++) {
            const float *qi = qh + (size_t)i * (size_t)HD;
            int32_t seg_i = j->segment_ids ? j->segment_ids[i] : 1;
            float max_s = -INFINITY;
            for (int t = 0; t < L; t++) {
                if (j->segment_ids && j->segment_ids[t] != seg_i) {
                    scores[t] = -INFINITY;
                    continue;
                }
                float s = i4_dot_f32(qi, kh + (size_t)t * (size_t)HD, HD) * scale;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_exp = 0.0f;
            for (int t = 0; t < L; t++) {
                if (scores[t] == -INFINITY) {
                    scores[t] = 0.0f;
                } else {
                    float e = expf(scores[t] - max_s);
                    scores[t] = e;
                    sum_exp += e;
                }
            }
            float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            float *oi = j->out + (size_t)i * (size_t)H + (size_t)h * (size_t)HD;
            memset(oi, 0, (size_t)HD * sizeof(float));
            for (int t = 0; t < L; t++) {
                float w = scores[t] * inv_sum;
                if (w == 0.0f) continue;
                const float *vt = vh + (size_t)t * (size_t)HD;
                for (int d = 0; d < HD; d++) oi[d] += w * vt[d];
            }
        }
    }
    free(scores);
}

int tripi_i4_dit_block_forward(
    const TriPiIdeogram4Dit *dit,
    int layer_idx,
    const float *x,
    int seq_len,
    const int32_t *segment_ids,
    const float *cos_tbl,
    const float *sin_tbl,
    const float *adaln_input,
    float *out_x
) {
    if (!dit || layer_idx < 0 || layer_idx >= dit->cfg.num_layers || seq_len <= 0) return -1;
    const I4TransformerBlock *blk = &dit->layers[layer_idx];
    int H  = dit->cfg.emb_dim;
    int NH = dit->cfg.num_heads;
    int HD = H / NH;
    int FF = dit->cfg.intermediate_size;
    int L  = seq_len;
    int nt = dit->n_threads;

    float *mod      = (float *)i4_alloc64((size_t)(4 * H) * sizeof(float));
    float *buf_h    = (float *)i4_alloc64((size_t)L * (size_t)H * sizeof(float));
    float *buf_h2   = (float *)i4_alloc64((size_t)L * (size_t)H * sizeof(float));
    float *qkv      = (float *)i4_alloc64((size_t)L * (size_t)(3 * H) * sizeof(float));
    float *q_hm     = (float *)i4_alloc64((size_t)NH * (size_t)L * (size_t)HD * sizeof(float));
    float *k_hm     = (float *)i4_alloc64((size_t)NH * (size_t)L * (size_t)HD * sizeof(float));
    float *v_hm     = (float *)i4_alloc64((size_t)NH * (size_t)L * (size_t)HD * sizeof(float));
    float *mlp_g    = (float *)i4_alloc64((size_t)L * (size_t)FF * sizeof(float));
    float *mlp_u    = (float *)i4_alloc64((size_t)L * (size_t)FF * sizeof(float));
    if (!mod || !buf_h || !buf_h2 || !qkv || !q_hm || !k_hm || !v_hm || !mlp_g || !mlp_u) {
        free(mod); free(buf_h); free(buf_h2); free(qkv);
        free(q_hm); free(k_hm); free(v_hm); free(mlp_g); free(mlp_u);
        return -1;
    }

    /* 1. AdaLN modulation: [scale_msa, gate_msa, scale_mlp, gate_mlp] */
    int block_err = 0;
    if (i4_linear_forward(&blk->adaln_modulation, adaln_input, 1, mod, NULL) != 0) block_err = -1;
    float *scale_msa = mod;
    float *gate_msa  = mod + H;
    float *scale_mlp = mod + 2 * H;
    float *gate_mlp  = mod + 3 * H;
    for (int i = 0; i < H; i++) {
        scale_msa[i] = 1.0f + scale_msa[i];
        gate_msa[i]  = tanhf(gate_msa[i]);
        scale_mlp[i] = 1.0f + scale_mlp[i];
        gate_mlp[i]  = tanhf(gate_mlp[i]);
    }

    /* 2. Attention pre-norm + scale_msa */
    i4_rms_norm(x, blk->attention_norm1, L, H, dit->cfg.norm_eps, buf_h);
    for (int l = 0; l < L; l++) {
        float *row = buf_h + (size_t)l * (size_t)H;
        for (int i = 0; i < H; i++) row[i] *= scale_msa[i];
    }

    /* 3. QKV projection + split + QK-RMSNorm (eps=1e-5) + 3D MRoPE */
    if (blk->split_qkv) {
        float *q_buf = qkv;
        float *k_buf = qkv + (size_t)L * (size_t)H;
        float *v_buf = qkv + (size_t)2 * (size_t)L * (size_t)H;
        if (i4_linear_forward(&blk->to_q, buf_h, L, q_buf, dit->pool) != 0 ||
            i4_linear_forward(&blk->to_k, buf_h, L, k_buf, dit->pool) != 0 ||
            i4_linear_forward(&blk->to_v, buf_h, L, v_buf, dit->pool) != 0) block_err = -1;
        for (int l = 0; l < L; l++) {
            const float *qs = q_buf + (size_t)l * (size_t)H;
            const float *ks = k_buf + (size_t)l * (size_t)H;
            const float *vs = v_buf + (size_t)l * (size_t)H;
            for (int h = 0; h < NH; h++) {
                float *qd = q_hm + ((size_t)h * (size_t)L + (size_t)l) * (size_t)HD;
                float *kd = k_hm + ((size_t)h * (size_t)L + (size_t)l) * (size_t)HD;
                float *vd = v_hm + ((size_t)h * (size_t)L + (size_t)l) * (size_t)HD;
                memcpy(qd, qs + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
                memcpy(kd, ks + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
                memcpy(vd, vs + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
            }
        }
    } else {
        if (i4_linear_forward(&blk->qkv, buf_h, L, qkv, dit->pool) != 0) block_err = -1;
        for (int l = 0; l < L; l++) {
            const float *src = qkv + (size_t)l * (size_t)(3 * H);
            for (int h = 0; h < NH; h++) {
                float *qd = q_hm + ((size_t)h * (size_t)L + (size_t)l) * (size_t)HD;
                float *kd = k_hm + ((size_t)h * (size_t)L + (size_t)l) * (size_t)HD;
                float *vd = v_hm + ((size_t)h * (size_t)L + (size_t)l) * (size_t)HD;
                memcpy(qd, src + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
                memcpy(kd, src + (size_t)H + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
                memcpy(vd, src + (size_t)(2 * H) + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
            }
        }
    }
    i4_rms_norm(q_hm, blk->norm_q, NH * L, HD, 1e-5f, q_hm);
    i4_rms_norm(k_hm, blk->norm_k, NH * L, HD, 1e-5f, k_hm);
    tripi_i4_apply_rope_inplace(q_hm, NH, L, HD, cos_tbl, sin_tbl);
    tripi_i4_apply_rope_inplace(k_hm, NH, L, HD, cos_tbl, sin_tbl);

    /* 4. Multi-head SDPA (threaded over heads via persistent pool) */
    int ant = nt > NH ? NH : nt;
    if (ant > 64) ant = 64;
    if (L * NH < 64) ant = 1;
    {
        I4AttnCtx actx;
        memset(&actx, 0, sizeof(actx));
        actx.q           = q_hm;
        actx.k           = k_hm;
        actx.v           = v_hm;
        actx.out         = buf_h;
        actx.segment_ids = segment_ids;
        actx.num_heads   = NH;
        actx.seq_len     = L;
        actx.head_dim    = HD;
        i4_pool_run(ant > 1 ? dit->pool : NULL, ant, i4_attn_pool_fn, &actx);
        for (int t = 0; t < ant; t++) {
            if (actx.errs[t] != 0) block_err = -1;
        }
    }

    /* 5. Output projection + attention_norm2 + gated residual */
    if (i4_linear_forward(&blk->o, buf_h, L, buf_h2, dit->pool) != 0) block_err = -1;
    i4_rms_norm(buf_h2, blk->attention_norm2, L, H, dit->cfg.norm_eps, buf_h2);
    for (int l = 0; l < L; l++) {
        const float *xr = x + (size_t)l * (size_t)H;
        const float *ar = buf_h2 + (size_t)l * (size_t)H;
        float *orow = out_x + (size_t)l * (size_t)H;
        for (int i = 0; i < H; i++) orow[i] = xr[i] + gate_msa[i] * ar[i];
    }

    /* 6. FFN: ffn_norm1 * scale_mlp -> SwiGLU w2(silu(w1(x)) * w3(x)) -> ffn_norm2 -> gated residual */
    i4_rms_norm(out_x, blk->ffn_norm1, L, H, dit->cfg.norm_eps, buf_h);
    for (int l = 0; l < L; l++) {
        float *row = buf_h + (size_t)l * (size_t)H;
        for (int i = 0; i < H; i++) row[i] *= scale_mlp[i];
    }
    if (i4_linear_forward(&blk->w1, buf_h, L, mlp_g, dit->pool) != 0 ||
        i4_linear_forward(&blk->w3, buf_h, L, mlp_u, dit->pool) != 0) block_err = -1;
    size_t n_ff = (size_t)L * (size_t)FF;
    for (size_t i = 0; i < n_ff; i++) mlp_g[i] = i4_silu(mlp_g[i]) * mlp_u[i];
    if (i4_linear_forward(&blk->w2, mlp_g, L, buf_h2, dit->pool) != 0) block_err = -1;
    i4_rms_norm(buf_h2, blk->ffn_norm2, L, H, dit->cfg.norm_eps, buf_h2);
    for (int l = 0; l < L; l++) {
        float *orow = out_x + (size_t)l * (size_t)H;
        const float *fr = buf_h2 + (size_t)l * (size_t)H;
        for (int i = 0; i < H; i++) orow[i] += gate_mlp[i] * fr[i];
    }

    free(mod); free(buf_h); free(buf_h2); free(qkv);
    free(q_hm); free(k_hm); free(v_hm); free(mlp_g); free(mlp_u);
    return block_err;
}

static int i4_compute_adaln_input(
    const TriPiIdeogram4Dit *dit,
    float t_scalar,
    float *out_adaln
) {
    int H  = dit->cfg.emb_dim;
    int AD = dit->cfg.adaln_dim;
    float *emb = (float *)i4_alloc64((size_t)H * sizeof(float));
    float *h1  = (float *)i4_alloc64((size_t)H * sizeof(float));
    float *h2  = (float *)i4_alloc64((size_t)H * sizeof(float));
    if (!emb || !h1 || !h2) {
        free(emb); free(h1); free(h2);
        return -1;
    }
    /* Ideogram4EmbedScalar(input_range=(0.0, 1.0)): scaled = 1e4 * t */
    i4_sinusoidal_embedding(1e4f * t_scalar, H, 1e4f, emb);
    int rc = 0;
    if (i4_linear_forward(&dit->t_mlp_in, emb, 1, h1, dit->pool) != 0) rc = -1;
    if (rc == 0) {
        for (int i = 0; i < H; i++) h1[i] = i4_silu(h1[i]);
        if (i4_linear_forward(&dit->t_mlp_out, h1, 1, h2, dit->pool) != 0) rc = -1;
    }
    if (rc == 0) {
        if (i4_linear_forward(&dit->adaln_proj, h2, 1, out_adaln, NULL) != 0) rc = -1;
    }
    if (rc == 0) {
        for (int i = 0; i < AD; i++) out_adaln[i] = i4_silu(out_adaln[i]);
    }
    free(emb); free(h1); free(h2);
    return rc;
}

int tripi_i4_dit_forward(
    const TriPiIdeogram4Dit *dit,
    const float *llm_features,
    const float *x,
    int seq_len,
    float t_scalar,
    const int32_t *position_ids,
    const int32_t *segment_ids,
    const int32_t *indicator,
    float *out_velocity
) {
    if (!dit || !x || !position_ids || !indicator || !out_velocity || seq_len <= 0) return -1;
    int H  = dit->cfg.emb_dim;
    int HD = H / dit->cfg.num_heads;
    int AD = dit->cfg.adaln_dim;
    int IC = dit->cfg.in_channels;
    int LD = dit->cfg.llm_features_dim;
    int L  = seq_len;

    float *adaln   = (float *)i4_alloc64((size_t)AD * sizeof(float));
    float *h       = (float *)i4_alloc64((size_t)L * (size_t)H * sizeof(float));
    float *h_next  = (float *)i4_alloc64((size_t)L * (size_t)H * sizeof(float));
    float *x_mask  = (float *)i4_alloc64((size_t)L * (size_t)IC * sizeof(float));
    float *cos_tbl = (float *)i4_alloc64((size_t)L * (size_t)HD * sizeof(float));
    float *sin_tbl = (float *)i4_alloc64((size_t)L * (size_t)HD * sizeof(float));
    if (!adaln || !h || !h_next || !x_mask || !cos_tbl || !sin_tbl) {
        free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
        return -1;
    }

    /* 1. Timestep embedding -> adaln_input */
    if (i4_compute_adaln_input(dit, t_scalar, adaln) != 0) {
        free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
        return -1;
    }

    /* 2. Image token projection (masked to OUTPUT_IMAGE_INDICATOR) */
    for (int l = 0; l < L; l++) {
        if (indicator[l] == TRIPI_I4_INDICATOR_IMAGE) {
            memcpy(x_mask + (size_t)l * (size_t)IC, x + (size_t)l * (size_t)IC, (size_t)IC * sizeof(float));
        }
    }
    if (i4_linear_forward(&dit->input_proj, x_mask, L, h, dit->pool) != 0) {
        free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
        return -1;
    }
    for (int l = 0; l < L; l++) {
        if (indicator[l] != TRIPI_I4_INDICATOR_IMAGE) {
            memset(h + (size_t)l * (size_t)H, 0, (size_t)H * sizeof(float));
        }
    }

    /* 3. LLM conditioning projection (masked to LLM_TOKEN_INDICATOR) */
    if (llm_features && LD > 0) {
        float *llm_normed = (float *)i4_alloc64((size_t)LD * sizeof(float));
        float *llm_proj   = (float *)i4_alloc64((size_t)H * sizeof(float));
        if (!llm_normed || !llm_proj) {
            free(llm_normed); free(llm_proj);
            free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
            return -1;
        }
        for (int l = 0; l < L; l++) {
            if (indicator[l] != TRIPI_I4_INDICATOR_LLM) continue;
            i4_rms_norm(llm_features + (size_t)l * (size_t)LD, dit->llm_cond_norm, 1, LD, 1e-6f, llm_normed);
            if (i4_linear_forward(&dit->llm_cond_proj, llm_normed, 1, llm_proj, dit->pool) != 0) {
                free(llm_normed); free(llm_proj);
                free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
                return -1;
            }
            float *hl = h + (size_t)l * (size_t)H;
            for (int i = 0; i < H; i++) hl[i] += llm_proj[i];
        }
        free(llm_normed);
        free(llm_proj);
    }

    /* 4. Add embed_image_indicator[(indicator == OUTPUT_IMAGE_INDICATOR)] */
    for (int l = 0; l < L; l++) {
        int idx = (indicator[l] == TRIPI_I4_INDICATOR_IMAGE) ? 1 : 0;
        const float *emb = dit->embed_image_indicator + (size_t)idx * (size_t)H;
        float *hl = h + (size_t)l * (size_t)H;
        for (int i = 0; i < H; i++) hl[i] += emb[i];
    }

    /* 5. 3D MRoPE tables */
    tripi_i4_mrope_compute(position_ids, L, HD, dit->cfg.rope_theta, dit->cfg.mrope_section, cos_tbl, sin_tbl);

    /* 6. Transformer blocks */
    for (int i = 0; i < dit->cfg.num_layers; i++) {
        if (tripi_i4_dit_block_forward(dit, i, h, L, segment_ids, cos_tbl, sin_tbl, adaln, h_next) != 0) {
            free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
            return -1;
        }
        float *tmp = h; h = h_next; h_next = tmp;
    }

    /* 7. Ideogram4FinalLayer: norm_final(h) * (1 + adaln_modulation(silu(adaln))) -> linear */
    float *c_silu = (float *)i4_alloc64((size_t)AD * sizeof(float));
    float *fscale = (float *)i4_alloc64((size_t)H * sizeof(float));
    if (!c_silu || !fscale) {
        free(c_silu); free(fscale);
        free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
        return -1;
    }
    for (int i = 0; i < AD; i++) c_silu[i] = i4_silu(adaln[i]);
    if (i4_linear_forward(&dit->final_adaln, c_silu, 1, fscale, NULL) != 0) {
        free(c_silu); free(fscale);
        free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
        return -1;
    }
    for (int i = 0; i < H; i++) fscale[i] = 1.0f + fscale[i];

    i4_layer_norm_no_affine(h, L, H, 1e-6f, h_next);
    for (int l = 0; l < L; l++) {
        float *row = h_next + (size_t)l * (size_t)H;
        for (int i = 0; i < H; i++) row[i] *= fscale[i];
    }
    int fin_rc = i4_linear_forward(&dit->final_linear, h_next, L, out_velocity, dit->pool);

    free(c_silu); free(fscale);
    free(adaln); free(h); free(h_next); free(x_mask); free(cos_tbl); free(sin_tbl);
    return fin_rc;
}

/* =========================================================================
 * 10. FLUX.2 32-Channel KL VAE Decoder (ideogram4/autoencoder.py)
 * ========================================================================= */

typedef struct {
    int    in_ch;
    int    out_ch;
    int    k;      /* 1 or 3 */
    int    k_pad;  /* (in_ch * k * k + 7) & ~7 */
    float *weight; /* [out_ch, in_ch, k, k] */
#if TRIPI_I4_HAS_BFMMLA
    bfloat16_t *w_bf16; /* [out_ch, k_pad] 64B-aligned pre-packed BF16 */
#endif
    float *bias;   /* [out_ch] */
} I4Conv2d;

typedef struct {
    int    num_ch;
    int    num_groups;
    float *weight;
    float *bias;
} I4GroupNorm;

typedef struct {
    int         in_ch;
    int         out_ch;
    I4GroupNorm norm1;
    I4Conv2d    conv1;
    I4GroupNorm norm2;
    I4Conv2d    conv2;
    bool        has_shortcut;
    I4Conv2d    shortcut;
} I4ResnetBlock;

typedef struct {
    int         ch;
    I4GroupNorm norm;
    I4Conv2d    q;
    I4Conv2d    k;
    I4Conv2d    v;
    I4Conv2d    proj_out;
} I4VaeAttnBlock;

typedef struct {
    I4ResnetBlock *blocks; /* num_res_blocks + 1 */
    int            n_blocks;
    bool           has_upsample;
    I4Conv2d       upsample_conv;
} I4VaeUpLevel;

typedef struct {
    I4ResnetBlock *blocks; /* num_res_blocks (2) */
    int            n_blocks;
    bool           has_downsample;
    I4Conv2d       downsample_conv;
} I4VaeDownLevel;

struct TriPiIdeogram4Vae {
    TriPiIdeogram4Config cfg;
    int                  n_threads;
    I4ThreadPool        *pool;
    size_t               weight_bytes;

    /* Decoder weights */
    I4Conv2d       post_quant_conv; /* [z_ch, z_ch, 1, 1] */
    I4Conv2d       conv_in;         /* [block_in, z_ch, 3, 3] */
    I4ResnetBlock  mid_block_1;
    I4VaeAttnBlock mid_attn_1;
    I4ResnetBlock  mid_block_2;
    I4VaeUpLevel   up[4];
    I4GroupNorm    norm_out;
    I4Conv2d       conv_out;        /* [3, ch, 3, 3] */

    /* Encoder weights (AutoencoderKLFlux2: 106 encoder.* + 2 quant_conv.*) */
    bool           has_encoder;
    I4Conv2d       enc_conv_in;     /* [ch * mult[0], 3, 3, 3] */
    I4VaeDownLevel down[4];
    I4ResnetBlock  enc_mid_block_1;
    I4VaeAttnBlock enc_mid_attn_1;
    I4ResnetBlock  enc_mid_block_2;
    I4GroupNorm    enc_norm_out;    /* [ch * mult[3]] */
    I4Conv2d       enc_conv_out;    /* [2*z_ch, ch * mult[3], 3, 3] */
    I4Conv2d       quant_conv;      /* [2*z_ch, 2*z_ch, 1, 1] */

    /* AutoencoderKLFlux2 2x2-patched batch-norm stats (eps=1e-4) */
    float         *bn_mean;         /* optional bn.running_mean [IC] */
    float         *bn_std;          /* optional sqrt(bn.running_var + 1e-4) [IC] */
    int            bn_channels;
};

static void i4_conv2d_free(I4Conv2d *c) {
    free(c->weight);
#if TRIPI_I4_HAS_BFMMLA
    free(c->w_bf16);
#endif
    free(c->bias);
    memset(c, 0, sizeof(*c));
}

static int i4_conv2d_pack_bf16(I4Conv2d *c) {
    int K_in = c->in_ch * c->k * c->k;
    c->k_pad = (K_in + 7) & ~7;
#if TRIPI_I4_HAS_BFMMLA
    size_t bytes = (size_t)c->out_ch * (size_t)c->k_pad * sizeof(bfloat16_t);
    if (bytes == 0) bytes = 64;
    bfloat16_t *wb = (bfloat16_t *)i4_alloc64(bytes);
    if (!wb) return -1;
    for (int oc = 0; oc < c->out_ch; oc++) {
        const float *src = c->weight + (size_t)oc * (size_t)K_in;
        bfloat16_t  *dst = wb + (size_t)oc * (size_t)c->k_pad;
        int k = 0;
        for (; k + 4 <= K_in; k += 4) {
            vst1_bf16(dst + k, vcvt_bf16_f32(vld1q_f32(src + k)));
        }
        for (; k < K_in; k++) {
            float tmp[4] = { src[k], 0.0f, 0.0f, 0.0f };
            bfloat16_t bt[4];
            vst1_bf16(bt, vcvt_bf16_f32(vld1q_f32(tmp)));
            dst[k] = bt[0];
        }
    }
    c->w_bf16 = wb;
#endif
    return 0;
}

static void i4_gn_free(I4GroupNorm *g) {
    free(g->weight);
    free(g->bias);
    memset(g, 0, sizeof(*g));
}

static void i4_res_free(I4ResnetBlock *r) {
    i4_gn_free(&r->norm1);
    i4_conv2d_free(&r->conv1);
    i4_gn_free(&r->norm2);
    i4_conv2d_free(&r->conv2);
    if (r->has_shortcut) i4_conv2d_free(&r->shortcut);
}

void tripi_i4_vae_free(TriPiIdeogram4Vae *vae) {
    if (!vae) return;
    i4_conv2d_free(&vae->post_quant_conv);
    i4_conv2d_free(&vae->conv_in);
    i4_res_free(&vae->mid_block_1);
    i4_gn_free(&vae->mid_attn_1.norm);
    i4_conv2d_free(&vae->mid_attn_1.q);
    i4_conv2d_free(&vae->mid_attn_1.k);
    i4_conv2d_free(&vae->mid_attn_1.v);
    i4_conv2d_free(&vae->mid_attn_1.proj_out);
    i4_res_free(&vae->mid_block_2);
    for (int lv = 0; lv < 4; lv++) {
        if (vae->up[lv].blocks) {
            for (int b = 0; b < vae->up[lv].n_blocks; b++) i4_res_free(&vae->up[lv].blocks[b]);
            free(vae->up[lv].blocks);
        }
        if (vae->up[lv].has_upsample) i4_conv2d_free(&vae->up[lv].upsample_conv);
    }
    i4_gn_free(&vae->norm_out);
    i4_conv2d_free(&vae->conv_out);

    /* Encoder weights */
    i4_conv2d_free(&vae->enc_conv_in);
    for (int lv = 0; lv < 4; lv++) {
        if (vae->down[lv].blocks) {
            for (int b = 0; b < vae->down[lv].n_blocks; b++) i4_res_free(&vae->down[lv].blocks[b]);
            free(vae->down[lv].blocks);
        }
        if (vae->down[lv].has_downsample) i4_conv2d_free(&vae->down[lv].downsample_conv);
    }
    i4_res_free(&vae->enc_mid_block_1);
    i4_gn_free(&vae->enc_mid_attn_1.norm);
    i4_conv2d_free(&vae->enc_mid_attn_1.q);
    i4_conv2d_free(&vae->enc_mid_attn_1.k);
    i4_conv2d_free(&vae->enc_mid_attn_1.v);
    i4_conv2d_free(&vae->enc_mid_attn_1.proj_out);
    i4_res_free(&vae->enc_mid_block_2);
    i4_gn_free(&vae->enc_norm_out);
    i4_conv2d_free(&vae->enc_conv_out);
    i4_conv2d_free(&vae->quant_conv);

    free(vae->bn_mean);
    free(vae->bn_std);
    i4_pool_destroy(vae->pool);
    vae->pool = NULL;
    free(vae);
}

static int i4_effective_groups(int num_ch, int req_groups) {
    int g = req_groups > 0 ? req_groups : 32;
    if (g > num_ch) g = num_ch;
    while (g > 1 && (num_ch % g) != 0) g--;
    return g;
}

typedef struct {
    const I4GroupNorm *gn;
    const float       *x;
    float             *y;
    int                G;
    int                CG;
    int                HW;
} I4GroupNormCtx;

static void i4_group_norm_worker_fn(int tid, int n_workers, void *arg) {
    I4GroupNormCtx *ctx = (I4GroupNormCtx *)arg;
    const I4GroupNorm *gn = ctx->gn;
    int G  = ctx->G;
    int CG = ctx->CG;
    int HW = ctx->HW;
    int gs = CG * HW;

    int base = G / n_workers;
    int rem  = G % n_workers;
    int g_start = tid * base + (tid < rem ? tid : rem);
    int g_end   = g_start + base + (tid < rem ? 1 : 0);

    for (int g = g_start; g < g_end; g++) {
        int c0 = g * CG;
        double mean = 0.0;
        for (int c = 0; c < CG; c++) {
            const float *xc = ctx->x + (size_t)(c0 + c) * (size_t)HW;
            for (int i = 0; i < HW; i++) mean += (double)xc[i];
        }
        mean /= (double)gs;
        double var = 0.0;
        for (int c = 0; c < CG; c++) {
            const float *xc = ctx->x + (size_t)(c0 + c) * (size_t)HW;
            for (int i = 0; i < HW; i++) {
                double d = (double)xc[i] - mean;
                var += d * d;
            }
        }
        float inv = 1.0f / sqrtf((float)(var / (double)gs) + 1e-6f);
        float mf  = (float)mean;
        for (int c = 0; c < CG; c++) {
            int ch = c0 + c;
            float w = gn->weight ? gn->weight[ch] : 1.0f;
            float b = gn->bias ? gn->bias[ch] : 0.0f;
            const float *xc = ctx->x + (size_t)ch * (size_t)HW;
            float *yc = ctx->y + (size_t)ch * (size_t)HW;
            for (int i = 0; i < HW; i++) yc[i] = (xc[i] - mf) * inv * w + b;
        }
    }
}

static void i4_group_norm_chw(const I4GroupNorm *gn, const float *x, int H, int W, float *y, I4ThreadPool *pool) {
    int C  = gn->num_ch;
    int G  = i4_effective_groups(C, gn->num_groups);
    int CG = C / G;
    int HW = H * W;

    I4GroupNormCtx ctx = { gn, x, y, G, CG, HW };
    int nt = (pool && pool->n_threads > 1) ? pool->n_threads : 1;
    if (nt > G) nt = G;
    if ((size_t)C * (size_t)HW < 4096u) nt = 1;
    i4_pool_run(nt > 1 ? pool : NULL, nt, i4_group_norm_worker_fn, &ctx);
}

#define I4_CONV_M_TILE 64

static void i4_sgemm_tile_4x4(
    float *Y,
    size_t HW,
    size_t p0,
    int M,
    const float *W,
    const float *bias,
    const float *Col,
    int K,
    int Cout,
    int M_pad
) {
#if TRIPI_I4_HAS_NEON
    int oc = 0;
    for (; oc + 4 <= Cout; oc += 4) {
        const float *w0 = W + (size_t)(oc + 0) * (size_t)K;
        const float *w1 = W + (size_t)(oc + 1) * (size_t)K;
        const float *w2 = W + (size_t)(oc + 2) * (size_t)K;
        const float *w3 = W + (size_t)(oc + 3) * (size_t)K;
        float bf0 = bias ? bias[oc + 0] : 0.0f;
        float bf1 = bias ? bias[oc + 1] : 0.0f;
        float bf2 = bias ? bias[oc + 2] : 0.0f;
        float bf3 = bias ? bias[oc + 3] : 0.0f;
        float32x4_t b0 = vdupq_n_f32(bf0);
        float32x4_t b1 = vdupq_n_f32(bf1);
        float32x4_t b2 = vdupq_n_f32(bf2);
        float32x4_t b3 = vdupq_n_f32(bf3);

        float *y0 = Y + (size_t)(oc + 0) * HW + p0;
        float *y1 = Y + (size_t)(oc + 1) * HW + p0;
        float *y2 = Y + (size_t)(oc + 2) * HW + p0;
        float *y3 = Y + (size_t)(oc + 3) * HW + p0;

        int m = 0;
        for (; m + 4 <= M; m += 4) {
            float32x4_t c0 = b0, c1 = b1, c2 = b2, c3 = b3;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) {
                float32x4_t xv = vld1q_f32(cp);
                c0 = vfmaq_n_f32(c0, xv, w0[k]);
                c1 = vfmaq_n_f32(c1, xv, w1[k]);
                c2 = vfmaq_n_f32(c2, xv, w2[k]);
                c3 = vfmaq_n_f32(c3, xv, w3[k]);
            }
            vst1q_f32(y0 + m, c0);
            vst1q_f32(y1 + m, c1);
            vst1q_f32(y2 + m, c2);
            vst1q_f32(y3 + m, c3);
        }
        for (; m < M; m++) {
            float s0 = bf0, s1 = bf1, s2 = bf2, s3 = bf3;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) {
                float xv = *cp;
                s0 += w0[k] * xv;
                s1 += w1[k] * xv;
                s2 += w2[k] * xv;
                s3 += w3[k] * xv;
            }
            y0[m] = s0; y1[m] = s1; y2[m] = s2; y3[m] = s3;
        }
    }
    for (; oc < Cout; oc++) {
        const float *w0 = W + (size_t)oc * (size_t)K;
        float b0 = bias ? bias[oc] : 0.0f;
        float *y0 = Y + (size_t)oc * HW + p0;
        for (int m = 0; m < M; m++) {
            float s = b0;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) s += w0[k] * (*cp);
            y0[m] = s;
        }
    }
#else
    int oc = 0;
    for (; oc + 4 <= Cout; oc += 4) {
        const float *w0 = W + (size_t)(oc + 0) * (size_t)K;
        const float *w1 = W + (size_t)(oc + 1) * (size_t)K;
        const float *w2 = W + (size_t)(oc + 2) * (size_t)K;
        const float *w3 = W + (size_t)(oc + 3) * (size_t)K;
        float bf0 = bias ? bias[oc + 0] : 0.0f;
        float bf1 = bias ? bias[oc + 1] : 0.0f;
        float bf2 = bias ? bias[oc + 2] : 0.0f;
        float bf3 = bias ? bias[oc + 3] : 0.0f;
        float *y0 = Y + (size_t)(oc + 0) * HW + p0;
        float *y1 = Y + (size_t)(oc + 1) * HW + p0;
        float *y2 = Y + (size_t)(oc + 2) * HW + p0;
        float *y3 = Y + (size_t)(oc + 3) * HW + p0;
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            float c0[4] = { bf0, bf0, bf0, bf0 };
            float c1[4] = { bf1, bf1, bf1, bf1 };
            float c2[4] = { bf2, bf2, bf2, bf2 };
            float c3[4] = { bf3, bf3, bf3, bf3 };
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) {
                float a0 = w0[k], a1 = w1[k], a2 = w2[k], a3 = w3[k];
                float x0 = cp[0], x1 = cp[1], x2 = cp[2], x3 = cp[3];
                c0[0] += a0 * x0; c0[1] += a0 * x1; c0[2] += a0 * x2; c0[3] += a0 * x3;
                c1[0] += a1 * x0; c1[1] += a1 * x1; c1[2] += a1 * x2; c1[3] += a1 * x3;
                c2[0] += a2 * x0; c2[1] += a2 * x1; c2[2] += a2 * x2; c2[3] += a2 * x3;
                c3[0] += a3 * x0; c3[1] += a3 * x1; c3[2] += a3 * x2; c3[3] += a3 * x3;
            }
            for (int j = 0; j < 4; j++) {
                y0[m + j] = c0[j]; y1[m + j] = c1[j];
                y2[m + j] = c2[j]; y3[m + j] = c3[j];
            }
        }
        for (; m < M; m++) {
            float s0 = bf0, s1 = bf1, s2 = bf2, s3 = bf3;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) {
                float xv = *cp;
                s0 += w0[k] * xv; s1 += w1[k] * xv;
                s2 += w2[k] * xv; s3 += w3[k] * xv;
            }
            y0[m] = s0; y1[m] = s1; y2[m] = s2; y3[m] = s3;
        }
    }
    for (; oc < Cout; oc++) {
        const float *w0 = W + (size_t)oc * (size_t)K;
        float b0 = bias ? bias[oc] : 0.0f;
        float *y0 = Y + (size_t)oc * HW + p0;
        for (int m = 0; m < M; m++) {
            float s = b0;
            const float *cp = Col + m;
            for (int k = 0; k < K; k++, cp += M_pad) s += w0[k] * (*cp);
            y0[m] = s;
        }
    }
#endif
}

typedef struct {
    const I4Conv2d *conv;
    const float    *X;
    float          *Y;
    int             H;
    int             W;
    int             out_H;
    int             out_W;
    int             stride; /* 1 (symmetric pad=1 for 3x3) or 2 (ZeroPad2d(0,1,0,1) for 3x3) */
    int             errs[64];
} I4Conv2dCtx;

#if TRIPI_I4_HAS_BFMMLA
static inline void i4_pack_col8_to_bf16_pairs(
    const float * restrict col_f32,
    bfloat16_t * restrict x_pairs,
    int nk4,
    int mpairs
) {
    for (int g = 0; g < nk4; g++) {
        const float *r0 = col_f32 + (size_t)(g * 4 + 0) * 8u;
        const float *r1 = col_f32 + (size_t)(g * 4 + 1) * 8u;
        const float *r2 = col_f32 + (size_t)(g * 4 + 2) * 8u;
        const float *r3 = col_f32 + (size_t)(g * 4 + 3) * 8u;

        float32x4_t a0 = vld1q_f32(r0);
        float32x4_t a1 = vld1q_f32(r1);
        float32x4_t a2 = vld1q_f32(r2);
        float32x4_t a3 = vld1q_f32(r3);
        float32x4_t t0 = vtrn1q_f32(a0, a1);
        float32x4_t t1 = vtrn2q_f32(a0, a1);
        float32x4_t t2 = vtrn1q_f32(a2, a3);
        float32x4_t t3 = vtrn2q_f32(a2, a3);
        float32x4_t c0 = vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2));
        float32x4_t c1 = vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3));
        bfloat16x8_t p0 = vcombine_bf16(vcvt_bf16_f32(c0), vcvt_bf16_f32(c1));
        vst1q_bf16(x_pairs + (size_t)g * 8u, p0);
        if (mpairs >= 2) {
            float32x4_t c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
            float32x4_t c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
            bfloat16x8_t p1 = vcombine_bf16(vcvt_bf16_f32(c2), vcvt_bf16_f32(c3));
            vst1q_bf16(x_pairs + ((size_t)nk4 + (size_t)g) * 8u, p1);
        }
        if (mpairs >= 3) {
            float32x4_t b0 = vld1q_f32(r0 + 4);
            float32x4_t b1 = vld1q_f32(r1 + 4);
            float32x4_t b2 = vld1q_f32(r2 + 4);
            float32x4_t b3 = vld1q_f32(r3 + 4);
            float32x4_t u0 = vtrn1q_f32(b0, b1);
            float32x4_t u1 = vtrn2q_f32(b0, b1);
            float32x4_t u2 = vtrn1q_f32(b2, b3);
            float32x4_t u3 = vtrn2q_f32(b2, b3);
            float32x4_t c4 = vcombine_f32(vget_low_f32(u0),  vget_low_f32(u2));
            float32x4_t c5 = vcombine_f32(vget_low_f32(u1),  vget_low_f32(u3));
            bfloat16x8_t p2 = vcombine_bf16(vcvt_bf16_f32(c4), vcvt_bf16_f32(c5));
            vst1q_bf16(x_pairs + ((size_t)2u * (size_t)nk4 + (size_t)g) * 8u, p2);
            if (mpairs >= 4) {
                float32x4_t c6 = vcombine_f32(vget_high_f32(u0), vget_high_f32(u2));
                float32x4_t c7 = vcombine_f32(vget_high_f32(u1), vget_high_f32(u3));
                bfloat16x8_t p3 = vcombine_bf16(vcvt_bf16_f32(c6), vcvt_bf16_f32(c7));
                vst1q_bf16(x_pairs + ((size_t)3u * (size_t)nk4 + (size_t)g) * 8u, p3);
            }
        }
    }
}

static void i4_conv2d_bf16_worker_fn(int tid, int n_workers, void *arg) {
    I4Conv2dCtx *ctx = (I4Conv2dCtx *)arg;
    const I4Conv2d *c = ctx->conv;
    const int H = ctx->H;
    const int W = ctx->W;
    const int out_H = ctx->out_H;
    const int out_W = ctx->out_W;
    const size_t in_HW  = (size_t)H * (size_t)W;
    const size_t out_HW = (size_t)out_H * (size_t)out_W;
    const size_t p_start = (out_HW * (size_t)tid) / (size_t)n_workers;
    const size_t p_end   = (out_HW * (size_t)(tid + 1)) / (size_t)n_workers;
    if (p_start >= p_end) return;

    const int K = c->in_ch * c->k * c->k;
    const int k_pad = c->k_pad;
    const int nk4 = k_pad / 4;
    const int Cout = c->out_ch;
    const size_t blk_stride = (size_t)4u * (size_t)nk4 * 8u;

    float *col_f32 = (float *)i4_alloc64((size_t)k_pad * 8u * sizeof(float));
    bfloat16_t *x_pairs_all = (bfloat16_t *)i4_alloc64((size_t)8u * blk_stride * sizeof(bfloat16_t));
    if (!col_f32 || !x_pairs_all) {
        free(col_f32);
        free(x_pairs_all);
        ctx->errs[tid] = -1;
        return;
    }

    for (size_t p_tile = p_start; p_tile < p_end; p_tile += 64u) {
        int tile_m = (int)((p_end - p_tile < 64u) ? (p_end - p_tile) : 64u);
        int n_blks = (tile_m + 7) / 8;
        int blk_mc[8], blk_mp[8];

        for (int bi = 0; bi < n_blks; bi++) {
            size_t p0 = p_tile + (size_t)bi * 8u;
            int mc = (int)((p_tile + (size_t)tile_m - p0 < 8u) ? (p_tile + (size_t)tile_m - p0) : 8u);
            int mpairs = (mc + 1) / 2;
            blk_mc[bi] = mc;
            blk_mp[bi] = mpairs;

            if (ctx->stride == 1 && c->k == 1) {
                for (int ic = 0; ic < c->in_ch; ic++) {
                    const float *xrow = ctx->X + (size_t)ic * in_HW + p0;
                    float *crow = col_f32 + (size_t)ic * 8u;
                    if (mc == 8) {
                        vst1q_f32(crow,     vld1q_f32(xrow));
                        vst1q_f32(crow + 4, vld1q_f32(xrow + 4));
                    } else {
                        for (int m = 0; m < mc; m++) crow[m] = xrow[m];
                        for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                    }
                }
            } else if (ctx->stride == 2) {
                int oys[8], oxs[8];
                for (int m = 0; m < mc; m++) {
                    size_t p = p0 + (size_t)m;
                    oys[m] = (int)(p / (size_t)out_W);
                    oxs[m] = (int)(p % (size_t)out_W);
                }
                for (int ic = 0; ic < c->in_ch; ic++) {
                    const float *xplane = ctx->X + (size_t)ic * in_HW;
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            float *crow = col_f32 + (size_t)((ic * 3 + ky) * 3 + kx) * 8u;
                            for (int m = 0; m < mc; m++) {
                                int y = oys[m] * 2 + ky;
                                int x = oxs[m] * 2 + kx;
                                crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                          ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                            }
                            for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                        }
                    }
                }
            } else {
                int y0 = (int)(p0 / (size_t)W);
                int x0 = (int)(p0 % (size_t)W);
                bool fast_interior = (mc == 8 && y0 >= 1 && y0 < H - 1 && x0 >= 1 && x0 + 8 <= W - 1);
                if (fast_interior) {
                    size_t base_r0 = (size_t)(y0 - 1) * (size_t)W + (size_t)(x0 - 1);
                    size_t base_r1 = (size_t)(y0    ) * (size_t)W + (size_t)(x0 - 1);
                    size_t base_r2 = (size_t)(y0 + 1) * (size_t)W + (size_t)(x0 - 1);
                    for (int ic = 0; ic < c->in_ch; ic++) {
                        const float *xp = ctx->X + (size_t)ic * in_HW;
                        float *dst = col_f32 + (size_t)(ic * 9) * 8u;
                        const float *p_r0 = xp + base_r0;
                        const float *p_r1 = xp + base_r1;
                        const float *p_r2 = xp + base_r2;
                        vst1q_f32(dst +  0, vld1q_f32(p_r0 + 0)); vst1q_f32(dst +  4, vld1q_f32(p_r0 + 4));
                        vst1q_f32(dst +  8, vld1q_f32(p_r0 + 1)); vst1q_f32(dst + 12, vld1q_f32(p_r0 + 5));
                        vst1q_f32(dst + 16, vld1q_f32(p_r0 + 2)); vst1q_f32(dst + 20, vld1q_f32(p_r0 + 6));
                        vst1q_f32(dst + 24, vld1q_f32(p_r1 + 0)); vst1q_f32(dst + 28, vld1q_f32(p_r1 + 4));
                        vst1q_f32(dst + 32, vld1q_f32(p_r1 + 1)); vst1q_f32(dst + 36, vld1q_f32(p_r1 + 5));
                        vst1q_f32(dst + 40, vld1q_f32(p_r1 + 2)); vst1q_f32(dst + 44, vld1q_f32(p_r1 + 6));
                        vst1q_f32(dst + 48, vld1q_f32(p_r2 + 0)); vst1q_f32(dst + 52, vld1q_f32(p_r2 + 4));
                        vst1q_f32(dst + 56, vld1q_f32(p_r2 + 1)); vst1q_f32(dst + 60, vld1q_f32(p_r2 + 5));
                        vst1q_f32(dst + 64, vld1q_f32(p_r2 + 2)); vst1q_f32(dst + 68, vld1q_f32(p_r2 + 6));
                    }
                } else {
                    int ys[8], xs[8];
                    for (int m = 0; m < mc; m++) {
                        size_t p = p0 + (size_t)m;
                        ys[m] = (int)(p / (size_t)W);
                        xs[m] = (int)(p % (size_t)W);
                    }
                    for (int ic = 0; ic < c->in_ch; ic++) {
                        const float *xplane = ctx->X + (size_t)ic * in_HW;
                        for (int ky = 0; ky < 3; ky++) {
                            int dy = ky - 1;
                            for (int kx = 0; kx < 3; kx++) {
                                int dx = kx - 1;
                                float *crow = col_f32 + (size_t)((ic * 3 + ky) * 3 + kx) * 8u;
                                for (int m = 0; m < mc; m++) {
                                    int y = ys[m] + dy;
                                    int x = xs[m] + dx;
                                    crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                              ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                                }
                                for (int m = mc; m < 8; m++) crow[m] = 0.0f;
                            }
                        }
                    }
                }
            }
            (void)K;
            i4_pack_col8_to_bf16_pairs(col_f32, x_pairs_all + (size_t)bi * blk_stride, nk4, mpairs);
        }

        const bfloat16_t *wb = c->w_bf16;
        const float *bias = c->bias;
        int oc = 0;
        for (; oc + 4 <= Cout; oc += 4) {
            const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
            const bfloat16_t *w1 = wb + (size_t)(oc + 1) * (size_t)k_pad;
            const bfloat16_t *w2 = wb + (size_t)(oc + 2) * (size_t)k_pad;
            const bfloat16_t *w3 = wb + (size_t)(oc + 3) * (size_t)k_pad;
            float b0 = bias ? bias[oc + 0] : 0.0f;
            float b1 = bias ? bias[oc + 1] : 0.0f;
            float b2 = bias ? bias[oc + 2] : 0.0f;
            float b3 = bias ? bias[oc + 3] : 0.0f;
            float32x4_t vb0 = vdupq_n_f32(b0), vb1 = vdupq_n_f32(b1);
            float32x4_t vb2 = vdupq_n_f32(b2), vb3 = vdupq_n_f32(b3);
            for (int bi = 0; bi < n_blks; bi++) {
                size_t p0 = p_tile + (size_t)bi * 8u;
                int mc = blk_mc[bi];
                float o0[8], o1[8], o2[8], o3[8];
                tripi_bfmmla_4rows_m8(w0, w1, w2, w3, x_pairs_all + (size_t)bi * blk_stride,
                                      nk4, blk_mp[bi], o0, o1, o2, o3);
                float *y0 = ctx->Y + (size_t)(oc + 0) * out_HW + p0;
                float *y1 = ctx->Y + (size_t)(oc + 1) * out_HW + p0;
                float *y2 = ctx->Y + (size_t)(oc + 2) * out_HW + p0;
                float *y3 = ctx->Y + (size_t)(oc + 3) * out_HW + p0;
                if (mc == 8) {
                    vst1q_f32(y0,     vaddq_f32(vld1q_f32(o0),     vb0));
                    vst1q_f32(y0 + 4, vaddq_f32(vld1q_f32(o0 + 4), vb0));
                    vst1q_f32(y1,     vaddq_f32(vld1q_f32(o1),     vb1));
                    vst1q_f32(y1 + 4, vaddq_f32(vld1q_f32(o1 + 4), vb1));
                    vst1q_f32(y2,     vaddq_f32(vld1q_f32(o2),     vb2));
                    vst1q_f32(y2 + 4, vaddq_f32(vld1q_f32(o2 + 4), vb2));
                    vst1q_f32(y3,     vaddq_f32(vld1q_f32(o3),     vb3));
                    vst1q_f32(y3 + 4, vaddq_f32(vld1q_f32(o3 + 4), vb3));
                } else {
                    for (int m = 0; m < mc; m++) {
                        y0[m] = o0[m] + b0; y1[m] = o1[m] + b1;
                        y2[m] = o2[m] + b2; y3[m] = o3[m] + b3;
                    }
                }
            }
        }
        if (oc < Cout) {
            int rem = Cout - oc;
            const bfloat16_t *w0 = wb + (size_t)(oc + 0) * (size_t)k_pad;
            const bfloat16_t *w1 = (rem > 1) ? wb + (size_t)(oc + 1) * (size_t)k_pad : w0;
            const bfloat16_t *w2 = (rem > 2) ? wb + (size_t)(oc + 2) * (size_t)k_pad : w0;
            for (int bi = 0; bi < n_blks; bi++) {
                size_t p0 = p_tile + (size_t)bi * 8u;
                int mc = blk_mc[bi];
                float o0[8], o1[8], o2[8], o3[8];
                tripi_bfmmla_4rows_m8(w0, w1, w2, w0, x_pairs_all + (size_t)bi * blk_stride,
                                      nk4, blk_mp[bi], o0, o1, o2, o3);
                float *outs[3] = { o0, o1, o2 };
                for (int r = 0; r < rem; r++) {
                    float br = bias ? bias[oc + r] : 0.0f;
                    float *yr = ctx->Y + (size_t)(oc + r) * out_HW + p0;
                    for (int m = 0; m < mc; m++) yr[m] = outs[r][m] + br;
                }
            }
        }
    }

    free(x_pairs_all);
    free(col_f32);
}
#endif /* TRIPI_I4_HAS_BFMMLA */

static void i4_conv2d_f32_worker_fn(int tid, int n_workers, void *arg) {
    I4Conv2dCtx *ctx = (I4Conv2dCtx *)arg;
    const I4Conv2d *c = ctx->conv;
    const int H = ctx->H;
    const int W = ctx->W;
    const int out_H = ctx->out_H;
    const int out_W = ctx->out_W;
    const size_t in_HW  = (size_t)H * (size_t)W;
    const size_t out_HW = (size_t)out_H * (size_t)out_W;
    const size_t p_start = (out_HW * (size_t)tid) / (size_t)n_workers;
    const size_t p_end   = (out_HW * (size_t)(tid + 1)) / (size_t)n_workers;
    if (p_start >= p_end) return;

    const int K = c->in_ch * c->k * c->k;
    float *col = (float *)i4_alloc64((size_t)K * (size_t)I4_CONV_M_TILE * sizeof(float));
    if (!col) {
        ctx->errs[tid] = -1;
        return;
    }

    for (size_t p0 = p_start; p0 < p_end; p0 += (size_t)I4_CONV_M_TILE) {
        int M = (int)((p_end - p0 < (size_t)I4_CONV_M_TILE) ? (p_end - p0) : (size_t)I4_CONV_M_TILE);
        int M_pad = (M + 3) & ~3;

        if (ctx->stride == 1 && c->k == 1) {
            for (int ic = 0; ic < c->in_ch; ic++) {
                const float *xrow = ctx->X + (size_t)ic * in_HW + p0;
                float *crow = col + (size_t)ic * (size_t)M_pad;
                memcpy(crow, xrow, (size_t)M * sizeof(float));
                for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
            }
        } else if (ctx->stride == 2) {
            int oys[I4_CONV_M_TILE], oxs[I4_CONV_M_TILE];
            for (int m = 0; m < M; m++) {
                size_t p = p0 + (size_t)m;
                oys[m] = (int)(p / (size_t)out_W);
                oxs[m] = (int)(p % (size_t)out_W);
            }
            for (int ic = 0; ic < c->in_ch; ic++) {
                const float *xplane = ctx->X + (size_t)ic * in_HW;
                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        float *crow = col + (size_t)((ic * 3 + ky) * 3 + kx) * (size_t)M_pad;
                        for (int m = 0; m < M; m++) {
                            int y = oys[m] * 2 + ky;
                            int x = oxs[m] * 2 + kx;
                            crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                      ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                        }
                        for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                    }
                }
            }
        } else {
            int y0 = (int)(p0 / (size_t)W);
            int x0 = (int)(p0 % (size_t)W);
            bool fast_interior = (y0 >= 1 && y0 < H - 1 && x0 >= 1 && x0 + M <= W - 1);
            if (fast_interior) {
                for (int ic = 0; ic < c->in_ch; ic++) {
                    const float *xplane = ctx->X + (size_t)ic * in_HW;
                    for (int ky = 0; ky < 3; ky++) {
                        const float *row_src = xplane + (size_t)(y0 + ky - 1) * (size_t)W + (size_t)(x0 - 1);
                        for (int kx = 0; kx < 3; kx++) {
                            float *crow = col + (size_t)((ic * 3 + ky) * 3 + kx) * (size_t)M_pad;
                            memcpy(crow, row_src + kx, (size_t)M * sizeof(float));
                            for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                        }
                    }
                }
            } else {
                int ys[I4_CONV_M_TILE], xs[I4_CONV_M_TILE];
                for (int m = 0; m < M; m++) {
                    size_t p = p0 + (size_t)m;
                    ys[m] = (int)(p / (size_t)W);
                    xs[m] = (int)(p % (size_t)W);
                }
                for (int ic = 0; ic < c->in_ch; ic++) {
                    const float *xplane = ctx->X + (size_t)ic * in_HW;
                    for (int ky = 0; ky < 3; ky++) {
                        int dy = ky - 1;
                        for (int kx = 0; kx < 3; kx++) {
                            int dx = kx - 1;
                            float *crow = col + (size_t)((ic * 3 + ky) * 3 + kx) * (size_t)M_pad;
                            for (int m = 0; m < M; m++) {
                                int y = ys[m] + dy;
                                int x = xs[m] + dx;
                                crow[m] = ((unsigned)y < (unsigned)H && (unsigned)x < (unsigned)W)
                                          ? xplane[(size_t)y * (size_t)W + (size_t)x] : 0.0f;
                            }
                            for (int m = M; m < M_pad; m++) crow[m] = 0.0f;
                        }
                    }
                }
            }
        }
        i4_sgemm_tile_4x4(ctx->Y, out_HW, p0, M, c->weight, c->bias, col, K, c->out_ch, M_pad);
    }
    free(col);
}

static int i4_conv2d_chw_ex(const I4Conv2d *conv, const float *x, int H, int W, int stride,
                            float *y, I4ThreadPool *pool) {
    int out_H = (stride == 2) ? (H / 2) : H;
    int out_W = (stride == 2) ? (W / 2) : W;
    size_t out_HW = (size_t)out_H * (size_t)out_W;
    size_t K_in = (size_t)conv->in_ch * (size_t)conv->k * (size_t)conv->k;
    int nt = (pool && pool->n_threads > 1) ? pool->n_threads : 1;
    if (nt > 64) nt = 64;
    if (out_HW < (size_t)nt) nt = (int)out_HW;
    if (nt > 1 && out_HW * (size_t)conv->out_ch * K_in < 65536u) nt = 1;

    I4Conv2dCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.conv   = conv;
    ctx.X      = x;
    ctx.Y      = y;
    ctx.H      = H;
    ctx.W      = W;
    ctx.out_H  = out_H;
    ctx.out_W  = out_W;
    ctx.stride = stride;

#if TRIPI_I4_HAS_BFMMLA
    if (conv->w_bf16 && !i4_fp32_ref_enabled()) {
        i4_pool_run(nt > 1 ? pool : NULL, nt, i4_conv2d_bf16_worker_fn, &ctx);
        for (int t = 0; t < nt; t++) {
            if (ctx.errs[t] != 0) return -1;
        }
        return 0;
    }
#endif
    i4_pool_run(nt > 1 ? pool : NULL, nt, i4_conv2d_f32_worker_fn, &ctx);
    for (int t = 0; t < nt; t++) {
        if (ctx.errs[t] != 0) return -1;
    }
    return 0;
}

static int i4_conv2d_chw(const I4Conv2d *conv, const float *x, int H, int W, float *y, I4ThreadPool *pool) {
    return i4_conv2d_chw_ex(conv, x, H, W, 1, y, pool);
}

static int i4_conv2d_downsample2x_chw(const I4Conv2d *conv, const float *x, int H, int W, float *y, I4ThreadPool *pool) {
    return i4_conv2d_chw_ex(conv, x, H, W, 2, y, pool);
}

static void i4_upsample_2x_nearest(const float *x, int C, int H, int W, float *y) {
    int H2 = H * 2, W2 = W * 2;
    for (int c = 0; c < C; c++) {
        const float *xc = x + (size_t)c * (size_t)H * (size_t)W;
        float *yc = y + (size_t)c * (size_t)H2 * (size_t)W2;
        for (int iy = 0; iy < H; iy++) {
            const float *xr = xc + (size_t)iy * (size_t)W;
            float *yr0 = yc + (size_t)(iy * 2) * (size_t)W2;
            float *yr1 = yc + (size_t)(iy * 2 + 1) * (size_t)W2;
            for (int ix = 0; ix < W; ix++) {
                float v = xr[ix];
                yr0[ix * 2] = v; yr0[ix * 2 + 1] = v;
                yr1[ix * 2] = v; yr1[ix * 2 + 1] = v;
            }
        }
    }
}

static int i4_resblock_forward(const I4ResnetBlock *rb, const float *x, int H, int W, float *out, I4ThreadPool *pool) {
    size_t in_n  = (size_t)rb->in_ch  * (size_t)H * (size_t)W;
    size_t out_n = (size_t)rb->out_ch * (size_t)H * (size_t)W;
    float *h1 = (float *)i4_alloc64(in_n * sizeof(float));
    float *h2 = (float *)i4_alloc64(out_n * sizeof(float));
    float *h3 = (float *)i4_alloc64(out_n * sizeof(float));
    if (!h1 || !h2 || !h3) { free(h1); free(h2); free(h3); return -1; }

    int rc = 0;
    i4_group_norm_chw(&rb->norm1, x, H, W, h1, pool);
    for (size_t i = 0; i < in_n; i++) h1[i] = i4_silu(h1[i]);
    if (i4_conv2d_chw(&rb->conv1, h1, H, W, h2, pool) != 0) rc = -1;

    if (rc == 0) {
        i4_group_norm_chw(&rb->norm2, h2, H, W, h3, pool);
        for (size_t i = 0; i < out_n; i++) h3[i] = i4_silu(h3[i]);
        if (i4_conv2d_chw(&rb->conv2, h3, H, W, h2, pool) != 0) rc = -1;
    }

    if (rc == 0) {
        if (rb->has_shortcut) {
            if (i4_conv2d_chw(&rb->shortcut, x, H, W, out, pool) != 0) {
                rc = -1;
            } else {
                for (size_t i = 0; i < out_n; i++) out[i] += h2[i];
            }
        } else {
            for (size_t i = 0; i < out_n; i++) out[i] = x[i] + h2[i];
        }
    }
    free(h1); free(h2); free(h3);
    return rc;
}

typedef struct {
    const float *qt; /* [HW, C] */
    const float *kt; /* [HW, C] */
    const float *v;  /* [C, HW] */
    float       *ao; /* [C, HW] */
    int          C;
    int          HW;
    float        scale;
    int          errs[64];
} I4VaeAttnCtx;

static void i4_vae_attn_worker_fn(int tid, int n_workers, void *arg) {
    I4VaeAttnCtx *ctx = (I4VaeAttnCtx *)arg;
    int C  = ctx->C;
    int HW = ctx->HW;
    int base = HW / n_workers;
    int rem  = HW % n_workers;
    int i_start = tid * base + (tid < rem ? tid : rem);
    int i_end   = i_start + base + (tid < rem ? 1 : 0);
    if (i_start >= i_end) return;

    float *sc = (float *)i4_alloc64((size_t)HW * sizeof(float));
    if (!sc) {
        ctx->errs[tid] = -1;
        return;
    }
    float scale = ctx->scale;
    for (int i = i_start; i < i_end; i++) {
        const float *qi = ctx->qt + (size_t)i * (size_t)C;
        float max_s = -INFINITY;
        for (int j = 0; j < HW; j++) {
            float dot = i4_dot_f32(qi, ctx->kt + (size_t)j * (size_t)C, C) * scale;
            sc[j] = dot;
            if (dot > max_s) max_s = dot;
        }
        float sum_e = 0.0f;
        for (int j = 0; j < HW; j++) { sc[j] = expf(sc[j] - max_s); sum_e += sc[j]; }
        float inv = 1.0f / (sum_e + 1e-12f);
        for (int j = 0; j < HW; j++) sc[j] *= inv;
        for (int c = 0; c < C; c++) {
            const float *vc = ctx->v + (size_t)c * (size_t)HW;
            ctx->ao[(size_t)c * (size_t)HW + (size_t)i] = i4_dot_f32(sc, vc, HW);
        }
    }
    free(sc);
}

static int i4_vae_attn_forward(const I4VaeAttnBlock *ab, const float *x, int H, int W, float *out, I4ThreadPool *pool) {
    int C  = ab->ch;
    int HW = H * W;
    size_t N = (size_t)C * (size_t)HW;
    float *hn = (float *)i4_alloc64(N * sizeof(float));
    float *q  = (float *)i4_alloc64(N * sizeof(float));
    float *k  = (float *)i4_alloc64(N * sizeof(float));
    float *v  = (float *)i4_alloc64(N * sizeof(float));
    float *qt = (float *)i4_alloc64(N * sizeof(float));
    float *kt = (float *)i4_alloc64(N * sizeof(float));
    float *ao = (float *)i4_alloc64(N * sizeof(float));
    if (!hn || !q || !k || !v || !qt || !kt || !ao) {
        free(hn); free(q); free(k); free(v); free(qt); free(kt); free(ao);
        return -1;
    }

    i4_group_norm_chw(&ab->norm, x, H, W, hn, pool);
    if (i4_conv2d_chw(&ab->q, hn, H, W, q, pool) != 0 ||
        i4_conv2d_chw(&ab->k, hn, H, W, k, pool) != 0 ||
        i4_conv2d_chw(&ab->v, hn, H, W, v, pool) != 0) {
        free(hn); free(q); free(k); free(v); free(qt); free(kt); free(ao);
        return -1;
    }

    /* Transpose Q, K from [C, HW] to [HW, C] for contiguous SIMD dot products */
    for (int i = 0; i < HW; i++) {
        float *qr = qt + (size_t)i * (size_t)C;
        float *kr = kt + (size_t)i * (size_t)C;
        for (int c = 0; c < C; c++) {
            qr[c] = q[(size_t)c * (size_t)HW + (size_t)i];
            kr[c] = k[(size_t)c * (size_t)HW + (size_t)i];
        }
    }

    /* Single-head attention over spatial tokens (HW, C) parallelized across spatial positions */
    I4VaeAttnCtx actx;
    memset(&actx, 0, sizeof(actx));
    actx.qt    = qt;
    actx.kt    = kt;
    actx.v     = v;
    actx.ao    = ao;
    actx.C     = C;
    actx.HW    = HW;
    actx.scale = 1.0f / sqrtf((float)C);

    int nt = (pool && pool->n_threads > 1) ? pool->n_threads : 1;
    if (nt > 64) nt = 64;
    if (nt > HW) nt = HW;
    if ((size_t)HW * (size_t)HW * (size_t)C < 65536u) nt = 1;
    i4_pool_run(nt > 1 ? pool : NULL, nt, i4_vae_attn_worker_fn, &actx);
    int rc = 0;
    for (int t = 0; t < nt; t++) {
        if (actx.errs[t] != 0) rc = -1;
    }

    if (rc == 0) {
        if (i4_conv2d_chw(&ab->proj_out, ao, H, W, hn, pool) != 0) {
            rc = -1;
        } else {
            for (size_t i = 0; i < N; i++) out[i] = x[i] + hn[i];
        }
    }

    free(hn); free(q); free(k); free(v); free(qt); free(kt); free(ao);
    return rc;
}

static int i4_synth_conv2d(I4Conv2d *c, int in_ch, int out_ch, int k, I4Rng *rng, size_t *tb) {
    c->in_ch  = in_ch;
    c->out_ch = out_ch;
    c->k      = k;
    size_t nw = (size_t)out_ch * (size_t)in_ch * (size_t)k * (size_t)k;
    c->weight = (float *)i4_alloc64(nw * sizeof(float));
    c->bias   = (float *)i4_alloc64((size_t)out_ch * sizeof(float));
    if (!c->weight || !c->bias) return -1;
    float s = 0.5f / sqrtf((float)(in_ch * k * k));
    for (size_t i = 0; i < nw; i++) c->weight[i] = i4_rng_normal(rng) * s;
    if (i4_conv2d_pack_bf16(c) != 0) return -1;
    if (tb) *tb += (nw + (size_t)out_ch) * sizeof(float);
    return 0;
}

static int i4_synth_gn(I4GroupNorm *g, int ch, int groups, size_t *tb) {
    g->num_ch     = ch;
    g->num_groups = i4_effective_groups(ch, groups);
    g->weight     = i4_alloc_ones(ch, tb);
    g->bias       = (float *)i4_alloc64((size_t)ch * sizeof(float));
    if (!g->weight || !g->bias) return -1;
    if (tb) *tb += (size_t)ch * sizeof(float);
    return 0;
}

static int i4_synth_resblock(I4ResnetBlock *rb, int in_ch, int out_ch, int groups, I4Rng *rng, size_t *tb) {
    rb->in_ch  = in_ch;
    rb->out_ch = out_ch;
    rb->has_shortcut = (in_ch != out_ch);
    if (i4_synth_gn(&rb->norm1, in_ch, groups, tb) != 0 ||
        i4_synth_conv2d(&rb->conv1, in_ch, out_ch, 3, rng, tb) != 0 ||
        i4_synth_gn(&rb->norm2, out_ch, groups, tb) != 0 ||
        i4_synth_conv2d(&rb->conv2, out_ch, out_ch, 3, rng, tb) != 0) return -1;
    if (rb->has_shortcut) {
        if (i4_synth_conv2d(&rb->shortcut, in_ch, out_ch, 1, rng, tb) != 0) return -1;
    }
    return 0;
}

TriPiIdeogram4Vae *tripi_i4_vae_create_synthetic(
    const TriPiIdeogram4Config *cfg,
    uint64_t seed,
    int n_threads,
    char *err,
    size_t err_cap
) {
    if (!cfg || cfg->vae_ch <= 0 || cfg->ae_channels <= 0) {
        i4_set_err(err, err_cap, "invalid VAE config");
        return NULL;
    }
    if (cfg->ae_scale_factor != TRIPI_I4_DEFAULT_AE_SCALE) {
        i4_set_err(err, err_cap, "unsupported ae_scale_factor=%d (FLUX.2 KL VAE requires 8)", cfg->ae_scale_factor);
        return NULL;
    }
    TriPiIdeogram4Vae *vae = (TriPiIdeogram4Vae *)calloc(1, sizeof(*vae));
    if (!vae) return NULL;
    vae->cfg = *cfg;
    vae->n_threads = i4_auto_threads(n_threads);

    I4Rng rng;
    i4_rng_seed(&rng, seed ^ 0x56414534ULL);

    int ch = cfg->vae_ch;
    int ng = cfg->vae_num_groups;
    int block_in = ch * cfg->vae_ch_mult[3];

    if (i4_synth_conv2d(&vae->post_quant_conv, cfg->ae_channels, cfg->ae_channels, 1, &rng, &vae->weight_bytes) != 0 ||
        i4_synth_conv2d(&vae->conv_in, cfg->ae_channels, block_in, 3, &rng, &vae->weight_bytes) != 0 ||
        i4_synth_resblock(&vae->mid_block_1, block_in, block_in, ng, &rng, &vae->weight_bytes) != 0) {
        tripi_i4_vae_free(vae); return NULL;
    }
    vae->mid_attn_1.ch = block_in;
    if (i4_synth_gn(&vae->mid_attn_1.norm, block_in, ng, &vae->weight_bytes) != 0 ||
        i4_synth_conv2d(&vae->mid_attn_1.q, block_in, block_in, 1, &rng, &vae->weight_bytes) != 0 ||
        i4_synth_conv2d(&vae->mid_attn_1.k, block_in, block_in, 1, &rng, &vae->weight_bytes) != 0 ||
        i4_synth_conv2d(&vae->mid_attn_1.v, block_in, block_in, 1, &rng, &vae->weight_bytes) != 0 ||
        i4_synth_conv2d(&vae->mid_attn_1.proj_out, block_in, block_in, 1, &rng, &vae->weight_bytes) != 0 ||
        i4_synth_resblock(&vae->mid_block_2, block_in, block_in, ng, &rng, &vae->weight_bytes) != 0) {
        tripi_i4_vae_free(vae); return NULL;
    }

    for (int lv = 3; lv >= 0; lv--) {
        int block_out = ch * cfg->vae_ch_mult[lv];
        int nb = cfg->vae_num_res_blocks + 1;
        vae->up[lv].blocks = (I4ResnetBlock *)calloc((size_t)nb, sizeof(I4ResnetBlock));
        if (!vae->up[lv].blocks) { tripi_i4_vae_free(vae); return NULL; }
        vae->up[lv].n_blocks = nb;
        for (int b = 0; b < nb; b++) {
            if (i4_synth_resblock(&vae->up[lv].blocks[b], block_in, block_out, ng, &rng, &vae->weight_bytes) != 0) {
                tripi_i4_vae_free(vae); return NULL;
            }
            block_in = block_out;
        }
        if (lv != 0) {
            vae->up[lv].has_upsample = true;
            if (i4_synth_conv2d(&vae->up[lv].upsample_conv, block_in, block_in, 3, &rng, &vae->weight_bytes) != 0) {
                tripi_i4_vae_free(vae); return NULL;
            }
        }
    }

    if (i4_synth_gn(&vae->norm_out, block_in, ng, &vae->weight_bytes) != 0 ||
        i4_synth_conv2d(&vae->conv_out, block_in, 3, 3, &rng, &vae->weight_bytes) != 0) {
        tripi_i4_vae_free(vae); return NULL;
    }

    /* Synthetic FLUX.2 encoder blocks matching exact AutoencoderKLFlux2 topology */
    {
        int enc_in = ch * cfg->vae_ch_mult[0];
        if (i4_synth_conv2d(&vae->enc_conv_in, 3, enc_in, 3, &rng, &vae->weight_bytes) != 0) {
            tripi_i4_vae_free(vae); return NULL;
        }
        for (int lv = 0; lv < 4; lv++) {
            int enc_out = ch * cfg->vae_ch_mult[lv];
            int nb = cfg->vae_num_res_blocks;
            vae->down[lv].blocks = (I4ResnetBlock *)calloc((size_t)nb, sizeof(I4ResnetBlock));
            if (!vae->down[lv].blocks) { tripi_i4_vae_free(vae); return NULL; }
            vae->down[lv].n_blocks = nb;
            for (int b = 0; b < nb; b++) {
                if (i4_synth_resblock(&vae->down[lv].blocks[b], enc_in, enc_out, ng, &rng, &vae->weight_bytes) != 0) {
                    tripi_i4_vae_free(vae); return NULL;
                }
                enc_in = enc_out;
            }
            if (lv < 3) {
                vae->down[lv].has_downsample = true;
                if (i4_synth_conv2d(&vae->down[lv].downsample_conv, enc_in, enc_in, 3, &rng, &vae->weight_bytes) != 0) {
                    tripi_i4_vae_free(vae); return NULL;
                }
            }
        }
        vae->enc_mid_attn_1.ch = enc_in;
        if (i4_synth_resblock(&vae->enc_mid_block_1, enc_in, enc_in, ng, &rng, &vae->weight_bytes) != 0 ||
            i4_synth_gn(&vae->enc_mid_attn_1.norm, enc_in, ng, &vae->weight_bytes) != 0 ||
            i4_synth_conv2d(&vae->enc_mid_attn_1.q, enc_in, enc_in, 1, &rng, &vae->weight_bytes) != 0 ||
            i4_synth_conv2d(&vae->enc_mid_attn_1.k, enc_in, enc_in, 1, &rng, &vae->weight_bytes) != 0 ||
            i4_synth_conv2d(&vae->enc_mid_attn_1.v, enc_in, enc_in, 1, &rng, &vae->weight_bytes) != 0 ||
            i4_synth_conv2d(&vae->enc_mid_attn_1.proj_out, enc_in, enc_in, 1, &rng, &vae->weight_bytes) != 0 ||
            i4_synth_resblock(&vae->enc_mid_block_2, enc_in, enc_in, ng, &rng, &vae->weight_bytes) != 0 ||
            i4_synth_gn(&vae->enc_norm_out, enc_in, ng, &vae->weight_bytes) != 0 ||
            i4_synth_conv2d(&vae->enc_conv_out, enc_in, 2 * cfg->ae_channels, 3, &rng, &vae->weight_bytes) != 0 ||
            i4_synth_conv2d(&vae->quant_conv, 2 * cfg->ae_channels, 2 * cfg->ae_channels, 1, &rng, &vae->weight_bytes) != 0) {
            tripi_i4_vae_free(vae); return NULL;
        }
        vae->has_encoder = true;
    }

    vae->pool = i4_pool_create(vae->n_threads);
    return vae;
}

static const I4RawTensor *i4_find_vae_tensor(const I4WeightArchive *ar, const char *native_k, const char *diff_k) {
    const I4RawTensor *t = i4_archive_find(ar, native_k);
    if (!t && diff_k) t = i4_archive_find(ar, diff_k);
    return t;
}

static int i4_load_vae_conv2d(
    const I4WeightArchive *ar,
    const char *nk,
    const char *dk,
    int in_ch,
    int out_ch,
    int k,
    I4Conv2d *c,
    size_t *tb,
    char *err,
    size_t err_cap
) {
    char nkw[256], nkb[256], dkw[256], dkb[256];
    snprintf(nkw, sizeof(nkw), "%s.weight", nk);
    snprintf(nkb, sizeof(nkb), "%s.bias", nk);
    snprintf(dkw, sizeof(dkw), "%s.weight", dk ? dk : nk);
    snprintf(dkb, sizeof(dkb), "%s.bias", dk ? dk : nk);

    const I4RawTensor *tw = i4_find_vae_tensor(ar, nkw, dkw);
    const I4RawTensor *tbi = i4_find_vae_tensor(ar, nkb, dkb);
    if (!tw) { i4_set_err(err, err_cap, "missing VAE conv weight: %s / %s", nkw, dkw); return -1; }
    size_t nw = (size_t)out_ch * (size_t)in_ch * (size_t)k * (size_t)k;
    c->in_ch = in_ch; c->out_ch = out_ch; c->k = k;
    c->weight = i4_raw_to_f32(tw, nw);
    if (!c->weight) {
        i4_set_err(err, err_cap, "failed converting VAE conv weight %s / %s (expected %zu elems, out=%d in=%d k=%d)",
                   nkw, dkw, nw, out_ch, in_ch, k);
        return -1;
    }
    if (tbi) {
        c->bias = i4_raw_to_f32(tbi, (size_t)out_ch);
        if (!c->bias) {
            i4_set_err(err, err_cap, "failed converting VAE conv bias %s / %s (expected %d elems)",
                       nkb, dkb, out_ch);
            return -1;
        }
    }
    if (i4_conv2d_pack_bf16(c) != 0) {
        i4_set_err(err, err_cap, "OOM packing VAE conv BF16 weight %s / %s", nkw, dkw);
        return -1;
    }
    if (tb) *tb += (nw + (tbi ? (size_t)out_ch : 0u)) * sizeof(float);
    return 0;
}

static int i4_load_vae_gn(
    const I4WeightArchive *ar,
    const char *nk,
    const char *dk,
    int ch,
    int groups,
    I4GroupNorm *g,
    size_t *tb,
    char *err,
    size_t err_cap
) {
    char nkw[256], nkb[256], dkw[256], dkb[256];
    snprintf(nkw, sizeof(nkw), "%s.weight", nk);
    snprintf(nkb, sizeof(nkb), "%s.bias", nk);
    snprintf(dkw, sizeof(dkw), "%s.weight", dk ? dk : nk);
    snprintf(dkb, sizeof(dkb), "%s.bias", dk ? dk : nk);

    const I4RawTensor *tw = i4_find_vae_tensor(ar, nkw, dkw);
    const I4RawTensor *tbi = i4_find_vae_tensor(ar, nkb, dkb);
    if (!tw || !tbi) { i4_set_err(err, err_cap, "missing VAE group norm: %s / %s", nkw, dkw); return -1; }
    g->num_ch = ch;
    g->num_groups = i4_effective_groups(ch, groups);
    g->weight = i4_raw_to_f32(tw, (size_t)ch);
    g->bias   = i4_raw_to_f32(tbi, (size_t)ch);
    if (!g->weight || !g->bias) {
        i4_set_err(err, err_cap, "failed converting VAE group norm %s / %s (expected %d elems)", nkw, dkw, ch);
        return -1;
    }
    if (tb) *tb += (size_t)(2 * ch) * sizeof(float);
    return 0;
}

static int i4_load_vae_resblock(
    const I4WeightArchive *ar,
    const char *np,
    const char *dp,
    int in_ch,
    int out_ch,
    int groups,
    I4ResnetBlock *rb,
    size_t *tb,
    char *err,
    size_t err_cap
) {
    char n[256], d[256];
    rb->in_ch = in_ch; rb->out_ch = out_ch; rb->has_shortcut = (in_ch != out_ch);
    snprintf(n, sizeof(n), "%s.norm1", np); snprintf(d, sizeof(d), "%s.norm1", dp);
    if (i4_load_vae_gn(ar, n, d, in_ch, groups, &rb->norm1, tb, err, err_cap) != 0) return -1;
    snprintf(n, sizeof(n), "%s.conv1", np); snprintf(d, sizeof(d), "%s.conv1", dp);
    if (i4_load_vae_conv2d(ar, n, d, in_ch, out_ch, 3, &rb->conv1, tb, err, err_cap) != 0) return -1;
    snprintf(n, sizeof(n), "%s.norm2", np); snprintf(d, sizeof(d), "%s.norm2", dp);
    if (i4_load_vae_gn(ar, n, d, out_ch, groups, &rb->norm2, tb, err, err_cap) != 0) return -1;
    snprintf(n, sizeof(n), "%s.conv2", np); snprintf(d, sizeof(d), "%s.conv2", dp);
    if (i4_load_vae_conv2d(ar, n, d, out_ch, out_ch, 3, &rb->conv2, tb, err, err_cap) != 0) return -1;
    if (rb->has_shortcut) {
        snprintf(n, sizeof(n), "%s.nin_shortcut", np); snprintf(d, sizeof(d), "%s.conv_shortcut", dp);
        if (i4_load_vae_conv2d(ar, n, d, in_ch, out_ch, 1, &rb->shortcut, tb, err, err_cap) != 0) return -1;
    }
    return 0;
}

static bool i4_archive_has_encoder_prefix(const I4WeightArchive *ar) {
    for (size_t i = 0; i < ar->n_tensors; i++) {
        const char *name = ar->tensors[i].name;
        if (!name) continue;
        if (strncmp(name, "encoder.", 8u) == 0 ||
            strncmp(name, "quant_conv.", 11u) == 0) {
            return true;
        }
    }
    return false;
}

static int i4_load_vae_encoder(
    const I4WeightArchive *ar,
    TriPiIdeogram4Vae *vae,
    char *err,
    size_t err_cap
) {
    const TriPiIdeogram4Config *cfg = &vae->cfg;
    int ch = cfg->vae_ch;
    int ng = cfg->vae_num_groups;
    int enc_in = ch * cfg->vae_ch_mult[0];

    if (i4_load_vae_conv2d(ar, "encoder.conv_in", "encoder.conv_in",
                           3, enc_in, 3, &vae->enc_conv_in, &vae->weight_bytes, err, err_cap) != 0) {
        return -1;
    }

    for (int lv = 0; lv < 4; lv++) {
        int enc_out = ch * cfg->vae_ch_mult[lv];
        int nb = cfg->vae_num_res_blocks;
        vae->down[lv].blocks = (I4ResnetBlock *)calloc((size_t)nb, sizeof(I4ResnetBlock));
        if (!vae->down[lv].blocks) {
            i4_set_err(err, err_cap, "OOM allocating FLUX.2 VAE encoder down level %d", lv);
            return -1;
        }
        vae->down[lv].n_blocks = nb;
        for (int b = 0; b < nb; b++) {
            char np[128], dp[128];
            snprintf(np, sizeof(np), "encoder.down.%d.block.%d", lv, b);
            snprintf(dp, sizeof(dp), "encoder.down_blocks.%d.resnets.%d", lv, b);
            if (i4_load_vae_resblock(ar, np, dp, enc_in, enc_out, ng,
                                     &vae->down[lv].blocks[b], &vae->weight_bytes, err, err_cap) != 0) {
                return -1;
            }
            enc_in = enc_out;
        }
        if (lv < 3) {
            char np[128], dp[128];
            snprintf(np, sizeof(np), "encoder.down.%d.downsample.conv", lv);
            snprintf(dp, sizeof(dp), "encoder.down_blocks.%d.downsamplers.0.conv", lv);
            vae->down[lv].has_downsample = true;
            if (i4_load_vae_conv2d(ar, np, dp, enc_in, enc_in, 3,
                                   &vae->down[lv].downsample_conv, &vae->weight_bytes, err, err_cap) != 0) {
                return -1;
            }
        }
    }

    vae->enc_mid_attn_1.ch = enc_in;
    if (i4_load_vae_resblock(ar, "encoder.mid.block_1", "encoder.mid_block.resnets.0",
                             enc_in, enc_in, ng, &vae->enc_mid_block_1, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_gn(ar, "encoder.mid.attn_1.norm", "encoder.mid_block.attentions.0.group_norm",
                       enc_in, ng, &vae->enc_mid_attn_1.norm, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "encoder.mid.attn_1.q", "encoder.mid_block.attentions.0.to_q",
                           enc_in, enc_in, 1, &vae->enc_mid_attn_1.q, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "encoder.mid.attn_1.k", "encoder.mid_block.attentions.0.to_k",
                           enc_in, enc_in, 1, &vae->enc_mid_attn_1.k, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "encoder.mid.attn_1.v", "encoder.mid_block.attentions.0.to_v",
                           enc_in, enc_in, 1, &vae->enc_mid_attn_1.v, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "encoder.mid.attn_1.proj_out", "encoder.mid_block.attentions.0.to_out.0",
                           enc_in, enc_in, 1, &vae->enc_mid_attn_1.proj_out, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_resblock(ar, "encoder.mid.block_2", "encoder.mid_block.resnets.1",
                             enc_in, enc_in, ng, &vae->enc_mid_block_2, &vae->weight_bytes, err, err_cap) != 0) {
        return -1;
    }

    if (i4_load_vae_gn(ar, "encoder.norm_out", "encoder.conv_norm_out",
                       enc_in, ng, &vae->enc_norm_out, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "encoder.conv_out", "encoder.conv_out",
                           enc_in, 2 * cfg->ae_channels, 3, &vae->enc_conv_out, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "encoder.quant_conv", "quant_conv",
                           2 * cfg->ae_channels, 2 * cfg->ae_channels, 1,
                           &vae->quant_conv, &vae->weight_bytes, err, err_cap) != 0) {
        return -1;
    }

    vae->has_encoder = true;
    return 0;
}

TriPiIdeogram4Vae *tripi_i4_vae_load_ex(
    const char *path,
    const TriPiIdeogram4Config *cfg,
    int n_threads,
    bool require_encoder,
    char *err,
    size_t err_cap
) {
    TriPiIdeogram4Config local_cfg;
    if (!cfg) { tripi_i4_config_default(&local_cfg); cfg = &local_cfg; }
    if (cfg->ae_scale_factor != TRIPI_I4_DEFAULT_AE_SCALE) {
        i4_set_err(err, err_cap, "unsupported ae_scale_factor=%d (FLUX.2 KL VAE requires 8)", cfg->ae_scale_factor);
        return NULL;
    }
    I4WeightArchive *ar = i4_archive_open(path, err, err_cap);
    if (!ar) return NULL;

    TriPiIdeogram4Vae *vae = (TriPiIdeogram4Vae *)calloc(1, sizeof(*vae));
    if (!vae) { i4_archive_close(ar); return NULL; }
    vae->cfg = *cfg;
    vae->n_threads = i4_auto_threads(n_threads);

    int ch = cfg->vae_ch;
    int ng = cfg->vae_num_groups;
    int block_in = ch * cfg->vae_ch_mult[3];

    if (i4_find_vae_tensor(ar, "decoder.post_quant_conv.weight", "post_quant_conv.weight")) {
        if (i4_load_vae_conv2d(ar, "decoder.post_quant_conv", "post_quant_conv", cfg->ae_channels, cfg->ae_channels, 1, &vae->post_quant_conv, &vae->weight_bytes, err, err_cap) != 0) {
            goto fail;
        }
    }
    if (i4_load_vae_conv2d(ar, "decoder.conv_in", "decoder.conv_in", cfg->ae_channels, block_in, 3, &vae->conv_in, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_resblock(ar, "decoder.mid.block_1", "decoder.mid_block.resnets.0", block_in, block_in, ng, &vae->mid_block_1, &vae->weight_bytes, err, err_cap) != 0) {
        goto fail;
    }
    vae->mid_attn_1.ch = block_in;
    if (i4_load_vae_gn(ar, "decoder.mid.attn_1.norm", "decoder.mid_block.attentions.0.group_norm", block_in, ng, &vae->mid_attn_1.norm, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "decoder.mid.attn_1.q", "decoder.mid_block.attentions.0.to_q", block_in, block_in, 1, &vae->mid_attn_1.q, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "decoder.mid.attn_1.k", "decoder.mid_block.attentions.0.to_k", block_in, block_in, 1, &vae->mid_attn_1.k, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "decoder.mid.attn_1.v", "decoder.mid_block.attentions.0.to_v", block_in, block_in, 1, &vae->mid_attn_1.v, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "decoder.mid.attn_1.proj_out", "decoder.mid_block.attentions.0.to_out.0", block_in, block_in, 1, &vae->mid_attn_1.proj_out, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_resblock(ar, "decoder.mid.block_2", "decoder.mid_block.resnets.1", block_in, block_in, ng, &vae->mid_block_2, &vae->weight_bytes, err, err_cap) != 0) {
        goto fail;
    }

    for (int lv = 3; lv >= 0; lv--) {
        int diff_idx = 3 - lv;
        int block_out = ch * cfg->vae_ch_mult[lv];
        int nb = cfg->vae_num_res_blocks + 1;
        vae->up[lv].blocks = (I4ResnetBlock *)calloc((size_t)nb, sizeof(I4ResnetBlock));
        if (!vae->up[lv].blocks) goto fail;
        vae->up[lv].n_blocks = nb;
        for (int b = 0; b < nb; b++) {
            char np[128], dp[128];
            snprintf(np, sizeof(np), "decoder.up.%d.block.%d", lv, b);
            snprintf(dp, sizeof(dp), "decoder.up_blocks.%d.resnets.%d", diff_idx, b);
            if (i4_load_vae_resblock(ar, np, dp, block_in, block_out, ng, &vae->up[lv].blocks[b], &vae->weight_bytes, err, err_cap) != 0) goto fail;
            block_in = block_out;
        }
        if (lv != 0) {
            char np[128], dp[128];
            snprintf(np, sizeof(np), "decoder.up.%d.upsample.conv", lv);
            snprintf(dp, sizeof(dp), "decoder.up_blocks.%d.upsamplers.0.conv", diff_idx);
            vae->up[lv].has_upsample = true;
            if (i4_load_vae_conv2d(ar, np, dp, block_in, block_in, 3, &vae->up[lv].upsample_conv, &vae->weight_bytes, err, err_cap) != 0) goto fail;
        }
    }

    if (i4_load_vae_gn(ar, "decoder.norm_out", "decoder.conv_norm_out", block_in, ng, &vae->norm_out, &vae->weight_bytes, err, err_cap) != 0 ||
        i4_load_vae_conv2d(ar, "decoder.conv_out", "decoder.conv_out", block_in, 3, 3, &vae->conv_out, &vae->weight_bytes, err, err_cap) != 0) {
        goto fail;
    }

    /* Optional AutoencoderKLFlux2 batch-norm latent stats (bn.running_mean / bn.running_var, eps=1e-4) */
    {
        const I4RawTensor *t_bm = i4_archive_find(ar, "bn.running_mean");
        const I4RawTensor *t_bv = i4_archive_find(ar, "bn.running_var");
        if ((t_bm != NULL) != (t_bv != NULL)) {
            i4_set_err(err, err_cap, "incomplete VAE batch-norm pair (bn.running_mean / bn.running_var)");
            goto fail;
        }
        if (t_bm && t_bv) {
            if (cfg->in_channels <= 0) {
                i4_set_err(err, err_cap, "invalid in_channels=%d for VAE batch-norm", cfg->in_channels);
                goto fail;
            }
            float *bm = i4_raw_to_f32(t_bm, (size_t)cfg->in_channels);
            float *bv = i4_raw_to_f32(t_bv, (size_t)cfg->in_channels);
            if (!bm || !bv) {
                free(bm);
                free(bv);
                i4_set_err(err, err_cap, "failed to load VAE bn.running_mean / bn.running_var");
                goto fail;
            }
            for (int c = 0; c < cfg->in_channels; c++) {
                if (!isfinite(bm[c]) || !isfinite(bv[c]) || bv[c] < 0.0f) {
                    i4_set_err(err, err_cap, "invalid VAE batch-norm stats at channel %d (mean=%g var=%g)",
                               c, bm[c], bv[c]);
                    free(bm);
                    free(bv);
                    goto fail;
                }
                bv[c] = sqrtf(bv[c] + 1e-4f);
            }
            vae->bn_mean = bm;
            vae->bn_std  = bv;
            vae->bn_channels = cfg->in_channels;
            vae->weight_bytes += 2u * (size_t)cfg->in_channels * sizeof(float);
        }
    }

    /* FLUX.2 encoder.* + quant_conv.* weights (fail closed if required or partial/corrupt) */
    if (i4_archive_has_encoder_prefix(ar)) {
        if (i4_load_vae_encoder(ar, vae, err, err_cap) != 0) {
            goto fail;
        }
    } else if (require_encoder) {
        i4_set_err(err, err_cap,
                   "FLUX.2 VAE checkpoint '%s' omits required encoder.* / quant_conv.* weights",
                   path ? path : "");
        goto fail;
    }

    i4_archive_close(ar);
    vae->pool = i4_pool_create(vae->n_threads);
    return vae;

fail:
    i4_archive_close(ar);
    tripi_i4_vae_free(vae);
    return NULL;
}

TriPiIdeogram4Vae *tripi_i4_vae_load(
    const char *path,
    const TriPiIdeogram4Config *cfg,
    int n_threads,
    char *err,
    size_t err_cap
) {
    return tripi_i4_vae_load_ex(path, cfg, n_threads, false, err, err_cap);
}

bool tripi_i4_vae_has_encoder(const TriPiIdeogram4Vae *vae) {
    return vae != NULL && vae->has_encoder;
}

bool tripi_i4_vae_has_bn(const TriPiIdeogram4Vae *vae) {
    return vae != NULL && vae->bn_mean != NULL && vae->bn_std != NULL && vae->bn_channels > 0;
}

int tripi_i4_vae_encode(
    const TriPiIdeogram4Vae *vae,
    const float *rgb_chw_f32,
    int height,
    int width,
    float *out_latents_chw,
    char *err,
    size_t err_cap
) {
    if (!vae || !rgb_chw_f32 || !out_latents_chw || height <= 0 || width <= 0) {
        i4_set_err(err, err_cap, "invalid arguments to tripi_i4_vae_encode");
        return -1;
    }
    if (!vae->has_encoder) {
        i4_set_err(err, err_cap,
                   "FLUX.2 VAE encoder weights not loaded (checkpoint omits encoder.* weights)");
        return -1;
    }
    if ((height % TRIPI_I4_DEFAULT_AE_SCALE) != 0 || (width % TRIPI_I4_DEFAULT_AE_SCALE) != 0) {
        i4_set_err(err, err_cap,
                   "FLUX.2 VAE encode requires height (%d) and width (%d) divisible by %d",
                   height, width, TRIPI_I4_DEFAULT_AE_SCALE);
        return -1;
    }

    int H = height;
    int W = width;
    int z_ch = vae->cfg.ae_channels;
    int cur_ch = vae->cfg.vae_ch * vae->cfg.vae_ch_mult[0];

    float *h = (float *)i4_alloc64((size_t)cur_ch * (size_t)H * (size_t)W * sizeof(float));
    if (!h) { i4_set_err(err, err_cap, "OOM allocating FLUX.2 encoder conv_in buffer"); return -1; }
    if (i4_conv2d_chw(&vae->enc_conv_in, rgb_chw_f32, H, W, h, vae->pool) != 0) {
        free(h);
        i4_set_err(err, err_cap, "FLUX.2 encoder conv_in failed");
        return -1;
    }

    for (int lv = 0; lv < 4; lv++) {
        for (int b = 0; b < vae->down[lv].n_blocks; b++) {
            const I4ResnetBlock *rb = &vae->down[lv].blocks[b];
            float *nxt = (float *)i4_alloc64((size_t)rb->out_ch * (size_t)H * (size_t)W * sizeof(float));
            if (!nxt || i4_resblock_forward(rb, h, H, W, nxt, vae->pool) != 0) {
                free(nxt); free(h);
                i4_set_err(err, err_cap, "FLUX.2 encoder down_blocks.%d.resnets.%d failed", lv, b);
                return -1;
            }
            free(h);
            h = nxt;
            cur_ch = rb->out_ch;
        }
        if (vae->down[lv].has_downsample) {
            int H2 = H / 2;
            int W2 = W / 2;
            float *down = (float *)i4_alloc64((size_t)cur_ch * (size_t)H2 * (size_t)W2 * sizeof(float));
            if (!down || i4_conv2d_downsample2x_chw(&vae->down[lv].downsample_conv, h, H, W, down, vae->pool) != 0) {
                free(down); free(h);
                i4_set_err(err, err_cap, "FLUX.2 encoder down_blocks.%d.downsamplers.0 failed", lv);
                return -1;
            }
            free(h);
            h = down;
            H = H2;
            W = W2;
        }
    }

    /* Mid block */
    float *tmp = (float *)i4_alloc64((size_t)cur_ch * (size_t)H * (size_t)W * sizeof(float));
    if (!tmp) { free(h); i4_set_err(err, err_cap, "OOM allocating FLUX.2 encoder mid buffer"); return -1; }
    if (i4_resblock_forward(&vae->enc_mid_block_1, h, H, W, tmp, vae->pool) != 0 ||
        i4_vae_attn_forward(&vae->enc_mid_attn_1, tmp, H, W, h, vae->pool) != 0 ||
        i4_resblock_forward(&vae->enc_mid_block_2, h, H, W, tmp, vae->pool) != 0) {
        free(h); free(tmp);
        i4_set_err(err, err_cap, "FLUX.2 encoder mid_block failed");
        return -1;
    }
    free(h);
    h = tmp;

    /* Head: conv_norm_out -> SiLU -> conv_out (2*z_ch) -> quant_conv (2*z_ch) -> posterior mean mu (first z_ch) */
    size_t lhw = (size_t)H * (size_t)W;
    size_t fn  = (size_t)cur_ch * lhw;
    float *h_norm  = (float *)i4_alloc64(fn * sizeof(float));
    float *moments = (float *)i4_alloc64((size_t)(2 * z_ch) * lhw * sizeof(float));
    float *qout    = (float *)i4_alloc64((size_t)(2 * z_ch) * lhw * sizeof(float));
    if (!h_norm || !moments || !qout) {
        free(h_norm); free(moments); free(qout); free(h);
        i4_set_err(err, err_cap, "OOM allocating FLUX.2 encoder output buffers");
        return -1;
    }

    i4_group_norm_chw(&vae->enc_norm_out, h, H, W, h_norm, vae->pool);
    free(h);
    for (size_t i = 0; i < fn; i++) h_norm[i] = i4_silu(h_norm[i]);

    if (i4_conv2d_chw(&vae->enc_conv_out, h_norm, H, W, moments, vae->pool) != 0) {
        free(h_norm); free(moments); free(qout);
        i4_set_err(err, err_cap, "FLUX.2 encoder conv_out failed");
        return -1;
    }
    free(h_norm);

    if (i4_conv2d_chw(&vae->quant_conv, moments, H, W, qout, vae->pool) != 0) {
        free(moments); free(qout);
        i4_set_err(err, err_cap, "FLUX.2 encoder quant_conv failed");
        return -1;
    }
    free(moments);

    /* Take posterior mean mu (first ae_channels of 2*ae_channels) */
    memcpy(out_latents_chw, qout, (size_t)z_ch * lhw * sizeof(float));
    free(qout);
    return 0;
}

int tripi_i4_vae_normalize_latents(
    const TriPiIdeogram4Vae *vae,
    const float *latents_chw,
    int lat_h,
    int lat_w,
    float *out_tokens
) {
    if (!vae || !latents_chw || !out_tokens || lat_h <= 0 || lat_w <= 0) return -1;
    int ps = vae->cfg.patch_size;
    int ae_ch = vae->cfg.ae_channels;
    int IC = vae->cfg.in_channels;
    if (ps <= 0 || (lat_h % ps) != 0 || (lat_w % ps) != 0 || IC != ae_ch * ps * ps) return -1;
    int grid_h = lat_h / ps;
    int grid_w = lat_w / ps;

    tripi_i4_latent_patchify(latents_chw, ae_ch, grid_h, grid_w, ps, out_tokens);

    if (vae->bn_mean && vae->bn_std && vae->bn_channels == IC) {
        /* AutoencoderKLFlux2 BN channel order is c * (ps*ps) + ph * ps + pw,
         * while token layout is (ph * ps + pw) * ae_ch + c. */
        for (int gh = 0; gh < grid_h; gh++) {
            for (int gw = 0; gw < grid_w; gw++) {
                float *row = out_tokens + (size_t)(gh * grid_w + gw) * (size_t)IC;
                for (int ph = 0; ph < ps; ph++) {
                    for (int pw = 0; pw < ps; pw++) {
                        int tok_base = (ph * ps + pw) * ae_ch;
                        for (int c = 0; c < ae_ch; c++) {
                            int bn_idx = c * (ps * ps) + ph * ps + pw;
                            row[tok_base + c] = (row[tok_base + c] - vae->bn_mean[bn_idx])
                                              / vae->bn_std[bn_idx];
                        }
                    }
                }
            }
        }
    } else if (IC == 128) {
        int num_tok = grid_h * grid_w;
        for (int t = 0; t < num_tok; t++) {
            float *row = out_tokens + (size_t)t * 128u;
            for (int c = 0; c < 128; c++) {
                row[c] = (row[c] - TRIPI_I4_LATENT_SHIFT[c]) / TRIPI_I4_LATENT_SCALE[c];
            }
        }
    }
    return 0;
}

int tripi_i4_vae_denormalize_latents(
    const TriPiIdeogram4Vae *vae,
    const float *tokens,
    int grid_h,
    int grid_w,
    float *out_latents_chw
) {
    if (!vae || !tokens || !out_latents_chw || grid_h <= 0 || grid_w <= 0) return -1;
    int ps = vae->cfg.patch_size;
    int ae_ch = vae->cfg.ae_channels;
    int IC = vae->cfg.in_channels;
    if (ps <= 0 || IC != ae_ch * ps * ps) return -1;

    if (vae->bn_mean && vae->bn_std && vae->bn_channels == IC) {
        int lat_h = grid_h * ps;
        int lat_w = grid_w * ps;
        for (int gh = 0; gh < grid_h; gh++) {
            for (int gw = 0; gw < grid_w; gw++) {
                const float *row = tokens + (size_t)(gh * grid_w + gw) * (size_t)IC;
                for (int ph = 0; ph < ps; ph++) {
                    for (int pw = 0; pw < ps; pw++) {
                        int y = gh * ps + ph;
                        int x = gw * ps + pw;
                        int tok_base = (ph * ps + pw) * ae_ch;
                        for (int c = 0; c < ae_ch; c++) {
                            int bn_idx = c * (ps * ps) + ph * ps + pw;
                            float v = row[tok_base + c] * vae->bn_std[bn_idx] + vae->bn_mean[bn_idx];
                            out_latents_chw[((size_t)c * (size_t)lat_h + (size_t)y) * (size_t)lat_w + (size_t)x] = v;
                        }
                    }
                }
            }
        }
        return 0;
    }
    tripi_i4_latent_unpatchify(tokens, ae_ch, grid_h, grid_w, ps, true, out_latents_chw);
    return 0;
}

int tripi_i4_vae_norm_latents_chw(
    const TriPiIdeogram4Vae *vae,
    const float *latents_in_chw,
    int lat_h,
    int lat_w,
    float *latents_out_chw
) {
    if (!vae || !latents_in_chw || !latents_out_chw || lat_h <= 0 || lat_w <= 0) return -1;
    int ps = vae->cfg.patch_size;
    int ae_ch = vae->cfg.ae_channels;
    int IC = vae->cfg.in_channels;
    if (ps <= 0 || (lat_h % ps) != 0 || (lat_w % ps) != 0 || IC != ae_ch * ps * ps) return -1;
    int grid_h = lat_h / ps;
    int grid_w = lat_w / ps;

    if (vae->bn_mean && vae->bn_std && vae->bn_channels == IC) {
        for (int gh = 0; gh < grid_h; gh++) {
            for (int gw = 0; gw < grid_w; gw++) {
                for (int ph = 0; ph < ps; ph++) {
                    for (int pw = 0; pw < ps; pw++) {
                        int y = gh * ps + ph;
                        int x = gw * ps + pw;
                        for (int c = 0; c < ae_ch; c++) {
                            size_t idx = ((size_t)c * (size_t)lat_h + (size_t)y) * (size_t)lat_w + (size_t)x;
                            int bn_idx = c * (ps * ps) + ph * ps + pw;
                            latents_out_chw[idx] = (latents_in_chw[idx] - vae->bn_mean[bn_idx])
                                                 / vae->bn_std[bn_idx];
                        }
                    }
                }
            }
        }
    } else if (IC == 128) {
        for (int gh = 0; gh < grid_h; gh++) {
            for (int gw = 0; gw < grid_w; gw++) {
                for (int ph = 0; ph < ps; ph++) {
                    for (int pw = 0; pw < ps; pw++) {
                        int y = gh * ps + ph;
                        int x = gw * ps + pw;
                        int tok_base = (ph * ps + pw) * ae_ch;
                        for (int c = 0; c < ae_ch; c++) {
                            size_t idx = ((size_t)c * (size_t)lat_h + (size_t)y) * (size_t)lat_w + (size_t)x;
                            latents_out_chw[idx] = (latents_in_chw[idx] - TRIPI_I4_LATENT_SHIFT[tok_base + c])
                                                 / TRIPI_I4_LATENT_SCALE[tok_base + c];
                        }
                    }
                }
            }
        }
    } else {
        memcpy(latents_out_chw, latents_in_chw, (size_t)ae_ch * (size_t)lat_h * (size_t)lat_w * sizeof(float));
    }
    return 0;
}

int tripi_i4_vae_denorm_latents_chw(
    const TriPiIdeogram4Vae *vae,
    const float *latents_in_chw,
    int lat_h,
    int lat_w,
    float *latents_out_chw
) {
    if (!vae || !latents_in_chw || !latents_out_chw || lat_h <= 0 || lat_w <= 0) return -1;
    int ps = vae->cfg.patch_size;
    int ae_ch = vae->cfg.ae_channels;
    int IC = vae->cfg.in_channels;
    if (ps <= 0 || (lat_h % ps) != 0 || (lat_w % ps) != 0 || IC != ae_ch * ps * ps) return -1;
    int grid_h = lat_h / ps;
    int grid_w = lat_w / ps;

    if (vae->bn_mean && vae->bn_std && vae->bn_channels == IC) {
        for (int gh = 0; gh < grid_h; gh++) {
            for (int gw = 0; gw < grid_w; gw++) {
                for (int ph = 0; ph < ps; ph++) {
                    for (int pw = 0; pw < ps; pw++) {
                        int y = gh * ps + ph;
                        int x = gw * ps + pw;
                        for (int c = 0; c < ae_ch; c++) {
                            size_t idx = ((size_t)c * (size_t)lat_h + (size_t)y) * (size_t)lat_w + (size_t)x;
                            int bn_idx = c * (ps * ps) + ph * ps + pw;
                            latents_out_chw[idx] = latents_in_chw[idx] * vae->bn_std[bn_idx]
                                                 + vae->bn_mean[bn_idx];
                        }
                    }
                }
            }
        }
    } else if (IC == 128) {
        for (int gh = 0; gh < grid_h; gh++) {
            for (int gw = 0; gw < grid_w; gw++) {
                for (int ph = 0; ph < ps; ph++) {
                    for (int pw = 0; pw < ps; pw++) {
                        int y = gh * ps + ph;
                        int x = gw * ps + pw;
                        int tok_base = (ph * ps + pw) * ae_ch;
                        for (int c = 0; c < ae_ch; c++) {
                            size_t idx = ((size_t)c * (size_t)lat_h + (size_t)y) * (size_t)lat_w + (size_t)x;
                            latents_out_chw[idx] = latents_in_chw[idx] * TRIPI_I4_LATENT_SCALE[tok_base + c]
                                                 + TRIPI_I4_LATENT_SHIFT[tok_base + c];
                        }
                    }
                }
            }
        }
    } else {
        memcpy(latents_out_chw, latents_in_chw, (size_t)ae_ch * (size_t)lat_h * (size_t)lat_w * sizeof(float));
    }
    return 0;
}

int tripi_i4_vae_decode(
    const TriPiIdeogram4Vae *vae,
    const float *latents_chw,
    int lat_h,
    int lat_w,
    float *out_rgb_f32,
    uint8_t *out_rgb_u8,
    char *err,
    size_t err_cap
) {
    if (!vae || !latents_chw || lat_h <= 0 || lat_w <= 0) {
        i4_set_err(err, err_cap, "invalid vae_decode arguments");
        return -1;
    }
    int H = lat_h, W = lat_w;
    int z_ch = vae->cfg.ae_channels;
    int cur_ch = vae->cfg.vae_ch * vae->cfg.vae_ch_mult[3];

    const float *conv_in_src = latents_chw;
    float *z_pq = NULL;
    if (vae->post_quant_conv.weight) {
        z_pq = (float *)i4_alloc64((size_t)z_ch * (size_t)H * (size_t)W * sizeof(float));
        if (!z_pq) return -1;
        if (i4_conv2d_chw(&vae->post_quant_conv, latents_chw, H, W, z_pq, vae->pool) != 0) {
            free(z_pq); return -1;
        }
        conv_in_src = z_pq;
    }
    float *h    = (float *)i4_alloc64((size_t)cur_ch * (size_t)H * (size_t)W * sizeof(float));
    float *tmp  = (float *)i4_alloc64((size_t)cur_ch * (size_t)H * (size_t)W * sizeof(float));
    if (!h || !tmp) { free(z_pq); free(h); free(tmp); return -1; }

    if (i4_conv2d_chw(&vae->conv_in, conv_in_src, H, W, h, vae->pool) != 0) {
        free(z_pq); free(h); free(tmp); return -1;
    }
    free(z_pq);

    if (i4_resblock_forward(&vae->mid_block_1, h, H, W, tmp, vae->pool) != 0 ||
        i4_vae_attn_forward(&vae->mid_attn_1, tmp, H, W, h, vae->pool) != 0 ||
        i4_resblock_forward(&vae->mid_block_2, h, H, W, tmp, vae->pool) != 0) {
        free(h); free(tmp); return -1;
    }
    free(h);
    h = tmp;

    for (int lv = 3; lv >= 0; lv--) {
        for (int b = 0; b < vae->up[lv].n_blocks; b++) {
            const I4ResnetBlock *rb = &vae->up[lv].blocks[b];
            float *nxt = (float *)i4_alloc64((size_t)rb->out_ch * (size_t)H * (size_t)W * sizeof(float));
            if (!nxt || i4_resblock_forward(rb, h, H, W, nxt, vae->pool) != 0) {
                free(nxt); free(h); return -1;
            }
            free(h);
            h = nxt;
            cur_ch = rb->out_ch;
        }
        if (vae->up[lv].has_upsample) {
            int H2 = H * 2, W2 = W * 2;
            float *up_nn   = (float *)i4_alloc64((size_t)cur_ch * (size_t)H2 * (size_t)W2 * sizeof(float));
            float *up_conv = (float *)i4_alloc64((size_t)cur_ch * (size_t)H2 * (size_t)W2 * sizeof(float));
            if (!up_nn || !up_conv) { free(up_nn); free(up_conv); free(h); return -1; }
            i4_upsample_2x_nearest(h, cur_ch, H, W, up_nn);
            free(h);
            if (i4_conv2d_chw(&vae->up[lv].upsample_conv, up_nn, H2, W2, up_conv, vae->pool) != 0) {
                free(up_nn); free(up_conv); return -1;
            }
            free(up_nn);
            h = up_conv;
            H = H2; W = W2;
        }
    }

    size_t fn = (size_t)cur_ch * (size_t)H * (size_t)W;
    float *h_norm = (float *)i4_alloc64(fn * sizeof(float));
    float *rgb    = (float *)i4_alloc64((size_t)3 * (size_t)H * (size_t)W * sizeof(float));
    if (!h_norm || !rgb) { free(h_norm); free(rgb); free(h); return -1; }

    i4_group_norm_chw(&vae->norm_out, h, H, W, h_norm, vae->pool);
    free(h);
    for (size_t i = 0; i < fn; i++) h_norm[i] = i4_silu(h_norm[i]);
    if (i4_conv2d_chw(&vae->conv_out, h_norm, H, W, rgb, vae->pool) != 0) {
        free(h_norm); free(rgb); return -1;
    }
    free(h_norm);

    size_t hw = (size_t)H * (size_t)W;
    for (size_t i = 0; i < 3 * hw; i++) {
        float v = rgb[i];
        if (v < -1.0f) v = -1.0f;
        if (v >  1.0f) v =  1.0f;
        rgb[i] = v;
    }
    if (out_rgb_f32) memcpy(out_rgb_f32, rgb, 3 * hw * sizeof(float));
    if (out_rgb_u8) {
        for (size_t p = 0; p < hw; p++) {
            for (int c = 0; c < 3; c++) {
                float v = (rgb[(size_t)c * hw + p] + 1.0f) * 127.5f;
                int iv = (int)lroundf(v);
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                out_rgb_u8[p * 3 + (size_t)c] = (uint8_t)iv;
            }
        }
    }
    free(rgb);
    return 0;
}

/* =========================================================================
 * 11. End-to-End Ideogram 4 Pipeline (Denoise + VAE Decode + PNG)
 * ========================================================================= */

struct TriPiIdeogram4 {
    TriPiIdeogram4Config cfg;
    TriPiIdeogram4Dit   *cond_dit;
    TriPiIdeogram4Dit   *uncond_dit;
    TriPiIdeogram4Vae   *vae;
};

TriPiIdeogram4 *tripi_i4_pipeline_create(
    const TriPiIdeogram4Config *cfg,
    TriPiIdeogram4Dit *cond_dit,
    TriPiIdeogram4Dit *uncond_dit,
    TriPiIdeogram4Vae *vae
) {
    if (!cfg || !cond_dit || !vae) return NULL;
    TriPiIdeogram4 *pipe = (TriPiIdeogram4 *)calloc(1, sizeof(*pipe));
    if (!pipe) return NULL;
    pipe->cfg        = *cfg;
    pipe->cond_dit   = cond_dit;
    pipe->uncond_dit = uncond_dit;
    pipe->vae        = vae;
    return pipe;
}

static bool i4_path_is_dir(const char *p) {
    struct stat st;
    return (p && p[0] && stat(p, &st) == 0 && S_ISDIR(st.st_mode));
}

static bool i4_path_is_file(const char *p) {
    struct stat st;
    return (p && p[0] && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

static char *i4_read_file_text(const char *path, size_t *out_len) {
    if (out_len) *out_len = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || sz > 16L * 1024L * 1024L) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = (sz > 0) ? fread(buf, 1, (size_t)sz, fp) : 0u;
    fclose(fp);
    buf[nr] = '\0';
    if (out_len) *out_len = nr;
    return buf;
}

bool tripi_i4_is_model_dir(const char *path) {
    if (!i4_path_is_dir(path)) return false;
    char buf[1024];

    /* Check model_index.json FIRST so real ideogram-4-nf4 (which contains Ideogram4Pipeline
     * AND text_encoder/model.safetensors) is recognized while Anima/Cosmos dirs are excluded. */
    snprintf(buf, sizeof(buf), "%s/model_index.json", path);
    if (i4_path_is_file(buf)) {
        size_t len = 0;
        char *txt = i4_read_file_text(buf, &len);
        if (txt) {
            bool is_anima = (strstr(txt, "Anima") != NULL || strstr(txt, "anima") != NULL ||
                             strstr(txt, "Cosmos") != NULL);
            bool is_i4    = (!is_anima && (strstr(txt, "Ideogram4") != NULL || strstr(txt, "ideogram4") != NULL));
            free(txt);
            if (is_anima) return false;
            if (is_i4) return true;
        }
    }

    snprintf(buf, sizeof(buf), "%s/ideogram4_config.json", path);
    if (i4_path_is_file(buf)) return true;

    /* Explicitly exclude Anima model directories without Ideogram4Pipeline metadata. */
    static const char *ANIMA_EXCL[] = {
        "%s/Anima-Gem-2.9B-v3.safetensors",
        "%s/Anima-Gem-2.9B-v2.safetensors",
        "%s/Anima-Gem-2.9B-v1.1.safetensors",
        "%s/Anima-Gem-2.9B-v1.safetensors",
    };
    for (size_t i = 0; i < sizeof(ANIMA_EXCL) / sizeof(ANIMA_EXCL[0]); i++) {
        snprintf(buf, sizeof(buf), ANIMA_EXCL[i], path);
        if (i4_path_is_file(buf)) return false;
    }
    snprintf(buf, sizeof(buf), "%s/diffusers_merged/text_encoder/model.safetensors", path);
    if (i4_path_is_file(buf)) return false;
    snprintf(buf, sizeof(buf), "%s/text_encoder/model.safetensors", path);
    if (i4_path_is_file(buf)) return false;
    snprintf(buf, sizeof(buf), "%s/llm_adapter", path);
    if (i4_path_is_dir(buf) || i4_path_is_file(buf)) return false;

    snprintf(buf, sizeof(buf), "%s/transformer/config.json", path);
    if (i4_path_is_file(buf)) {
        size_t len = 0;
        char *txt = i4_read_file_text(buf, &len);
        if (txt) {
            bool is_i4 = (strstr(txt, "Ideogram4") != NULL || strstr(txt, "ideogram4") != NULL ||
                          strstr(txt, "\"adaln_dim\"") != NULL);
            free(txt);
            if (is_i4) return true;
        }
    }

    /* Require Ideogram 4-specific unconditional_transformer/ alongside transformer/ + vae/. */
    char p_tr[1024], p_uncond[1024], p_vae[1024];
    snprintf(p_tr, sizeof(p_tr), "%s/transformer", path);
    snprintf(p_uncond, sizeof(p_uncond), "%s/unconditional_transformer", path);
    snprintf(p_vae, sizeof(p_vae), "%s/vae/diffusion_pytorch_model.safetensors", path);
    if ((i4_path_is_dir(p_tr) || i4_path_is_file(p_tr)) &&
        (i4_path_is_dir(p_uncond) || i4_path_is_file(p_uncond)) &&
        i4_path_is_file(p_vae)) {
        return true;
    }
    return false;
}

static int i4_json_read_pos_i32(const TriPiJson *j, const char *key, int *dst) {
    const TriPiJson *el = tripi_json_get(j, key);
    if (!el) return 0;
    if (el->type != TRIPI_JSON_NUMBER || !isfinite(el->v.num)) return -1;
    double dv = el->v.num;
    if (dv < 1.0 || dv > (double)INT32_MAX || floor(dv) != dv) return -1;
    *dst = (int)dv;
    return 0;
}

static int i4_apply_json_cfg(const TriPiJson *j, TriPiIdeogram4Config *cfg) {
    if (!j || j->type != TRIPI_JSON_OBJECT || !cfg) return -1;
    if (i4_json_read_pos_i32(j, "emb_dim", &cfg->emb_dim) != 0 ||
        i4_json_read_pos_i32(j, "num_layers", &cfg->num_layers) != 0 ||
        i4_json_read_pos_i32(j, "num_heads", &cfg->num_heads) != 0 ||
        i4_json_read_pos_i32(j, "intermediate_size", &cfg->intermediate_size) != 0 ||
        i4_json_read_pos_i32(j, "adaln_dim", &cfg->adaln_dim) != 0 ||
        i4_json_read_pos_i32(j, "ae_channels", &cfg->ae_channels) != 0 ||
        i4_json_read_pos_i32(j, "patch_size", &cfg->patch_size) != 0 ||
        i4_json_read_pos_i32(j, "ae_scale_factor", &cfg->ae_scale_factor) != 0 ||
        i4_json_read_pos_i32(j, "qwen_hidden_size", &cfg->qwen_hidden_size) != 0 ||
        i4_json_read_pos_i32(j, "num_activation_layers", &cfg->num_activation_layers) != 0 ||
        i4_json_read_pos_i32(j, "max_text_tokens", &cfg->max_text_tokens) != 0 ||
        i4_json_read_pos_i32(j, "vae_ch", &cfg->vae_ch) != 0 ||
        i4_json_read_pos_i32(j, "vae_num_res_blocks", &cfg->vae_num_res_blocks) != 0 ||
        i4_json_read_pos_i32(j, "vae_num_groups", &cfg->vae_num_groups) != 0) {
        return -1;
    }
    if (tripi_json_get(j, "rope_theta")) {
        double rt = tripi_json_get_num(j, "rope_theta", -1.0);
        if (!isfinite(rt) || rt <= 0.0) return -1;
        cfg->rope_theta = rt;
    }
    if (tripi_json_get(j, "norm_eps")) {
        double eps = tripi_json_get_num(j, "norm_eps", -1.0);
        if (!isfinite(eps) || eps <= 0.0) return -1;
        cfg->norm_eps = (float)eps;
    }
    const TriPiJson *jm = tripi_json_get(j, "mrope_section");
    if (jm && jm->type == TRIPI_JSON_ARRAY && tripi_json_len(jm) == 3) {
        for (int k = 0; k < 3; k++) {
            const TriPiJson *el = tripi_json_at(jm, (size_t)k);
            if (!el || el->type != TRIPI_JSON_NUMBER || !isfinite(el->v.num) ||
                el->v.num < 0.0 || el->v.num > (double)INT32_MAX) return -1;
            cfg->mrope_section[k] = (int)el->v.num;
        }
    }
    const TriPiJson *jc = tripi_json_get(j, "vae_ch_mult");
    if (jc && jc->type == TRIPI_JSON_ARRAY && tripi_json_len(jc) == 4) {
        for (int k = 0; k < 4; k++) {
            const TriPiJson *el = tripi_json_at(jc, (size_t)k);
            if (!el || el->type != TRIPI_JSON_NUMBER || !isfinite(el->v.num) ||
                el->v.num < 1.0 || el->v.num > (double)INT32_MAX) return -1;
            cfg->vae_ch_mult[k] = (int)el->v.num;
        }
    }
    size_t ps2_sz = 0, ic_sz = 0, ld_sz = 0;
    if (cfg->patch_size <= 0 || cfg->ae_channels <= 0 ||
        !i4_mul_sz((size_t)cfg->patch_size, (size_t)cfg->patch_size, &ps2_sz) ||
        !i4_mul_sz((size_t)cfg->ae_channels, ps2_sz, &ic_sz) ||
        ic_sz == 0 || ic_sz > (size_t)INT32_MAX) return -1;
    cfg->in_channels = (int)ic_sz;
    if (i4_json_read_pos_i32(j, "in_channels", &cfg->in_channels) != 0) return -1;
    if (cfg->qwen_hidden_size <= 0 || cfg->num_activation_layers <= 0 ||
        !i4_mul_sz((size_t)cfg->qwen_hidden_size, (size_t)cfg->num_activation_layers, &ld_sz) ||
        ld_sz == 0 || ld_sz > (size_t)INT32_MAX) return -1;
    cfg->llm_features_dim = (int)ld_sz;
    if (i4_json_read_pos_i32(j, "llm_features_dim", &cfg->llm_features_dim) != 0) return -1;
    return 0;
}

static int i4_apply_vae_json_cfg(const TriPiJson *j, TriPiIdeogram4Config *cfg) {
    if (!j || j->type != TRIPI_JSON_OBJECT || !cfg) return -1;
    /* NOTE: Never read "in_channels" from vae/config.json — in diffusers AutoencoderKLFlux2,
     * vae/config.json has "in_channels": 3 (RGB pixels), which must NOT overwrite DiT cfg->in_channels (128). */
    if (tripi_json_get(j, "ae_channels")) {
        if (i4_json_read_pos_i32(j, "ae_channels", &cfg->ae_channels) != 0) return -1;
    } else if (tripi_json_get(j, "latent_channels")) {
        if (i4_json_read_pos_i32(j, "latent_channels", &cfg->ae_channels) != 0) return -1;
    }
    if (i4_json_read_pos_i32(j, "ae_scale_factor", &cfg->ae_scale_factor) != 0 ||
        i4_json_read_pos_i32(j, "vae_ch", &cfg->vae_ch) != 0) return -1;
    if (tripi_json_get(j, "vae_num_res_blocks")) {
        if (i4_json_read_pos_i32(j, "vae_num_res_blocks", &cfg->vae_num_res_blocks) != 0) return -1;
    } else if (tripi_json_get(j, "layers_per_block")) {
        if (i4_json_read_pos_i32(j, "layers_per_block", &cfg->vae_num_res_blocks) != 0) return -1;
    }
    if (tripi_json_get(j, "vae_num_groups")) {
        if (i4_json_read_pos_i32(j, "vae_num_groups", &cfg->vae_num_groups) != 0) return -1;
    } else if (tripi_json_get(j, "norm_num_groups")) {
        if (i4_json_read_pos_i32(j, "norm_num_groups", &cfg->vae_num_groups) != 0) return -1;
    }
    const TriPiJson *jc = tripi_json_get(j, "vae_ch_mult");
    if (jc && jc->type == TRIPI_JSON_ARRAY && tripi_json_len(jc) == 4) {
        for (int k = 0; k < 4; k++) {
            const TriPiJson *el = tripi_json_at(jc, (size_t)k);
            if (!el || el->type != TRIPI_JSON_NUMBER || !isfinite(el->v.num) ||
                el->v.num < 1.0 || el->v.num > (double)INT32_MAX) return -1;
            cfg->vae_ch_mult[k] = (int)el->v.num;
        }
    } else {
        const TriPiJson *jb = tripi_json_get(j, "block_out_channels");
        if (jb && jb->type == TRIPI_JSON_ARRAY && tripi_json_len(jb) == 4) {
            const TriPiJson *e0 = tripi_json_at(jb, 0);
            if (e0 && e0->type == TRIPI_JSON_NUMBER && isfinite(e0->v.num) &&
                e0->v.num >= 1.0 && e0->v.num <= (double)INT32_MAX) {
                int base_ch = (int)e0->v.num;
                bool ok = true;
                int mults[4] = {1, 1, 1, 1};
                for (int k = 0; k < 4; k++) {
                    const TriPiJson *el = tripi_json_at(jb, (size_t)k);
                    if (!el || el->type != TRIPI_JSON_NUMBER || !isfinite(el->v.num) ||
                        el->v.num < 1.0 || el->v.num > (double)INT32_MAX || ((int)el->v.num % base_ch) != 0) {
                        ok = false;
                        break;
                    }
                    mults[k] = (int)el->v.num / base_ch;
                }
                if (ok) {
                    cfg->vae_ch = base_ch;
                    for (int k = 0; k < 4; k++) cfg->vae_ch_mult[k] = mults[k];
                }
            }
        }
    }
    return 0;
}

static int i4_validate_config(const TriPiIdeogram4Config *cfg, char *err, size_t err_cap) {
    if (!cfg) {
        i4_set_err(err, err_cap, "NULL Ideogram 4 config");
        return -1;
    }
    if (cfg->patch_size <= 0 || cfg->patch_size > 64 ||
        cfg->ae_channels <= 0 || cfg->ae_channels > 4096 ||
        cfg->ae_scale_factor <= 0 || cfg->ae_scale_factor > 64 ||
        cfg->in_channels <= 0) {
        i4_set_err(err, err_cap,
                   "invalid Ideogram 4 latent geometry (in_channels=%d, ae_channels=%d, patch_size=%d, ae_scale=%d)",
                   cfg->in_channels, cfg->ae_channels, cfg->patch_size, cfg->ae_scale_factor);
        return -1;
    }
    int64_t ps2 = (int64_t)cfg->patch_size * (int64_t)cfg->patch_size;
    int64_t expected_ic = (int64_t)cfg->ae_channels * ps2;
    if (expected_ic <= 0 || expected_ic > (int64_t)INT32_MAX || (int64_t)cfg->in_channels != expected_ic) {
        i4_set_err(err, err_cap,
                   "Ideogram 4 cross-component latent channel mismatch: DiT in_channels=%d != VAE ae_channels(%d) * patch_size(%d)^2 (%lld)",
                   cfg->in_channels, cfg->ae_channels, cfg->patch_size, (long long)expected_ic);
        return -1;
    }
    if (cfg->emb_dim <= 0 || cfg->num_heads <= 0 || (cfg->emb_dim % cfg->num_heads) != 0 ||
        cfg->num_layers <= 0 || cfg->intermediate_size <= 0 || cfg->adaln_dim <= 0) {
        i4_set_err(err, err_cap,
                   "invalid Ideogram 4 DiT config (emb=%d heads=%d layers=%d ff=%d adaln=%d)",
                   cfg->emb_dim, cfg->num_heads, cfg->num_layers, cfg->intermediate_size, cfg->adaln_dim);
        return -1;
    }
    if (cfg->vae_ch <= 0 || cfg->vae_num_groups <= 0 || cfg->vae_num_res_blocks < 0) {
        i4_set_err(err, err_cap,
                   "invalid Ideogram 4 VAE config (ch=%d groups=%d res_blocks=%d)",
                   cfg->vae_ch, cfg->vae_num_groups, cfg->vae_num_res_blocks);
        return -1;
    }
    for (int k = 0; k < 4; k++) {
        if (cfg->vae_ch_mult[k] <= 0) {
            i4_set_err(err, err_cap, "invalid Ideogram 4 VAE vae_ch_mult[%d]=%d", k, cfg->vae_ch_mult[k]);
            return -1;
        }
    }
    return 0;
}

int tripi_i4_config_from_dir(const char *model_dir, TriPiIdeogram4Config *cfg) {
    if (!cfg) return -1;
    tripi_i4_config_default(cfg);
    if (!model_dir || !model_dir[0]) return 0;

    const char *dit_rel_paths[2] = {
        "ideogram4_config.json",
        "transformer/config.json",
    };
    for (int i = 0; i < 2; i++) {
        char p[1024];
        snprintf(p, sizeof(p), "%s/%s", model_dir, dit_rel_paths[i]);
        if (!i4_path_is_file(p)) continue;
        size_t len = 0;
        char *txt = i4_read_file_text(p, &len);
        if (!txt) return -1;
        TriPiJson *j = tripi_json_parse(txt, len);
        free(txt);
        if (!j) return -1;
        int arc = i4_apply_json_cfg(j, cfg);
        tripi_json_free(j);
        if (arc != 0) return -1;
    }
    {
        char p[1024];
        snprintf(p, sizeof(p), "%s/vae/config.json", model_dir);
        if (i4_path_is_file(p)) {
            size_t len = 0;
            char *txt = i4_read_file_text(p, &len);
            if (!txt) return -1;
            TriPiJson *j = tripi_json_parse(txt, len);
            free(txt);
            if (!j) return -1;
            int vrc = i4_apply_vae_json_cfg(j, cfg);
            tripi_json_free(j);
            if (vrc != 0) return -1;
        }
    }
    return i4_validate_config(cfg, NULL, 0);
}

TriPiIdeogram4 *tripi_i4_pipeline_load(
    const char *model_dir,
    const TriPiIdeogram4Config *cfg,
    int n_threads,
    char *err,
    size_t err_cap
) {
    if (!model_dir || !model_dir[0]) { i4_set_err(err, err_cap, "NULL or empty model_dir"); return NULL; }
    if (!i4_path_is_dir(model_dir)) {
        i4_set_err(err, err_cap, "Ideogram 4 model directory not found: %s", model_dir);
        return NULL;
    }
    TriPiIdeogram4Config local_cfg;
    if (!cfg) {
        if (tripi_i4_config_from_dir(model_dir, &local_cfg) != 0) {
            if (i4_validate_config(&local_cfg, err, err_cap) == 0) {
                i4_set_err(err, err_cap, "failed to parse Ideogram 4 config JSON in %s", model_dir);
            }
            return NULL;
        }
        cfg = &local_cfg;
    }
    if (i4_validate_config(cfg, err, err_cap) != 0) {
        return NULL;
    }

    char p_cond[1024], p_uncond[1024], p_vae[1024];
    snprintf(p_cond, sizeof(p_cond), "%s/transformer", model_dir);
    snprintf(p_uncond, sizeof(p_uncond), "%s/unconditional_transformer", model_dir);
    snprintf(p_vae, sizeof(p_vae), "%s/vae/diffusion_pytorch_model.safetensors", model_dir);

    struct stat st_chk;
    if (stat(p_cond, &st_chk) != 0) {
        i4_set_err(err, err_cap, "Ideogram 4 transformer weights missing at %s", p_cond);
        return NULL;
    }
    if (stat(p_vae, &st_chk) != 0) {
        i4_set_err(err, err_cap, "Ideogram 4 FLUX.2 VAE weights missing at %s", p_vae);
        return NULL;
    }

    TriPiIdeogram4Dit *cond = tripi_i4_dit_load(p_cond, cfg, n_threads, err, err_cap);
    if (!cond) return NULL;

    TriPiIdeogram4Dit *uncond = NULL;
    struct stat st;
    if (stat(p_uncond, &st) == 0) {
        uncond = tripi_i4_dit_load(p_uncond, cfg, n_threads, err, err_cap);
        if (!uncond) { tripi_i4_dit_free(cond); return NULL; }
    }

    TriPiIdeogram4Vae *vae = tripi_i4_vae_load(p_vae, cfg, n_threads, err, err_cap);
    if (!vae) {
        tripi_i4_dit_free(cond);
        tripi_i4_dit_free(uncond);
        return NULL;
    }

    TriPiIdeogram4 *pipe = tripi_i4_pipeline_create(cfg, cond, uncond, vae);
    if (!pipe) {
        tripi_i4_dit_free(cond);
        tripi_i4_dit_free(uncond);
        tripi_i4_vae_free(vae);
    }
    return pipe;
}

void tripi_i4_pipeline_free(TriPiIdeogram4 *pipe) {
    if (!pipe) return;
    tripi_i4_dit_free(pipe->cond_dit);
    tripi_i4_dit_free(pipe->uncond_dit);
    tripi_i4_vae_free(pipe->vae);
    free(pipe);
}

int tripi_i4_generate_from_features(
    const TriPiIdeogram4 *pipe,
    const float *text_features,
    int num_text_tokens,
    const TriPiIdeogram4GenConfig *gcfg,
    uint8_t **out_rgb_u8,
    int *out_w,
    int *out_h,
    TriPiIdeogram4Stats *stats,
    char *err,
    size_t err_cap
) {
    if (!pipe || !gcfg || !out_rgb_u8) {
        i4_set_err(err, err_cap, "invalid arguments to tripi_i4_generate_from_features");
        return -1;
    }
    int stride = pipe->cfg.patch_size * pipe->cfg.ae_scale_factor;
    if (gcfg->width <= 0 || gcfg->height <= 0 ||
        (gcfg->width % stride) != 0 || (gcfg->height % stride) != 0) {
        i4_set_err(err, err_cap, "width/height must be divisible by %d", stride);
        return -1;
    }
    if (gcfg->num_steps <= 0) {
        i4_set_err(err, err_cap, "num_steps must be > 0");
        return -1;
    }

    bool is_img2img = (gcfg->init_rgb_chw != NULL || gcfg->init_latents != NULL);
    if (gcfg->latent_mask && !is_img2img) {
        i4_set_err(err, err_cap, "latent_mask requires init_rgb_chw or init_latents");
        return -1;
    }
    float strength = 1.0f;
    if (is_img2img) {
        strength = (gcfg->strength > 0.0f) ? gcfg->strength : 1.0f;
        if (!isfinite(strength) || strength > 1.0f) {
            i4_set_err(err, err_cap, "strength must be finite and in (0, 1]");
            return -1;
        }
    }

    double t_start = i4_now_ms();
    if (stats) memset(stats, 0, sizeof(*stats));

    int grid_h = gcfg->height / stride;
    int grid_w = gcfg->width  / stride;
    int lat_h_pre = grid_h * pipe->cfg.patch_size;
    int lat_w_pre = grid_w * pipe->cfg.patch_size;
    int num_img = grid_h * grid_w;
    int total_seq = num_text_tokens + num_img;
    int IC = pipe->cfg.in_channels;
    int LD = pipe->cfg.llm_features_dim;
    int AD = pipe->cfg.adaln_dim;
    int n_lat_elems = num_img * IC;

    int32_t *pos_ids = (int32_t *)i4_alloc64((size_t)total_seq * 3u * sizeof(int32_t));
    int32_t *seg_ids = (int32_t *)i4_alloc64((size_t)total_seq * sizeof(int32_t));
    int32_t *indic   = (int32_t *)i4_alloc64((size_t)total_seq * sizeof(int32_t));
    float   *z       = (float *)i4_alloc64((size_t)num_img * (size_t)IC * sizeof(float));
    float   *z_orig  = is_img2img ? (float *)i4_alloc64((size_t)n_lat_elems * sizeof(float)) : NULL;
    float   *z_eps   = is_img2img ? (float *)i4_alloc64((size_t)n_lat_elems * sizeof(float)) : NULL;
    float   *pos_x   = (float *)i4_alloc64((size_t)total_seq * (size_t)IC * sizeof(float));
    float   *pos_out = (float *)i4_alloc64((size_t)total_seq * (size_t)IC * sizeof(float));
    float   *neg_v   = (float *)i4_alloc64((size_t)num_img * (size_t)IC * sizeof(float));
    float   *full_llm = NULL;
    if (num_text_tokens > 0 && text_features && LD > 0) {
        full_llm = (float *)i4_alloc64((size_t)total_seq * (size_t)LD * sizeof(float));
    }
    float *adaln_sig = (float *)i4_alloc64((size_t)AD * sizeof(float));
    float *comb_v    = (float *)i4_alloc64((size_t)num_img * (size_t)IC * sizeof(float));

    if (!pos_ids || !seg_ids || !indic || !z || !pos_x || !pos_out || !neg_v || !adaln_sig || !comb_v ||
        (is_img2img && (!z_orig || !z_eps)) ||
        (num_text_tokens > 0 && text_features && LD > 0 && !full_llm)) {
        free(pos_ids); free(seg_ids); free(indic); free(z); free(z_orig); free(z_eps);
        free(pos_x); free(pos_out); free(neg_v); free(full_llm);
        free(adaln_sig); free(comb_v);
        i4_set_err(err, err_cap, "OOM allocating generation buffers");
        return -1;
    }

    if (is_img2img) {
        if (gcfg->init_rgb_chw) {
            float *raw_lat = (float *)i4_alloc64((size_t)pipe->cfg.ae_channels * (size_t)lat_h_pre * (size_t)lat_w_pre * sizeof(float));
            if (!raw_lat) {
                free(pos_ids); free(seg_ids); free(indic); free(z); free(z_orig); free(z_eps);
                free(pos_x); free(pos_out); free(neg_v); free(full_llm);
                free(adaln_sig); free(comb_v);
                i4_set_err(err, err_cap, "OOM allocating FLUX.2 encoder latent buffer");
                return -1;
            }
            if (tripi_i4_vae_encode(pipe->vae, gcfg->init_rgb_chw, gcfg->height, gcfg->width,
                                    raw_lat, err, err_cap) != 0 ||
                tripi_i4_vae_normalize_latents(pipe->vae, raw_lat, lat_h_pre, lat_w_pre, z_orig) != 0) {
                free(raw_lat);
                free(pos_ids); free(seg_ids); free(indic); free(z); free(z_orig); free(z_eps);
                free(pos_x); free(pos_out); free(neg_v); free(full_llm);
                free(adaln_sig); free(comb_v);
                return -1;
            }
            free(raw_lat);
        } else {
            tripi_i4_latent_patchify(gcfg->init_latents, pipe->cfg.ae_channels,
                                     grid_h, grid_w, pipe->cfg.patch_size, z_orig);
        }
    }

    tripi_i4_build_sequence_meta(num_text_tokens, grid_h, grid_w, pos_ids, seg_ids, indic);
    if (full_llm) {
        memcpy(full_llm, text_features, (size_t)num_text_tokens * (size_t)LD * sizeof(float));
    }

    /* Seeded initial Gaussian latent noise eps ~ N(0, I). */
    I4Rng rng;
    i4_rng_seed(&rng, gcfg->seed);
    if (is_img2img) {
        for (int i = 0; i < n_lat_elems; i++) z_eps[i] = i4_rng_normal(&rng);
    } else {
        for (int i = 0; i < n_lat_elems; i++) z[i] = i4_rng_normal(&rng);
    }

    TriPiI4Schedule sched = tripi_i4_schedule_for_resolution(
        gcfg->height, gcfg->width, gcfg->mu, gcfg->std, gcfg->logsnr_min, gcfg->logsnr_max
    );

    int active_steps = gcfg->num_steps;
    if (is_img2img) {
        active_steps = (strength >= 1.0f)
                       ? gcfg->num_steps
                       : (int)floor((double)gcfg->num_steps * (double)strength);
        if (active_steps < 1) active_steps = 1;
        if (active_steps > gcfg->num_steps) active_steps = gcfg->num_steps;

        double u_init = (double)active_steps / (double)gcfg->num_steps;
        float t_init = (active_steps >= gcfg->num_steps) ? 0.0f : tripi_i4_schedule_eval(&sched, u_init);
        float one_minus_t = 1.0f - t_init;
        for (int k = 0; k < n_lat_elems; k++) {
            z[k] = t_init * z_orig[k] + one_minus_t * z_eps[k];
        }
    }

    TriPiI4TeaCache tc;
    if (tripi_i4_teacache_init(&tc, gcfg->teacache_thresh, AD, n_lat_elems) != 0) {
        free(pos_ids); free(seg_ids); free(indic); free(z); free(z_orig); free(z_eps);
        free(pos_x); free(pos_out); free(neg_v); free(full_llm);
        free(adaln_sig); free(comb_v);
        return -1;
    }

    const TriPiIdeogram4Dit *uncond_dit = pipe->uncond_dit ? pipe->uncond_dit : pipe->cond_dit;
    int steps_exec = 0, steps_skip = 0;
    double t_dit0 = i4_now_ms();

    for (int i = active_steps - 1; i >= 0; i--) {
        double u_t = (double)(i + 1) / (double)gcfg->num_steps;
        double u_s = (double)i       / (double)gcfg->num_steps;
        float t_val = tripi_i4_schedule_eval(&sched, u_t);
        float s_val = tripi_i4_schedule_eval(&sched, u_s);
        float gw_i  = gcfg->guidance_schedule ? gcfg->guidance_schedule[i] : gcfg->guidance_scale;

        if (gcfg->teacache_thresh > 0.0f) {
            i4_compute_adaln_input(pipe->cond_dit, t_val, adaln_sig);
            if (tripi_i4_teacache_should_skip(&tc, adaln_sig, i, active_steps)) {
                float delta = s_val - t_val;
                for (int k = 0; k < n_lat_elems; k++) z[k] += tc.cached_v[k] * delta;
                if (is_img2img && gcfg->latent_mask) {
                    int ps = pipe->cfg.patch_size;
                    int ae_ch = pipe->cfg.ae_channels;
                    float s_blend = (i == 0) ? 1.0f : s_val;
                    float one_minus_s = 1.0f - s_blend;
                    for (int gh = 0; gh < grid_h; gh++) {
                        for (int gw = 0; gw < grid_w; gw++) {
                            size_t tok_off = (size_t)(gh * grid_w + gw) * (size_t)IC;
                            for (int ph = 0; ph < ps; ph++) {
                                for (int pw = 0; pw < ps; pw++) {
                                    float m = gcfg->latent_mask[(size_t)(gh * ps + ph) * (size_t)lat_w_pre + (size_t)(gw * ps + pw)];
                                    size_t base = tok_off + (size_t)(ph * ps + pw) * (size_t)ae_ch;
                                    if (m <= 0.0f) {
                                        for (int c = 0; c < ae_ch; c++) {
                                            z[base + (size_t)c] = (s_blend >= 1.0f)
                                                ? z_orig[base + (size_t)c]
                                                : (s_blend * z_orig[base + (size_t)c] + one_minus_s * z_eps[base + (size_t)c]);
                                        }
                                    } else if (m < 1.0f) {
                                        for (int c = 0; c < ae_ch; c++) {
                                            float zo_s = (s_blend >= 1.0f)
                                                ? z_orig[base + (size_t)c]
                                                : (s_blend * z_orig[base + (size_t)c] + one_minus_s * z_eps[base + (size_t)c]);
                                            z[base + (size_t)c] = (1.0f - m) * zo_s + m * z[base + (size_t)c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                steps_skip++;
                continue;
            }
        }

        /* Conditional branch: [text_z_padding (zeros), z] */
        memset(pos_x, 0, (size_t)num_text_tokens * (size_t)IC * sizeof(float));
        memcpy(pos_x + (size_t)num_text_tokens * (size_t)IC, z, (size_t)n_lat_elems * sizeof(float));
        if (tripi_i4_dit_forward(
                pipe->cond_dit, full_llm, pos_x, total_seq, t_val,
                pos_ids, seg_ids, indic, pos_out) != 0) {
            tripi_i4_teacache_free(&tc);
            free(pos_ids); free(seg_ids); free(indic); free(z); free(z_orig); free(z_eps);
            free(pos_x); free(pos_out); free(neg_v); free(full_llm);
            free(adaln_sig); free(comb_v);
            i4_set_err(err, err_cap, "conditional DiT forward failed");
            return -1;
        }
        const float *pos_v = pos_out + (size_t)num_text_tokens * (size_t)IC;

        /* Unconditional branch (asymmetric CFG): image tokens only, no text tokens */
        if (tripi_i4_dit_forward(
                uncond_dit, NULL, z, num_img, t_val,
                pos_ids + (size_t)num_text_tokens * 3u,
                seg_ids + num_text_tokens,
                indic + num_text_tokens,
                neg_v) != 0) {
            tripi_i4_teacache_free(&tc);
            free(pos_ids); free(seg_ids); free(indic); free(z); free(z_orig); free(z_eps);
            free(pos_x); free(pos_out); free(neg_v); free(full_llm);
            free(adaln_sig); free(comb_v);
            i4_set_err(err, err_cap, "unconditional DiT forward failed");
            return -1;
        }

        float w_pos = gw_i;
        float w_neg = 1.0f - gw_i;
        for (int k = 0; k < n_lat_elems; k++) comb_v[k] = w_pos * pos_v[k] + w_neg * neg_v[k];
        if (gcfg->teacache_thresh > 0.0f) {
            tripi_i4_teacache_update(&tc, adaln_sig, comb_v);
        }
        tripi_i4_euler_cfg_step(z, pos_v, neg_v, n_lat_elems, gw_i, t_val, s_val);

        /* Per-step masked latent blending preserving mask=0 cells cleanly */
        if (is_img2img && gcfg->latent_mask) {
            int ps = pipe->cfg.patch_size;
            int ae_ch = pipe->cfg.ae_channels;
            float s_blend = (i == 0) ? 1.0f : s_val;
            float one_minus_s = 1.0f - s_blend;
            for (int gh = 0; gh < grid_h; gh++) {
                for (int gw = 0; gw < grid_w; gw++) {
                    size_t tok_off = (size_t)(gh * grid_w + gw) * (size_t)IC;
                    for (int ph = 0; ph < ps; ph++) {
                        for (int pw = 0; pw < ps; pw++) {
                            float m = gcfg->latent_mask[(size_t)(gh * ps + ph) * (size_t)lat_w_pre + (size_t)(gw * ps + pw)];
                            size_t base = tok_off + (size_t)(ph * ps + pw) * (size_t)ae_ch;
                            if (m <= 0.0f) {
                                for (int c = 0; c < ae_ch; c++) {
                                    z[base + (size_t)c] = (s_blend >= 1.0f)
                                        ? z_orig[base + (size_t)c]
                                        : (s_blend * z_orig[base + (size_t)c] + one_minus_s * z_eps[base + (size_t)c]);
                                }
                            } else if (m < 1.0f) {
                                for (int c = 0; c < ae_ch; c++) {
                                    float zo_s = (s_blend >= 1.0f)
                                        ? z_orig[base + (size_t)c]
                                        : (s_blend * z_orig[base + (size_t)c] + one_minus_s * z_eps[base + (size_t)c]);
                                    z[base + (size_t)c] = (1.0f - m) * zo_s + m * z[base + (size_t)c];
                                }
                            }
                        }
                    }
                }
            }
        }
        steps_exec++;
    }
    double t_dit1 = i4_now_ms();

    tripi_i4_teacache_free(&tc);
    free(pos_ids); free(seg_ids); free(indic); free(z_orig); free(z_eps);
    free(pos_x); free(pos_out); free(neg_v); free(full_llm);
    free(adaln_sig); free(comb_v);

    /* Unpatchify (applying 128-ch BN or latent norm) + FLUX.2 VAE decode */
    if (pipe->cfg.ae_scale_factor != TRIPI_I4_DEFAULT_AE_SCALE || pipe->cfg.patch_size <= 0) {
        free(z);
        i4_set_err(err, err_cap, "unsupported ae_scale_factor=%d (FLUX.2 KL VAE requires 8)",
                   pipe->cfg.ae_scale_factor);
        return -1;
    }
    int lat_h = grid_h * pipe->cfg.patch_size;
    int lat_w = grid_w * pipe->cfg.patch_size;
    if (lat_h * TRIPI_I4_DEFAULT_AE_SCALE != gcfg->height ||
        lat_w * TRIPI_I4_DEFAULT_AE_SCALE != gcfg->width) {
        free(z);
        i4_set_err(err, err_cap, "VAE decoded dimensions (%dx%d) do not match requested (%dx%d)",
                   lat_w * TRIPI_I4_DEFAULT_AE_SCALE, lat_h * TRIPI_I4_DEFAULT_AE_SCALE,
                   gcfg->width, gcfg->height);
        return -1;
    }
    float *lat_chw = (float *)i4_alloc64((size_t)pipe->cfg.ae_channels * (size_t)lat_h * (size_t)lat_w * sizeof(float));
    uint8_t *rgb   = (uint8_t *)malloc((size_t)gcfg->height * (size_t)gcfg->width * 3u);
    if (!lat_chw || !rgb) {
        free(z); free(lat_chw); free(rgb);
        i4_set_err(err, err_cap, "OOM allocating VAE decode buffers");
        return -1;
    }

    if (tripi_i4_vae_denormalize_latents(pipe->vae, z, grid_h, grid_w, lat_chw) != 0) {
        free(z); free(lat_chw); free(rgb);
        i4_set_err(err, err_cap, "failed denormalizing Ideogram 4 latents");
        return -1;
    }
    free(z);

    double t_vae0 = i4_now_ms();
    int vrc = tripi_i4_vae_decode(pipe->vae, lat_chw, lat_h, lat_w, NULL, rgb, err, err_cap);
    double t_vae1 = i4_now_ms();
    free(lat_chw);
    if (vrc != 0) {
        free(rgb);
        return -1;
    }

    *out_rgb_u8 = rgb;
    if (out_w) *out_w = gcfg->width;
    if (out_h) *out_h = gcfg->height;
    if (stats) {
        stats->dit_total_ms           = t_dit1 - t_dit0;
        stats->dit_step_avg_ms        = steps_exec > 0 ? (stats->dit_total_ms / (double)steps_exec) : 0.0;
        stats->vae_decode_ms          = t_vae1 - t_vae0;
        stats->total_ms               = t_vae1 - t_start;
        stats->steps_executed         = steps_exec;
        stats->teacache_skipped_steps = steps_skip;
        stats->weight_bytes           = pipe->cond_dit->weight_bytes +
                                        (pipe->uncond_dit ? pipe->uncond_dit->weight_bytes : 0u) +
                                        pipe->vae->weight_bytes;
    }
    return 0;
}

int tripi_i4_generate_png_from_features(
    const TriPiIdeogram4 *pipe,
    const float *text_features,
    int num_text_tokens,
    const TriPiIdeogram4GenConfig *gcfg,
    uint8_t **out_png,
    size_t *out_png_len,
    TriPiIdeogram4Stats *stats,
    char *err,
    size_t err_cap
) {
    if (!out_png || !out_png_len) {
        i4_set_err(err, err_cap, "NULL out_png or out_png_len");
        return -1;
    }
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    if (tripi_i4_generate_from_features(pipe, text_features, num_text_tokens, gcfg, &rgb, &w, &h, stats, err, err_cap) != 0) {
        return -1;
    }
    double t_png0 = i4_now_ms();
    int prc = tripi_png_encode_mem(rgb, w, h, 3, out_png, out_png_len);
    double t_png1 = i4_now_ms();
    free(rgb);
    if (prc != 0) {
        i4_set_err(err, err_cap, "PNG encoding failed");
        return -1;
    }
    if (stats) {
        stats->png_encode_ms = t_png1 - t_png0;
        stats->total_ms     += stats->png_encode_ms;
    }
    return 0;
}

/* =========================================================================
 * 9. Native C11 Qwen3-VL-8B NF4 13-Layer Text Encoder & HF tokenizer.json BPE
 * ========================================================================= */

typedef struct {
    int    num_layers;
    int    hidden_size;
    int    intermediate_size;
    int    num_heads;
    int    num_kv_heads;
    int    head_dim;
    int    vocab_size;
    float  rms_norm_eps;
    double rope_theta;
} I4Qwen3VlCfg;

static void i4_qwen3vl_cfg_default(I4Qwen3VlCfg *qc) {
    memset(qc, 0, sizeof(*qc));
    qc->num_layers        = 36;
    qc->hidden_size       = 4096;
    qc->intermediate_size = 12288;
    qc->num_heads         = 32;
    qc->num_kv_heads      = 8;
    qc->head_dim          = 128;
    qc->vocab_size        = 151936;
    qc->rms_norm_eps      = 1e-6f;
    qc->rope_theta        = 5000000.0;
}

static int i4_qwen3vl_cfg_from_json(const char *path, I4Qwen3VlCfg *qc) {
    size_t len = 0;
    char *txt = i4_read_file_text(path, &len);
    if (!txt) return -1;
    TriPiJson *root = tripi_json_parse(txt, len);
    free(txt);
    if (!root || root->type != TRIPI_JSON_OBJECT) { tripi_json_free(root); return -1; }
    const TriPiJson *tc = tripi_json_get(root, "text_config");
    const TriPiJson *j  = (tc && tc->type == TRIPI_JSON_OBJECT) ? tc : root;

    int rc = 0;
    if (i4_json_read_pos_i32(j, "num_hidden_layers", &qc->num_layers) != 0 ||
        i4_json_read_pos_i32(j, "hidden_size", &qc->hidden_size) != 0 ||
        i4_json_read_pos_i32(j, "intermediate_size", &qc->intermediate_size) != 0 ||
        i4_json_read_pos_i32(j, "num_attention_heads", &qc->num_heads) != 0 ||
        i4_json_read_pos_i32(j, "num_key_value_heads", &qc->num_kv_heads) != 0 ||
        i4_json_read_pos_i32(j, "vocab_size", &qc->vocab_size) != 0) {
        rc = -1;
    }
    if (rc == 0) {
        if (tripi_json_get(j, "head_dim")) {
            if (i4_json_read_pos_i32(j, "head_dim", &qc->head_dim) != 0) rc = -1;
        } else if (qc->num_heads > 0) {
            qc->head_dim = qc->hidden_size / qc->num_heads;
        }
    }
    if (rc == 0 && tripi_json_get(j, "rms_norm_eps")) {
        double eps = tripi_json_get_num(j, "rms_norm_eps", -1.0);
        if (!isfinite(eps) || eps <= 0.0) rc = -1;
        else qc->rms_norm_eps = (float)eps;
    }
    if (rc == 0) {
        if (tripi_json_get(j, "rope_theta")) {
            double rt = tripi_json_get_num(j, "rope_theta", -1.0);
            if (!isfinite(rt) || rt <= 0.0) rc = -1;
            else qc->rope_theta = rt;
        } else {
            const TriPiJson *rp = tripi_json_get(j, "rope_parameters");
            if (rp && rp->type == TRIPI_JSON_OBJECT && tripi_json_get(rp, "rope_theta")) {
                double rt = tripi_json_get_num(rp, "rope_theta", -1.0);
                if (!isfinite(rt) || rt <= 0.0) rc = -1;
                else qc->rope_theta = rt;
            }
        }
    }
    tripi_json_free(root);
    return rc;
}

/* Compact open-addressed string -> int32 hash table for HF tokenizer.json vocab/merges. */
typedef struct {
    char   **keys;
    int32_t *vals;
    size_t   cap;
} I4StrMap;

static uint64_t i4_fnv1a_bytes(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static int i4_strmap_init(I4StrMap *m, size_t min_cap) {
    size_t cap = 64;
    while (cap < min_cap * 2u) cap <<= 1u;
    m->keys = (char **)calloc(cap, sizeof(char *));
    m->vals = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!m->keys || !m->vals) { free(m->keys); free(m->vals); m->keys = NULL; m->vals = NULL; m->cap = 0; return -1; }
    m->cap = cap;
    return 0;
}

static void i4_strmap_free(I4StrMap *m) {
    if (!m) return;
    if (m->keys) {
        for (size_t i = 0; i < m->cap; i++) free(m->keys[i]);
        free(m->keys);
    }
    free(m->vals);
    m->keys = NULL; m->vals = NULL; m->cap = 0;
}

static int i4_strmap_put(I4StrMap *m, const char *k, size_t klen, int32_t v) {
    if (!m || !m->keys || m->cap == 0) return -1;
    size_t mask = m->cap - 1u;
    size_t idx = (size_t)i4_fnv1a_bytes(k, klen) & mask;
    while (m->keys[idx]) {
        if (strlen(m->keys[idx]) == klen && memcmp(m->keys[idx], k, klen) == 0) {
            m->vals[idx] = v;
            return 0;
        }
        idx = (idx + 1u) & mask;
    }
    char *cp = (char *)malloc(klen + 1u);
    if (!cp) return -1;
    memcpy(cp, k, klen);
    cp[klen] = '\0';
    m->keys[idx] = cp;
    m->vals[idx] = v;
    return 0;
}

static bool i4_strmap_get(const I4StrMap *m, const char *k, size_t klen, int32_t *out) {
    if (!m || !m->keys || m->cap == 0) return false;
    size_t mask = m->cap - 1u;
    size_t idx = (size_t)i4_fnv1a_bytes(k, klen) & mask;
    while (m->keys[idx]) {
        if (strlen(m->keys[idx]) == klen && memcmp(m->keys[idx], k, klen) == 0) {
            if (out) *out = m->vals[idx];
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

/* Standard GPT-2 / Qwen2 byte-to-UTF8 unicode encoding table. */
static void i4_byte_to_gpt2_utf8(uint8_t b, char out[4], size_t *out_len) {
    uint32_t cp;
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174)) {
        cp = (uint32_t)b;
    } else {
        uint32_t n = 0;
        for (uint32_t i = 0; i < (uint32_t)b; i++) {
            if (!((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255))) n++;
        }
        cp = 256u + n;
    }
    if (cp < 0x80u) {
        out[0] = (char)cp; *out_len = 1u;
    } else {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        *out_len = 2u;
    }
}

static bool i4_dir_has_safetensors(const char *dir_path) {
    if (!i4_path_is_dir(dir_path)) return false;
    DIR *d = opendir(dir_path);
    if (!d) return false;
    bool found = false;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        size_t n = strlen(ent->d_name);
        if (n > 12u && strcmp(ent->d_name + n - 12u, ".safetensors") == 0) {
            found = true;
            break;
        }
    }
    closedir(d);
    return found;
}

/* Encode a UTF-8 prompt using HF tokenizer.json (Qwen2Tokenizer BPE).
 * Byte-ID fallback is strictly gated behind TRIPI_I4_SYNTHETIC_COND=1. */
static int i4_tokenize_prompt(
    const char *model_dir,
    const char *prompt,
    int vocab_size,
    int max_tokens,
    int32_t **out_ids,
    int *out_len,
    char *err,
    size_t err_cap
) {
    if (!prompt) prompt = "";
    if (vocab_size <= 0 || max_tokens <= 0) {
        i4_set_err(err, err_cap, "invalid tokenizer bounds (vocab=%d, max_tokens=%d)", vocab_size, max_tokens);
        return -1;
    }
    char tok_path[1024];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer/tokenizer.json", model_dir);
    if (!i4_path_is_file(tok_path)) {
        const char *synth_env = getenv("TRIPI_I4_SYNTHETIC_COND");
        if (synth_env && strcmp(synth_env, "1") == 0 && vocab_size <= 256) {
            size_t plen = strlen(prompt);
            int n = (int)(plen > 0 ? plen : 1u);
            if (n > max_tokens) n = max_tokens;
            int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(int32_t));
            if (!ids) { i4_set_err(err, err_cap, "OOM allocating token ids"); return -1; }
            for (int i = 0; i < n; i++) {
                ids[i] = plen > 0 ? ((int32_t)(unsigned char)prompt[i] % vocab_size) : 0;
            }
            *out_ids = ids;
            *out_len = n;
            return 0;
        }
        i4_set_err(err, err_cap, "Ideogram 4 requires Qwen3-VL tokenizer at %s", tok_path);
        return -1;
    }

    size_t tlen = 0;
    char *txt = i4_read_file_text(tok_path, &tlen);
    if (!txt) { i4_set_err(err, err_cap, "failed to read %s", tok_path); return -1; }
    TriPiJson *root = tripi_json_parse(txt, tlen);
    free(txt);
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        i4_set_err(err, err_cap, "invalid tokenizer.json at %s", tok_path);
        return -1;
    }
    const TriPiJson *jmodel = tripi_json_get(root, "model");
    const TriPiJson *jvocab = jmodel ? tripi_json_get(jmodel, "vocab") : NULL;
    const TriPiJson *jmerges = jmodel ? tripi_json_get(jmodel, "merges") : NULL;
    const TriPiJson *jadded = tripi_json_get(root, "added_tokens");
    if (!jvocab || jvocab->type != TRIPI_JSON_OBJECT || jvocab->v.obj.len == 0) {
        tripi_json_free(root);
        i4_set_err(err, err_cap, "tokenizer.json missing or empty model.vocab");
        return -1;
    }

    I4StrMap vmap = {0}, mmap_t = {0};
    size_t n_vocab = jvocab->v.obj.len;
    size_t n_added = (jadded && jadded->type == TRIPI_JSON_ARRAY) ? jadded->v.arr.len : 0u;
    size_t n_merges = (jmerges && jmerges->type == TRIPI_JSON_ARRAY) ? jmerges->v.arr.len : 0u;
    if (i4_strmap_init(&vmap, n_vocab + n_added + 64u) != 0 ||
        i4_strmap_init(&mmap_t, n_merges + 64u) != 0) {
        i4_strmap_free(&vmap); i4_strmap_free(&mmap_t); tripi_json_free(root);
        i4_set_err(err, err_cap, "OOM initializing tokenizer maps");
        return -1;
    }
    typedef struct {
        char   *text;
        size_t  len;
        int32_t id;
    } I4AddedTok;
    I4AddedTok *added_list = NULL;
    size_t added_cnt = 0;
    if (n_added > 0u) {
        added_list = (I4AddedTok *)calloc(n_added, sizeof(I4AddedTok));
        if (!added_list) {
            i4_strmap_free(&vmap); i4_strmap_free(&mmap_t); tripi_json_free(root);
            i4_set_err(err, err_cap, "OOM allocating added_tokens list");
            return -1;
        }
    }

    bool map_oom = false;
    for (size_t i = 0; i < n_vocab && !map_oom; i++) {
        const char *k = jvocab->v.obj.keys[i];
        const TriPiJson *val = jvocab->v.obj.vals[i];
        if (k && val && val->type == TRIPI_JSON_NUMBER) {
            if (i4_strmap_put(&vmap, k, strlen(k), (int32_t)val->v.num) != 0) map_oom = true;
        }
    }
    for (size_t i = 0; i < n_added && !map_oom; i++) {
        const TriPiJson *at = jadded->v.arr.items[i];
        if (at && at->type == TRIPI_JSON_OBJECT) {
            const char *c = tripi_json_get_str(at, "content", NULL);
            int64_t id = tripi_json_get_i64(at, "id", -1);
            if (c && c[0] && id >= 0 && id < vocab_size) {
                size_t cl = strlen(c);
                if (i4_strmap_put(&vmap, c, cl, (int32_t)id) != 0) { map_oom = true; break; }
                char *dup = (char *)malloc(cl + 1u);
                if (!dup) { map_oom = true; break; }
                memcpy(dup, c, cl + 1u);
                added_list[added_cnt].text = dup;
                added_list[added_cnt].len  = cl;
                added_list[added_cnt].id   = (int32_t)id;
                added_cnt++;
            }
        }
    }
    /* Sort added tokens longest-first so prefix overlaps match greedily. */
    for (size_t i = 1; i < added_cnt; i++) {
        I4AddedTok tmp = added_list[i];
        size_t j = i;
        while (j > 0 && added_list[j - 1u].len < tmp.len) {
            added_list[j] = added_list[j - 1u];
            j--;
        }
        added_list[j] = tmp;
    }
    for (size_t i = 0; i < n_merges && !map_oom; i++) {
        const TriPiJson *m = jmerges->v.arr.items[i];
        char pair_buf[512];
        if (m && m->type == TRIPI_JSON_STRING && m->v.str.s) {
            const char *sp = strchr(m->v.str.s, ' ');
            if (sp) {
                size_t l1 = (size_t)(sp - m->v.str.s);
                size_t l2 = strlen(sp + 1);
                if (l1 + l2 + 2u < sizeof(pair_buf)) {
                    memcpy(pair_buf, m->v.str.s, l1);
                    pair_buf[l1] = '\x01';
                    memcpy(pair_buf + l1 + 1u, sp + 1, l2);
                    if (i4_strmap_put(&mmap_t, pair_buf, l1 + l2 + 1u, (int32_t)i) != 0) map_oom = true;
                }
            }
        } else if (m && m->type == TRIPI_JSON_ARRAY && m->v.arr.len == 2 &&
                   m->v.arr.items[0]->type == TRIPI_JSON_STRING &&
                   m->v.arr.items[1]->type == TRIPI_JSON_STRING) {
            const char *a = m->v.arr.items[0]->v.str.s;
            const char *b = m->v.arr.items[1]->v.str.s;
            size_t l1 = strlen(a), l2 = strlen(b);
            if (l1 + l2 + 2u < sizeof(pair_buf)) {
                memcpy(pair_buf, a, l1);
                pair_buf[l1] = '\x01';
                memcpy(pair_buf + l1 + 1u, b, l2);
                if (i4_strmap_put(&mmap_t, pair_buf, l1 + l2 + 1u, (int32_t)i) != 0) map_oom = true;
            }
        }
    }
    tripi_json_free(root);
    if (map_oom) {
        for (size_t i = 0; i < added_cnt; i++) free(added_list[i].text);
        free(added_list);
        i4_strmap_free(&vmap); i4_strmap_free(&mmap_t);
        i4_set_err(err, err_cap, "OOM populating tokenizer maps");
        return -1;
    }

    int32_t *ids = (int32_t *)malloc((size_t)max_tokens * sizeof(int32_t));
    if (!ids) {
        for (size_t i = 0; i < added_cnt; i++) free(added_list[i].text);
        free(added_list);
        i4_strmap_free(&vmap); i4_strmap_free(&mmap_t);
        i4_set_err(err, err_cap, "OOM allocating token id buffer");
        return -1;
    }
    int n_out = 0;
    bool tok_oom = false;

    /* Qwen2 / GPT-2 pre-tokenization + greedy added-token matching before BPE. */
    const char *p = prompt;
    while (*p && n_out < max_tokens && !tok_oom) {
        /* 1. Check added_tokens literal match at current position */
        bool matched_added = false;
        for (size_t ai = 0; ai < added_cnt; ai++) {
            size_t al = added_list[ai].len;
            if (al > 0 && strncmp(p, added_list[ai].text, al) == 0) {
                ids[n_out++] = added_list[ai].id;
                p += al;
                matched_added = true;
                break;
            }
        }
        if (matched_added) continue;

        /* 2. Compute next Qwen2/GPT-2 pre-token chunk (stopping before any added token) */
        const char *cs = p;
        size_t clen = 0;
        if (p[0] == '\'') {
            /* Contractions: 's, 't, 'm, 'd, 're, 've, 'll (case-insensitive) */
            unsigned char c1 = (unsigned char)tolower((unsigned char)p[1]);
            unsigned char c2 = p[1] ? (unsigned char)tolower((unsigned char)p[2]) : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') clen = 2u;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) clen = 3u;
        }
        if (clen == 0) {
            unsigned char b0 = (unsigned char)p[0];
            if (isdigit(b0)) {
                /* Qwen2 splits digits individually: \p{N} */
                clen = 1u;
            } else if (b0 == '\r' || b0 == '\n') {
                size_t k = 0;
                while (p[k] == '\r' || p[k] == '\n') k++;
                clen = k;
            } else if (isspace(b0)) {
                size_t k = 0;
                while (p[k] && isspace((unsigned char)p[k]) && p[k] != '\r' && p[k] != '\n') k++;
                if (k == 1u && p[1] && !isspace((unsigned char)p[1]) && !isdigit((unsigned char)p[1])) {
                    /* Leading single space attached to word or punctuation run */
                    unsigned char b1 = (unsigned char)p[1];
                    if (isalpha(b1) || b1 >= 0x80u) {
                        size_t j = 1u;
                        while (p[j] && (isalpha((unsigned char)p[j]) || (unsigned char)p[j] >= 0x80u)) j++;
                        clen = j;
                    } else {
                        size_t j = 1u;
                        while (p[j] && !isspace((unsigned char)p[j]) && !isalnum((unsigned char)p[j]) &&
                               (unsigned char)p[j] < 0x80u && p[j] != '\'') j++;
                        clen = (j > 1u) ? j : 2u;
                    }
                } else {
                    /* Whitespace run (leave last space before a word for the next chunk if k > 1) */
                    if (k > 1u && p[k] && !isspace((unsigned char)p[k]) && !isdigit((unsigned char)p[k])) k--;
                    clen = k;
                }
            } else if (isalpha(b0) || b0 >= 0x80u) {
                size_t j = 0;
                while (p[j] && (isalpha((unsigned char)p[j]) || (unsigned char)p[j] >= 0x80u)) j++;
                clen = j;
            } else {
                size_t j = 0;
                while (p[j] && !isspace((unsigned char)p[j]) && !isalnum((unsigned char)p[j]) &&
                       (unsigned char)p[j] < 0x80u && (j == 0 || p[j] != '\'')) j++;
                clen = (j > 0u) ? j : 1u;
            }
        }
        /* Clamp chunk before any embedded added_token */
        if (added_cnt > 0 && clen > 1u) {
            for (size_t off = 1u; off < clen; off++) {
                bool hit = false;
                for (size_t ai = 0; ai < added_cnt; ai++) {
                    if (added_list[ai].len > 0 && strncmp(cs + off, added_list[ai].text, added_list[ai].len) == 0) {
                        clen = off;
                        hit = true;
                        break;
                    }
                }
                if (hit) break;
            }
        }
        if (clen == 0) break;
        p = cs + clen;

        char **syms = (char **)calloc(clen, sizeof(char *));
        size_t *slens = (size_t *)calloc(clen, sizeof(size_t));
        size_t n_syms = 0;
        if (!syms || !slens) {
            free(syms); free(slens);
            tok_oom = true;
            break;
        }
        for (size_t i = 0; i < clen; i++) {
            char u[4]; size_t ul = 0;
            i4_byte_to_gpt2_utf8((uint8_t)cs[i], u, &ul);
            syms[i] = (char *)malloc(ul + 1u);
            if (!syms[i]) { tok_oom = true; break; }
            memcpy(syms[i], u, ul);
            syms[i][ul] = '\0';
            slens[i] = ul;
            n_syms++;
        }

        while (!tok_oom && n_syms > 1u) {
            int32_t best_rank = INT32_MAX;
            size_t best_idx = (size_t)-1;
            for (size_t i = 0; i + 1u < n_syms; i++) {
                size_t pl = slens[i] + slens[i + 1u] + 1u;
                char stack_buf[512];
                char *pb = (pl < sizeof(stack_buf)) ? stack_buf : (char *)malloc(pl + 1u);
                if (!pb) { tok_oom = true; break; }
                memcpy(pb, syms[i], slens[i]);
                pb[slens[i]] = '\x01';
                memcpy(pb + slens[i] + 1u, syms[i + 1u], slens[i + 1u]);
                int32_t rank = 0;
                if (i4_strmap_get(&mmap_t, pb, pl, &rank) && rank < best_rank) {
                    best_rank = rank;
                    best_idx = i;
                }
                if (pb != stack_buf) free(pb);
            }
            if (tok_oom || best_idx == (size_t)-1) break;
            size_t nl = slens[best_idx] + slens[best_idx + 1u];
            char *merged = (char *)malloc(nl + 1u);
            if (!merged) { tok_oom = true; break; }
            memcpy(merged, syms[best_idx], slens[best_idx]);
            memcpy(merged + slens[best_idx], syms[best_idx + 1u], slens[best_idx + 1u]);
            merged[nl] = '\0';
            free(syms[best_idx]);
            free(syms[best_idx + 1u]);
            syms[best_idx] = merged;
            slens[best_idx] = nl;
            for (size_t j = best_idx + 1u; j + 1u < n_syms; j++) {
                syms[j] = syms[j + 1u];
                slens[j] = slens[j + 1u];
            }
            n_syms--;
        }

        /* Always free ALL syms even when n_out hits max_tokens (prevents truncation leak). */
        bool unknown_sym = false;
        for (size_t i = 0; i < n_syms; i++) {
            if (!tok_oom && !unknown_sym && n_out < max_tokens) {
                int32_t tid = 0;
                if (i4_strmap_get(&vmap, syms[i], slens[i], &tid) && tid >= 0 && tid < vocab_size) {
                    ids[n_out++] = tid;
                } else {
                    unknown_sym = true;
                }
            }
            free(syms[i]);
        }
        free(syms);
        free(slens);
        if (unknown_sym) {
            for (size_t i = 0; i < added_cnt; i++) free(added_list[i].text);
            free(added_list);
            i4_strmap_free(&vmap);
            i4_strmap_free(&mmap_t);
            free(ids);
            i4_set_err(err, err_cap, "BPE tokenizer encountered unknown symbol not in vocab");
            return -1;
        }
    }

    for (size_t i = 0; i < added_cnt; i++) free(added_list[i].text);
    free(added_list);
    i4_strmap_free(&vmap);
    i4_strmap_free(&mmap_t);
    if (tok_oom) {
        free(ids);
        i4_set_err(err, err_cap, "OOM during BPE tokenization");
        return -1;
    }
    if (n_out == 0) {
        if (prompt[0] != '\0') {
            free(ids);
            i4_set_err(err, err_cap, "BPE tokenization produced empty token sequence for non-empty prompt");
            return -1;
        }
        ids[n_out++] = 0;
    }
    *out_ids = ids;
    *out_len = n_out;
    return 0;
}

/* Apply 1D NeoX split-half RoPE to [n_heads, seq_len, head_dim]. */
static void i4_qwen_apply_rope_1d(float *x, int n_heads, int seq_len, int head_dim, double rope_theta) {
    if (!x || n_heads <= 0 || seq_len <= 0 || head_dim < 2) return;
    const int half = head_dim / 2;
    float cs_stack[256], sn_stack[256];
    float *cs = cs_stack, *sn = sn_stack;
    if (half > 256) {
        cs = (float *)malloc((size_t)half * sizeof(float));
        sn = (float *)malloc((size_t)half * sizeof(float));
        if (!cs || !sn) {
            free(cs);
            free(sn);
            for (int t = 0; t < seq_len; t++) {
                for (int i = 0; i < half; i++) {
                    double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)head_dim);
                    double ang = (double)t * inv_freq;
                    float c = (float)cos(ang), s = (float)sin(ang);
                    for (int h = 0; h < n_heads; h++) {
                        float *v = x + ((size_t)h * (size_t)seq_len + (size_t)t) * (size_t)head_dim;
                        float x0 = v[i], x1 = v[i + half];
                        v[i]        = x0 * c - x1 * s;
                        v[i + half] = x1 * c + x0 * s;
                    }
                }
            }
            return;
        }
    }
    for (int t = 0; t < seq_len; t++) {
        for (int i = 0; i < half; i++) {
            double inv_freq = 1.0 / pow(rope_theta, (double)(2 * i) / (double)head_dim);
            double ang = (double)t * inv_freq;
            cs[i] = (float)cos(ang);
            sn[i] = (float)sin(ang);
        }
        for (int h = 0; h < n_heads; h++) {
            float *v = x + ((size_t)h * (size_t)seq_len + (size_t)t) * (size_t)head_dim;
            tripi_rope_neox_head_f32(v, cs, sn, (size_t)head_dim);
        }
    }
    if (cs != cs_stack) {
        free(cs);
        free(sn);
    }
}

/* Streaming layer-by-layer Qwen3-VL-8B NF4 36-block / 13-tap hidden-state feature extractor.
 * Writes tapped layers directly into the final interleaved [L, H, num_taps] output buffer
 * (halving peak tap RAM vs intermediate per-layer copies), frees each layer immediately,
 * and unmaps text_encoder/model.safetensors before returning so it never coexists with DiT! */
static int i4_qwen3vl_encode_prompt(
    const char *model_dir,
    const char *prompt,
    const TriPiIdeogram4Config *dit_cfg,
    int n_threads,
    float **out_features,
    int *out_num_tokens,
    char *err,
    size_t err_cap
) {
    char te_dir[1024], te_cfg_path[1024];
    snprintf(te_dir, sizeof(te_dir), "%s/text_encoder", model_dir);
    snprintf(te_cfg_path, sizeof(te_cfg_path), "%s/text_encoder/config.json", model_dir);

    I4Qwen3VlCfg qc;
    i4_qwen3vl_cfg_default(&qc);
    if (i4_path_is_file(te_cfg_path)) {
        if (i4_qwen3vl_cfg_from_json(te_cfg_path, &qc) != 0) {
            i4_set_err(err, err_cap, "invalid Qwen3-VL text_encoder/config.json at %s", te_cfg_path);
            return -1;
        }
    }

    /* NEW-P0-2: Validate Qwen3-VL geometry before any allocation or indexing */
    int H   = qc.hidden_size;
    int FF  = qc.intermediate_size;
    int NH  = qc.num_heads;
    int NKV = qc.num_kv_heads;
    int HD  = qc.head_dim;
    int num_taps = dit_cfg->num_activation_layers > 0 ? dit_cfg->num_activation_layers : TRIPI_I4_NUM_ACTIVATION_LAYERS;
    if (qc.num_layers <= 0 || H <= 0 || FF <= 0 || NH <= 0 || NKV <= 0 || HD <= 0 ||
        qc.vocab_size <= 0 || (HD % 2) != 0 || NH < NKV || (NH % NKV) != 0) {
        i4_set_err(err, err_cap,
                   "invalid Qwen3-VL config (nl=%d H=%d FF=%d NH=%d NKV=%d HD=%d V=%d)",
                   qc.num_layers, H, FF, NH, NKV, HD, qc.vocab_size);
        return -1;
    }

    /* NEW-P0-1: Validate H * num_taps == dit_cfg->llm_features_dim with overflow-checked math */
    size_t feat_dim = 0;
    if (!i4_mul_sz((size_t)H, (size_t)num_taps, &feat_dim) ||
        dit_cfg->llm_features_dim <= 0 || feat_dim != (size_t)dit_cfg->llm_features_dim) {
        i4_set_err(err, err_cap,
                   "Qwen3-VL feature dim mismatch (%d * %d != dit llm_features_dim %d)",
                   H, num_taps, dit_cfg->llm_features_dim);
        return -1;
    }

    int max_tok = dit_cfg->max_text_tokens > 0 ? dit_cfg->max_text_tokens : TRIPI_I4_DEFAULT_MAX_TEXT_TOKENS;
    int32_t *tok_ids = NULL;
    int L = 0;
    if (i4_tokenize_prompt(model_dir, prompt, qc.vocab_size, max_tok, &tok_ids, &L, err, err_cap) != 0) {
        return -1;
    }
    if (L <= 0) {
        free(tok_ids);
        i4_set_err(err, err_cap, "empty token sequence");
        return -1;
    }

    /* Overflow-checked buffer byte sizes */
    size_t q_dim_sz = 0, kv_dim_sz = 0, lh_sz = 0, lq_sz = 0, lkv_sz = 0, lff_sz = 0, feat_total = 0;
    size_t lh_b = 0, lq_b = 0, lkv_b = 0, lff_b = 0, feat_b = 0;
    if (!i4_mul_sz((size_t)NH, (size_t)HD, &q_dim_sz) ||
        !i4_mul_sz((size_t)NKV, (size_t)HD, &kv_dim_sz) ||
        q_dim_sz > (size_t)INT32_MAX || kv_dim_sz > (size_t)INT32_MAX ||
        !i4_mul_sz((size_t)L, (size_t)H, &lh_sz) ||
        !i4_mul_sz((size_t)L, q_dim_sz, &lq_sz) ||
        !i4_mul_sz((size_t)L, kv_dim_sz, &lkv_sz) ||
        !i4_mul_sz((size_t)L, (size_t)FF, &lff_sz) ||
        !i4_mul_sz((size_t)L, feat_dim, &feat_total) ||
        !i4_mul_sz(lh_sz, sizeof(float), &lh_b) ||
        !i4_mul_sz(lq_sz, sizeof(float), &lq_b) ||
        !i4_mul_sz(lkv_sz, sizeof(float), &lkv_b) ||
        !i4_mul_sz(lff_sz, sizeof(float), &lff_b) ||
        !i4_mul_sz(feat_total, sizeof(float), &feat_b)) {
        free(tok_ids);
        i4_set_err(err, err_cap, "Qwen3-VL buffer size overflow");
        return -1;
    }
    /* Hard 4 GiB total scratch+feature budget for unified-memory safety
     * (accounts for feats, h/h_norm/o_out, q_buf/qt/a_out, k_buf/v_buf/kt/vt, g_buf/u_buf, scores, tap_layers). */
    {
        const uint64_t kMaxTeMem = 4ULL * 1024ULL * 1024ULL * 1024ULL;
        uint64_t scores_b = (uint64_t)L * (uint64_t)sizeof(float);
        uint64_t taps_b   = (uint64_t)num_taps * (uint64_t)sizeof(int);
        uint64_t parts[7] = {
            (uint64_t)feat_b,
            3ULL * (uint64_t)lh_b,
            3ULL * (uint64_t)lq_b,
            4ULL * (uint64_t)lkv_b,
            2ULL * (uint64_t)lff_b,
            scores_b,
            taps_b
        };
        uint64_t total_b = 0;
        bool cap_hit = false;
        for (int pi = 0; pi < 7; pi++) {
            if (parts[pi] > kMaxTeMem || total_b > kMaxTeMem - parts[pi]) {
                cap_hit = true;
                break;
            }
            total_b += parts[pi];
        }
        if (cap_hit) {
            free(tok_ids);
            i4_set_err(err, err_cap, "Qwen3-VL scratch budget exceeded (> %llu bytes)",
                       (unsigned long long)kMaxTeMem);
            return -1;
        }
    }

    I4WeightArchive *ar = i4_archive_open(te_dir, err, err_cap);
    if (!ar) { free(tok_ids); return -1; }

    /* NEW-P0-3: Validate embedding tensor dtype (F32/F16/BF16 only), rank, dims, and byte extent */
    const I4RawTensor *t_emb = i4_archive_find(ar, "language_model.embed_tokens.weight");
    if (!t_emb) t_emb = i4_archive_find(ar, "model.embed_tokens.weight");
    if (!t_emb || !t_emb->ptr) {
        free(tok_ids); i4_archive_close(ar);
        i4_set_err(err, err_cap, "Qwen3-VL missing language_model.embed_tokens.weight");
        return -1;
    }
    size_t elem_sz = 0;
    if (t_emb->dtype == I4_RAW_F32)       elem_sz = 4u;
    else if (t_emb->dtype == I4_RAW_BF16) elem_sz = 2u;
    else if (t_emb->dtype == I4_RAW_F16)  elem_sz = 2u;
    else {
        free(tok_ids); i4_archive_close(ar);
        i4_set_err(err, err_cap, "Qwen3-VL embed_tokens.weight has unsupported dtype (expected F32/BF16/F16)");
        return -1;
    }
    if (t_emb->ndims != 2 || t_emb->dims[0] == 0 || t_emb->dims[1] != (uint64_t)H) {
        free(tok_ids); i4_archive_close(ar);
        i4_set_err(err, err_cap, "Qwen3-VL embed_tokens.weight shape mismatch (expected [V, %d])", H);
        return -1;
    }
    size_t row_bytes = 0;
    if (!i4_mul_sz((size_t)H, elem_sz, &row_bytes)) {
        free(tok_ids); i4_archive_close(ar);
        i4_set_err(err, err_cap, "Qwen3-VL embed_tokens row size overflow");
        return -1;
    }

    int nt = i4_auto_threads(n_threads);
    int *tap_layers = (int *)calloc((size_t)num_taps, sizeof(int));
    float *feats    = (float *)i4_alloc64(feat_b);
    float *h        = (float *)i4_alloc64(lh_b);
    float *h_norm   = (float *)i4_alloc64(lh_b);
    float *q_buf    = (float *)i4_alloc64(lq_b);
    float *k_buf    = (float *)i4_alloc64(lkv_b);
    float *v_buf    = (float *)i4_alloc64(lkv_b);
    float *qt       = (float *)i4_alloc64(lq_b);
    float *kt       = (float *)i4_alloc64(lkv_b);
    float *vt       = (float *)i4_alloc64(lkv_b);
    float *a_out    = (float *)i4_alloc64(lq_b);
    float *o_out    = (float *)i4_alloc64(lh_b);
    float *g_buf    = (float *)i4_alloc64(lff_b);
    float *u_buf    = (float *)i4_alloc64(lff_b);
    float *scores   = (float *)i4_alloc64((size_t)L * sizeof(float));

    if (!tap_layers || !feats || !h || !h_norm || !q_buf || !k_buf || !v_buf ||
        !qt || !kt || !vt || !a_out || !o_out || !g_buf || !u_buf || !scores) {
        free(tap_layers); free(feats);
        free(h); free(h_norm); free(q_buf); free(k_buf); free(v_buf);
        free(qt); free(kt); free(vt); free(a_out); free(o_out);
        free(g_buf); free(u_buf); free(scores);
        free(tok_ids); i4_archive_close(ar);
        i4_set_err(err, err_cap, "OOM allocating Qwen3-VL scratch buffers");
        return -1;
    }

    for (int k = 0; k < num_taps; k++) {
        if (qc.num_layers == 36 && num_taps == TRIPI_I4_NUM_ACTIVATION_LAYERS) {
            tap_layers[k] = TRIPI_I4_QWEN3_VL_LAYERS[k];
        } else {
            tap_layers[k] = (num_taps > 1)
                ? (int)(((int64_t)k * (int64_t)(qc.num_layers - 1)) / (int64_t)(num_taps - 1))
                : (qc.num_layers - 1);
        }
    }

    /* Zero-copy embedding lookup with strict bounds checking (rejects truncated rows) */
    for (int t = 0; t < L; t++) {
        int32_t tid = tok_ids[t];
        size_t off_b = 0;
        if (tid < 0 || (uint64_t)tid >= t_emb->dims[0] ||
            !i4_mul_sz((size_t)tid, row_bytes, &off_b) ||
            off_b > t_emb->nbytes || row_bytes > t_emb->nbytes - off_b) {
            free(tap_layers); free(feats);
            free(h); free(h_norm); free(q_buf); free(k_buf); free(v_buf);
            free(qt); free(kt); free(vt); free(a_out); free(o_out);
            free(g_buf); free(u_buf); free(scores);
            free(tok_ids); i4_archive_close(ar);
            i4_set_err(err, err_cap, "Qwen3-VL embed_tokens.weight truncated or token id %d out of range", tid);
            return -1;
        }
        const uint8_t *src = t_emb->ptr + off_b;
        float *dst = h + (size_t)t * (size_t)H;
        if (t_emb->dtype == I4_RAW_BF16) {
            const uint16_t *s16 = (const uint16_t *)src;
            for (int d = 0; d < H; d++) dst[d] = tripi_i4_bf16_to_f32(s16[d]);
        } else if (t_emb->dtype == I4_RAW_F16) {
            const uint16_t *s16 = (const uint16_t *)src;
            for (int d = 0; d < H; d++) dst[d] = tripi_i4_f16_to_f32(s16[d]);
        } else {
            memcpy(dst, src, row_bytes);
        }
    }
    free(tok_ids);

    const char *pfx = i4_archive_find(ar, "language_model.layers.0.input_layernorm.weight")
                    ? "language_model.layers" : "model.layers";
    int rc = 0;
    float attn_scale = 1.0f / sqrtf((float)HD);
    int gqa_rep = NH / NKV;
    I4ThreadPool *qpool = i4_pool_create(nt);

#ifdef MADV_WILLNEED
    long page_sz_l = sysconf(_SC_PAGESIZE);
    size_t page_sz = (page_sz_l > 0) ? (size_t)page_sz_l : 4096u;
#define I4_ADVISE_QWEN3_BLOCK(layer_idx) do { \
        static const char *const k_sub[] = { \
            "self_attn.q_proj.weight", "self_attn.q_proj.weight.absmax", \
            "self_attn.k_proj.weight", "self_attn.k_proj.weight.absmax", \
            "self_attn.v_proj.weight", "self_attn.v_proj.weight.absmax", \
            "self_attn.o_proj.weight", "self_attn.o_proj.weight.absmax", \
            "mlp.gate_proj.weight",    "mlp.gate_proj.weight.absmax", \
            "mlp.up_proj.weight",      "mlp.up_proj.weight.absmax", \
            "mlp.down_proj.weight",    "mlp.down_proj.weight.absmax" \
        }; \
        char ak[256]; \
        for (size_t ai = 0; ai < sizeof(k_sub) / sizeof(k_sub[0]); ai++) { \
            snprintf(ak, sizeof(ak), "%s.%d.%s", pfx, (layer_idx), k_sub[ai]); \
            const I4RawTensor *at = i4_archive_find(ar, ak); \
            if (at && at->ptr && at->nbytes > 0) { \
                uintptr_t a0 = (uintptr_t)at->ptr & ~(uintptr_t)(page_sz - 1u); \
                uintptr_t a1 = (uintptr_t)at->ptr + (size_t)at->nbytes; \
                if (a1 > a0) (void)madvise((void *)a0, (size_t)(a1 - a0), MADV_WILLNEED); \
            } \
        } \
    } while (0)
    if (qc.num_layers > 0) I4_ADVISE_QWEN3_BLOCK(0);
#endif

    for (int l = 0; l < qc.num_layers; l++) {
        char k[256];
        size_t wb = 0;
        float *in_ln = NULL, *post_ln = NULL, *q_norm = NULL, *k_norm = NULL;
        I4Linear wq = {0}, wk = {0}, wv = {0}, wo = {0}, wg = {0}, wu = {0}, wd = {0};

        snprintf(k, sizeof(k), "%s.%d.input_layernorm.weight", pfx, l);
        in_ln = i4_load_vec_f32(ar, k, (size_t)H, &wb, err, err_cap);
        snprintf(k, sizeof(k), "%s.%d.post_attention_layernorm.weight", pfx, l);
        post_ln = i4_load_vec_f32(ar, k, (size_t)H, &wb, err, err_cap);

        bool norm_ok = (in_ln != NULL && post_ln != NULL);
        if (norm_ok) {
            snprintf(k, sizeof(k), "%s.%d.self_attn.q_norm.weight", pfx, l);
            q_norm = i4_load_vec_f32(ar, k, (size_t)HD, &wb, err, err_cap);
            if (!q_norm) norm_ok = false;
        }
        if (norm_ok) {
            snprintf(k, sizeof(k), "%s.%d.self_attn.k_norm.weight", pfx, l);
            k_norm = i4_load_vec_f32(ar, k, (size_t)HD, &wb, err, err_cap);
            if (!k_norm) norm_ok = false;
        }

        /* P1-C: Zero-copy borrow directly from active mmap archive; all 7 linears are freed
         * at end of block l before i4_archive_close(ar), avoiding ~4.2 GB of copy churn. */
        snprintf(k, sizeof(k), "%s.%d.self_attn.q_proj", pfx, l);
        int ok = (norm_ok &&
                  i4_load_linear_from_archive_ex(ar, k, H, (int)q_dim_sz, false, true, &wq, &wb, err, err_cap) == 0);
        if (ok) {
            snprintf(k, sizeof(k), "%s.%d.self_attn.k_proj", pfx, l);
            ok = (i4_load_linear_from_archive_ex(ar, k, H, (int)kv_dim_sz, false, true, &wk, &wb, err, err_cap) == 0);
        }
        if (ok) {
            snprintf(k, sizeof(k), "%s.%d.self_attn.v_proj", pfx, l);
            ok = (i4_load_linear_from_archive_ex(ar, k, H, (int)kv_dim_sz, false, true, &wv, &wb, err, err_cap) == 0);
        }
        if (ok) {
            snprintf(k, sizeof(k), "%s.%d.self_attn.o_proj", pfx, l);
            ok = (i4_load_linear_from_archive_ex(ar, k, (int)q_dim_sz, H, false, true, &wo, &wb, err, err_cap) == 0);
        }
        if (ok) {
            snprintf(k, sizeof(k), "%s.%d.mlp.gate_proj", pfx, l);
            ok = (i4_load_linear_from_archive_ex(ar, k, H, FF, false, true, &wg, &wb, err, err_cap) == 0);
        }
        if (ok) {
            snprintf(k, sizeof(k), "%s.%d.mlp.up_proj", pfx, l);
            ok = (i4_load_linear_from_archive_ex(ar, k, H, FF, false, true, &wu, &wb, err, err_cap) == 0);
        }
        if (ok) {
            snprintf(k, sizeof(k), "%s.%d.mlp.down_proj", pfx, l);
            ok = (i4_load_linear_from_archive_ex(ar, k, FF, H, false, true, &wd, &wb, err, err_cap) == 0);
        }
        if (!ok) {
            free(in_ln); free(post_ln); free(q_norm); free(k_norm);
            i4_linear_free(&wq); i4_linear_free(&wk); i4_linear_free(&wv); i4_linear_free(&wo);
            i4_linear_free(&wg); i4_linear_free(&wu); i4_linear_free(&wd);
            rc = -1;
            break;
        }
#ifdef MADV_WILLNEED
        if (l + 1 < qc.num_layers) I4_ADVISE_QWEN3_BLOCK(l + 1);
#endif

        /* 1. Self-Attention with required QK-RMSNorm + 1D RoPE + Causal GQA */
        i4_rms_norm(h, in_ln, L, H, qc.rms_norm_eps, h_norm);
        int lin_err = 0;
        if (i4_linear_forward(&wq, h_norm, L, q_buf, qpool) != 0 ||
            i4_linear_forward(&wk, h_norm, L, k_buf, qpool) != 0 ||
            i4_linear_forward(&wv, h_norm, L, v_buf, qpool) != 0) lin_err = -1;

        for (int t = 0; t < L && lin_err == 0; t++) {
            for (int hh = 0; hh < NH; hh++) {
                float *dst = qt + ((size_t)hh * (size_t)L + (size_t)t) * (size_t)HD;
                const float *src = q_buf + ((size_t)t * (size_t)NH + (size_t)hh) * (size_t)HD;
                i4_rms_norm(src, q_norm, 1, HD, qc.rms_norm_eps, dst);
            }
            for (int kh = 0; kh < NKV; kh++) {
                float *dk = kt + ((size_t)kh * (size_t)L + (size_t)t) * (size_t)HD;
                float *dv = vt + ((size_t)kh * (size_t)L + (size_t)t) * (size_t)HD;
                const float *sk = k_buf + ((size_t)t * (size_t)NKV + (size_t)kh) * (size_t)HD;
                const float *sv = v_buf + ((size_t)t * (size_t)NKV + (size_t)kh) * (size_t)HD;
                i4_rms_norm(sk, k_norm, 1, HD, qc.rms_norm_eps, dk);
                memcpy(dv, sv, (size_t)HD * sizeof(float));
            }
        }
        i4_qwen_apply_rope_1d(qt, NH, L, HD, qc.rope_theta);
        i4_qwen_apply_rope_1d(kt, NKV, L, HD, qc.rope_theta);

        for (int hh = 0; hh < NH; hh++) {
            int kh = hh / gqa_rep;
            const float *qh = qt + (size_t)hh * (size_t)L * (size_t)HD;
            const float *khp = kt + (size_t)kh * (size_t)L * (size_t)HD;
            const float *vhp = vt + (size_t)kh * (size_t)L * (size_t)HD;
            for (int i = 0; i < L; i++) {
                const float *qi = qh + (size_t)i * (size_t)HD;
                float max_s = -INFINITY;
                for (int t = 0; t <= i; t++) {
                    float s = i4_dot_f32(qi, khp + (size_t)t * (size_t)HD, HD) * attn_scale;
                    scores[t] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int t = 0; t <= i; t++) {
                    scores[t] = expf(scores[t] - max_s);
                    sum_e += scores[t];
                }
                float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                float *oi = a_out + ((size_t)i * (size_t)NH + (size_t)hh) * (size_t)HD;
                memset(oi, 0, (size_t)HD * sizeof(float));
                for (int t = 0; t <= i; t++) {
                    float w = scores[t] * inv_s;
                    const float *vt_row = vhp + (size_t)t * (size_t)HD;
                    for (int d = 0; d < HD; d++) oi[d] += w * vt_row[d];
                }
            }
        }
        if (lin_err == 0 && i4_linear_forward(&wo, a_out, L, o_out, qpool) != 0) lin_err = -1;
        if (lin_err == 0) {
            for (size_t i = 0; i < lh_sz; i++) h[i] += o_out[i];

            /* 2. SwiGLU MLP */
            i4_rms_norm(h, post_ln, L, H, qc.rms_norm_eps, h_norm);
            if (i4_linear_forward(&wg, h_norm, L, g_buf, qpool) != 0 ||
                i4_linear_forward(&wu, h_norm, L, u_buf, qpool) != 0) lin_err = -1;
            if (lin_err == 0) {
                for (size_t i = 0; i < lff_sz; i++) {
                    float gv = g_buf[i];
                    g_buf[i] = (gv / (1.0f + expf(-gv))) * u_buf[i];
                }
                if (i4_linear_forward(&wd, g_buf, L, o_out, qpool) != 0) lin_err = -1;
                if (lin_err == 0) {
                    for (size_t i = 0; i < lh_sz; i++) h[i] += o_out[i];
                }
            }
        }

        /* Free layer weights immediately */
        free(in_ln); free(post_ln); free(q_norm); free(k_norm);
        i4_linear_free(&wq); i4_linear_free(&wk); i4_linear_free(&wv); i4_linear_free(&wo);
        i4_linear_free(&wg); i4_linear_free(&wu); i4_linear_free(&wd);
        if (lin_err != 0) {
            i4_set_err(err, err_cap, "OOM in Qwen3-VL linear worker at layer %d", l);
            rc = -1;
            break;
        }

        /* NEW-P1-6: Write directly into final interleaved [L, H, num_taps] output buffer */
        for (int k_tap = 0; k_tap < num_taps; k_tap++) {
            if (tap_layers[k_tap] == l) {
                for (int t = 0; t < L; t++) {
                    const float *hr = h + (size_t)t * (size_t)H;
                    float *fr = feats + (size_t)t * feat_dim;
                    for (int d = 0; d < H; d++) {
                        fr[(size_t)d * (size_t)num_taps + (size_t)k_tap] = hr[d];
                    }
                }
            }
        }
    }

    i4_pool_destroy(qpool);
#ifdef MADV_WILLNEED
#undef I4_ADVISE_QWEN3_BLOCK
#endif
    i4_archive_close(ar);
    free(tap_layers);
    free(h); free(h_norm); free(q_buf); free(k_buf); free(v_buf);
    free(qt); free(kt); free(vt); free(a_out); free(o_out);
    free(g_buf); free(u_buf); free(scores);

    if (rc == 0) {
        *out_features = feats;
        *out_num_tokens = L;
    } else {
        free(feats);
    }
    return rc;
}

int tripi_i4_generate_png(
    const char *model_dir,
    const char *prompt,
    const TriPiIdeogram4GenConfig *gcfg,
    uint8_t **out_png,
    size_t *out_png_len,
    TriPiIdeogram4Stats *stats,
    char *err,
    size_t err_cap
) {
    if (!model_dir || !gcfg || !out_png || !out_png_len) {
        i4_set_err(err, err_cap, "invalid arguments to tripi_i4_generate_png");
        return -1;
    }

    TriPiIdeogram4Config dir_cfg;
    if (tripi_i4_config_from_dir(model_dir, &dir_cfg) != 0) {
        (void)i4_validate_config(&dir_cfg, err, err_cap);
        return -1;
    }

    char te_dir[1024], te_st[1024], tok_file[1024];
    snprintf(te_dir, sizeof(te_dir), "%s/text_encoder", model_dir);
    snprintf(te_st, sizeof(te_st), "%s/text_encoder/model.safetensors", model_dir);
    snprintf(tok_file, sizeof(tok_file), "%s/tokenizer/tokenizer.json", model_dir);
    bool has_te_weights = (i4_path_is_file(te_st) || i4_dir_has_safetensors(te_dir));
    bool has_tokenizer  = i4_path_is_file(tok_file);
    bool has_text_encoder = has_te_weights && has_tokenizer;

    const char *synth_env = getenv("TRIPI_I4_SYNTHETIC_COND");
    bool allow_synth = (synth_env && strcmp(synth_env, "1") == 0);

    int num_text_tokens = 0;
    float *text_features = NULL;

    if (prompt && prompt[0]) {
        if (has_text_encoder) {
            /* Phase 1: Run Qwen3-VL-8B NF4 36-block / 13-tap encoder & free it BEFORE loading DiT+VAE */
            if (i4_qwen3vl_encode_prompt(model_dir, prompt, &dir_cfg, gcfg->n_threads,
                                         &text_features, &num_text_tokens, err, err_cap) != 0) {
                return -1;
            }
        } else if (allow_synth) {
            int LD = dir_cfg.llm_features_dim;
            int max_tok = dir_cfg.max_text_tokens > 0 ? dir_cfg.max_text_tokens : 64;
            if (max_tok > 64) max_tok = 64;
            uint64_t tok_hashes[64];
            const char *p = prompt;
            while (*p && num_text_tokens < max_tok) {
                while (*p && isspace((unsigned char)*p)) p++;
                if (!*p) break;
                uint64_t h = 0xcbf29ce484222325ULL;
                while (*p && !isspace((unsigned char)*p)) {
                    h ^= (uint64_t)(unsigned char)(*p++);
                    h *= 0x100000001b3ULL;
                }
                tok_hashes[num_text_tokens++] = h;
            }
            if (num_text_tokens > 0 && LD > 0) {
                text_features = (float *)i4_alloc64((size_t)num_text_tokens * (size_t)LD * sizeof(float));
                if (!text_features) {
                    i4_set_err(err, err_cap, "OOM allocating prompt features");
                    return -1;
                }
                for (int t = 0; t < num_text_tokens; t++) {
                    I4Rng prng;
                    i4_rng_seed(&prng, tok_hashes[t] ^ ((uint64_t)t * 0x9e3779b97f4a7c15ULL));
                    float *row = text_features + (size_t)t * (size_t)LD;
                    for (int d = 0; d < LD; d++) {
                        row[d] = i4_rng_normal(&prng) * 0.1f;
                    }
                }
            }
        } else {
            if (!has_te_weights && !has_tokenizer) {
                i4_set_err(err, err_cap,
                           "Ideogram 4 requires Qwen3-VL text encoder and tokenizer "
                           "(missing text_encoder/*.safetensors and tokenizer/tokenizer.json; "
                           "pass features via tripi_i4_generate_png_from_features() or set TRIPI_I4_SYNTHETIC_COND=1)");
            } else if (!has_te_weights) {
                i4_set_err(err, err_cap,
                           "Ideogram 4 requires Qwen3-VL text encoder weights "
                           "(missing text_encoder/*.safetensors; pass features via "
                           "tripi_i4_generate_png_from_features() or set TRIPI_I4_SYNTHETIC_COND=1)");
            } else {
                i4_set_err(err, err_cap,
                           "Ideogram 4 requires Qwen3-VL tokenizer "
                           "(missing tokenizer/tokenizer.json; pass features via "
                           "tripi_i4_generate_png_from_features() or set TRIPI_I4_SYNTHETIC_COND=1)");
            }
            return TRIPI_I4_ERR_UNSUPPORTED;
        }
    }

    /* Phase 2: Load DiT + FLUX.2 VAE now that text encoder is completely freed */
    TriPiIdeogram4 *pipe = tripi_i4_pipeline_load(model_dir, &dir_cfg, gcfg->n_threads, err, err_cap);
    if (!pipe) {
        free(text_features);
        return -1;
    }

    int rc = tripi_i4_generate_png_from_features(pipe, text_features, num_text_tokens,
                                                 gcfg, out_png, out_png_len, stats, err, err_cap);
    free(text_features);
    tripi_i4_pipeline_free(pipe);
    return rc;
}

/* Internal host-test hook: build a deterministic synthetic I4Linear of any
 * TriPiI4WeightDtype and execute i4_linear_forward via I4ThreadPool. */
int tripi_i4_test_linear_forward_dtype(
    TriPiI4WeightDtype dtype,
    int M,
    int N,
    int K,
    int n_threads,
    uint64_t seed,
    const float *x,
    float *y
) {
    if (!x || !y || M <= 0 || N <= 0 || K <= 0) return -1;
    size_t ne = (size_t)N * (size_t)K;
    float *w_ref = (float *)i4_alloc64(ne * sizeof(float));
    float *bias  = (float *)i4_alloc64((size_t)N * sizeof(float));
    if (!w_ref || !bias) {
        free(w_ref); free(bias);
        return -1;
    }
    I4Rng rng;
    i4_rng_seed(&rng, seed);
    float s_init = 1.0f / sqrtf((float)K);
    for (size_t i = 0; i < ne; i++) w_ref[i] = i4_rng_normal(&rng) * s_init;
    for (int r = 0; r < N; r++) bias[r] = i4_rng_normal(&rng) * 0.1f;

    I4Linear lin;
    memset(&lin, 0, sizeof(lin));
    lin.in_features  = K;
    lin.out_features = N;
    lin.dtype        = dtype;
    lin.bias         = bias;

    int prep_rc = 0;
    switch (dtype) {
        case TRIPI_I4_DTYPE_F32:
            lin.weight = w_ref;
            w_ref = NULL;
            break;
        case TRIPI_I4_DTYPE_F16: {
            uint16_t *w16 = (uint16_t *)i4_alloc64(ne * sizeof(uint16_t));
            if (!w16) { prep_rc = -1; break; }
            for (size_t i = 0; i < ne; i++) w16[i] = tripi_i4_f32_to_f16(w_ref[i]);
            lin.weight = w16;
            break;
        }
        case TRIPI_I4_DTYPE_BF16: {
            uint16_t *w16 = (uint16_t *)i4_alloc64(ne * sizeof(uint16_t));
            if (!w16) { prep_rc = -1; break; }
            for (size_t i = 0; i < ne; i++) w16[i] = tripi_i4_f32_to_bf16(w_ref[i]);
            lin.weight = w16;
            break;
        }
        case TRIPI_I4_DTYPE_FP8_E4M3: {
            uint8_t *w8 = (uint8_t *)i4_alloc64(ne);
            float *sc = (float *)i4_alloc64((size_t)N * sizeof(float));
            if (!w8 || !sc) { free(w8); free(sc); prep_rc = -1; break; }
            for (int r = 0; r < N; r++) {
                const float *wr = w_ref + (size_t)r * (size_t)K;
                float amax = 1e-6f;
                for (int c = 0; c < K; c++) {
                    float a = fabsf(wr[c]);
                    if (a > amax) amax = a;
                }
                float row_s = amax / 448.0f;
                sc[r] = row_s;
                for (int c = 0; c < K; c++) {
                    w8[(size_t)r * (size_t)K + (size_t)c] = tripi_i4_f32_to_fp8_e4m3fn(wr[c] / row_s);
                }
            }
            lin.weight    = w8;
            lin.row_scale = sc;
            break;
        }
        case TRIPI_I4_DTYPE_NF4: {
            int bs = 64;
            size_t n_bytes = (ne + 1u) / 2u;
            size_t n_blks  = (ne + (size_t)bs - 1u) / (size_t)bs;
            uint8_t *wp = (uint8_t *)i4_alloc64(n_bytes);
            float *am = (float *)i4_alloc64(n_blks * sizeof(float));
            if (!wp || !am) { free(wp); free(am); prep_rc = -1; break; }
            for (size_t b = 0; b < n_blks; b++) {
                size_t start = b * (size_t)bs;
                size_t end = start + (size_t)bs;
                if (end > ne) end = ne;
                float amax = 1e-6f;
                for (size_t i = start; i < end; i++) {
                    float a = fabsf(w_ref[i]);
                    if (a > amax) amax = a;
                }
                am[b] = amax;
                for (size_t i = start; i < end; i++) {
                    float v = w_ref[i] / amax;
                    uint8_t best_q = 0;
                    float best_d = fabsf(v - TRIPI_I4_NF4_LUT[0]);
                    for (uint8_t q = 1; q < 16; q++) {
                        float d = fabsf(v - TRIPI_I4_NF4_LUT[q]);
                        if (d < best_d) { best_d = d; best_q = q; }
                    }
                    if ((i & 1u) == 0u) wp[i >> 1] |= (uint8_t)(best_q << 4);
                    else                wp[i >> 1] |= best_q;
                }
            }
            lin.weight    = wp;
            lin.absmax    = am;
            lin.blocksize = bs;
            break;
        }
        case TRIPI_I4_DTYPE_Q8_0: {
            size_t bpr = ((size_t)K + 31u) / 32u;
            uint8_t *wq = (uint8_t *)i4_alloc64((size_t)N * bpr * 34u);
            if (!wq) { prep_rc = -1; break; }
            for (int r = 0; r < N; r++) {
                const float *wr = w_ref + (size_t)r * (size_t)K;
                uint8_t *rb = wq + (size_t)r * bpr * 34u;
                for (size_t b = 0; b < bpr; b++) {
                    int c0 = (int)(b * 32u);
                    int lim = (c0 + 32 <= K) ? 32 : (K - c0);
                    float amax = 1e-6f;
                    for (int j = 0; j < lim; j++) {
                        float a = fabsf(wr[c0 + j]);
                        if (a > amax) amax = a;
                    }
                    float d = amax / 127.0f;
                    uint16_t d16 = tripi_i4_f32_to_f16(d);
                    float d_actual = tripi_i4_f16_to_f32(d16);
                    if (d_actual == 0.0f) d_actual = 1e-6f;
                    memcpy(rb + b * 34u, &d16, 2);
                    int8_t *qs = (int8_t *)(rb + b * 34u + 2u);
                    for (int j = 0; j < lim; j++) {
                        int qv = (int)lroundf(wr[c0 + j] / d_actual);
                        if (qv < -127) qv = -127;
                        if (qv >  127) qv =  127;
                        qs[j] = (int8_t)qv;
                    }
                }
            }
            lin.weight = wq;
            break;
        }
        case TRIPI_I4_DTYPE_Q4_0: {
            size_t bpr = ((size_t)K + 31u) / 32u;
            uint8_t *wq = (uint8_t *)i4_alloc64((size_t)N * bpr * 18u);
            if (!wq) { prep_rc = -1; break; }
            for (int r = 0; r < N; r++) {
                const float *wr = w_ref + (size_t)r * (size_t)K;
                uint8_t *rb = wq + (size_t)r * bpr * 18u;
                for (size_t b = 0; b < bpr; b++) {
                    int c0 = (int)(b * 32u);
                    int lim = (c0 + 32 <= K) ? 32 : (K - c0);
                    float amax = 1e-6f;
                    for (int j = 0; j < lim; j++) {
                        float a = fabsf(wr[c0 + j]);
                        if (a > amax) amax = a;
                    }
                    float d = amax / 7.0f;
                    uint16_t d16 = tripi_i4_f32_to_f16(d);
                    float d_actual = tripi_i4_f16_to_f32(d16);
                    if (d_actual == 0.0f) d_actual = 1e-6f;
                    memcpy(rb + b * 18u, &d16, 2);
                    uint8_t *qs = rb + b * 18u + 2u;
                    for (int j = 0; j < 16; j++) {
                        int lo = (j < lim) ? (int)lroundf(wr[c0 + j] / d_actual) + 8 : 8;
                        int hi = (j + 16 < lim) ? (int)lroundf(wr[c0 + j + 16] / d_actual) + 8 : 8;
                        if (lo < 0) lo = 0;
                        if (lo > 15) lo = 15;
                        if (hi < 0) hi = 0;
                        if (hi > 15) hi = 15;
                        qs[j] = (uint8_t)((lo & 0x0F) | ((hi & 0x0F) << 4));
                    }
                }
            }
            lin.weight = wq;
            break;
        }
        default:
            prep_rc = -1;
            break;
    }
    free(w_ref);

    int rc = -1;
    if (prep_rc == 0) {
        I4ThreadPool *pool = i4_pool_create(n_threads);
        rc = i4_linear_forward(&lin, x, M, y, pool);
        i4_pool_destroy(pool);
    }
    i4_linear_free(&lin);
    return rc;
}
