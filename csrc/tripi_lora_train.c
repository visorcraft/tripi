/*
 * tripi_lora_train.c - Offline Frozen-Backbone LoRA Trainer & PEFT SafeTensors Exporter
 *                      (X6 / Phase 5D: Dense GQA + Hybrid GDN Chunked BPTT).
 *
 * Pure GNU C11, library-safe error returns (never calls abort()/exit()),
 * zero mutable file-scope globals, fail-closed resource budgeting, on-the-fly
 * quantized row dequantization (zero full-FP32 weight duplication).
 */
#define _GNU_SOURCE

#include "tripi_lora_train.h"
#include "tripi_executor.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_tokenizer.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define LT_HAS_NEON 1
#else
#define LT_HAS_NEON 0
#endif

#define TRIPI_LORA_TRAIN_DEFAULT_MAX_RAM (512ULL * 1024ULL * 1024ULL)
#define TRIPI_LORA_TRAIN_MAX_RANK        1024
#define TRIPI_LORA_TRAIN_MAX_LAYER       255
#define TRIPI_LORA_TRAIN_PI              3.14159265358979323846
#define LT_BWD_ROW_TILE                  64
#define LT_HEAD_TOK_CHUNK                32

/* ============================================================================
 * Shared Internal Helpers
 * ============================================================================ */

static void lt_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static bool u64_mul_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return true;
    *out = a * b;
    return false;
}

static bool u64_add_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return true;
    *out = a + b;
    return false;
}

static uint64_t xorshift64star(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rng_uniform_open(uint64_t *state) {
    uint64_t r = xorshift64star(state) >> 11; /* 53 bits */
    return ((double)r + 0.5) * (1.0 / 9007199254740992.0);
}

static float *alloc_zero_f32(size_t n_elems) {
    if (n_elems == 0) return NULL;
    if (n_elems > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)calloc(n_elems, sizeof(float));
}

static void write_u64_le(uint8_t dst[8], uint64_t v) {
    for (int i = 0; i < 8; i++) dst[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
}

static void write_f32_le(uint8_t dst[4], float f) {
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    dst[0] = (uint8_t)(u & 0xFFu);
    dst[1] = (uint8_t)((u >> 8) & 0xFFu);
    dst[2] = (uint8_t)((u >> 16) & 0xFFu);
    dst[3] = (uint8_t)((u >> 24) & 0xFFu);
}

static float compute_scale(int32_t rank, float alpha, bool use_rslora) {
    double denom = use_rslora ? sqrt((double)rank) : (double)rank;
    return (float)((double)alpha / denom);
}

static int write_all_atomic(const char *path, const uint8_t *data, size_t len,
                            char *err, size_t err_cap) {
    if (!path || !path[0]) {
        lt_set_err(err, err_cap, "tripi_lora_train: empty output path");
        return -1;
    }
    char tmp_path[PATH_MAX];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        lt_set_err(err, err_cap, "tripi_lora_train: output path too long");
        return -1;
    }

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: open('%s') failed: %s", tmp_path, strerror(errno));
        return -1;
    }

    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            close(fd);
            unlink(tmp_path);
            lt_set_err(err, err_cap, "tripi_lora_train: write('%s') failed: %s", tmp_path, strerror(saved));
            return -1;
        }
        off += (size_t)w;
    }

    if (fsync(fd) != 0) {
        int saved = errno;
        close(fd);
        unlink(tmp_path);
        lt_set_err(err, err_cap, "tripi_lora_train: fsync('%s') failed: %s", tmp_path, strerror(saved));
        return -1;
    }
    if (close(fd) != 0) {
        int saved = errno;
        unlink(tmp_path);
        lt_set_err(err, err_cap, "tripi_lora_train: close('%s') failed: %s", tmp_path, strerror(saved));
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        int saved = errno;
        unlink(tmp_path);
        lt_set_err(err, err_cap, "tripi_lora_train: rename('%s' -> '%s') failed: %s",
                   tmp_path, path, strerror(saved));
        return -1;
    }
    return 0;
}

static int sibling_config_path(const char *out_path, char cfg_path[PATH_MAX],
                               char *err, size_t err_cap) {
    const char *slash = strrchr(out_path, '/');
    if (slash && slash > out_path) {
        size_t dlen = (size_t)(slash - out_path);
        if (dlen + 21u >= PATH_MAX) {
            lt_set_err(err, err_cap, "tripi_lora_train: adapter_config.json path too long");
            return -1;
        }
        memcpy(cfg_path, out_path, dlen);
        snprintf(cfg_path + dlen, PATH_MAX - dlen, "/adapter_config.json");
    } else if (slash == out_path) {
        snprintf(cfg_path, PATH_MAX, "/adapter_config.json");
    } else {
        snprintf(cfg_path, PATH_MAX, "adapter_config.json");
    }
    return 0;
}

static float lt_lr_compute(TriPiLoraLrSchedule sched, float lr, float min_lr,
                           uint32_t warmup_steps, uint32_t total_steps, uint32_t step) {
    if (!isfinite(lr) || lr <= 0.0f) return 0.0f;
    double peak = (double)lr;
    double floor_lr = (double)min_lr;
    if (floor_lr < 0.0) floor_lr = 0.0;
    if (floor_lr > peak) floor_lr = peak;

    if (warmup_steps > 0 && step < warmup_steps) {
        double frac = (double)(step + 1u) / (double)warmup_steps;
        return (float)(peak * frac);
    }
    if (sched == TRIPI_LORA_LR_CONSTANT) {
        return (float)peak;
    }
    uint32_t total = (total_steps > warmup_steps) ? total_steps : (warmup_steps + 1u);
    uint32_t decay_steps = total - warmup_steps;
    uint32_t elapsed = (step >= warmup_steps) ? (step - warmup_steps) : 0u;
    if (elapsed >= decay_steps) return (float)floor_lr;

    double progress = (double)elapsed / (double)decay_steps;
    if (sched == TRIPI_LORA_LR_LINEAR) {
        return (float)(peak - (peak - floor_lr) * progress);
    }
    double c = 0.5 * (1.0 + cos(TRIPI_LORA_TRAIN_PI * progress));
    return (float)(floor_lr + (peak - floor_lr) * c);
}

static void adamw_update_vec(float *p, const float *g, float *m, float *v, size_t n,
                             double clip_scale, double lr, double beta1, double beta2,
                             double bc1, double bc2, double eps, double wd) {
    for (size_t i = 0; i < n; i++) {
        double gi = (double)g[i] * clip_scale;
        double mi = beta1 * (double)m[i] + (1.0 - beta1) * gi;
        double vi = beta2 * (double)v[i] + (1.0 - beta2) * gi * gi;
        m[i] = (float)mi;
        v[i] = (float)vi;
        double m_hat = mi / bc1;
        double v_hat = vi / bc2;
        double pi = (double)p[i];
        pi *= (1.0 - lr * wd);
        pi -= lr * m_hat / (sqrt(v_hat) + eps);
        p[i] = (float)pi;
    }
}

static void accum_grad_err(double analytic, double numeric, double *max_abs, double *max_rel) {
    double abs_e = fabs(analytic - numeric);
    double denom = fmax(1e-6, fmax(fabs(analytic), fabs(numeric)));
    double rel_e = abs_e / denom;
    if (abs_e > *max_abs) *max_abs = abs_e;
    if (rel_e > *max_rel) *max_rel = rel_e;
}

/* ============================================================================
 * Part 1: Single-Projection Frozen-Backbone LoRA Trainer (X6)
 * ============================================================================ */

struct TriPiLoraTrainer {
    TriPiLoraTrainConfig cfg;
    TriPiLoraTrainBudget budget;
    const float         *w_frozen; /* Borrowed read-only [out_dim, in_dim] or NULL */

    float   *a;        /* [rank, in_dim] */
    float   *b;        /* [out_dim, rank] */
    float   *da;       /* [rank, in_dim] */
    float   *db;       /* [out_dim, rank] */
    float   *ma;       /* [rank, in_dim] AdamW m */
    float   *va;       /* [rank, in_dim] AdamW v */
    float   *mb;       /* [out_dim, rank] AdamW m */
    float   *vb;       /* [out_dim, rank] AdamW v */

    float   *act_x;    /* [batch_size, in_dim] cached forward input */
    float   *act_mid;  /* [batch_size, rank] cached A * x */
    float   *act_dmid; /* [batch_size, rank] backward scratch */

    int32_t  cached_batch;
    uint32_t step;
};

static int build_safetensors_header(const TriPiLoraTrainConfig *cfg,
                                    uint64_t a_bytes, uint64_t b_bytes,
                                    char *buf, size_t cap, size_t *out_len) {
    const char *mod = tripi_lora_train_slot_peft_name(cfg->slot);
    if (!mod) return -1;

    char name_a[160];
    char name_b[160];
    int na = snprintf(name_a, sizeof(name_a),
                      "base_model.model.model.layers.%d.%s.lora_A.weight",
                      cfg->layer_idx, mod);
    int nb = snprintf(name_b, sizeof(name_b),
                      "base_model.model.model.layers.%d.%s.lora_B.weight",
                      cfg->layer_idx, mod);
    if (na <= 0 || (size_t)na >= sizeof(name_a) || nb <= 0 || (size_t)nb >= sizeof(name_b)) {
        return -1;
    }

    uint64_t off_b1 = 0;
    if (u64_add_ovf(a_bytes, b_bytes, &off_b1)) return -1;

    int n = snprintf(
        buf, cap,
        "{\"__metadata__\":{"
        "\"format\":\"pt\","
        "\"trainer\":\"tripi_lora_train\","
        "\"alpha\":\"%.6f\","
        "\"rank\":\"%d\","
        "\"use_rslora\":\"%d\","
        "\"layer_idx\":\"%d\","
        "\"slot\":\"%s\","
        "\"lora_a\":\"%s\","
        "\"lora_b\":\"%s\""
        "},"
        "\"%s\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[0,%llu]},"
        "\"%s\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]}}",
        (double)cfg->alpha, cfg->rank, cfg->use_rslora ? 1 : 0,
        cfg->layer_idx, mod, name_a, name_b,
        name_a, cfg->rank, cfg->in_dim, (unsigned long long)a_bytes,
        name_b, cfg->out_dim, cfg->rank,
        (unsigned long long)a_bytes, (unsigned long long)off_b1);
    if (n <= 0) return -1;

    size_t raw_len = (size_t)n;
    size_t aligned = ((raw_len + 7u) / 8u) * 8u;
    if (out_len) *out_len = aligned;
    if (buf && cap > 0) {
        if (aligned + 1u > cap) return -1;
        while (raw_len < aligned) buf[raw_len++] = ' ';
        buf[aligned] = '\0';
    }
    return 0;
}

void tripi_lora_train_config_default(TriPiLoraTrainConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->layer_idx = 0;
    cfg->slot = TRIPI_LORA_Q;
    cfg->in_dim = 16;
    cfg->out_dim = 16;
    cfg->rank = 4;
    cfg->alpha = 8.0f;
    cfg->use_rslora = false;
    cfg->batch_size = 8;
    cfg->loss_kind = TRIPI_LORA_LOSS_MSE;
    cfg->lr_schedule = TRIPI_LORA_LR_COSINE;
    cfg->lr = 1e-2f;
    cfg->min_lr = 1e-4f;
    cfg->beta1 = 0.9f;
    cfg->beta2 = 0.999f;
    cfg->eps = 1e-8f;
    cfg->weight_decay = 0.01f;
    cfg->grad_clip_norm = 1.0f;
    cfg->warmup_steps = 5;
    cfg->total_steps = 100;
    cfg->seed = 0x54524950494C4F52ULL;
    cfg->max_ram_bytes = TRIPI_LORA_TRAIN_DEFAULT_MAX_RAM;
    cfg->include_frozen_in_budget = true;
    cfg->frozen_weight_bytes_override = 0;
}

const char *tripi_lora_train_slot_peft_name(TriPiLoraSlot slot) {
    switch (slot) {
        case TRIPI_LORA_Q:           return "self_attn.q_proj";
        case TRIPI_LORA_K:           return "self_attn.k_proj";
        case TRIPI_LORA_V:           return "self_attn.v_proj";
        case TRIPI_LORA_O:           return "self_attn.o_proj";
        case TRIPI_LORA_QKV:         return "self_attn.qkv_proj";
        case TRIPI_LORA_ATTN_GATE:   return "self_attn.g_proj";
        case TRIPI_LORA_ALPHA:       return "linear_attn.in_proj_a";
        case TRIPI_LORA_BETA:        return "linear_attn.in_proj_b";
        case TRIPI_LORA_FFN_GATE:    return "mlp.gate_proj";
        case TRIPI_LORA_FFN_UP:      return "mlp.up_proj";
        case TRIPI_LORA_FFN_GATE_UP: return "mlp.gate_up_proj";
        case TRIPI_LORA_FFN_DOWN:    return "mlp.down_proj";
        case TRIPI_LORA_SHEXP_GATE:  return "mlp.shared_expert.gate_proj";
        case TRIPI_LORA_SHEXP_UP:    return "mlp.shared_expert.up_proj";
        case TRIPI_LORA_SHEXP_DOWN:  return "mlp.shared_expert.down_proj";
        default:                     return NULL;
    }
}

bool tripi_lora_train_slot_from_name(const char *name, TriPiLoraSlot *out_slot) {
    if (!name || !name[0] || !out_slot) return false;
    static const struct {
        const char   *alias;
        TriPiLoraSlot slot;
    } k_map[] = {
        { "q",                           TRIPI_LORA_Q },
        { "q_proj",                      TRIPI_LORA_Q },
        { "self_attn.q_proj",            TRIPI_LORA_Q },
        { "in_proj_qkv",                 TRIPI_LORA_Q },
        { "linear_attn.in_proj_qkv",     TRIPI_LORA_Q },
        { "k",                           TRIPI_LORA_K },
        { "k_proj",                      TRIPI_LORA_K },
        { "self_attn.k_proj",            TRIPI_LORA_K },
        { "in_proj_z",                   TRIPI_LORA_K },
        { "linear_attn.in_proj_z",       TRIPI_LORA_K },
        { "v",                           TRIPI_LORA_V },
        { "v_proj",                      TRIPI_LORA_V },
        { "self_attn.v_proj",            TRIPI_LORA_V },
        { "o",                           TRIPI_LORA_O },
        { "o_proj",                      TRIPI_LORA_O },
        { "self_attn.o_proj",            TRIPI_LORA_O },
        { "out_proj",                    TRIPI_LORA_O },
        { "linear_attn.out_proj",        TRIPI_LORA_O },
        { "qkv",                         TRIPI_LORA_QKV },
        { "qkv_proj",                    TRIPI_LORA_QKV },
        { "self_attn.qkv_proj",          TRIPI_LORA_QKV },
        { "attn_gate",                   TRIPI_LORA_ATTN_GATE },
        { "g_proj",                      TRIPI_LORA_ATTN_GATE },
        { "self_attn.g_proj",            TRIPI_LORA_ATTN_GATE },
        { "alpha",                       TRIPI_LORA_ALPHA },
        { "in_proj_a",                   TRIPI_LORA_ALPHA },
        { "linear_attn.in_proj_a",       TRIPI_LORA_ALPHA },
        { "beta",                        TRIPI_LORA_BETA },
        { "in_proj_b",                   TRIPI_LORA_BETA },
        { "linear_attn.in_proj_b",       TRIPI_LORA_BETA },
        { "gate_proj",                   TRIPI_LORA_FFN_GATE },
        { "ffn_gate",                    TRIPI_LORA_FFN_GATE },
        { "mlp.gate_proj",               TRIPI_LORA_FFN_GATE },
        { "up_proj",                     TRIPI_LORA_FFN_UP },
        { "ffn_up",                      TRIPI_LORA_FFN_UP },
        { "mlp.up_proj",                 TRIPI_LORA_FFN_UP },
        { "gate_up_proj",                TRIPI_LORA_FFN_GATE_UP },
        { "ffn_gate_up",                 TRIPI_LORA_FFN_GATE_UP },
        { "mlp.gate_up_proj",            TRIPI_LORA_FFN_GATE_UP },
        { "down_proj",                   TRIPI_LORA_FFN_DOWN },
        { "ffn_down",                    TRIPI_LORA_FFN_DOWN },
        { "mlp.down_proj",               TRIPI_LORA_FFN_DOWN },
        { "shexp_gate",                  TRIPI_LORA_SHEXP_GATE },
        { "mlp.shared_expert.gate_proj", TRIPI_LORA_SHEXP_GATE },
        { "shexp_up",                    TRIPI_LORA_SHEXP_UP },
        { "mlp.shared_expert.up_proj",   TRIPI_LORA_SHEXP_UP },
        { "shexp_down",                  TRIPI_LORA_SHEXP_DOWN },
        { "mlp.shared_expert.down_proj", TRIPI_LORA_SHEXP_DOWN },
    };
    for (size_t i = 0; i < sizeof(k_map) / sizeof(k_map[0]); i++) {
        if (strcmp(name, k_map[i].alias) == 0) {
            *out_slot = k_map[i].slot;
            return true;
        }
    }
    return false;
}

static int validate_config(const TriPiLoraTrainConfig *cfg, char *err, size_t err_cap) {
    if (!cfg) {
        lt_set_err(err, err_cap, "tripi_lora_train: NULL config");
        return -1;
    }
    if (cfg->layer_idx < 0 || cfg->layer_idx > TRIPI_LORA_TRAIN_MAX_LAYER) {
        lt_set_err(err, err_cap, "tripi_lora_train: layer_idx %d out of range [0,%d]",
                   cfg->layer_idx, TRIPI_LORA_TRAIN_MAX_LAYER);
        return -1;
    }
    if (!tripi_lora_train_slot_peft_name(cfg->slot)) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid slot %d", (int)cfg->slot);
        return -1;
    }
    if (cfg->in_dim <= 0 || cfg->out_dim <= 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid dims K=%d N=%d", cfg->in_dim, cfg->out_dim);
        return -1;
    }
    if (cfg->rank <= 0 || cfg->rank > TRIPI_LORA_TRAIN_MAX_RANK) {
        lt_set_err(err, err_cap, "tripi_lora_train: rank %d out of range [1,%d]",
                   cfg->rank, TRIPI_LORA_TRAIN_MAX_RANK);
        return -1;
    }
    if (!isfinite(cfg->alpha) || cfg->alpha <= 0.0f) {
        lt_set_err(err, err_cap, "tripi_lora_train: alpha must be finite and > 0");
        return -1;
    }
    if (cfg->batch_size <= 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: batch_size must be >= 1");
        return -1;
    }
    if (cfg->loss_kind != TRIPI_LORA_LOSS_MSE && cfg->loss_kind != TRIPI_LORA_LOSS_CROSS_ENTROPY) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid loss_kind %d", (int)cfg->loss_kind);
        return -1;
    }
    if (cfg->lr_schedule != TRIPI_LORA_LR_CONSTANT &&
        cfg->lr_schedule != TRIPI_LORA_LR_LINEAR &&
        cfg->lr_schedule != TRIPI_LORA_LR_COSINE) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid lr_schedule %d", (int)cfg->lr_schedule);
        return -1;
    }
    if (!isfinite(cfg->lr) || cfg->lr <= 0.0f ||
        !isfinite(cfg->min_lr) || cfg->min_lr < 0.0f || cfg->min_lr > cfg->lr) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid lr/min_lr (%g / %g)",
                   (double)cfg->lr, (double)cfg->min_lr);
        return -1;
    }
    if (!isfinite(cfg->beta1) || cfg->beta1 < 0.0f || cfg->beta1 >= 1.0f ||
        !isfinite(cfg->beta2) || cfg->beta2 < 0.0f || cfg->beta2 >= 1.0f ||
        !isfinite(cfg->eps) || cfg->eps <= 0.0f ||
        !isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0f ||
        !isfinite(cfg->grad_clip_norm)) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid AdamW hyperparameters");
        return -1;
    }
    return 0;
}

int tripi_lora_train_budget(const TriPiLoraTrainConfig *cfg,
                            TriPiLoraTrainBudget *out,
                            char *err, size_t err_cap) {
    if (out) memset(out, 0, sizeof(*out));
    if (validate_config(cfg, err, err_cap) != 0) return -1;

    uint64_t a_elems = 0, b_elems = 0, ab_elems = 0;
    uint64_t a_bytes = 0, b_bytes = 0, param_bytes = 0;
    if (u64_mul_ovf((uint64_t)cfg->rank, (uint64_t)cfg->in_dim, &a_elems) ||
        u64_mul_ovf((uint64_t)cfg->out_dim, (uint64_t)cfg->rank, &b_elems) ||
        u64_add_ovf(a_elems, b_elems, &ab_elems) ||
        u64_mul_ovf(a_elems, sizeof(float), &a_bytes) ||
        u64_mul_ovf(b_elems, sizeof(float), &b_bytes) ||
        u64_mul_ovf(ab_elems, sizeof(float), &param_bytes)) {
        lt_set_err(err, err_cap, "tripi_lora_train: parameter byte size overflow");
        return -1;
    }

    uint64_t row_elems = 0, act_elems = 0, act_bytes = 0;
    if (u64_add_ovf((uint64_t)cfg->in_dim, (uint64_t)cfg->rank * 2ULL, &row_elems) ||
        u64_add_ovf(row_elems, (uint64_t)cfg->out_dim * 2ULL, &row_elems) ||
        u64_mul_ovf((uint64_t)cfg->batch_size, row_elems, &act_elems) ||
        u64_mul_ovf(act_elems, sizeof(float), &act_bytes)) {
        lt_set_err(err, err_cap, "tripi_lora_train: activation byte size overflow");
        return -1;
    }

    uint64_t frozen_bytes = 0;
    if (cfg->include_frozen_in_budget) {
        if (cfg->frozen_weight_bytes_override > 0) {
            frozen_bytes = cfg->frozen_weight_bytes_override;
        } else {
            uint64_t w_elems = 0;
            if (u64_mul_ovf((uint64_t)cfg->out_dim, (uint64_t)cfg->in_dim, &w_elems) ||
                u64_mul_ovf(w_elems, sizeof(float), &frozen_bytes)) {
                lt_set_err(err, err_cap, "tripi_lora_train: frozen weight byte size overflow");
                return -1;
            }
        }
    }

    char hdr_probe[1024];
    size_t hdr_len = 0;
    if (build_safetensors_header(cfg, a_bytes, b_bytes, hdr_probe, sizeof(hdr_probe), &hdr_len) != 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: failed to size SafeTensors header");
        return -1;
    }

    uint64_t export_bytes = 0;
    if (u64_add_ovf(8ULL + (uint64_t)hdr_len, param_bytes, &export_bytes)) {
        lt_set_err(err, err_cap, "tripi_lora_train: adapter export size overflow");
        return -1;
    }

    uint64_t opt_total = 0;
    uint64_t total_ram = sizeof(TriPiLoraTrainer);
    if (u64_mul_ovf(param_bytes, 4ULL, &opt_total) ||
        u64_add_ovf(total_ram, opt_total, &total_ram) ||
        u64_add_ovf(total_ram, act_bytes, &total_ram) ||
        u64_add_ovf(total_ram, frozen_bytes, &total_ram)) {
        lt_set_err(err, err_cap, "tripi_lora_train: total RAM estimate overflow");
        return -1;
    }

    uint64_t ceiling = (cfg->max_ram_bytes > 0) ? cfg->max_ram_bytes : TRIPI_LORA_TRAIN_DEFAULT_MAX_RAM;
    bool fits = (total_ram <= ceiling);

    if (out) {
        out->param_bytes = param_bytes;
        out->grad_bytes = param_bytes;
        out->opt_m_bytes = param_bytes;
        out->opt_v_bytes = param_bytes;
        out->activation_bytes = act_bytes;
        out->frozen_backbone_bytes = frozen_bytes;
        out->adapter_export_bytes = export_bytes;
        out->total_ram_bytes = total_ram;
        out->max_ram_bytes = ceiling;
        out->fits_budget = fits;
    }

    if (!fits) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: RAM budget exceeded (required=%llu B > limit=%llu B; "
                   "params=%llu B, opt_mv=%llu B, act=%llu B, frozen=%llu B)",
                   (unsigned long long)total_ram, (unsigned long long)ceiling,
                   (unsigned long long)param_bytes, (unsigned long long)(param_bytes * 2ULL),
                   (unsigned long long)act_bytes, (unsigned long long)frozen_bytes);
        return -1;
    }
    return 0;
}

TriPiLoraTrainer *tripi_lora_train_create(const TriPiLoraTrainConfig *cfg,
                                          const float *w_frozen_opt,
                                          char *err, size_t err_cap) {
    TriPiLoraTrainBudget budget;
    if (tripi_lora_train_budget(cfg, &budget, err, err_cap) != 0) {
        return NULL;
    }

    TriPiLoraTrainer *tr = (TriPiLoraTrainer *)calloc(1, sizeof(*tr));
    if (!tr) {
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating trainer struct");
        return NULL;
    }
    tr->cfg = *cfg;
    tr->budget = budget;
    tr->w_frozen = w_frozen_opt;

    size_t na = (size_t)cfg->rank * (size_t)cfg->in_dim;
    size_t nb = (size_t)cfg->out_dim * (size_t)cfg->rank;
    size_t nx = (size_t)cfg->batch_size * (size_t)cfg->in_dim;
    size_t nm = (size_t)cfg->batch_size * (size_t)cfg->rank;

    tr->a        = alloc_zero_f32(na);
    tr->b        = alloc_zero_f32(nb);
    tr->da       = alloc_zero_f32(na);
    tr->db       = alloc_zero_f32(nb);
    tr->ma       = alloc_zero_f32(na);
    tr->va       = alloc_zero_f32(na);
    tr->mb       = alloc_zero_f32(nb);
    tr->vb       = alloc_zero_f32(nb);
    tr->act_x    = alloc_zero_f32(nx);
    tr->act_mid  = alloc_zero_f32(nm);
    tr->act_dmid = alloc_zero_f32(nm);

    if (!tr->a || !tr->b || !tr->da || !tr->db ||
        !tr->ma || !tr->va || !tr->mb || !tr->vb ||
        !tr->act_x || !tr->act_mid || !tr->act_dmid) {
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating training buffers");
        tripi_lora_train_destroy(tr);
        return NULL;
    }

    uint64_t rng = cfg->seed ? cfg->seed : 0x54524950494C4F52ULL;
    double bound = 1.0 / sqrt((double)cfg->in_dim);
    for (size_t i = 0; i < na; i++) {
        double u = rng_uniform_open(&rng) * 2.0 - 1.0;
        tr->a[i] = (float)(u * bound);
    }
    return tr;
}

void tripi_lora_train_destroy(TriPiLoraTrainer *tr) {
    if (!tr) return;
    free(tr->a);
    free(tr->b);
    free(tr->da);
    free(tr->db);
    free(tr->ma);
    free(tr->va);
    free(tr->mb);
    free(tr->vb);
    free(tr->act_x);
    free(tr->act_mid);
    free(tr->act_dmid);
    free(tr);
}

const TriPiLoraTrainConfig *tripi_lora_train_config(const TriPiLoraTrainer *tr) {
    return tr ? &tr->cfg : NULL;
}

const TriPiLoraTrainBudget *tripi_lora_train_budget_info(const TriPiLoraTrainer *tr) {
    return tr ? &tr->budget : NULL;
}

float tripi_lora_train_scale(const TriPiLoraTrainer *tr) {
    if (!tr) return 0.0f;
    return compute_scale(tr->cfg.rank, tr->cfg.alpha, tr->cfg.use_rslora);
}

uint32_t tripi_lora_train_step_count(const TriPiLoraTrainer *tr) {
    return tr ? tr->step : 0u;
}

const float *tripi_lora_train_weight_a(const TriPiLoraTrainer *tr) { return tr ? tr->a : NULL; }
const float *tripi_lora_train_weight_b(const TriPiLoraTrainer *tr) { return tr ? tr->b : NULL; }
float       *tripi_lora_train_weight_a_mut(TriPiLoraTrainer *tr)   { return tr ? tr->a : NULL; }
float       *tripi_lora_train_weight_b_mut(TriPiLoraTrainer *tr)   { return tr ? tr->b : NULL; }
const float *tripi_lora_train_grad_a(const TriPiLoraTrainer *tr)   { return tr ? tr->da : NULL; }
const float *tripi_lora_train_grad_b(const TriPiLoraTrainer *tr)   { return tr ? tr->db : NULL; }

float tripi_lora_train_lr_at_step(const TriPiLoraTrainConfig *cfg, uint32_t step) {
    if (!cfg) return 0.0f;
    return lt_lr_compute(cfg->lr_schedule, cfg->lr, cfg->min_lr,
                         cfg->warmup_steps, cfg->total_steps, step);
}

int tripi_lora_train_forward(TriPiLoraTrainer *tr,
                             const float *x, int32_t batch,
                             float *out_y) {
    if (!tr || !x || !out_y || batch <= 0 || batch > tr->cfg.batch_size) return -1;
    const int32_t K = tr->cfg.in_dim;
    const int32_t N = tr->cfg.out_dim;
    const int32_t r = tr->cfg.rank;
    const double scale = (double)tripi_lora_train_scale(tr);

    memcpy(tr->act_x, x, (size_t)batch * (size_t)K * sizeof(float));
    tr->cached_batch = batch;

    for (int32_t b = 0; b < batch; b++) {
        const float *xb = x + (size_t)b * (size_t)K;
        float *mb = tr->act_mid + (size_t)b * (size_t)r;
        float *yb = out_y + (size_t)b * (size_t)N;

        for (int32_t j = 0; j < r; j++) {
            const float *aj = tr->a + (size_t)j * (size_t)K;
            double acc = 0.0;
            for (int32_t k = 0; k < K; k++) acc += (double)aj[k] * (double)xb[k];
            mb[j] = (float)acc;
        }

        for (int32_t o = 0; o < N; o++) {
            double acc = 0.0;
            if (tr->w_frozen) {
                const float *wo = tr->w_frozen + (size_t)o * (size_t)K;
                for (int32_t k = 0; k < K; k++) acc += (double)wo[k] * (double)xb[k];
            }
            const float *bo = tr->b + (size_t)o * (size_t)r;
            double delta = 0.0;
            for (int32_t j = 0; j < r; j++) delta += (double)bo[j] * (double)mb[j];
            yb[o] = (float)(acc + scale * delta);
        }
    }
    return 0;
}

int tripi_lora_train_loss_mse(const float *y, const float *target_y,
                              int32_t batch, int32_t out_dim,
                              double *out_loss, float *out_dy) {
    if (!y || !target_y || !out_loss || batch <= 0 || out_dim <= 0) return -1;
    size_t total = (size_t)batch * (size_t)out_dim;
    double inv_total = 1.0 / (double)total;
    double sum_sq = 0.0;

    for (size_t i = 0; i < total; i++) {
        double diff = (double)y[i] - (double)target_y[i];
        if (!isfinite(diff)) return -1;
        sum_sq += diff * diff;
        if (out_dy) out_dy[i] = (float)(2.0 * inv_total * diff);
    }
    *out_loss = sum_sq * inv_total;
    return isfinite(*out_loss) ? 0 : -1;
}

int tripi_lora_train_loss_cross_entropy(const float *y, const int32_t *target_cls,
                                        int32_t batch, int32_t out_dim,
                                        double *out_loss, float *out_dy) {
    if (!y || !target_cls || !out_loss || batch <= 0 || out_dim <= 0) return -1;
    double sum_loss = 0.0;
    double inv_b = 1.0 / (double)batch;

    for (int32_t b = 0; b < batch; b++) {
        int32_t tgt = target_cls[b];
        if (tgt < 0 || tgt >= out_dim) return -1;
        const float *yb = y + (size_t)b * (size_t)out_dim;
        double max_v = -INFINITY;
        for (int32_t o = 0; o < out_dim; o++) {
            if (!isfinite(yb[o])) return -1;
            if ((double)yb[o] > max_v) max_v = (double)yb[o];
        }
        double sum_exp = 0.0;
        for (int32_t o = 0; o < out_dim; o++) {
            sum_exp += exp((double)yb[o] - max_v);
        }
        if (!isfinite(sum_exp) || sum_exp <= 0.0) return -1;
        double log_z = max_v + log(sum_exp);
        sum_loss += -((double)yb[tgt] - log_z);

        if (out_dy) {
            float *dyb = out_dy + (size_t)b * (size_t)out_dim;
            for (int32_t o = 0; o < out_dim; o++) {
                double p = exp((double)yb[o] - log_z);
                double g = (p - ((o == tgt) ? 1.0 : 0.0)) * inv_b;
                dyb[o] = (float)g;
            }
        }
    }
    *out_loss = sum_loss * inv_b;
    return isfinite(*out_loss) ? 0 : -1;
}

void tripi_lora_train_zero_grad(TriPiLoraTrainer *tr) {
    if (!tr) return;
    size_t na = (size_t)tr->cfg.rank * (size_t)tr->cfg.in_dim;
    size_t nb = (size_t)tr->cfg.out_dim * (size_t)tr->cfg.rank;
    memset(tr->da, 0, na * sizeof(float));
    memset(tr->db, 0, nb * sizeof(float));
}

int tripi_lora_train_backward(TriPiLoraTrainer *tr,
                              const float *dy, int32_t batch,
                              float *out_dx_opt) {
    if (!tr || !dy || batch <= 0 || batch != tr->cached_batch) return -1;
    const int32_t K = tr->cfg.in_dim;
    const int32_t N = tr->cfg.out_dim;
    const int32_t r = tr->cfg.rank;
    const double scale = (double)tripi_lora_train_scale(tr);

    for (int32_t o = 0; o < N; o++) {
        float *dbo = tr->db + (size_t)o * (size_t)r;
        for (int32_t j = 0; j < r; j++) {
            double acc = 0.0;
            for (int32_t b = 0; b < batch; b++) {
                double dy_bo = (double)dy[(size_t)b * (size_t)N + (size_t)o];
                double m_bj  = (double)tr->act_mid[(size_t)b * (size_t)r + (size_t)j];
                acc += dy_bo * m_bj;
            }
            dbo[j] = (float)((double)dbo[j] + scale * acc);
        }
    }

    for (int32_t b = 0; b < batch; b++) {
        const float *dyb = dy + (size_t)b * (size_t)N;
        float *dmb = tr->act_dmid + (size_t)b * (size_t)r;
        for (int32_t j = 0; j < r; j++) {
            double acc = 0.0;
            for (int32_t o = 0; o < N; o++) {
                acc += (double)dyb[o] * (double)tr->b[(size_t)o * (size_t)r + (size_t)j];
            }
            dmb[j] = (float)(scale * acc);
        }
    }

    for (int32_t j = 0; j < r; j++) {
        float *daj = tr->da + (size_t)j * (size_t)K;
        for (int32_t k = 0; k < K; k++) {
            double acc = 0.0;
            for (int32_t b = 0; b < batch; b++) {
                double dm_bj = (double)tr->act_dmid[(size_t)b * (size_t)r + (size_t)j];
                double x_bk  = (double)tr->act_x[(size_t)b * (size_t)K + (size_t)k];
                acc += dm_bj * x_bk;
            }
            daj[k] = (float)((double)daj[k] + acc);
        }
    }

    if (out_dx_opt) {
        for (int32_t b = 0; b < batch; b++) {
            const float *dyb = dy + (size_t)b * (size_t)N;
            const float *dmb = tr->act_dmid + (size_t)b * (size_t)r;
            float *dxb = out_dx_opt + (size_t)b * (size_t)K;
            for (int32_t k = 0; k < K; k++) {
                double acc = 0.0;
                if (tr->w_frozen) {
                    for (int32_t o = 0; o < N; o++) {
                        acc += (double)dyb[o] * (double)tr->w_frozen[(size_t)o * (size_t)K + (size_t)k];
                    }
                }
                for (int32_t j = 0; j < r; j++) {
                    acc += (double)dmb[j] * (double)tr->a[(size_t)j * (size_t)K + (size_t)k];
                }
                dxb[k] = (float)acc;
            }
        }
    }
    return 0;
}

int tripi_lora_train_step(TriPiLoraTrainer *tr, TriPiLoraStepMetrics *out_metrics_opt) {
    if (!tr) return -1;
    size_t na = (size_t)tr->cfg.rank * (size_t)tr->cfg.in_dim;
    size_t nb = (size_t)tr->cfg.out_dim * (size_t)tr->cfg.rank;

    double sum_sq = 0.0;
    for (size_t i = 0; i < na; i++) {
        if (!isfinite(tr->da[i]) || !isfinite(tr->a[i])) return -1;
        sum_sq += (double)tr->da[i] * (double)tr->da[i];
    }
    for (size_t i = 0; i < nb; i++) {
        if (!isfinite(tr->db[i]) || !isfinite(tr->b[i])) return -1;
        sum_sq += (double)tr->db[i] * (double)tr->db[i];
    }
    if (!isfinite(sum_sq)) return -1;

    double gnorm = sqrt(sum_sq);
    double clip_scale = 1.0;
    bool clipped = false;
    if (tr->cfg.grad_clip_norm > 0.0f && gnorm > (double)tr->cfg.grad_clip_norm) {
        clip_scale = (double)tr->cfg.grad_clip_norm / gnorm;
        clipped = true;
    }

    float lr_f = tripi_lora_train_lr_at_step(&tr->cfg, tr->step);
    uint32_t next_step = tr->step + 1u;
    double beta1 = (double)tr->cfg.beta1;
    double beta2 = (double)tr->cfg.beta2;
    double bc1 = 1.0 - pow(beta1, (double)next_step);
    double bc2 = 1.0 - pow(beta2, (double)next_step);
    if (bc1 <= 0.0 || bc2 <= 0.0) return -1;

    adamw_update_vec(tr->a, tr->da, tr->ma, tr->va, na,
                     clip_scale, (double)lr_f, beta1, beta2, bc1, bc2,
                     (double)tr->cfg.eps, (double)tr->cfg.weight_decay);
    adamw_update_vec(tr->b, tr->db, tr->mb, tr->vb, nb,
                     clip_scale, (double)lr_f, beta1, beta2, bc1, bc2,
                     (double)tr->cfg.eps, (double)tr->cfg.weight_decay);

    tr->step = next_step;
    if (out_metrics_opt) {
        out_metrics_opt->step = tr->step;
        out_metrics_opt->lr_used = lr_f;
        out_metrics_opt->grad_norm = gnorm;
        out_metrics_opt->clipped = clipped;
    }
    return 0;
}

static int eval_loss_f64_oracle(const TriPiLoraTrainConfig *cfg,
                                const float *w_frozen,
                                const double *a_d, const double *b_d,
                                const double *x_d, int32_t batch,
                                const float *target_y_opt,
                                const int32_t *target_cls_opt,
                                double *mid_d, double *y_d,
                                double *out_loss) {
    const int32_t K = cfg->in_dim;
    const int32_t N = cfg->out_dim;
    const int32_t r = cfg->rank;
    const double scale = (double)compute_scale(r, cfg->alpha, cfg->use_rslora);

    for (int32_t b = 0; b < batch; b++) {
        const double *xb = x_d + (size_t)b * (size_t)K;
        double *mb = mid_d + (size_t)b * (size_t)r;
        double *yb = y_d + (size_t)b * (size_t)N;
        for (int32_t j = 0; j < r; j++) {
            const double *aj = a_d + (size_t)j * (size_t)K;
            double acc = 0.0;
            for (int32_t k = 0; k < K; k++) acc += aj[k] * xb[k];
            mb[j] = acc;
        }
        for (int32_t o = 0; o < N; o++) {
            double acc = 0.0;
            if (w_frozen) {
                const float *wo = w_frozen + (size_t)o * (size_t)K;
                for (int32_t k = 0; k < K; k++) acc += (double)wo[k] * xb[k];
            }
            const double *bo = b_d + (size_t)o * (size_t)r;
            double delta = 0.0;
            for (int32_t j = 0; j < r; j++) delta += bo[j] * mb[j];
            yb[o] = acc + scale * delta;
        }
    }

    if (cfg->loss_kind == TRIPI_LORA_LOSS_MSE) {
        if (!target_y_opt) return -1;
        size_t total = (size_t)batch * (size_t)N;
        double s = 0.0;
        for (size_t i = 0; i < total; i++) {
            double d = y_d[i] - (double)target_y_opt[i];
            s += d * d;
        }
        *out_loss = s / (double)total;
        return 0;
    }
    if (!target_cls_opt) return -1;
    double s = 0.0;
    for (int32_t b = 0; b < batch; b++) {
        int32_t tgt = target_cls_opt[b];
        if (tgt < 0 || tgt >= N) return -1;
        const double *yb = y_d + (size_t)b * (size_t)N;
        double m = -INFINITY;
        for (int32_t o = 0; o < N; o++) if (yb[o] > m) m = yb[o];
        double z = 0.0;
        for (int32_t o = 0; o < N; o++) z += exp(yb[o] - m);
        s += -(yb[tgt] - (m + log(z)));
    }
    *out_loss = s / (double)batch;
    return 0;
}

int tripi_lora_train_gradcheck(TriPiLoraTrainer *tr,
                               const float *x,
                               const float *target_y_opt,
                               const int32_t *target_cls_opt,
                               int32_t batch,
                               double eps,
                               double tol_rel,
                               TriPiLoraGradCheckResult *out,
                               char *err, size_t err_cap) {
    if (out) memset(out, 0, sizeof(*out));
    if (!tr || !x || !out || batch <= 0 || batch > tr->cfg.batch_size) {
        lt_set_err(err, err_cap, "tripi_lora_train_gradcheck: invalid arguments");
        return -1;
    }
    if (!isfinite(eps) || eps <= 0.0) eps = 1e-5;
    if (!isfinite(tol_rel) || tol_rel <= 0.0) tol_rel = 1e-4;

    const size_t na = (size_t)tr->cfg.rank * (size_t)tr->cfg.in_dim;
    const size_t nb = (size_t)tr->cfg.out_dim * (size_t)tr->cfg.rank;
    const size_t nx = (size_t)batch * (size_t)tr->cfg.in_dim;
    const size_t ny = (size_t)batch * (size_t)tr->cfg.out_dim;
    const size_t nm = (size_t)batch * (size_t)tr->cfg.rank;

    float  *saved_da = (float *)malloc(na * sizeof(float));
    float  *saved_db = (float *)malloc(nb * sizeof(float));
    float  *y_f      = (float *)malloc(ny * sizeof(float));
    float  *dy_f     = (float *)malloc(ny * sizeof(float));
    float  *dx_f     = (float *)malloc(nx * sizeof(float));
    double *a_d      = (double *)malloc(na * sizeof(double));
    double *b_d      = (double *)malloc(nb * sizeof(double));
    double *x_d      = (double *)malloc(nx * sizeof(double));
    double *mid_d    = (double *)malloc(nm * sizeof(double));
    double *y_d      = (double *)malloc(ny * sizeof(double));

    int rc = -1;
    if (!saved_da || !saved_db || !y_f || !dy_f || !dx_f ||
        !a_d || !b_d || !x_d || !mid_d || !y_d) {
        lt_set_err(err, err_cap, "tripi_lora_train_gradcheck: OOM");
        goto cleanup;
    }

    memcpy(saved_da, tr->da, na * sizeof(float));
    memcpy(saved_db, tr->db, nb * sizeof(float));

    double base_loss = 0.0;
    if (tripi_lora_train_forward(tr, x, batch, y_f) != 0) {
        lt_set_err(err, err_cap, "tripi_lora_train_gradcheck: forward failed");
        goto restore_and_cleanup;
    }
    if (tr->cfg.loss_kind == TRIPI_LORA_LOSS_MSE) {
        if (tripi_lora_train_loss_mse(y_f, target_y_opt, batch, tr->cfg.out_dim, &base_loss, dy_f) != 0) {
            lt_set_err(err, err_cap, "tripi_lora_train_gradcheck: MSE loss failed");
            goto restore_and_cleanup;
        }
    } else {
        if (tripi_lora_train_loss_cross_entropy(y_f, target_cls_opt, batch, tr->cfg.out_dim, &base_loss, dy_f) != 0) {
            lt_set_err(err, err_cap, "tripi_lora_train_gradcheck: cross-entropy loss failed");
            goto restore_and_cleanup;
        }
    }
    tripi_lora_train_zero_grad(tr);
    if (tripi_lora_train_backward(tr, dy_f, batch, dx_f) != 0) {
        lt_set_err(err, err_cap, "tripi_lora_train_gradcheck: backward failed");
        goto restore_and_cleanup;
    }

    for (size_t i = 0; i < na; i++) a_d[i] = (double)tr->a[i];
    for (size_t i = 0; i < nb; i++) b_d[i] = (double)tr->b[i];
    for (size_t i = 0; i < nx; i++) x_d[i] = (double)x[i];

    for (size_t i = 0; i < na; i++) {
        double orig = a_d[i], lp = 0.0, lm = 0.0;
        a_d[i] = orig + eps;
        if (eval_loss_f64_oracle(&tr->cfg, tr->w_frozen, a_d, b_d, x_d, batch, target_y_opt, target_cls_opt, mid_d, y_d, &lp) != 0) goto restore_and_cleanup;
        a_d[i] = orig - eps;
        if (eval_loss_f64_oracle(&tr->cfg, tr->w_frozen, a_d, b_d, x_d, batch, target_y_opt, target_cls_opt, mid_d, y_d, &lm) != 0) goto restore_and_cleanup;
        a_d[i] = orig;
        accum_grad_err((double)tr->da[i], (lp - lm) / (2.0 * eps), &out->max_abs_err_a, &out->max_rel_err_a);
    }

    for (size_t i = 0; i < nb; i++) {
        double orig = b_d[i], lp = 0.0, lm = 0.0;
        b_d[i] = orig + eps;
        if (eval_loss_f64_oracle(&tr->cfg, tr->w_frozen, a_d, b_d, x_d, batch, target_y_opt, target_cls_opt, mid_d, y_d, &lp) != 0) goto restore_and_cleanup;
        b_d[i] = orig - eps;
        if (eval_loss_f64_oracle(&tr->cfg, tr->w_frozen, a_d, b_d, x_d, batch, target_y_opt, target_cls_opt, mid_d, y_d, &lm) != 0) goto restore_and_cleanup;
        b_d[i] = orig;
        accum_grad_err((double)tr->db[i], (lp - lm) / (2.0 * eps), &out->max_abs_err_b, &out->max_rel_err_b);
    }

    for (size_t i = 0; i < nx; i++) {
        double orig = x_d[i], lp = 0.0, lm = 0.0;
        x_d[i] = orig + eps;
        if (eval_loss_f64_oracle(&tr->cfg, tr->w_frozen, a_d, b_d, x_d, batch, target_y_opt, target_cls_opt, mid_d, y_d, &lp) != 0) goto restore_and_cleanup;
        x_d[i] = orig - eps;
        if (eval_loss_f64_oracle(&tr->cfg, tr->w_frozen, a_d, b_d, x_d, batch, target_y_opt, target_cls_opt, mid_d, y_d, &lm) != 0) goto restore_and_cleanup;
        x_d[i] = orig;
        accum_grad_err((double)dx_f[i], (lp - lm) / (2.0 * eps), &out->max_abs_err_x, &out->max_rel_err_x);
    }

    out->max_rel_err_all = fmax(out->max_rel_err_a, fmax(out->max_rel_err_b, out->max_rel_err_x));
    out->passed = (out->max_rel_err_all < tol_rel);
    rc = 0;

restore_and_cleanup:
    memcpy(tr->da, saved_da, na * sizeof(float));
    memcpy(tr->db, saved_db, nb * sizeof(float));
cleanup:
    free(saved_da);
    free(saved_db);
    free(y_f);
    free(dy_f);
    free(dx_f);
    free(a_d);
    free(b_d);
    free(x_d);
    free(mid_d);
    free(y_d);
    return rc;
}

int tripi_lora_train_export_safetensors(const TriPiLoraTrainer *tr,
                                        uint8_t **out_buf, size_t *out_len,
                                        char *err, size_t err_cap) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    if (!tr || !out_buf || !out_len) {
        lt_set_err(err, err_cap, "tripi_lora_train_export: invalid arguments");
        return -1;
    }

    size_t na = (size_t)tr->cfg.rank * (size_t)tr->cfg.in_dim;
    size_t nb = (size_t)tr->cfg.out_dim * (size_t)tr->cfg.rank;
    for (size_t i = 0; i < na; i++) {
        if (!isfinite(tr->a[i])) {
            lt_set_err(err, err_cap, "tripi_lora_train_export: non-finite value in lora_A");
            return -1;
        }
    }
    for (size_t i = 0; i < nb; i++) {
        if (!isfinite(tr->b[i])) {
            lt_set_err(err, err_cap, "tripi_lora_train_export: non-finite value in lora_B");
            return -1;
        }
    }

    uint64_t a_bytes = (uint64_t)na * sizeof(float);
    uint64_t b_bytes = (uint64_t)nb * sizeof(float);
    char hdr[1024];
    size_t hdr_len = 0;
    if (build_safetensors_header(&tr->cfg, a_bytes, b_bytes, hdr, sizeof(hdr), &hdr_len) != 0) {
        lt_set_err(err, err_cap, "tripi_lora_train_export: header serialization failed");
        return -1;
    }

    uint64_t total_u64 = 0;
    if (u64_add_ovf(8ULL + (uint64_t)hdr_len, a_bytes, &total_u64) ||
        u64_add_ovf(total_u64, b_bytes, &total_u64) ||
        total_u64 > (uint64_t)SIZE_MAX) {
        lt_set_err(err, err_cap, "tripi_lora_train_export: buffer size overflow");
        return -1;
    }

    size_t total = (size_t)total_u64;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        lt_set_err(err, err_cap, "tripi_lora_train_export: OOM allocating %zu bytes", total);
        return -1;
    }

    write_u64_le(buf, (uint64_t)hdr_len);
    memcpy(buf + 8u, hdr, hdr_len);
    uint8_t *dst = buf + 8u + hdr_len;
    for (size_t i = 0; i < na; i++) {
        write_f32_le(dst, tr->a[i]);
        dst += 4u;
    }
    for (size_t i = 0; i < nb; i++) {
        write_f32_le(dst, tr->b[i]);
        dst += 4u;
    }

    *out_buf = buf;
    *out_len = total;
    return 0;
}

int tripi_lora_train_save_atomic(const TriPiLoraTrainer *tr,
                                 const char *out_path,
                                 bool write_adapter_config,
                                 char *err, size_t err_cap) {
    uint8_t *buf = NULL;
    size_t len = 0;
    if (tripi_lora_train_export_safetensors(tr, &buf, &len, err, err_cap) != 0) return -1;

    int rc = write_all_atomic(out_path, buf, len, err, err_cap);
    free(buf);
    if (rc != 0) return -1;

    if (write_adapter_config) {
        char cfg_path[PATH_MAX];
        if (sibling_config_path(out_path, cfg_path, err, err_cap) != 0) return -1;

        const char *mod = tripi_lora_train_slot_peft_name(tr->cfg.slot);
        char cfg_json[512];
        int cn = snprintf(cfg_json, sizeof(cfg_json),
                          "{\n"
                          "  \"peft_type\": \"LORA\",\n"
                          "  \"r\": %d,\n"
                          "  \"lora_alpha\": %.6f,\n"
                          "  \"use_rslora\": %s,\n"
                          "  \"target_modules\": [\"%s\"]\n"
                          "}\n",
                          tr->cfg.rank,
                          (double)tr->cfg.alpha,
                          tr->cfg.use_rslora ? "true" : "false",
                          mod ? mod : "self_attn.q_proj");
        if (cn <= 0 || (size_t)cn >= sizeof(cfg_json)) {
            lt_set_err(err, err_cap, "tripi_lora_train: failed formatting adapter_config.json");
            return -1;
        }
        if (write_all_atomic(cfg_path, (const uint8_t *)cfg_json, (size_t)cn, err, err_cap) != 0) {
            return -1;
        }
    }
    return 0;
}

/* ============================================================================
 * Part 2A: On-The-Fly GGML Row Dequantizer & Parallel Frozen Quantized GEMM
 * ============================================================================ */

static inline float lt_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float lt_bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static const float LT_MXFP4_LUT[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

static const int8_t LT_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline void lt_q4k_unpack_sc(const uint8_t *sc, uint8_t scales[8], uint8_t mins[8]) {
    for (int j = 0; j < 4; j++) {
        scales[j] = sc[j] & 63u;
        mins[j]   = sc[j + 4] & 63u;
    }
    for (int j = 4; j < 8; j++) {
        scales[j] = (uint8_t)((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        mins[j]   = (uint8_t)((sc[j + 4] >> 4)    | ((sc[j]     >> 6) << 4));
    }
}

static inline void lt_q3k_unpack_sc(const uint8_t *sc_raw, int8_t scales[16]) {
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

static bool lt_ggml_row_type_supported(int32_t ggml_type, int32_t K) {
    if (K <= 0) return false;
    switch (ggml_type) {
        case 0:   /* F32 */
        case 1:   /* F16 */
        case 30:  /* BF16 */
            return true;
        case 2:   /* Q4_0 */
        case 3:   /* Q4_1 */
        case 6:   /* Q5_0 */
        case 7:   /* Q5_1 */
        case 8:   /* Q8_0 */
        case 20:  /* IQ4_NL */
        case 39:  /* MXFP4 */
            return (K % 32) == 0;
        case 42:  /* Q2_0 */
            return (K % 64) == 0;
        case 142: /* PQ2_0 */
            return (K % 128) == 0;
        case 10:  /* Q2_K */
        case 11:  /* Q3_K */
        case 12:  /* Q4_K */
        case 13:  /* Q5_K */
        case 14:  /* Q6_K */
        case 23:  /* IQ4_XS */
        case 34:  /* TQ1_0 */
            return (K % 256) == 0;
        default:
            return false;
    }
}

static void lt_dequant_row(const uint8_t *w_row, int32_t ggml_type, int32_t K, float *out) {
    switch (ggml_type) {
        case 0: /* F32 */
            memcpy(out, w_row, (size_t)K * sizeof(float));
            return;
        case 1: { /* F16 */
            const uint16_t *h = (const uint16_t *)w_row;
            for (int32_t i = 0; i < K; i++) out[i] = lt_fp16_to_f32(h[i]);
            return;
        }
        case 30: { /* BF16 */
            const uint16_t *b = (const uint16_t *)w_row;
            for (int32_t i = 0; i < K; i++) out[i] = lt_bf16_to_f32(b[i]);
            return;
        }
        case 2: { /* Q4_0 */
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 18u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = lt_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2;
                float *dst = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * (float)((int)(qs[i] & 0x0Fu) - 8);
                    dst[i + 16] = d * (float)((int)(qs[i] >> 4)    - 8);
                }
            }
            return;
        }
        case 3: { /* Q4_1 */
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 20u;
                uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
                float d = lt_fp16_to_f32(dh), m = lt_fp16_to_f32(mh);
                const uint8_t *qs = blk + 4;
                float *dst = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * (float)(qs[i] & 0x0Fu) + m;
                    dst[i + 16] = d * (float)(qs[i] >> 4)    + m;
                }
            }
            return;
        }
        case 6: { /* Q5_0 */
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 22u;
                uint16_t dh; uint32_t qh;
                memcpy(&dh, blk, 2); memcpy(&qh, blk + 2, 4);
                float d = lt_fp16_to_f32(dh);
                const uint8_t *qs = blk + 6;
                float *dst = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    uint8_t xh0 = (uint8_t)(((qh >> i) << 4) & 0x10u);
                    uint8_t xh1 = (uint8_t)((qh >> (i + 12)) & 0x10u);
                    dst[i]      = d * (float)((int)((qs[i] & 0x0Fu) | xh0) - 16);
                    dst[i + 16] = d * (float)((int)((qs[i] >> 4)    | xh1) - 16);
                }
            }
            return;
        }
        case 7: { /* Q5_1 */
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 24u;
                uint16_t dh, mh; uint32_t qh;
                memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2); memcpy(&qh, blk + 4, 4);
                float d = lt_fp16_to_f32(dh), m = lt_fp16_to_f32(mh);
                const uint8_t *qs = blk + 8;
                float *dst = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    uint8_t xh0 = (uint8_t)(((qh >> i) << 4) & 0x10u);
                    uint8_t xh1 = (uint8_t)((qh >> (i + 12)) & 0x10u);
                    dst[i]      = d * (float)((qs[i] & 0x0Fu) | xh0) + m;
                    dst[i + 16] = d * (float)((qs[i] >> 4)    | xh1) + m;
                }
            }
            return;
        }
        case 8: { /* Q8_0 */
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 34u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = lt_fp16_to_f32(dh);
                const int8_t *qs = (const int8_t *)(blk + 2);
                float *dst = out + (size_t)b * 32u;
                for (int i = 0; i < 32; i++) dst[i] = d * (float)qs[i];
            }
            return;
        }
        case 20: { /* IQ4_NL */
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 18u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = lt_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2;
                float *dst = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * (float)LT_IQ4NL_LUT[qs[i] & 0x0Fu];
                    dst[i + 16] = d * (float)LT_IQ4NL_LUT[qs[i] >> 4];
                }
            }
            return;
        }
        case 39: { /* MXFP4 */
            int32_t nb = K / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 17u;
                uint32_t e = blk[0];
                uint32_t bits = (e == 255u) ? 0u : ((e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23));
                float d = 0.0f; memcpy(&d, &bits, 4);
                const uint8_t *qs = blk + 1;
                float *dst = out + (size_t)b * 32u;
                for (int i = 0; i < 16; i++) {
                    dst[i]      = d * LT_MXFP4_LUT[qs[i] & 0x0Fu];
                    dst[i + 16] = d * LT_MXFP4_LUT[qs[i] >> 4];
                }
            }
            return;
        }
        case 10: { /* Q2_K */
            int32_t nb = K / 256;
            float *y = out;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 84u;
                const uint8_t *scales = blk;
                const uint8_t *q = blk + 16;
                uint16_t hd, hm; memcpy(&hd, blk + 80, 2); memcpy(&hm, blk + 82, 2);
                float d = lt_fp16_to_f32(hd), dm = lt_fp16_to_f32(hm);
                int is = 0;
                for (int n = 0; n < 2; n++) {
                    int shift = 0;
                    for (int j = 0; j < 4; j++) {
                        uint8_t sc = scales[is++];
                        float dl = d * (float)(sc & 0x0Fu), ml = dm * (float)(sc >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                        sc = scales[is++];
                        dl = d * (float)(sc & 0x0Fu); ml = dm * (float)(sc >> 4);
                        for (int l = 0; l < 16; l++) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case 11: { /* Q3_K */
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 110u;
                const uint8_t *hm = blk, *qs = blk + 32;
                uint16_t hd; memcpy(&hd, blk + 108, 2);
                float d = lt_fp16_to_f32(hd);
                int8_t scales[16];
                lt_q3k_unpack_sc(blk + 96, scales);
                int is = 0;
                uint8_t mbit = 1;
                for (int n = 0; n < 2; n++) {
                    const uint8_t *qsn = qs + n * 32;
                    float *yn = out + (size_t)b * 256u + (size_t)n * 128u;
                    int shift = 0;
                    for (int j = 0; j < 4; j++) {
                        for (int half = 0; half < 2; half++) {
                            float dl = d * (float)((int)scales[is++] - 32);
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
            return;
        }
        case 12: { /* Q4_K */
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 144u;
                uint16_t dh, dminh; memcpy(&dh, blk, 2); memcpy(&dminh, blk + 2, 2);
                float d = lt_fp16_to_f32(dh), dmin = lt_fp16_to_f32(dminh);
                uint8_t sc[8], mn[8];
                lt_q4k_unpack_sc(blk + 4, sc, mn);
                const uint8_t *qs = blk + 16;
                float *dst = out + (size_t)b * 256u;
                for (int g = 0; g < 4; g++) {
                    float d1 = d * (float)sc[2 * g],     m1 = dmin * (float)mn[2 * g];
                    float d2 = d * (float)sc[2 * g + 1], m2 = dmin * (float)mn[2 * g + 1];
                    const uint8_t *q = qs + g * 32;
                    for (int i = 0; i < 32; i++) {
                        dst[g * 64 + i]      = d1 * (float)(q[i] & 0x0Fu) - m1;
                        dst[g * 64 + 32 + i] = d2 * (float)(q[i] >> 4)    - m2;
                    }
                }
            }
            return;
        }
        case 13: { /* Q5_K */
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 176u;
                uint16_t dh, dminh; memcpy(&dh, blk, 2); memcpy(&dminh, blk + 2, 2);
                float d = lt_fp16_to_f32(dh), dmin = lt_fp16_to_f32(dminh);
                uint8_t sc[8], mn[8];
                lt_q4k_unpack_sc(blk + 4, sc, mn);
                const uint8_t *qh = blk + 16, *qs = blk + 48;
                float *dst = out + (size_t)b * 256u;
                for (int g = 0; g < 4; g++) {
                    float d1 = d * (float)sc[2 * g],     m1 = dmin * (float)mn[2 * g];
                    float d2 = d * (float)sc[2 * g + 1], m2 = dmin * (float)mn[2 * g + 1];
                    const uint8_t *q = qs + g * 32;
                    uint8_t u1 = (uint8_t)(1u << (2 * g));
                    uint8_t u2 = (uint8_t)(1u << (2 * g + 1));
                    for (int i = 0; i < 32; i++) {
                        int q1 = (int)(q[i] & 0x0Fu) + ((qh[i] & u1) ? 16 : 0);
                        int q2 = (int)(q[i] >> 4)    + ((qh[i] & u2) ? 16 : 0);
                        dst[g * 64 + i]      = d1 * (float)q1 - m1;
                        dst[g * 64 + 32 + i] = d2 * (float)q2 - m2;
                    }
                }
            }
            return;
        }
        case 14: { /* Q6_K */
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 210u;
                const uint8_t *ql = blk, *qh = blk + 128;
                const int8_t  *sc = (const int8_t *)(blk + 192);
                uint16_t dh; memcpy(&dh, blk + 208, 2);
                float d = lt_fp16_to_f32(dh);
                float *dst = out + (size_t)b * 256u;
                for (int n = 0; n < 2; n++) {
                    const uint8_t *qln = ql + n * 64, *qhn = qh + n * 32;
                    const int8_t  *scn = sc + n * 8;
                    float *y = dst + n * 128;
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
            return;
        }
        case 23: { /* IQ4_XS */
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 136u;
                uint16_t hd, sh; memcpy(&hd, blk, 2); memcpy(&sh, blk + 2, 2);
                float d = lt_fp16_to_f32(hd);
                const uint8_t *sl = blk + 4, *qs = blk + 8;
                for (int g = 0; g < 8; g++) {
                    int sc = (int)(((sl[g >> 1] >> (4 * (g & 1))) & 0x0Fu) | (((sh >> (2 * g)) & 3u) << 4));
                    float dl = d * (float)(sc - 32);
                    const uint8_t *qg = qs + g * 16;
                    float *yg = out + (size_t)b * 256u + (size_t)g * 32u;
                    for (int i = 0; i < 16; i++) {
                        yg[i]      = dl * (float)LT_IQ4NL_LUT[qg[i] & 0x0Fu];
                        yg[i + 16] = dl * (float)LT_IQ4NL_LUT[qg[i] >> 4];
                    }
                }
            }
            return;
        }
        case 34: { /* TQ1_0 */
            static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
            int32_t nb = K / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * 54u;
                const uint8_t *qs = blk, *qh = blk + 48;
                uint16_t dh; memcpy(&dh, blk + 52, 2);
                float d = lt_fp16_to_f32(dh);
                float *dst = out + (size_t)b * 256u;
                for (int r = 0; r < 160; r++) {
                    uint8_t q = (uint8_t)(qs[r & 31] * pow3[r >> 5]);
                    dst[r] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 80; s++) {
                    uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                    dst[160 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
                for (int s = 0; s < 16; s++) {
                    uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                    dst[240 + s] = d * (float)((int)(((uint32_t)q * 3u) >> 8) - 1);
                }
            }
            return;
        }
        case 42:
        case 142: { /* Q2_0 / PQ2_0 */
            uint32_t qk = (ggml_type == 42) ? 64u : 128u;
            uint32_t bb = (ggml_type == 42) ? 18u : 34u;
            int32_t nb = K / (int32_t)qk;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t *blk = w_row + (size_t)b * bb;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = lt_fp16_to_f32(dh);
                const uint8_t *qs = blk + 2;
                float *dst = out + (size_t)b * qk;
                for (uint32_t i = 0; i < qk / 4u; i++) {
                    uint8_t v = qs[i];
                    dst[i * 4u + 0u] = d * (float)((int)(v & 0x03u) - 1);
                    dst[i * 4u + 1u] = d * (float)((int)((v >> 2) & 0x03u) - 1);
                    dst[i * 4u + 2u] = d * (float)((int)((v >> 4) & 0x03u) - 1);
                    dst[i * 4u + 3u] = d * (float)((int)((v >> 6) & 0x03u) - 1);
                }
            }
            return;
        }
        default:
            memset(out, 0, (size_t)K * sizeof(float));
            return;
    }
}

/* High-precision FP64-accumulated dot product (with NEON fast path for long vectors) */
static inline float lt_dot_f32(const float *a, const float *b, int32_t n) {
    double acc = 0.0;
    for (int32_t i = 0; i < n; i++) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
}

static inline void lt_axpy_f32(float *dst, float scale, const float *src, int32_t n) {
    int32_t i = 0;
#if LT_HAS_NEON
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i,     vfmaq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i),     vs));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), vs));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vs));
    }
#endif
    for (; i < n; i++) dst[i] += scale * src[i];
}

typedef struct {
    const uint8_t *ptr;
    int32_t        ggml_type;
    int32_t        out_dim;
    int32_t        in_dim;
    size_t         row_bytes;
    const float   *bias_f32; /* optional [out_dim] */
} LtFrozenMat;

typedef struct {
    TriPiExecutor     *ex;
    const LtFrozenMat *W;
    const float       *X;        /* [T, K] */
    float             *Y;        /* [T, N] */
    float             *row_pool; /* [n_threads * max_K] */
    size_t             row_stride;
    int32_t            T;
} LtQLinearFwdCtx;

static void lt_qlinear_fwd_task(int tid, int nt, void *p) {
    LtQLinearFwdCtx *c = (LtQLinearFwdCtx *)p;
    int lo = 0, hi = c->W->out_dim;
    if (nt > 1) {
        tripi_executor_split_range(c->ex, tid, nt, c->W->out_dim, 1, &lo, &hi);
    }
    if (lo >= hi) return;

    const int32_t K = c->W->in_dim;
    const int32_t N = c->W->out_dim;
    const int32_t T = c->T;
    float *w_row = c->row_pool + (size_t)tid * c->row_stride;
    const float *bias = c->W->bias_f32;

    for (int32_t o = lo; o < hi; o++) {
        const float *w_use = NULL;
        if (c->W->ggml_type == 0) {
            w_use = (const float *)(c->W->ptr + (size_t)o * c->W->row_bytes);
        } else {
            lt_dequant_row(c->W->ptr + (size_t)o * c->W->row_bytes, c->W->ggml_type, K, w_row);
            w_use = w_row;
        }
        float bval = bias ? bias[o] : 0.0f;
        for (int32_t t = 0; t < T; t++) {
            c->Y[(size_t)t * (size_t)N + (size_t)o] =
                lt_dot_f32(c->X + (size_t)t * (size_t)K, w_use, K) + bval;
        }
    }
}

static void lt_qlinear_fwd(TriPiExecutor *ex, float *row_pool, size_t row_stride,
                           const LtFrozenMat *W, const float *X, int32_t T, float *Y) {
    LtQLinearFwdCtx ctx = { ex, W, X, Y, row_pool, row_stride, T };
    if (ex && tripi_executor_get_active_threads(ex) > 1 && W->out_dim >= 16) {
        tripi_executor_dispatch(ex, lt_qlinear_fwd_task, &ctx);
    } else {
        lt_qlinear_fwd_task(0, 1, &ctx);
    }
}

typedef struct {
    TriPiExecutor     *ex;
    const LtFrozenMat *W;
    float             *w_tile;
    int32_t            o0;
    int32_t            n_rows;
} LtDequantTileCtx;

static void lt_dequant_tile_task(int tid, int nt, void *p) {
    LtDequantTileCtx *c = (LtDequantTileCtx *)p;
    int lo = 0, hi = c->n_rows;
    if (nt > 1) {
        tripi_executor_split_range(c->ex, tid, nt, c->n_rows, 1, &lo, &hi);
    }
    const int32_t K = c->W->in_dim;
    for (int32_t r = lo; r < hi; r++) {
        int32_t o = c->o0 + r;
        lt_dequant_row(c->W->ptr + (size_t)o * c->W->row_bytes, c->W->ggml_type, K,
                       c->w_tile + (size_t)r * (size_t)K);
    }
}

typedef struct {
    TriPiExecutor *ex;
    const float   *dY;     /* [T, N] */
    const float   *w_tile; /* [n_rows, K] */
    float         *dX;     /* [T, K] accumulated */
    int32_t        T;
    int32_t        N;
    int32_t        K;
    int32_t        o0;
    int32_t        n_rows;
} LtBwdTileCtx;

static void lt_bwd_tile_task(int tid, int nt, void *p) {
    LtBwdTileCtx *c = (LtBwdTileCtx *)p;
    int lo = 0, hi = c->T;
    if (nt > 1) {
        tripi_executor_split_range(c->ex, tid, nt, c->T, 1, &lo, &hi);
    }
    const int32_t N = c->N, K = c->K, o0 = c->o0, nr = c->n_rows;
    for (int32_t t = lo; t < hi; t++) {
        const float *dyt = c->dY + (size_t)t * (size_t)N + (size_t)o0;
        float *dxt = c->dX + (size_t)t * (size_t)K;
        for (int32_t r = 0; r < nr; r++) {
            float g = dyt[r];
            if (g != 0.0f) {
                lt_axpy_f32(dxt, g, c->w_tile + (size_t)r * (size_t)K, K);
            }
        }
    }
}

/* Accumulates dX[T, K] += dY[T, N] @ W[N, K] on-the-fly without duplicating W in FP32. */
static void lt_qlinear_bwd_dx_add(TriPiExecutor *ex, float *w_tile,
                                  const LtFrozenMat *W, const float *dY,
                                  int32_t T, float *dX) {
    const int32_t N = W->out_dim;
    const int32_t K = W->in_dim;
    const bool use_par = (ex && tripi_executor_get_active_threads(ex) > 1);

    for (int32_t o0 = 0; o0 < N; o0 += LT_BWD_ROW_TILE) {
        int32_t nr = N - o0;
        if (nr > LT_BWD_ROW_TILE) nr = LT_BWD_ROW_TILE;

        const float *tile_ptr = w_tile;
        if (W->ggml_type == 0) {
            tile_ptr = (const float *)(W->ptr + (size_t)o0 * W->row_bytes);
        } else {
            LtDequantTileCtx dc = { ex, W, w_tile, o0, nr };
            if (use_par && nr >= 8) {
                tripi_executor_dispatch(ex, lt_dequant_tile_task, &dc);
            } else {
                lt_dequant_tile_task(0, 1, &dc);
            }
        }

        LtBwdTileCtx bc = { ex, dY, tile_ptr, dX, T, N, K, o0, nr };
        if (use_par && T >= 2) {
            tripi_executor_dispatch(ex, lt_bwd_tile_task, &bc);
        } else {
            lt_bwd_tile_task(0, 1, &bc);
        }
    }
}

/* ============================================================================
 * Part 2B: Trainable LoRA Pair Ops & Exact Differential Math Primitives
 * ============================================================================ */

typedef struct {
    int32_t       layer_idx;
    TriPiLoraSlot slot;
    bool          is_gdn_layer;
    int32_t       in_dim;
    int32_t       out_dim;
    int32_t       rank;
    float         scale;
    char          peft_module[64];

    float *a;   /* [rank, in_dim] */
    float *b;   /* [out_dim, rank] */
    float *da;  /* [rank, in_dim] */
    float *db;  /* [out_dim, rank] */
    float *ma;  /* [rank, in_dim] */
    float *va;  /* [rank, in_dim] */
    float *mb;  /* [out_dim, rank] */
    float *vb;  /* [out_dim, rank] */
} LtLoraPair;

/* Y[T, N] += scale * ((X[T, K] @ A^T) @ B^T) */
static void lt_lora_pair_fwd(const LtLoraPair *lp, const float *X, int32_t T,
                             float *mid_scratch, float *Y) {
    if (!lp) return;
    const int32_t K = lp->in_dim;
    const int32_t N = lp->out_dim;
    const int32_t r = lp->rank;
    const double sc = (double)lp->scale;

    for (int32_t t = 0; t < T; t++) {
        const float *xt = X + (size_t)t * (size_t)K;
        float *mt = mid_scratch + (size_t)t * (size_t)r;
        float *yt = Y + (size_t)t * (size_t)N;
        for (int32_t j = 0; j < r; j++) {
            mt[j] = lt_dot_f32(lp->a + (size_t)j * (size_t)K, xt, K);
        }
        for (int32_t o = 0; o < N; o++) {
            const float *bo = lp->b + (size_t)o * (size_t)r;
            double d = 0.0;
            for (int32_t j = 0; j < r; j++) d += (double)bo[j] * (double)mt[j];
            yt[o] = (float)((double)yt[o] + sc * d);
        }
    }
}

/* Accumulates into lp->da, lp->db, and dX[T, K] += dmid @ A */
static void lt_lora_pair_bwd(LtLoraPair *lp, const float *X, const float *dY, int32_t T,
                             float *mid_scratch, float *dmid_scratch, float *dX) {
    if (!lp) return;
    const int32_t K = lp->in_dim;
    const int32_t N = lp->out_dim;
    const int32_t r = lp->rank;
    const double sc = (double)lp->scale;

    /* Recompute mid = X @ A^T [T, r] */
    for (int32_t t = 0; t < T; t++) {
        const float *xt = X + (size_t)t * (size_t)K;
        float *mt = mid_scratch + (size_t)t * (size_t)r;
        for (int32_t j = 0; j < r; j++) {
            mt[j] = lt_dot_f32(lp->a + (size_t)j * (size_t)K, xt, K);
        }
    }

    /* dB[o, j] += sc * sum_t dY[t, o] * mid[t, j] */
    for (int32_t o = 0; o < N; o++) {
        float *dbo = lp->db + (size_t)o * (size_t)r;
        for (int32_t j = 0; j < r; j++) {
            double acc = 0.0;
            for (int32_t t = 0; t < T; t++) {
                acc += (double)dY[(size_t)t * (size_t)N + (size_t)o] *
                       (double)mid_scratch[(size_t)t * (size_t)r + (size_t)j];
            }
            dbo[j] = (float)((double)dbo[j] + sc * acc);
        }
    }

    /* dmid[t, j] = sc * sum_o dY[t, o] * B[o, j] */
    for (int32_t t = 0; t < T; t++) {
        const float *dyt = dY + (size_t)t * (size_t)N;
        float *dmt = dmid_scratch + (size_t)t * (size_t)r;
        for (int32_t j = 0; j < r; j++) {
            double acc = 0.0;
            for (int32_t o = 0; o < N; o++) {
                acc += (double)dyt[o] * (double)lp->b[(size_t)o * (size_t)r + (size_t)j];
            }
            dmt[j] = (float)(sc * acc);
        }
    }

    /* dA[j, k] += sum_t dmid[t, j] * X[t, k] (FP64 reduction across T) */
    for (int32_t j = 0; j < r; j++) {
        float *daj = lp->da + (size_t)j * (size_t)K;
        for (int32_t k = 0; k < K; k++) {
            double acc = 0.0;
            for (int32_t t = 0; t < T; t++) {
                acc += (double)dmid_scratch[(size_t)t * (size_t)r + (size_t)j] *
                       (double)X[(size_t)t * (size_t)K + (size_t)k];
            }
            daj[k] = (float)((double)daj[k] + acc);
        }
    }

    /* dX[t, k] += sum_j dmid[t, j] * A[j, k] */
    if (dX) {
        for (int32_t t = 0; t < T; t++) {
            const float *dmt = dmid_scratch + (size_t)t * (size_t)r;
            float *dxt = dX + (size_t)t * (size_t)K;
            for (int32_t j = 0; j < r; j++) {
                if (dmt[j] != 0.0f) {
                    lt_axpy_f32(dxt, dmt[j], lp->a + (size_t)j * (size_t)K, K);
                }
            }
        }
    }
}

/* RMSNorm forward & exact backward (FP64 internal reduction for smooth gradcheck) */
static void lt_rmsnorm_fwd_vec(const float *x, const float *w, int32_t D, float eps, float *y) {
    double ss = 0.0;
    for (int32_t i = 0; i < D; i++) ss += (double)x[i] * (double)x[i];
    double r = 1.0 / sqrt(ss / (double)D + (double)eps);
    if (w) {
        for (int32_t i = 0; i < D; i++) y[i] = (float)((double)x[i] * r * (double)w[i]);
    } else {
        for (int32_t i = 0; i < D; i++) y[i] = (float)((double)x[i] * r);
    }
}

static void lt_rmsnorm_bwd_vec_add(const float *dy, const float *x, const float *w,
                                   int32_t D, float eps, float *dx_acc) {
    double ss = 0.0;
    double gdotx = 0.0;
    for (int32_t i = 0; i < D; i++) {
        double xi = (double)x[i];
        double wi = w ? (double)w[i] : 1.0;
        ss += xi * xi;
        gdotx += (double)dy[i] * wi * xi;
    }
    double r = 1.0 / sqrt(ss / (double)D + (double)eps);
    double coeff = (r * r * gdotx) / (double)D;
    for (int32_t i = 0; i < D; i++) {
        double wi = w ? (double)w[i] : 1.0;
        double dxi = r * ((double)dy[i] * wi - coeff * (double)x[i]);
        dx_acc[i] = (float)((double)dx_acc[i] + dxi);
    }
}

/* L2Norm (matching tripi_v4_gdn.c: 1 / sqrt(sum(x^2) + eps)) forward & exact backward */
static void lt_l2norm_fwd_vec(const float *x, int32_t D, float eps, float *y) {
    double ss = 0.0;
    for (int32_t i = 0; i < D; i++) ss += (double)x[i] * (double)x[i];
    double r = 1.0 / sqrt(ss + (double)eps);
    for (int32_t i = 0; i < D; i++) y[i] = (float)((double)x[i] * r);
}

static void lt_l2norm_bwd_vec(const float *dy, const float *x, int32_t D, float eps, float *dx) {
    double ss = 0.0;
    double ddotx = 0.0;
    for (int32_t i = 0; i < D; i++) {
        double xi = (double)x[i];
        ss += xi * xi;
        ddotx += (double)dy[i] * xi;
    }
    double r = 1.0 / sqrt(ss + (double)eps);
    double coeff = r * r * ddotx;
    for (int32_t i = 0; i < D; i++) {
        dx[i] = (float)(r * ((double)dy[i] - coeff * (double)x[i]));
    }
}

static inline double lt_sigmoid_d(double x) {
    if (x >= 0.0) {
        double z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = exp(x);
        return z / (1.0 + z);
    }
}

static inline double lt_silu_d(double x) {
    return x * lt_sigmoid_d(x);
}

static inline double lt_silu_deriv_d(double x) {
    double s = lt_sigmoid_d(x);
    return s * (1.0 + x * (1.0 - s));
}

static inline double lt_softplus_d(double x) {
    if (x > 20.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

/* Precompute RoPE cos/sin table [max_pos, rot_dim / 2] in FP64 phase */
static void lt_build_rope_table(int32_t max_pos, int32_t rot_dim, double theta,
                                float *cos_tab, float *sin_tab) {
    const int32_t half = rot_dim / 2;
    for (int32_t i = 0; i < half; i++) {
        double inv_freq = 1.0 / pow(theta, (double)(2 * i) / (double)rot_dim);
        for (int32_t p = 0; p < max_pos; p++) {
            double ang = (double)p * inv_freq;
            cos_tab[(size_t)p * (size_t)half + (size_t)i] = (float)cos(ang);
            sin_tab[(size_t)p * (size_t)half + (size_t)i] = (float)sin(ang);
        }
    }
}

static void lt_rope_apply_vec(float *v, int32_t rot_dim, int32_t rope_type,
                              const float *cs, const float *sn, bool inverse) {
    const int32_t half = rot_dim / 2;
    const double sgn = inverse ? -1.0 : 1.0;
    if (rope_type == 0) { /* Interleaved (even, odd) */
        for (int32_t i = 0; i < half; i++) {
            double x0 = (double)v[2 * i];
            double x1 = (double)v[2 * i + 1];
            double c  = (double)cs[i];
            double s  = sgn * (double)sn[i];
            v[2 * i]     = (float)(x0 * c - x1 * s);
            v[2 * i + 1] = (float)(x0 * s + x1 * c);
        }
    } else { /* NeoX (rotate-half) */
        for (int32_t i = 0; i < half; i++) {
            double x0 = (double)v[i];
            double x1 = (double)v[i + half];
            double c  = (double)cs[i];
            double s  = sgn * (double)sn[i];
            v[i]        = (float)(x0 * c - x1 * s);
            v[i + half] = (float)(x0 * s + x1 * c);
        }
    }
}

/* ============================================================================
 * Part 2B.1: Parallel GQA Causal Softmax Attention Forward & Backward
 * ============================================================================ */

typedef struct {
    TriPiExecutor *ex;
    const float   *Q;   /* [T, NH * HD] */
    const float   *K;   /* [T, NKV * HD] */
    const float   *V;   /* [T, NKV * HD] */
    float         *O;   /* [T, NH * HD] */
    const float   *dO;  /* [T, NH * HD] (backward only) */
    float         *dQ;  /* [T, NH * HD] */
    float         *dK;  /* [T, NKV * HD] */
    float         *dV;  /* [T, NKV * HD] */
    int32_t        T, NH, NKV, HD;
} LtGqaAttnCtx;

static void lt_gqa_attn_fwd_task(int tid, int nt, void *p) {
    LtGqaAttnCtx *c = (LtGqaAttnCtx *)p;
    int lo = 0, hi = c->NKV;
    if (nt > 1) tripi_executor_split_range(c->ex, tid, nt, c->NKV, 1, &lo, &hi);
    const int32_t T = c->T, NH = c->NH, NKV = c->NKV, HD = c->HD;
    const int32_t gqa = NH / NKV;
    const int32_t q_dim = NH * HD, kv_dim = NKV * HD;
    const double scale = 1.0 / sqrt((double)HD);
    double scores[TRIPI_LORA_MODEL_MAX_SEQ_LEN];

    for (int32_t kv = lo; kv < hi; kv++) {
        for (int32_t g = 0; g < gqa; g++) {
            int32_t h = kv * gqa + g;
            for (int32_t t = 0; t < T; t++) {
                const float *qt = c->Q + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;
                double max_s = -INFINITY;
                for (int32_t s = 0; s <= t; s++) {
                    const float *ks = c->K + (size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                    double dot = 0.0;
                    for (int32_t d = 0; d < HD; d++) dot += (double)qt[d] * (double)ks[d];
                    scores[s] = dot * scale;
                    if (scores[s] > max_s) max_s = scores[s];
                }
                double sum_e = 0.0;
                for (int32_t s = 0; s <= t; s++) {
                    scores[s] = exp(scores[s] - max_s);
                    sum_e += scores[s];
                }
                double inv_e = 1.0 / sum_e;
                for (int32_t s = 0; s <= t; s++) scores[s] *= inv_e;

                float *ot = c->O + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;
                for (int32_t d = 0; d < HD; d++) {
                    double acc = 0.0;
                    for (int32_t s = 0; s <= t; s++) {
                        acc += scores[s] * (double)c->V[(size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD + (size_t)d];
                    }
                    ot[d] = (float)acc;
                }
            }
        }
    }
}

static void lt_gqa_attn_bwd_task(int tid, int nt, void *p) {
    LtGqaAttnCtx *c = (LtGqaAttnCtx *)p;
    int lo = 0, hi = c->NKV;
    if (nt > 1) tripi_executor_split_range(c->ex, tid, nt, c->NKV, 1, &lo, &hi);
    const int32_t T = c->T, NH = c->NH, NKV = c->NKV, HD = c->HD;
    const int32_t gqa = NH / NKV;
    const int32_t q_dim = NH * HD, kv_dim = NKV * HD;
    const double scale = 1.0 / sqrt((double)HD);
    double probs[TRIPI_LORA_MODEL_MAX_SEQ_LEN];
    double dprobs[TRIPI_LORA_MODEL_MAX_SEQ_LEN];

    for (int32_t kv = lo; kv < hi; kv++) {
        for (int32_t t = 0; t < T; t++) {
            memset(c->dK + (size_t)t * (size_t)kv_dim + (size_t)kv * (size_t)HD, 0, (size_t)HD * sizeof(float));
            memset(c->dV + (size_t)t * (size_t)kv_dim + (size_t)kv * (size_t)HD, 0, (size_t)HD * sizeof(float));
        }
        for (int32_t g = 0; g < gqa; g++) {
            int32_t h = kv * gqa + g;
            for (int32_t t = 0; t < T; t++) {
                const float *qt  = c->Q  + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;
                const float *dot = c->dO + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;
                float       *dqt = c->dQ + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;

                /* Recompute causal softmax probabilities for (h, t) */
                double max_s = -INFINITY;
                for (int32_t s = 0; s <= t; s++) {
                    const float *ks = c->K + (size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                    double dot_qk = 0.0;
                    for (int32_t d = 0; d < HD; d++) dot_qk += (double)qt[d] * (double)ks[d];
                    probs[s] = dot_qk * scale;
                    if (probs[s] > max_s) max_s = probs[s];
                }
                double sum_e = 0.0;
                for (int32_t s = 0; s <= t; s++) {
                    probs[s] = exp(probs[s] - max_s);
                    sum_e += probs[s];
                }
                double inv_e = 1.0 / sum_e;
                for (int32_t s = 0; s <= t; s++) probs[s] *= inv_e;

                /* dP[s] = dot(dO[t], V[s]), dV[s] += P[s] * dO[t], D_t = sum_s P[s] * dP[s] */
                double Dt = 0.0;
                for (int32_t s = 0; s <= t; s++) {
                    const float *vs  = c->V  + (size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                    float       *dvs = c->dV + (size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                    double dp = 0.0;
                    double ps = probs[s];
                    for (int32_t d = 0; d < HD; d++) {
                        dp += (double)dot[d] * (double)vs[d];
                        dvs[d] = (float)((double)dvs[d] + ps * (double)dot[d]);
                    }
                    dprobs[s] = dp;
                    Dt += ps * dp;
                }

                /* da[s] = P[s] * (dP[s] - D_t) * scale -> dQ[t], dK[s] */
                for (int32_t d = 0; d < HD; d++) dqt[d] = 0.0f;
                for (int32_t s = 0; s <= t; s++) {
                    double da = probs[s] * (dprobs[s] - Dt) * scale;
                    const float *ks  = c->K  + (size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                    float       *dks = c->dK + (size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                    for (int32_t d = 0; d < HD; d++) {
                        dqt[d] = (float)((double)dqt[d] + da * (double)ks[d]);
                        dks[d] = (float)((double)dks[d] + da * (double)qt[d]);
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Part 2B.2: Hybrid GDN (Gated DeltaNet) Forward & Chunked State-Sub-Checkpointed BPTT
 * ============================================================================ */

typedef struct {
    TriPiExecutor *ex;
    const float   *qkv_norm;   /* [T, C] post-conv-SiLU + L2-normed Q/K + V */
    const float   *z_all;      /* [T, NV * DV] */
    const float   *a_in;       /* [T, NV] */
    const float   *b_in;       /* [T, NV] */
    const float   *ssm_a;      /* [NV] */
    const float   *ssm_dt_b;   /* [NV] */
    const float   *ssm_norm;   /* [DV] */
    float         *y_gated;    /* [T, NV * DV] (fwd output) */
    const float   *d_y_gated;  /* [T, NV * DV] (bwd input) */
    float         *d_qkv_norm; /* [T, C] (bwd output) */
    float         *d_z;        /* [T, NV * DV] (bwd output) */
    float         *d_a_in;     /* [T, NV] (bwd output) */
    float         *d_b_in;     /* [T, NV] (bwd output) */
    float         *state_pool; /* per-thread GDN state scratch */
    size_t         thread_floats;
    int32_t        T, NK, NV, DK, DV, C, chunk_size;
    float          eps;
} LtGdnRecCtx;

static void lt_gdn_rec_fwd_task(int tid, int nt, void *p) {
    LtGdnRecCtx *c = (LtGdnRecCtx *)p;
    int lo = 0, hi = c->NK;
    if (nt > 1) tripi_executor_split_range(c->ex, tid, nt, c->NK, 1, &lo, &hi);

    const int32_t T = c->T, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const int32_t n_vpk = NV / NK;
    const double scale = 1.0 / sqrt((double)DK);
    float *S = c->state_pool + (size_t)tid * c->thread_floats; /* [DV, DK] */
    float *o_tmp = S + (size_t)DV * (size_t)DK;                /* [DV] */

    for (int32_t hk = lo; hk < hi; hk++) {
        for (int32_t vs = 0; vs < n_vpk; vs++) {
            int32_t hv = vs * NK + hk; /* GGUF tiled V-head order: hk = hv % NK */
            memset(S, 0, (size_t)DV * (size_t)DK * sizeof(float));
            double a_val = (double)c->ssm_a[hv];
            double dt_b  = (double)c->ssm_dt_b[hv];

            for (int32_t t = 0; t < T; t++) {
                const float *q = c->qkv_norm + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK;
                const float *k = c->qkv_norm + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                const float *v = c->qkv_norm + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                const float *z = c->z_all    + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                float       *y = c->y_gated  + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;

                double alp = (double)c->a_in[(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
                double g_t = exp(a_val * lt_softplus_d(alp));
                double b_t = lt_sigmoid_d((double)c->b_in[(size_t)t * (size_t)NV + (size_t)hv]);

                for (int32_t j = 0; j < DV; j++) {
                    float *sj = S + (size_t)j * (size_t)DK;
                    double pj = 0.0;
                    for (int32_t i = 0; i < DK; i++) pj += (double)sj[i] * (double)k[i];
                    double dj = b_t * ((double)v[j] - g_t * pj);
                    double oj = 0.0;
                    for (int32_t i = 0; i < DK; i++) {
                        double s_new = g_t * (double)sj[i] + dj * (double)k[i];
                        sj[i] = (float)s_new;
                        oj += s_new * (double)q[i];
                    }
                    o_tmp[j] = (float)(oj * scale);
                }

                lt_rmsnorm_fwd_vec(o_tmp, c->ssm_norm, DV, c->eps, y);
                for (int32_t j = 0; j < DV; j++) {
                    y[j] = (float)((double)y[j] * lt_silu_d((double)z[j]));
                }
            }
        }
    }
}

/*
 * Exact Reverse-Mode BPTT with Within-Layer Chunked State Sub-Checkpointing:
 *   For each head hv = vs * NK + hk:
 *     1. Forward pass saves boundary state S_{c * C_chk - 1} for c = 0..n_chk-1 ONLY.
 *     2. Reverse loop over chunks c = n_chk-1 .. 0:
 *        - Recomputes chunk's L <= C_chk states S_chunk[0..L] starting from S_chk[c],
 *          computing exact o_k -> RMSNorm + SiLU-gate backward -> do_k and d_z[t, hv, :].
 *        - Backpropagates dS from k = L-1 .. 0 through S_t = g_t S_{t-1} + d_t k_t^T,
 *          accumulating exact dq, dk (shared across vs for same hk with zero contention!),
 *          dv, da_in, db_in.
 */
static void lt_gdn_rec_bwd_chunked_task(int tid, int nt, void *p) {
    LtGdnRecCtx *c = (LtGdnRecCtx *)p;
    int lo = 0, hi = c->NK;
    if (nt > 1) tripi_executor_split_range(c->ex, tid, nt, c->NK, 1, &lo, &hi);

    const int32_t T = c->T, NK = c->NK, NV = c->NV, DK = c->DK, DV = c->DV, C = c->C;
    const int32_t n_vpk = NV / NK;
    const int32_t C_chk = c->chunk_size;
    const int32_t n_chk = (T + C_chk - 1) / C_chk;
    const size_t  s_elems = (size_t)DV * (size_t)DK;
    const double  scale = 1.0 / sqrt((double)DK);

    /* Partition this thread's preallocated scratch slice:
     *   S_chk  [n_chk, DV * DK]
     *   S_sub  [C_chk + 1, DV * DK]
     *   dS     [DV * DK]
     *   p_sub  [C_chk * DV]
     *   e_sub  [C_chk * DV]
     *   d_sub  [C_chk * DV]
     *   do_sub [C_chk * DV]
     *   o_tmp  [DV], ynorm_tmp [DV], dynorm_tmp [DV], dd_tmp [DV], dp_tmp [DV]
     */
    float *base      = c->state_pool + (size_t)tid * c->thread_floats;
    float *S_chk     = base;
    float *S_sub     = S_chk + (size_t)n_chk * s_elems;
    float *dS        = S_sub + (size_t)(C_chk + 1) * s_elems;
    float *p_sub     = dS    + s_elems;
    float *e_sub     = p_sub + (size_t)C_chk * (size_t)DV;
    float *d_sub     = e_sub + (size_t)C_chk * (size_t)DV;
    float *do_sub    = d_sub + (size_t)C_chk * (size_t)DV;
    float *o_tmp     = do_sub + (size_t)C_chk * (size_t)DV;
    float *ynorm_tmp = o_tmp + (size_t)DV;
    float *dyn_tmp   = ynorm_tmp + (size_t)DV;
    float *dd_tmp    = dyn_tmp + (size_t)DV;
    float *dp_tmp    = dd_tmp + (size_t)DV;

    for (int32_t hk = lo; hk < hi; hk++) {
        /* Zero dq and dk slices for this K-head across all T */
        for (int32_t t = 0; t < T; t++) {
            memset(c->d_qkv_norm + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK, 0, (size_t)DK * sizeof(float));
            memset(c->d_qkv_norm + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK, 0, (size_t)DK * sizeof(float));
        }

        for (int32_t vs = 0; vs < n_vpk; vs++) {
            int32_t hv = vs * NK + hk;
            double a_val = (double)c->ssm_a[hv];
            double dt_b  = (double)c->ssm_dt_b[hv];

            /* Pass 1: Forward state sweep saving ONLY chunk boundary states S_chk[0..n_chk-1] */
            float *S_cur = S_sub; /* reuse S_sub[0] as running state */
            memset(S_cur, 0, s_elems * sizeof(float));
            for (int32_t ch = 0; ch < n_chk; ch++) {
                memcpy(S_chk + (size_t)ch * s_elems, S_cur, s_elems * sizeof(float));
                int32_t t0 = ch * C_chk;
                int32_t t1 = t0 + C_chk;
                if (t1 > T) t1 = T;
                for (int32_t t = t0; t < t1; t++) {
                    const float *k = c->qkv_norm + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                    const float *v = c->qkv_norm + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                    double alp = (double)c->a_in[(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
                    double g_t = exp(a_val * lt_softplus_d(alp));
                    double b_t = lt_sigmoid_d((double)c->b_in[(size_t)t * (size_t)NV + (size_t)hv]);
                    for (int32_t j = 0; j < DV; j++) {
                        float *sj = S_cur + (size_t)j * (size_t)DK;
                        double pj = 0.0;
                        for (int32_t i = 0; i < DK; i++) pj += (double)sj[i] * (double)k[i];
                        double dj = b_t * ((double)v[j] - g_t * pj);
                        for (int32_t i = 0; i < DK; i++) {
                            sj[i] = (float)(g_t * (double)sj[i] + dj * (double)k[i]);
                        }
                    }
                }
            }

            /* Pass 2: Reverse BPTT chunk-by-chunk */
            memset(dS, 0, s_elems * sizeof(float));
            for (int32_t ch = n_chk - 1; ch >= 0; ch--) {
                int32_t t0 = ch * C_chk;
                int32_t t1 = t0 + C_chk;
                if (t1 > T) t1 = T;
                int32_t L = t1 - t0;

                /* 2a. Recompute forward states S_sub[0..L] & Step-7 backward for chunk */
                memcpy(S_sub, S_chk + (size_t)ch * s_elems, s_elems * sizeof(float));
                for (int32_t loc = 0; loc < L; loc++) {
                    int32_t t = t0 + loc;
                    const float *S_prev = S_sub + (size_t)loc * s_elems;
                    float       *S_next = S_sub + (size_t)(loc + 1) * s_elems;
                    const float *q = c->qkv_norm + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK;
                    const float *k = c->qkv_norm + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                    const float *v = c->qkv_norm + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                    const float *z = c->z_all    + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                    const float *dyg = c->d_y_gated + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;
                    float       *dz_t = c->d_z      + (size_t)t * (size_t)(NV * DV) + (size_t)hv * (size_t)DV;

                    double alp = (double)c->a_in[(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
                    double g_t = exp(a_val * lt_softplus_d(alp));
                    double b_t = lt_sigmoid_d((double)c->b_in[(size_t)t * (size_t)NV + (size_t)hv]);

                    float *p_loc = p_sub + (size_t)loc * (size_t)DV;
                    float *e_loc = e_sub + (size_t)loc * (size_t)DV;
                    float *d_loc = d_sub + (size_t)loc * (size_t)DV;
                    float *do_loc = do_sub + (size_t)loc * (size_t)DV;

                    for (int32_t j = 0; j < DV; j++) {
                        const float *spj = S_prev + (size_t)j * (size_t)DK;
                        float       *snj = S_next + (size_t)j * (size_t)DK;
                        double pj = 0.0;
                        for (int32_t i = 0; i < DK; i++) pj += (double)spj[i] * (double)k[i];
                        double ej = (double)v[j] - g_t * pj;
                        double dj = b_t * ej;
                        p_loc[j] = (float)pj;
                        e_loc[j] = (float)ej;
                        d_loc[j] = (float)dj;
                        double oj = 0.0;
                        for (int32_t i = 0; i < DK; i++) {
                            double sn = g_t * (double)spj[i] + dj * (double)k[i];
                            snj[i] = (float)sn;
                            oj += sn * (double)q[i];
                        }
                        o_tmp[j] = (float)(oj * scale);
                    }

                    /* Step 7 backward: y_gated = RMSNorm(o_tmp, ssm_norm, eps) * SiLU(z) */
                    lt_rmsnorm_fwd_vec(o_tmp, c->ssm_norm, DV, c->eps, ynorm_tmp);
                    for (int32_t j = 0; j < DV; j++) {
                        double zv = (double)z[j];
                        dyn_tmp[j] = (float)((double)dyg[j] * lt_silu_d(zv));
                        dz_t[j]    = (float)((double)dyg[j] * (double)ynorm_tmp[j] * lt_silu_deriv_d(zv));
                        do_loc[j]  = 0.0f;
                    }
                    lt_rmsnorm_bwd_vec_add(dyn_tmp, o_tmp, c->ssm_norm, DV, c->eps, do_loc);
                }

                /* 2b. Exact reverse BPTT over loc = L-1 .. 0 */
                for (int32_t loc = L - 1; loc >= 0; loc--) {
                    int32_t t = t0 + loc;
                    const float *S_prev = S_sub + (size_t)loc * s_elems;
                    const float *S_curr = S_sub + (size_t)(loc + 1) * s_elems;
                    const float *q   = c->qkv_norm + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK;
                    const float *k   = c->qkv_norm + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                    float       *dqt = c->d_qkv_norm + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK;
                    float       *dkt = c->d_qkv_norm + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                    float       *dvt = c->d_qkv_norm + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;

                    const float *p_loc  = p_sub  + (size_t)loc * (size_t)DV;
                    const float *e_loc  = e_sub  + (size_t)loc * (size_t)DV;
                    const float *d_loc  = d_sub  + (size_t)loc * (size_t)DV;
                    const float *do_loc = do_sub + (size_t)loc * (size_t)DV;

                    double alp = (double)c->a_in[(size_t)t * (size_t)NV + (size_t)hv] + dt_b;
                    double g_t = exp(a_val * lt_softplus_d(alp));
                    double b_t = lt_sigmoid_d((double)c->b_in[(size_t)t * (size_t)NV + (size_t)hv]);

                    /* 1. dS_bar = dS + scale * do_t * q_t^T; dq_t += scale * S_curr^T @ do_t */
                    for (int32_t i = 0; i < DK; i++) {
                        double dq_acc = 0.0;
                        for (int32_t j = 0; j < DV; j++) {
                            dq_acc += (double)do_loc[j] * (double)S_curr[(size_t)j * (size_t)DK + (size_t)i];
                        }
                        dqt[i] = (float)((double)dqt[i] + scale * dq_acc);
                    }
                    for (int32_t j = 0; j < DV; j++) {
                        float *dsj = dS + (size_t)j * (size_t)DK;
                        double sc_do = scale * (double)do_loc[j];
                        for (int32_t i = 0; i < DK; i++) {
                            dsj[i] = (float)((double)dsj[i] + sc_do * (double)q[i]);
                        }
                    }

                    /* 2. dd_t[j] = dot(dS_bar[j], k_t), dg_dir = <dS_bar, S_prev>, dk_dir = dS_bar^T @ d_t */
                    double dg_t = 0.0;
                    for (int32_t j = 0; j < DV; j++) {
                        const float *dsj = dS     + (size_t)j * (size_t)DK;
                        const float *spj = S_prev + (size_t)j * (size_t)DK;
                        double ddj = 0.0;
                        for (int32_t i = 0; i < DK; i++) {
                            ddj  += (double)dsj[i] * (double)k[i];
                            dg_t += (double)dsj[i] * (double)spj[i];
                        }
                        dd_tmp[j] = (float)ddj;
                    }

                    /* 3-4. dbeta_t, de_t (= dv_t), dg_t -= dot(de_t, p_t), dp_t = -g_t * de_t */
                    double dbeta_t = 0.0;
                    for (int32_t j = 0; j < DV; j++) {
                        double ddj = (double)dd_tmp[j];
                        double ej  = (double)e_loc[j];
                        double dej = b_t * ddj;
                        dbeta_t   += ddj * ej;
                        dvt[j]     = (float)dej;
                        dg_t      -= dej * (double)p_loc[j];
                        dp_tmp[j]  = (float)(-g_t * dej);
                    }

                    /* 5a. dk_t += dS_bar^T @ d_t + S_prev^T @ dp_t */
                    for (int32_t i = 0; i < DK; i++) {
                        double dk_acc = 0.0;
                        for (int32_t j = 0; j < DV; j++) {
                            dk_acc += (double)dS[(size_t)j * (size_t)DK + (size_t)i] * (double)d_loc[j]
                                    + (double)S_prev[(size_t)j * (size_t)DK + (size_t)i] * (double)dp_tmp[j];
                        }
                        dkt[i] = (float)((double)dkt[i] + dk_acc);
                    }

                    /* 5b. dS <- g_t * dS_bar + dp_t * k_t^T (adjoint w.r.t. S_{t-1}) */
                    for (int32_t j = 0; j < DV; j++) {
                        float *dsj = dS + (size_t)j * (size_t)DK;
                        double dpj = (double)dp_tmp[j];
                        for (int32_t i = 0; i < DK; i++) {
                            dsj[i] = (float)(g_t * (double)dsj[i] + dpj * (double)k[i]);
                        }
                    }

                    /* Step 5 backward: da_in = dg_t * g_t * a_val * sigmoid(alp), db_in = dbeta_t * b_t * (1 - b_t) */
                    c->d_a_in[(size_t)t * (size_t)NV + (size_t)hv] =
                        (float)(dg_t * g_t * a_val * lt_sigmoid_d(alp));
                    c->d_b_in[(size_t)t * (size_t)NV + (size_t)hv] =
                        (float)(dbeta_t * b_t * (1.0 - b_t));
                }
            }
        }
    }
}

/* ============================================================================
 * Part 2C: Full-Model Frozen-Backbone GGUF LoRA Trainer Lifecycle & Budgeter
 * ============================================================================ */

typedef struct {
    bool        is_gdn;
    bool        attn_q_gated;
    float      *attn_norm;    /* [H] */
    float      *ffn_norm;     /* [H] */
    float      *q_norm;       /* [HD] optional */
    float      *k_norm;       /* [HD] optional */

    /* Dense GQA / Full-Attn weights + optional biases */
    LtFrozenMat wq, wk, wv, wo;
    float      *bq, *bk, *bv, *bo;

    /* Hybrid GDN weights */
    LtFrozenMat w_qkv, w_z, w_alpha, w_beta, w_out;
    float      *conv_w;       /* [dconv, C] transposed tap-first */
    float      *ssm_a;        /* [NV] */
    float      *ssm_dt_bias;  /* [NV] */
    float      *ssm_norm;     /* [DV] */

    /* SwiGLU FFN weights */
    LtFrozenMat w_gate, w_up, w_down;

    /* Index into mt->pairs[], or -1 if slot not trainable on this layer */
    int32_t     lora_idx[TRIPI_LORA_SLOT_COUNT];
} LtModelLayer;

struct TriPiLoraModelTrainer {
    TriPiLoraModelConfig cfg;
    TriPiLoraModelInfo   info;

    TriPiGguf           *gguf;
    TriPiTokenizer      *tok;
    TriPiExecutor       *exec;
    int32_t              n_threads;

    LtFrozenMat          tok_embd;
    LtFrozenMat          lm_head;
    float               *out_norm;     /* [H] */
    float                norm_eps;
    float                rope_theta;

    LtModelLayer        *layers;       /* [nl] */
    LtLoraPair          *pairs;        /* [num_lora_pairs] */
    int32_t              n_pairs;
    uint32_t             step;

    /* Precomputed RoPE tables [seq_len, rope_dim / 2] */
    float               *rope_cos;
    float               *rope_sin;

    /* Shared activation & backward scratch (allocated once for max seq_len) */
    float               *ckpt_x;       /* [(nl + 1) * seq_len * H] */
    float               *x_mid;        /* [seq_len * H] */
    float               *h_norm;       /* [seq_len * H] */
    float               *o_proj;       /* [seq_len * H] */
    float               *d_x;          /* [seq_len * H] */
    float               *d_h;          /* [seq_len * H] */
    float               *d_o;          /* [seq_len * H] */

    float               *ff_gate;      /* [seq_len * FF] */
    float               *ff_up;        /* [seq_len * FF] */
    float               *ff_mid;       /* [seq_len * FF] */
    float               *d_ff_gate;    /* [seq_len * FF] */
    float               *d_ff_up;      /* [seq_len * FF] */
    float               *d_ff_mid;     /* [seq_len * FF] */

    /* Attention scratch (allocated iff n_attn_layers > 0) */
    float               *qg_buf;       /* [seq_len * 2 * NH * HD] */
    float               *q_pre;        /* [seq_len * NH * HD] */
    float               *k_pre;        /* [seq_len * NKV * HD] */
    float               *q_rot;        /* [seq_len * NH * HD] */
    float               *k_rot;        /* [seq_len * NKV * HD] */
    float               *v_buf;        /* [seq_len * NKV * HD] */
    float               *gate_q;       /* [seq_len * NH * HD] */
    float               *attn_out;     /* [seq_len * NH * HD] */
    float               *attn_gated;   /* [seq_len * NH * HD] */
    float               *d_qg;         /* [seq_len * 2 * NH * HD] */
    float               *d_q;          /* [seq_len * NH * HD] */
    float               *d_k;          /* [seq_len * NKV * HD] */
    float               *d_v;          /* [seq_len * NKV * HD] */
    float               *d_attn;       /* [seq_len * NH * HD] */
    float               *d_gate_q;     /* [seq_len * NH * HD] */
    float               *attn_norm_tmp;/* [HD] pre-allocated QK-norm backward scratch */

    /* Hybrid GDN scratch (allocated iff n_gdn_layers > 0) */
    float               *gdn_u;        /* [seq_len * C] */
    float               *gdn_yconv;    /* [seq_len * C] */
    float               *gdn_utilde;   /* [seq_len * C] */
    float               *gdn_qkv_norm; /* [seq_len * C] */
    float               *gdn_z;        /* [seq_len * Z] */
    float               *gdn_a;        /* [seq_len * NV] */
    float               *gdn_b;        /* [seq_len * NV] */
    float               *gdn_y;        /* [seq_len * Z] */
    float               *d_gdn_u;      /* [seq_len * C] */
    float               *d_gdn_qkv;    /* [seq_len * C] */
    float               *d_gdn_z;      /* [seq_len * Z] */
    float               *d_gdn_a;      /* [seq_len * NV] */
    float               *d_gdn_b;      /* [seq_len * NV] */
    float               *d_gdn_y;      /* [seq_len * Z] */
    float               *gdn_norm_tmp; /* [DK] pre-allocated L2-norm backward scratch */
    float               *gdn_state_pool;
    size_t               gdn_thread_floats;

    /* LoRA, quantized GEMM, and chunked LM head scratch */
    float               *lora_mid;     /* [seq_len * rank] */
    float               *lora_dmid;    /* [seq_len * rank] */
    float               *row_pool;     /* [n_threads * max_K] */
    size_t               row_stride;
    float               *w_tile;       /* [LT_BWD_ROW_TILE * max_K] */
    float               *head_logits;  /* [LT_HEAD_TOK_CHUNK * vocab] */
    float               *head_h;       /* [LT_HEAD_TOK_CHUNK * H] */
    float               *head_dh;      /* [LT_HEAD_TOK_CHUNK * H] */
};

void tripi_lora_model_config_default(TriPiLoraModelConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->model_path = NULL;
    cfg->target_slot_mask = (1u << TRIPI_LORA_Q) | (1u << TRIPI_LORA_K) |
                            (1u << TRIPI_LORA_V) | (1u << TRIPI_LORA_O);
    cfg->layer_start = 0;
    cfg->layer_end = -1;
    cfg->rank = 8;
    cfg->alpha = 16.0f;
    cfg->use_rslora = false;
    cfg->seq_len = 256;
    cfg->grad_accum_steps = 1;
    cfg->gdn_chunk_size = TRIPI_LORA_MODEL_DEFAULT_GDN_CHK;
    cfg->n_threads = 4;
    cfg->lr_schedule = TRIPI_LORA_LR_COSINE;
    cfg->lr = 2e-4f;
    cfg->min_lr = 1e-5f;
    cfg->beta1 = 0.9f;
    cfg->beta2 = 0.999f;
    cfg->eps = 1e-8f;
    cfg->weight_decay = 0.01f;
    cfg->grad_clip_norm = 1.0f;
    cfg->warmup_steps = 5;
    cfg->total_steps = 100;
    cfg->seed = 0x5452495049354400ULL;
    cfg->max_ram_bytes = TRIPI_LORA_MODEL_DEFAULT_MAX_RAM;
    cfg->assistant_only_loss = true;
}

int tripi_lora_parse_target_modules(const char *csv, uint32_t *out_mask,
                                    char *err, size_t err_cap) {
    if (out_mask) *out_mask = 0u;
    if (!csv || !csv[0] || !out_mask) {
        lt_set_err(err, err_cap, "tripi_lora_train: empty --target-modules");
        return -1;
    }
    uint32_t mask = 0u;
    const char *p = csv;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ',') p++;
        const char *end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
        size_t len = (size_t)(end - start);
        if (len == 0 || len >= 64u) {
            lt_set_err(err, err_cap, "tripi_lora_train: invalid target module token in '%s'", csv);
            return -1;
        }
        char tok[64];
        memcpy(tok, start, len);
        tok[len] = '\0';
        if (strcmp(tok, "all") == 0) {
            mask |= (1u << TRIPI_LORA_Q) | (1u << TRIPI_LORA_K) | (1u << TRIPI_LORA_V) |
                    (1u << TRIPI_LORA_O) | (1u << TRIPI_LORA_ALPHA) | (1u << TRIPI_LORA_BETA) |
                    (1u << TRIPI_LORA_FFN_GATE) | (1u << TRIPI_LORA_FFN_UP) | (1u << TRIPI_LORA_FFN_DOWN);
            continue;
        }
        TriPiLoraSlot slot = TRIPI_LORA_Q;
        if (!tripi_lora_train_slot_from_name(tok, &slot)) {
            lt_set_err(err, err_cap, "tripi_lora_train: unknown target module '%s'", tok);
            return -1;
        }
        mask |= (1u << (unsigned)slot);
    }
    if (mask == 0u) {
        lt_set_err(err, err_cap, "tripi_lora_train: --target-modules resolved to empty set");
        return -1;
    }
    *out_mask = mask;
    return 0;
}

int tripi_lora_parse_layer_range(const char *spec, int32_t *out_start, int32_t *out_end,
                                 char *err, size_t err_cap) {
    if (!spec || !spec[0] || !out_start || !out_end) {
        lt_set_err(err, err_cap, "tripi_lora_train: empty --layers spec");
        return -1;
    }
    if (strcmp(spec, "all") == 0 || strcmp(spec, "*") == 0) {
        *out_start = 0;
        *out_end = -1;
        return 0;
    }
    errno = 0;
    char *ep = NULL;
    long a = strtol(spec, &ep, 10);
    if (errno != 0 || ep == spec || a < 0 || a > TRIPI_LORA_TRAIN_MAX_LAYER) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid --layers '%s'", spec);
        return -1;
    }
    if (*ep == '\0') {
        *out_start = (int32_t)a;
        *out_end = (int32_t)a;
        return 0;
    }
    const char *rhs = NULL;
    if (*ep == '-' || *ep == ':') rhs = ep + 1;
    else if (ep[0] == '.' && ep[1] == '.') rhs = ep + 2;
    else {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid --layers delimiter in '%s'", spec);
        return -1;
    }
    errno = 0;
    char *ep2 = NULL;
    long b = strtol(rhs, &ep2, 10);
    if (errno != 0 || ep2 == rhs || *ep2 != '\0' || b < a || b > TRIPI_LORA_TRAIN_MAX_LAYER) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid --layers range '%s'", spec);
        return -1;
    }
    *out_start = (int32_t)a;
    *out_end = (int32_t)b;
    return 0;
}

static bool lt_u64_add(uint64_t a, uint64_t b, uint64_t *out) {
    return !__builtin_add_overflow(a, b, out);
}

static bool lt_u64_mul(uint64_t a, uint64_t b, uint64_t *out) {
    return !__builtin_mul_overflow(a, b, out);
}

static bool lt_u64_mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t *out) {
    uint64_t ab = 0ULL;
    return lt_u64_mul(a, b, &ab) && lt_u64_mul(ab, c, out);
}

static bool lt_u64_mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t *out) {
    uint64_t abc = 0ULL;
    return lt_u64_mul3(a, b, c, &abc) && lt_u64_mul(abc, d, out);
}

static bool lt_i64_mul_i32(int64_t a, int64_t b, int32_t *out) {
    int64_t prod = 0;
    if (a < 0 || b < 0 || __builtin_mul_overflow(a, b, &prod) || prod > INT32_MAX) return false;
    *out = (int32_t)prod;
    return true;
}

static bool lt_gguf_tensor_ne(const TriPiGgufTensor *t, uint64_t *out_ne) {
    if (!t || t->ndims == 0u || t->ndims > 4u) return false;
    uint64_t ne = 1ULL;
    for (uint32_t i = 0u; i < t->ndims; i++) {
        if (t->dims[i] == 0ULL) return false;
        if (__builtin_mul_overflow(ne, t->dims[i], &ne)) return false;
    }
    if (out_ne) *out_ne = ne;
    return true;
}

static bool lt_check_vec_tensor(const TriPiGgufTensor *t, uint64_t exp_ne,
                                const char *label, char *err, size_t err_cap) {
    uint64_t ne = 0ULL;
    if (!t || !lt_gguf_tensor_ne(t, &ne) || ne != exp_ne) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: tensor '%s' element count mismatch (got %llu, expected %llu)",
                   label, (unsigned long long)ne, (unsigned long long)exp_ne);
        return false;
    }
    return true;
}

static int lt_bind_mat(const TriPiGgufTensor *t, int32_t exp_out, int32_t exp_in,
                       const float *bias_opt, size_t bias_ne, LtFrozenMat *dst,
                       const char *label, char *err, size_t err_cap) {
    if (!t || !t->ptr) {
        lt_set_err(err, err_cap, "tripi_lora_train: missing required tensor '%s'", label);
        return -1;
    }
    if (exp_in <= 0 || exp_out <= 0 ||
        !tripi_gguf_tensor_match_2d(t, (uint64_t)exp_in, (uint64_t)exp_out)) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: tensor '%s' shape mismatch (got ndims=%u [%llu,%llu], expected [%d,%d])",
                   t->name, t->ndims, (unsigned long long)t->dims[0],
                   (unsigned long long)tripi_gguf_tensor_dim(t, 1u),
                   exp_in, exp_out);
        return -1;
    }
    if (bias_opt && bias_ne != (size_t)exp_out) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: bias for '%s' element count mismatch (got %zu, expected %d)",
                   label, bias_ne, exp_out);
        return -1;
    }
    if (!lt_ggml_row_type_supported(t->ggml_type, exp_in)) {
        lt_set_err(err, err_cap, "tripi_lora_train: unsupported ggml_type %d for tensor '%s' (K=%d)",
                   t->ggml_type, t->name, exp_in);
        return -1;
    }
    dst->ptr       = t->ptr;
    dst->ggml_type = t->ggml_type;
    dst->out_dim   = exp_out;
    dst->in_dim    = exp_in;
    dst->row_bytes = (size_t)t->row_bytes;
    dst->bias_f32  = bias_opt;
    return 0;
}

static int lt_bind_mat_slice(const TriPiGgufTensor *t, int32_t row_off, int32_t n_rows, int32_t exp_in,
                             LtFrozenMat *dst, const char *label, char *err, size_t err_cap) {
    int64_t end_row = 0;
    uint32_t eff = tripi_gguf_tensor_eff_ndims(t);
    if (!t || !t->ptr || eff == 0u || eff > 2u || row_off < 0 || n_rows <= 0 ||
        (int64_t)t->dims[0] != (int64_t)exp_in ||
        __builtin_add_overflow((int64_t)row_off, (int64_t)n_rows, &end_row) ||
        end_row > (int64_t)tripi_gguf_tensor_dim(t, 1u)) {
        lt_set_err(err, err_cap, "tripi_lora_train: fused tensor '%s' slice mismatch", label);
        return -1;
    }
    if (!lt_ggml_row_type_supported(t->ggml_type, exp_in)) {
        lt_set_err(err, err_cap, "tripi_lora_train: unsupported ggml_type %d for tensor '%s'",
                   t->ggml_type, t->name);
        return -1;
    }
    dst->ptr       = t->ptr + (size_t)row_off * (size_t)t->row_bytes;
    dst->ggml_type = t->ggml_type;
    dst->out_dim   = n_rows;
    dst->in_dim    = exp_in;
    dst->row_bytes = (size_t)t->row_bytes;
    dst->bias_f32  = NULL;
    return 0;
}

static const char *lt_pair_peft_module_name(bool is_gdn_layer, TriPiLoraSlot slot) {
    if (is_gdn_layer) {
        switch (slot) {
            case TRIPI_LORA_Q:        return "linear_attn.in_proj_qkv";
            case TRIPI_LORA_K:        return "linear_attn.in_proj_z";
            case TRIPI_LORA_ALPHA:    return "linear_attn.in_proj_a";
            case TRIPI_LORA_BETA:     return "linear_attn.in_proj_b";
            case TRIPI_LORA_O:        return "linear_attn.out_proj";
            case TRIPI_LORA_FFN_GATE: return "mlp.gate_proj";
            case TRIPI_LORA_FFN_UP:   return "mlp.up_proj";
            case TRIPI_LORA_FFN_DOWN: return "mlp.down_proj";
            default:                  return NULL;
        }
    }
    switch (slot) {
        case TRIPI_LORA_Q:        return "self_attn.q_proj";
        case TRIPI_LORA_K:        return "self_attn.k_proj";
        case TRIPI_LORA_V:        return "self_attn.v_proj";
        case TRIPI_LORA_O:        return "self_attn.o_proj";
        case TRIPI_LORA_FFN_GATE: return "mlp.gate_proj";
        case TRIPI_LORA_FFN_UP:   return "mlp.up_proj";
        case TRIPI_LORA_FFN_DOWN: return "mlp.down_proj";
        default:                  return NULL;
    }
}

void tripi_lora_model_destroy(TriPiLoraModelTrainer *mt) {
    if (!mt) return;
    if (mt->layers) {
        for (int32_t l = 0; l < mt->info.nl; l++) {
            LtModelLayer *L = &mt->layers[l];
            free(L->attn_norm);
            free(L->ffn_norm);
            free(L->q_norm);
            free(L->k_norm);
            free(L->bq);
            free(L->bk);
            free(L->bv);
            free(L->bo);
            free(L->conv_w);
            free(L->ssm_a);
            free(L->ssm_dt_bias);
            free(L->ssm_norm);
        }
        free(mt->layers);
    }
    if (mt->pairs) {
        for (int32_t i = 0; i < mt->n_pairs; i++) {
            free(mt->pairs[i].a);
            free(mt->pairs[i].b);
            free(mt->pairs[i].da);
            free(mt->pairs[i].db);
            free(mt->pairs[i].ma);
            free(mt->pairs[i].va);
            free(mt->pairs[i].mb);
            free(mt->pairs[i].vb);
        }
        free(mt->pairs);
    }
    free(mt->out_norm);
    free(mt->rope_cos);
    free(mt->rope_sin);
    free(mt->ckpt_x);
    free(mt->x_mid);
    free(mt->h_norm);
    free(mt->o_proj);
    free(mt->d_x);
    free(mt->d_h);
    free(mt->d_o);
    free(mt->ff_gate);
    free(mt->ff_up);
    free(mt->ff_mid);
    free(mt->d_ff_gate);
    free(mt->d_ff_up);
    free(mt->d_ff_mid);
    free(mt->qg_buf);
    free(mt->q_pre);
    free(mt->k_pre);
    free(mt->q_rot);
    free(mt->k_rot);
    free(mt->v_buf);
    free(mt->gate_q);
    free(mt->attn_out);
    free(mt->attn_gated);
    free(mt->d_qg);
    free(mt->d_q);
    free(mt->d_k);
    free(mt->d_v);
    free(mt->d_attn);
    free(mt->d_gate_q);
    free(mt->attn_norm_tmp);
    free(mt->gdn_u);
    free(mt->gdn_yconv);
    free(mt->gdn_utilde);
    free(mt->gdn_qkv_norm);
    free(mt->gdn_z);
    free(mt->gdn_a);
    free(mt->gdn_b);
    free(mt->gdn_y);
    free(mt->d_gdn_u);
    free(mt->d_gdn_qkv);
    free(mt->d_gdn_z);
    free(mt->d_gdn_a);
    free(mt->d_gdn_b);
    free(mt->d_gdn_y);
    free(mt->gdn_norm_tmp);
    free(mt->gdn_state_pool);
    free(mt->lora_mid);
    free(mt->lora_dmid);
    free(mt->row_pool);
    free(mt->w_tile);
    free(mt->head_logits);
    free(mt->head_h);
    free(mt->head_dh);
    tripi_executor_destroy(mt->exec);
    tripi_tok_free(mt->tok);
    tripi_gguf_close(mt->gguf);
    free(mt);
}

static int validate_model_config(const TriPiLoraModelConfig *cfg, char *err, size_t err_cap) {
    if (!cfg || !cfg->model_path || !cfg->model_path[0]) {
        lt_set_err(err, err_cap, "tripi_lora_train: missing --model GGUF path");
        return -1;
    }
    if (cfg->target_slot_mask == 0u) {
        lt_set_err(err, err_cap, "tripi_lora_train: empty target_slot_mask");
        return -1;
    }
    if (cfg->rank <= 0 || cfg->rank > TRIPI_LORA_TRAIN_MAX_RANK) {
        lt_set_err(err, err_cap, "tripi_lora_train: rank %d out of range [1,%d]",
                   cfg->rank, TRIPI_LORA_TRAIN_MAX_RANK);
        return -1;
    }
    if (!isfinite(cfg->alpha) || cfg->alpha <= 0.0f) {
        lt_set_err(err, err_cap, "tripi_lora_train: alpha must be finite and > 0");
        return -1;
    }
    if (cfg->seq_len < 2 || cfg->seq_len > TRIPI_LORA_MODEL_MAX_SEQ_LEN) {
        lt_set_err(err, err_cap, "tripi_lora_train: seq_len %d out of range [2,%d]",
                   cfg->seq_len, TRIPI_LORA_MODEL_MAX_SEQ_LEN);
        return -1;
    }
    if (cfg->grad_accum_steps <= 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: grad_accum_steps must be >= 1");
        return -1;
    }
    if (cfg->gdn_chunk_size < 0 || cfg->gdn_chunk_size > TRIPI_LORA_MODEL_MAX_GDN_CHK) {
        lt_set_err(err, err_cap, "tripi_lora_train: gdn_chunk_size %d out of range [0,%d]",
                   cfg->gdn_chunk_size, TRIPI_LORA_MODEL_MAX_GDN_CHK);
        return -1;
    }
    if (cfg->lr_schedule != TRIPI_LORA_LR_CONSTANT &&
        cfg->lr_schedule != TRIPI_LORA_LR_LINEAR &&
        cfg->lr_schedule != TRIPI_LORA_LR_COSINE) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid lr_schedule %d", (int)cfg->lr_schedule);
        return -1;
    }
    if (!isfinite(cfg->lr) || cfg->lr <= 0.0f ||
        !isfinite(cfg->min_lr) || cfg->min_lr < 0.0f || cfg->min_lr > cfg->lr) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid lr/min_lr (%g / %g)",
                   (double)cfg->lr, (double)cfg->min_lr);
        return -1;
    }
    if (!isfinite(cfg->beta1) || cfg->beta1 < 0.0f || cfg->beta1 >= 1.0f ||
        !isfinite(cfg->beta2) || cfg->beta2 < 0.0f || cfg->beta2 >= 1.0f ||
        !isfinite(cfg->eps) || cfg->eps <= 0.0f ||
        !isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0f ||
        !isfinite(cfg->grad_clip_norm)) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid AdamW hyperparameters");
        return -1;
    }
    return 0;
}

TriPiLoraModelTrainer *tripi_lora_model_create(const TriPiLoraModelConfig *cfg,
                                               char *err, size_t err_cap) {
    if (validate_model_config(cfg, err, err_cap) != 0) return NULL;

    TriPiLoraModelTrainer *mt = (TriPiLoraModelTrainer *)calloc(1, sizeof(*mt));
    if (!mt) {
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating model trainer");
        return NULL;
    }
    mt->cfg = *cfg;
    if (mt->cfg.gdn_chunk_size <= 0) mt->cfg.gdn_chunk_size = TRIPI_LORA_MODEL_DEFAULT_GDN_CHK;
    mt->n_threads = (cfg->n_threads > 0) ? cfg->n_threads : 4;
    if (mt->n_threads > TRIPI_EXEC_MAX_THREADS) mt->n_threads = TRIPI_EXEC_MAX_THREADS;

    mt->gguf = tripi_gguf_open(cfg->model_path);
    if (!mt->gguf) {
        lt_set_err(err, err_cap, "tripi_lora_train: failed to open GGUF '%s'", cfg->model_path);
        goto fail;
    }
    mt->tok = tripi_tok_from_gguf(mt->gguf);
    if (!mt->tok) {
        lt_set_err(err, err_cap, "tripi_lora_train: failed to load GGUF tokenizer from '%s'", cfg->model_path);
        goto fail;
    }

    const char *arch = tripi_gguf_arch(mt->gguf);
    snprintf(mt->info.arch, sizeof(mt->info.arch), "%s", arch ? arch : "");

    /* Reject MoE / Hadamard / LoopRes / unsupported model families fail-closed */
    int64_t expert_count = tripi_gguf_arch_i64(mt->gguf, "expert_count", 0);
    if (expert_count > 0) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: unsupported architecture '%s' (MoE with expert_count=%lld "
                   "is not supported for offline LoRA training)",
                   mt->info.arch, (long long)expert_count);
        goto fail;
    }
    if (tripi_gguf_get_i64(mt->gguf, "prism.hadamard.version", 0) > 0) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: unsupported Hadamard-rotated GGUF '%s' for offline LoRA training",
                   mt->info.arch);
        goto fail;
    }
    if (tripi_gguf_arch_i64(mt->gguf, "loopres.num_loops", 0) >= 2) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: unsupported LoopRes GGUF '%s' for offline LoRA training",
                   mt->info.arch);
        goto fail;
    }

    TriPiLoraModelFamily fam = TRIPI_LORA_MODEL_UNKNOWN;
    if (strcmp(arch, "llama") == 0 || strcmp(arch, "qwen2") == 0 ||
        strcmp(arch, "qwen3") == 0 || strcmp(arch, "ernie4_5") == 0) {
        fam = TRIPI_LORA_MODEL_DENSE_GQA;
    } else if (strcmp(arch, "qwen35") == 0) {
        fam = TRIPI_LORA_MODEL_HYBRID_GDN;
    } else {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: unsupported architecture '%s' "
                   "(supported: llama, qwen2, qwen3, ernie4_5, qwen35 dense hybrid)",
                   mt->info.arch[0] ? mt->info.arch : "<empty>");
        goto fail;
    }
    mt->info.family = fam;

    int64_t nl_i64 = (int64_t)tripi_gguf_base_block_count(mt->gguf, NULL);
    int64_t H_i64  = tripi_gguf_arch_i64(mt->gguf, "embedding_length", 0);
    int64_t NH_i64 = tripi_gguf_arch_i64(mt->gguf, "attention.head_count", 0);
    int64_t NKV_i64 = 0;
    const TriPiGgufKv *kv_nkv = tripi_gguf_arch_kv(mt->gguf, "attention.head_count_kv");
    if (kv_nkv && kv_nkv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (int64_t l = 0; l < nl_i64 && (uint64_t)l < kv_nkv->v.arr.count; l++) {
            int64_t v = tripi_gguf_arr_i64(&kv_nkv->v.arr, (uint64_t)l);
            if (v > NKV_i64) NKV_i64 = v;
        }
    } else {
        NKV_i64 = tripi_gguf_arch_i64(mt->gguf, "attention.head_count_kv", NH_i64);
    }
    int64_t HD_i64 = tripi_gguf_arch_i64(mt->gguf, "attention.key_length",
                                         NH_i64 > 0 ? (H_i64 / NH_i64) : 0);
    int64_t FF_i64 = tripi_gguf_arch_i64(mt->gguf, "feed_forward_length", 0);
    int64_t rope_dim_i64 = tripi_gguf_arch_i64(mt->gguf, "rope.dimension_count", HD_i64);
    if (rope_dim_i64 <= 0 || rope_dim_i64 > HD_i64) rope_dim_i64 = HD_i64;
    if ((rope_dim_i64 & 1) != 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: odd rope_dim=%lld unsupported", (long long)rope_dim_i64);
        goto fail;
    }

    int32_t rope_type = (strcmp(arch, "llama") == 0 || strcmp(arch, "ernie4_5") == 0) ? 0 : 1;
    double def_eps   = (fam == TRIPI_LORA_MODEL_HYBRID_GDN) ? 1e-6 : 1e-5;
    double def_theta = (fam == TRIPI_LORA_MODEL_HYBRID_GDN) ? 1000000.0 : 10000.0;
    mt->norm_eps   = (float)tripi_gguf_arch_f64(mt->gguf, "attention.layer_norm_rms_epsilon", def_eps);
    mt->rope_theta = (float)tripi_gguf_arch_f64(mt->gguf, "rope.freq_base", def_theta);

    const TriPiGgufTensor *t_emb = tripi_gguf_find_tensor(mt->gguf, "token_embd.weight");
    const TriPiGgufTensor *t_out = tripi_gguf_find_tensor(mt->gguf, "output.weight");
    if (!t_out) t_out = t_emb;
    if (!t_emb || tripi_gguf_tensor_eff_ndims(t_emb) != 2u || (int64_t)t_emb->dims[0] != H_i64 ||
        t_emb->dims[1] == 0ULL || t_emb->dims[1] > (uint64_t)INT32_MAX) {
        lt_set_err(err, err_cap, "tripi_lora_train: missing or invalid token_embd.weight");
        goto fail;
    }

    if (nl_i64 <= 0 || nl_i64 > TRIPI_LORA_TRAIN_MAX_LAYER + 1 ||
        H_i64 <= 0 || H_i64 > INT32_MAX ||
        FF_i64 <= 0 || FF_i64 > INT32_MAX ||
        NH_i64 <= 0 || NH_i64 > INT32_MAX ||
        NKV_i64 <= 0 || NKV_i64 > INT32_MAX ||
        HD_i64 <= 0 || HD_i64 > INT32_MAX ||
        (NH_i64 % NKV_i64) != 0) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: invalid model dims (nl=%lld H=%lld NH=%lld NKV=%lld HD=%lld FF=%lld V=%llu)",
                   (long long)nl_i64, (long long)H_i64, (long long)NH_i64,
                   (long long)NKV_i64, (long long)HD_i64, (long long)FF_i64,
                   (unsigned long long)t_emb->dims[1]);
        goto fail;
    }
    const int32_t nl       = (int32_t)nl_i64;
    const int32_t H        = (int32_t)H_i64;
    const int32_t NH       = (int32_t)NH_i64;
    const int32_t NKV      = (int32_t)NKV_i64;
    const int32_t HD       = (int32_t)HD_i64;
    const int32_t FF       = (int32_t)FF_i64;
    const int32_t V        = (int32_t)t_emb->dims[1];
    const int32_t rope_dim = (int32_t)rope_dim_i64;

    if (lt_bind_mat(t_emb, V, H, NULL, 0u, &mt->tok_embd, "token_embd.weight", err, err_cap) != 0 ||
        lt_bind_mat(t_out, V, H, NULL, 0u, &mt->lm_head, "output.weight", err, err_cap) != 0) {
        goto fail;
    }

    int32_t fai = 0, gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_dconv = 0;
    if (fam == TRIPI_LORA_MODEL_HYBRID_GDN) {
        int64_t fai_i64   = tripi_gguf_arch_i64(mt->gguf, "full_attention_interval", 4);
        if (fai_i64 <= 0) fai_i64 = 4;
        int64_t dconv_i64 = tripi_gguf_arch_i64(mt->gguf, "ssm.conv_kernel", 4);
        int64_t dk_i64    = tripi_gguf_arch_i64(mt->gguf, "ssm.state_size", 128);
        int64_t nk_i64    = tripi_gguf_arch_i64(mt->gguf, "ssm.group_count", 16);
        int64_t nv_i64    = tripi_gguf_arch_i64(mt->gguf, "ssm.time_step_rank", 32);
        int64_t def_inner = 0;
        if (nv_i64 <= 0 || dk_i64 <= 0 || __builtin_mul_overflow(nv_i64, dk_i64, &def_inner)) {
            lt_set_err(err, err_cap, "tripi_lora_train: GDN ssm.inner_size overflow");
            goto fail;
        }
        int64_t inner_i64 = tripi_gguf_arch_i64(mt->gguf, "ssm.inner_size", def_inner);
        int64_t dv_i64    = (nv_i64 > 0) ? (inner_i64 / nv_i64) : 0;
        if (fai_i64 > INT32_MAX ||
            dconv_i64 <= 0 || dconv_i64 > INT32_MAX ||
            dk_i64 <= 0 || dk_i64 > INT32_MAX ||
            nk_i64 <= 0 || nk_i64 > INT32_MAX ||
            nv_i64 <= 0 || nv_i64 > INT32_MAX ||
            inner_i64 <= 0 || inner_i64 > INT32_MAX ||
            (inner_i64 % nv_i64) != 0 ||
            dv_i64 <= 0 || dv_i64 > INT32_MAX ||
            (nv_i64 % nk_i64) != 0) {
            lt_set_err(err, err_cap,
                       "tripi_lora_train: invalid GDN metadata (nk=%lld nv=%lld dk=%lld dv=%lld dconv=%lld)",
                       (long long)nk_i64, (long long)nv_i64, (long long)dk_i64,
                       (long long)dv_i64, (long long)dconv_i64);
            goto fail;
        }
        fai       = (int32_t)fai_i64;
        gdn_dconv = (int32_t)dconv_i64;
        gdn_dk    = (int32_t)dk_i64;
        gdn_nk    = (int32_t)nk_i64;
        gdn_nv    = (int32_t)nv_i64;
        gdn_dv    = (int32_t)dv_i64;
    }

    int32_t q_dim = 0, kv_dim = 0, gdn_z = 0, gdn_c = 0;
    if (!lt_i64_mul_i32((int64_t)NH, (int64_t)HD, &q_dim) ||
        !lt_i64_mul_i32((int64_t)NKV, (int64_t)HD, &kv_dim)) {
        lt_set_err(err, err_cap, "tripi_lora_train: derived attention dimension overflow (NH=%d NKV=%d HD=%d)",
                   NH, NKV, HD);
        goto fail;
    }
    if (fam == TRIPI_LORA_MODEL_HYBRID_GDN) {
        int64_t nk_dk = 0, two_nk_dk = 0, c64 = 0;
        if (!lt_i64_mul_i32((int64_t)gdn_nv, (int64_t)gdn_dv, &gdn_z) ||
            __builtin_mul_overflow((int64_t)gdn_nk, (int64_t)gdn_dk, &nk_dk) ||
            __builtin_mul_overflow(2LL, nk_dk, &two_nk_dk) ||
            __builtin_add_overflow(two_nk_dk, (int64_t)gdn_z, &c64) ||
            c64 <= 0 || c64 > INT32_MAX) {
            lt_set_err(err, err_cap, "tripi_lora_train: derived GDN dimension overflow");
            goto fail;
        }
        gdn_c = (int32_t)c64;
    }

    mt->info.nl             = nl;
    mt->info.H              = H;
    mt->info.NH             = NH;
    mt->info.NKV            = NKV;
    mt->info.HD             = HD;
    mt->info.rope_dim       = rope_dim;
    mt->info.rope_type      = rope_type;
    mt->info.FF             = FF;
    mt->info.vocab          = V;
    mt->info.gdn_nk         = gdn_nk;
    mt->info.gdn_nv         = gdn_nv;
    mt->info.gdn_dk         = gdn_dk;
    mt->info.gdn_dv         = gdn_dv;
    mt->info.gdn_dconv      = gdn_dconv;
    mt->info.gdn_chunk_size = mt->cfg.gdn_chunk_size;

    uint64_t mmap_bytes = 0;
    for (int s = 0; s < tripi_gguf_num_shards(mt->gguf); s++) {
        if (!lt_u64_add(mmap_bytes, tripi_gguf_shard_size(mt->gguf, s), &mmap_bytes)) {
            lt_set_err(err, err_cap, "tripi_lora_train: GGUF shard byte total overflow");
            goto fail;
        }
    }
    mt->info.mmap_weight_bytes = mmap_bytes;

    /* Resolve target layer range */
    int32_t l_start = cfg->layer_start;
    int32_t l_end   = (cfg->layer_end < 0) ? (nl - 1) : cfg->layer_end;
    if (l_start < 0 || l_start >= nl || l_end < l_start || l_end >= nl) {
        lt_set_err(err, err_cap, "tripi_lora_train: layer range [%d..%d] out of model [0..%d]",
                   l_start, l_end, nl - 1);
        goto fail;
    }

    /* Phase 1 (zero heap allocation): inspect tensor shapes, validate norm/bias/GDN
     * vector element counts, enumerate LoRA pairs, and enforce ram_cap BEFORE
     * allocating out_norm, mt->layers, layer norms/biases, or GDN parameter vectors. */
    const TriPiGgufTensor *t_out_norm = tripi_gguf_find_tensor(mt->gguf, "output_norm.weight");
    if (!t_out_norm) {
        lt_set_err(err, err_cap, "tripi_lora_train: missing output_norm.weight");
        goto fail;
    }
    if (!lt_check_vec_tensor(t_out_norm, (uint64_t)H, "output_norm.weight", err, err_cap)) {
        goto fail;
    }

    uint64_t param_vec_bytes = 0ULL;
    uint64_t layers_arr_bytes = 0ULL;
    if (!lt_u64_mul((uint64_t)H, sizeof(float), &param_vec_bytes) ||
        !lt_u64_mul((uint64_t)nl, sizeof(LtModelLayer), &layers_arr_bytes)) {
        lt_set_err(err, err_cap, "tripi_lora_train: layer metadata size overflow");
        goto fail;
    }

    int32_t max_K = H;
    if (FF > max_K) max_K = FF;
    if (q_dim > max_K) max_K = q_dim;
    if (gdn_z > max_K) max_K = gdn_z;
    if (gdn_c > max_K) max_K = gdn_c;
    bool any_attn_gated = false;
    int32_t n_pairs = 0;
    uint64_t total_param_elems = 0ULL;

    for (int32_t l = 0; l < nl; l++) {
        const TriPiGgufTensor *t_an = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_norm.weight", l);
        const TriPiGgufTensor *t_fn = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ffn_norm.weight", l);
        if (!t_fn) t_fn = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.post_attention_norm.weight", l);
        if (!t_an || !t_fn) {
            lt_set_err(err, err_cap, "tripi_lora_train: missing norm weights at layer %d", l);
            goto fail;
        }
        uint64_t add_b = 0ULL;
        if (!lt_check_vec_tensor(t_an, (uint64_t)H, "attn_norm.weight", err, err_cap) ||
            !lt_check_vec_tensor(t_fn, (uint64_t)H, "ffn_norm.weight", err, err_cap) ||
            !lt_u64_mul3(2ULL, (uint64_t)H, sizeof(float), &add_b) ||
            !lt_u64_add(param_vec_bytes, add_b, &param_vec_bytes)) {
            goto fail;
        }

        bool is_gdn = (fam == TRIPI_LORA_MODEL_HYBRID_GDN && ((l + 1) % fai != 0));
        bool is_gated = false;
        if (is_gdn) {
            mt->info.n_gdn_layers++;
            const TriPiGgufTensor *t_cv = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_conv1d.weight", l);
            const TriPiGgufTensor *t_sa = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_a", l);
            const TriPiGgufTensor *t_sb = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_dt.bias", l);
            const TriPiGgufTensor *t_sn = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_norm.weight", l);
            uint64_t conv_ne = 0ULL, gdn_vec_elems = 0ULL, gdn_vec_b = 0ULL;
            if (!lt_u64_mul((uint64_t)gdn_dconv, (uint64_t)gdn_c, &conv_ne) ||
                !lt_check_vec_tensor(t_cv, conv_ne, "ssm_conv1d.weight", err, err_cap) ||
                !lt_check_vec_tensor(t_sa, (uint64_t)gdn_nv, "ssm_a", err, err_cap) ||
                !lt_check_vec_tensor(t_sb, (uint64_t)gdn_nv, "ssm_dt.bias", err, err_cap) ||
                !lt_check_vec_tensor(t_sn, (uint64_t)gdn_dv, "ssm_norm.weight", err, err_cap) ||
                !lt_u64_add(conv_ne, (uint64_t)gdn_nv, &gdn_vec_elems) ||
                !lt_u64_add(gdn_vec_elems, (uint64_t)gdn_nv, &gdn_vec_elems) ||
                !lt_u64_add(gdn_vec_elems, (uint64_t)gdn_dv, &gdn_vec_elems) ||
                !lt_u64_mul(gdn_vec_elems, sizeof(float), &gdn_vec_b) ||
                !lt_u64_add(param_vec_bytes, gdn_vec_b, &param_vec_bytes)) {
                goto fail;
            }
        } else {
            mt->info.n_attn_layers++;
            const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_q.weight", l);
            int32_t q_out = q_dim;
            if (fam == TRIPI_LORA_MODEL_HYBRID_GDN && tq && tripi_gguf_tensor_eff_ndims(tq) == 2u) {
                int64_t q2 = 0;
                if (__builtin_mul_overflow((int64_t)q_dim, 2LL, &q2)) {
                    lt_set_err(err, err_cap, "tripi_lora_train: gated Q dimension overflow");
                    goto fail;
                }
                if ((int64_t)tq->dims[1] == q2) {
                    if (q2 > INT32_MAX) {
                        lt_set_err(err, err_cap, "tripi_lora_train: gated Q dimension exceeds INT32_MAX");
                        goto fail;
                    }
                    is_gated = true;
                    any_attn_gated = true;
                    q_out = (int32_t)q2;
                }
            }
            const TriPiGgufTensor *t_qn = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_q_norm.weight", l);
            const TriPiGgufTensor *t_kn = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_k_norm.weight", l);
            const TriPiGgufTensor *t_bq = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_q.bias", l);
            const TriPiGgufTensor *t_bk = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_k.bias", l);
            const TriPiGgufTensor *t_bv = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_v.bias", l);
            const TriPiGgufTensor *t_bo = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_output.bias", l);
            uint64_t opt_elems = 0ULL, opt_b = 0ULL;
            if (t_qn) {
                if (!lt_check_vec_tensor(t_qn, (uint64_t)HD, "attn_q_norm.weight", err, err_cap) ||
                    !lt_u64_add(opt_elems, (uint64_t)HD, &opt_elems)) goto fail;
            }
            if (t_kn) {
                if (!lt_check_vec_tensor(t_kn, (uint64_t)HD, "attn_k_norm.weight", err, err_cap) ||
                    !lt_u64_add(opt_elems, (uint64_t)HD, &opt_elems)) goto fail;
            }
            if (t_bq) {
                if (!lt_check_vec_tensor(t_bq, (uint64_t)q_out, "attn_q.bias", err, err_cap) ||
                    !lt_u64_add(opt_elems, (uint64_t)q_out, &opt_elems)) goto fail;
            }
            if (t_bk) {
                if (!lt_check_vec_tensor(t_bk, (uint64_t)kv_dim, "attn_k.bias", err, err_cap) ||
                    !lt_u64_add(opt_elems, (uint64_t)kv_dim, &opt_elems)) goto fail;
            }
            if (t_bv) {
                if (!lt_check_vec_tensor(t_bv, (uint64_t)kv_dim, "attn_v.bias", err, err_cap) ||
                    !lt_u64_add(opt_elems, (uint64_t)kv_dim, &opt_elems)) goto fail;
            }
            if (t_bo) {
                if (!lt_check_vec_tensor(t_bo, (uint64_t)H, "attn_output.bias", err, err_cap) ||
                    !lt_u64_add(opt_elems, (uint64_t)H, &opt_elems)) goto fail;
            }
            if (!lt_u64_mul(opt_elems, sizeof(float), &opt_b) ||
                !lt_u64_add(param_vec_bytes, opt_b, &param_vec_bytes)) {
                lt_set_err(err, err_cap, "tripi_lora_train: attention vector byte total overflow");
                goto fail;
            }
        }

        if (l >= l_start && l <= l_end) {
            const TriPiLoraSlot slots_order[] = {
                TRIPI_LORA_Q, TRIPI_LORA_K, TRIPI_LORA_V, TRIPI_LORA_O,
                TRIPI_LORA_ALPHA, TRIPI_LORA_BETA,
                TRIPI_LORA_FFN_GATE, TRIPI_LORA_FFN_UP, TRIPI_LORA_FFN_DOWN
            };
            for (size_t si = 0; si < sizeof(slots_order) / sizeof(slots_order[0]); si++) {
                TriPiLoraSlot s = slots_order[si];
                if ((cfg->target_slot_mask & (1u << (unsigned)s)) == 0u) continue;
                if (!lt_pair_peft_module_name(is_gdn, s)) continue;
                int32_t in_d = 0, out_d = 0;
                if (is_gdn) {
                    switch (s) {
                        case TRIPI_LORA_Q:        in_d = H;     out_d = gdn_c;  break;
                        case TRIPI_LORA_K:        in_d = H;     out_d = gdn_z;  break;
                        case TRIPI_LORA_ALPHA:    in_d = H;     out_d = gdn_nv; break;
                        case TRIPI_LORA_BETA:     in_d = H;     out_d = gdn_nv; break;
                        case TRIPI_LORA_O:        in_d = gdn_z; out_d = H;      break;
                        case TRIPI_LORA_FFN_GATE: in_d = H;     out_d = FF;     break;
                        case TRIPI_LORA_FFN_UP:   in_d = H;     out_d = FF;     break;
                        case TRIPI_LORA_FFN_DOWN: in_d = FF;    out_d = H;      break;
                        default: continue;
                    }
                } else {
                    switch (s) {
                        case TRIPI_LORA_Q:        in_d = H;     out_d = is_gated ? (2 * q_dim) : q_dim; break;
                        case TRIPI_LORA_K:        in_d = H;     out_d = kv_dim; break;
                        case TRIPI_LORA_V:        in_d = H;     out_d = kv_dim; break;
                        case TRIPI_LORA_O:        in_d = q_dim; out_d = H;      break;
                        case TRIPI_LORA_FFN_GATE: in_d = H;     out_d = FF;     break;
                        case TRIPI_LORA_FFN_UP:   in_d = H;     out_d = FF;     break;
                        case TRIPI_LORA_FFN_DOWN: in_d = FF;    out_d = H;      break;
                        default: continue;
                    }
                }
                uint64_t pa = 0ULL, pb = 0ULL, pab = 0ULL;
                if (!lt_u64_mul((uint64_t)cfg->rank, (uint64_t)in_d, &pa) ||
                    !lt_u64_mul((uint64_t)out_d, (uint64_t)cfg->rank, &pb) ||
                    !lt_u64_add(pa, pb, &pab) ||
                    !lt_u64_add(total_param_elems, pab, &total_param_elems) ||
                    n_pairs == INT32_MAX) {
                    lt_set_err(err, err_cap, "tripi_lora_train: trainable parameter count overflow");
                    goto fail;
                }
                n_pairs++;
            }
        }
    }
    if (n_pairs == 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: no trainable LoRA pairs matched --target-modules/--layers");
        goto fail;
    }

    const int32_t Tmax = cfg->seq_len;
    const int32_t C_chk = mt->cfg.gdn_chunk_size;
    const int32_t max_n_chk = (Tmax + C_chk - 1) / C_chk;
    size_t gdn_t_floats = 0;
    if (mt->info.n_gdn_layers > 0) {
        uint64_t s_el = 0ULL, t1 = 0ULL, t2 = 0ULL, tf64 = 0ULL;
        uint64_t chk_cnt = (uint64_t)max_n_chk + (uint64_t)C_chk + 2ULL;
        uint64_t v_cnt   = 4ULL * (uint64_t)C_chk + 5ULL;
        if (!lt_u64_mul((uint64_t)gdn_dv, (uint64_t)gdn_dk, &s_el) ||
            !lt_u64_mul(chk_cnt, s_el, &t1) ||
            !lt_u64_mul(v_cnt, (uint64_t)gdn_dv, &t2) ||
            !lt_u64_add(t1, t2, &tf64) ||
            tf64 > (uint64_t)SIZE_MAX) {
            lt_set_err(err, err_cap, "tripi_lora_train: GDN scratch size overflow");
            goto fail;
        }
        gdn_t_floats = (size_t)tf64;
    }
    mt->gdn_thread_floats = gdn_t_floats;

    /* Compute exact overflow-checked working RAM budget BEFORE any heap allocations */
    uint64_t work_bytes = 0ULL, term = 0ULL;
    if (!lt_u64_add(layers_arr_bytes, param_vec_bytes, &work_bytes) ||
        !lt_u64_mul3(total_param_elems, 4ULL, sizeof(float), &term) ||
        !lt_u64_add(work_bytes, term, &work_bytes) ||
        !lt_u64_mul4((uint64_t)nl + 1ULL, (uint64_t)Tmax, (uint64_t)H, sizeof(float), &term) ||
        !lt_u64_add(work_bytes, term, &work_bytes) ||
        !lt_u64_mul4(6ULL, (uint64_t)Tmax, (uint64_t)H, sizeof(float), &term) ||
        !lt_u64_add(work_bytes, term, &work_bytes) ||
        !lt_u64_mul4(6ULL, (uint64_t)Tmax, (uint64_t)FF, sizeof(float), &term) ||
        !lt_u64_add(work_bytes, term, &work_bytes)) {
        lt_set_err(err, err_cap, "tripi_lora_train: working RAM budget overflow");
        goto fail;
    }
    if (mt->info.n_attn_layers > 0) {
        uint64_t q7 = 0ULL, kv5 = 0ULL, qkv = 0ULL, hd_b = 0ULL;
        if (!lt_u64_mul(7ULL, (uint64_t)q_dim, &q7) ||
            !lt_u64_mul(5ULL, (uint64_t)kv_dim, &kv5) ||
            !lt_u64_add(q7, kv5, &qkv) ||
            !lt_u64_mul3((uint64_t)Tmax, qkv, sizeof(float), &term) ||
            !lt_u64_add(work_bytes, term, &work_bytes) ||
            !lt_u64_mul((uint64_t)HD, sizeof(float), &hd_b) ||
            !lt_u64_add(work_bytes, hd_b, &work_bytes)) {
            lt_set_err(err, err_cap, "tripi_lora_train: attention workspace budget overflow");
            goto fail;
        }
        if (any_attn_gated) {
            if (!lt_u64_mul4(6ULL, (uint64_t)Tmax, (uint64_t)q_dim, sizeof(float), &term) ||
                !lt_u64_add(work_bytes, term, &work_bytes)) {
                lt_set_err(err, err_cap, "tripi_lora_train: gated Q workspace budget overflow");
                goto fail;
            }
        }
    }
    if (mt->info.n_gdn_layers > 0) {
        uint64_t c6 = 0ULL, z4 = 0ULL, nv4 = 0ULL, gsum = 0ULL, dk_b = 0ULL, pool_b = 0ULL;
        if (!lt_u64_mul(6ULL, (uint64_t)gdn_c, &c6) ||
            !lt_u64_mul(4ULL, (uint64_t)gdn_z, &z4) ||
            !lt_u64_mul(4ULL, (uint64_t)gdn_nv, &nv4) ||
            !lt_u64_add(c6, z4, &gsum) ||
            !lt_u64_add(gsum, nv4, &gsum) ||
            !lt_u64_mul3((uint64_t)Tmax, gsum, sizeof(float), &term) ||
            !lt_u64_add(work_bytes, term, &work_bytes) ||
            !lt_u64_mul((uint64_t)gdn_dk, sizeof(float), &dk_b) ||
            !lt_u64_add(work_bytes, dk_b, &work_bytes) ||
            !lt_u64_mul3((uint64_t)mt->n_threads, (uint64_t)gdn_t_floats, sizeof(float), &pool_b) ||
            !lt_u64_add(work_bytes, pool_b, &work_bytes)) {
            lt_set_err(err, err_cap, "tripi_lora_train: GDN workspace budget overflow");
            goto fail;
        }
    }
    {
        uint64_t v_plus_2h = 0ULL, two_h = 0ULL, head_b = 0ULL;
        if (!lt_u64_mul4(2ULL, (uint64_t)Tmax, (uint64_t)cfg->rank, sizeof(float), &term) ||
            !lt_u64_add(work_bytes, term, &work_bytes) ||
            !lt_u64_mul3((uint64_t)mt->n_threads + (uint64_t)LT_BWD_ROW_TILE, (uint64_t)max_K, sizeof(float), &term) ||
            !lt_u64_add(work_bytes, term, &work_bytes) ||
            !lt_u64_mul(2ULL, (uint64_t)H, &two_h) ||
            !lt_u64_add((uint64_t)V, two_h, &v_plus_2h) ||
            !lt_u64_mul3((uint64_t)LT_HEAD_TOK_CHUNK, v_plus_2h, sizeof(float), &head_b) ||
            !lt_u64_add(work_bytes, head_b, &work_bytes)) {
            lt_set_err(err, err_cap, "tripi_lora_train: tail workspace budget overflow");
            goto fail;
        }
    }

    uint64_t total_rss_est = 0ULL;
    if (!lt_u64_add(work_bytes, mmap_bytes, &total_rss_est)) {
        lt_set_err(err, err_cap, "tripi_lora_train: total RSS budget overflow");
        goto fail;
    }

    uint64_t ram_cap = (cfg->max_ram_bytes > 0) ? cfg->max_ram_bytes : TRIPI_LORA_MODEL_DEFAULT_MAX_RAM;
    mt->info.num_lora_pairs      = n_pairs;
    mt->info.trainable_params    = total_param_elems;
    mt->info.working_ram_bytes   = work_bytes;
    mt->info.total_rss_est_bytes = total_rss_est;

    if (mt->info.total_rss_est_bytes > ram_cap) {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: RAM budget exceeded (est_rss=%llu B [mmap=%llu + work=%llu] > cap=%llu B)",
                   (unsigned long long)mt->info.total_rss_est_bytes,
                   (unsigned long long)mmap_bytes,
                   (unsigned long long)work_bytes,
                   (unsigned long long)ram_cap);
        goto fail;
    }

    /* Phase 2 (budget admitted): allocate out_norm, layer array, norms, biases & GDN vectors */
    {
        size_t out_norm_ne = 0u;
        mt->out_norm = tripi_gguf_alloc_f32(mt->gguf, "output_norm.weight", &out_norm_ne);
        if (!mt->out_norm || out_norm_ne != (size_t)H) {
            lt_set_err(err, err_cap, "tripi_lora_train: invalid output_norm.weight (ne=%zu, expected %d)",
                       out_norm_ne, H);
            goto fail;
        }
    }

    mt->layers = (LtModelLayer *)calloc((size_t)nl, sizeof(LtModelLayer));
    if (!mt->layers) {
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating layers");
        goto fail;
    }

    for (int32_t l = 0; l < nl; l++) {
        LtModelLayer *L = &mt->layers[l];
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) L->lora_idx[s] = -1;

        size_t an_ne = 0u, fn_ne = 0u;
        L->attn_norm = tripi_gguf_alloc_f32_fmt(mt->gguf, &an_ne, "blk.%d.attn_norm.weight", l);
        L->ffn_norm  = tripi_gguf_alloc_f32_fmt(mt->gguf, &fn_ne, "blk.%d.ffn_norm.weight", l);
        if (!L->ffn_norm) {
            L->ffn_norm = tripi_gguf_alloc_f32_fmt(mt->gguf, &fn_ne, "blk.%d.post_attention_norm.weight", l);
        }
        if (!L->attn_norm || !L->ffn_norm || an_ne != (size_t)H || fn_ne != (size_t)H) {
            lt_set_err(err, err_cap, "tripi_lora_train: missing/invalid norm weights at layer %d", l);
            goto fail;
        }

        bool is_gdn = (fam == TRIPI_LORA_MODEL_HYBRID_GDN && ((l + 1) % fai != 0));
        L->is_gdn = is_gdn;

        if (is_gdn) {
            const TriPiGgufTensor *tqkv = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_qkv.weight", l);
            const TriPiGgufTensor *tgat = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_gate.weight", l);
            const TriPiGgufTensor *tqz  = (!tqkv || !tgat)
                ? tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_qkv_gate.weight", l) : NULL;
            const TriPiGgufTensor *tout = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_out.weight", l);
            const TriPiGgufTensor *ta   = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_alpha.weight", l);
            const TriPiGgufTensor *tb   = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_beta.weight", l);
            const TriPiGgufTensor *tba  = (!ta || !tb)
                ? tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ssm_beta_alpha.weight", l) : NULL;

            if (tqkv && tgat) {
                if (lt_bind_mat(tqkv, gdn_c, H, NULL, 0u, &L->w_qkv, "attn_qkv.weight", err, err_cap) != 0 ||
                    lt_bind_mat(tgat, gdn_z, H, NULL, 0u, &L->w_z,   "attn_gate.weight", err, err_cap) != 0) {
                    goto fail;
                }
            } else if (tqz) {
                if (lt_bind_mat_slice(tqz, 0,     gdn_c, H, &L->w_qkv, "attn_qkv_gate.qkv", err, err_cap) != 0 ||
                    lt_bind_mat_slice(tqz, gdn_c, gdn_z, H, &L->w_z,   "attn_qkv_gate.z",   err, err_cap) != 0) {
                    goto fail;
                }
            } else {
                lt_set_err(err, err_cap, "tripi_lora_train: missing GDN QKV/gate tensors at layer %d", l);
                goto fail;
            }

            if (ta && tb) {
                if (lt_bind_mat(ta, gdn_nv, H, NULL, 0u, &L->w_alpha, "ssm_alpha.weight", err, err_cap) != 0 ||
                    lt_bind_mat(tb, gdn_nv, H, NULL, 0u, &L->w_beta,  "ssm_beta.weight",  err, err_cap) != 0) {
                    goto fail;
                }
            } else if (tba) {
                /* Matches tripi_engine_load.c:1124-1125: rows [0..NV) = beta, [NV..2*NV) = alpha */
                if (lt_bind_mat_slice(tba, 0,      gdn_nv, H, &L->w_beta,  "ssm_beta_alpha.b", err, err_cap) != 0 ||
                    lt_bind_mat_slice(tba, gdn_nv, gdn_nv, H, &L->w_alpha, "ssm_beta_alpha.a", err, err_cap) != 0) {
                    goto fail;
                }
            } else {
                lt_set_err(err, err_cap, "tripi_lora_train: missing GDN alpha/beta tensors at layer %d", l);
                goto fail;
            }

            if (lt_bind_mat(tout, H, gdn_z, NULL, 0u, &L->w_out, "ssm_out.weight", err, err_cap) != 0) {
                goto fail;
            }

            char cname[96];
            snprintf(cname, sizeof(cname), "blk.%d.ssm_conv1d.weight", l);
            size_t cr = 0, cc = 0;
            L->conv_w = tripi_gguf_alloc_f32_transpose(mt->gguf, cname, &cr, &cc);
            if (!L->conv_w || (int32_t)cr != gdn_dconv || (int32_t)cc != gdn_c) {
                lt_set_err(err, err_cap,
                           "tripi_lora_train: invalid %s (got transposed [%zu,%zu], expected [%d,%d])",
                           cname, cr, cc, gdn_dconv, gdn_c);
                goto fail;
            }
            size_t na_ne = 0, nb_ne = 0, nn_ne = 0;
            L->ssm_a       = tripi_gguf_alloc_f32_fmt(mt->gguf, &na_ne, "blk.%d.ssm_a", l);
            L->ssm_dt_bias = tripi_gguf_alloc_f32_fmt(mt->gguf, &nb_ne, "blk.%d.ssm_dt.bias", l);
            L->ssm_norm    = tripi_gguf_alloc_f32_fmt(mt->gguf, &nn_ne, "blk.%d.ssm_norm.weight", l);
            if (!L->ssm_a || !L->ssm_dt_bias || !L->ssm_norm ||
                na_ne != (size_t)gdn_nv || nb_ne != (size_t)gdn_nv || nn_ne != (size_t)gdn_dv) {
                lt_set_err(err, err_cap, "tripi_lora_train: missing/invalid GDN ssm params at layer %d", l);
                goto fail;
            }
        } else {
            size_t qn_ne = 0u, kn_ne = 0u, bq_ne = 0u, bk_ne = 0u, bv_ne = 0u, bo_ne = 0u;
            const TriPiGgufTensor *t_qn = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_q_norm.weight", l);
            const TriPiGgufTensor *t_kn = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_k_norm.weight", l);
            const TriPiGgufTensor *t_bq = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_q.bias", l);
            const TriPiGgufTensor *t_bk = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_k.bias", l);
            const TriPiGgufTensor *t_bv = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_v.bias", l);
            const TriPiGgufTensor *t_bo = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_output.bias", l);

            if (t_qn) {
                L->q_norm = tripi_gguf_alloc_f32_fmt(mt->gguf, &qn_ne, "blk.%d.attn_q_norm.weight", l);
                if (!L->q_norm || qn_ne != (size_t)HD) {
                    lt_set_err(err, err_cap, "tripi_lora_train: invalid attn_q_norm.weight at layer %d", l);
                    goto fail;
                }
            }
            if (t_kn) {
                L->k_norm = tripi_gguf_alloc_f32_fmt(mt->gguf, &kn_ne, "blk.%d.attn_k_norm.weight", l);
                if (!L->k_norm || kn_ne != (size_t)HD) {
                    lt_set_err(err, err_cap, "tripi_lora_train: invalid attn_k_norm.weight at layer %d", l);
                    goto fail;
                }
            }
            if (t_bq) {
                L->bq = tripi_gguf_alloc_f32_fmt(mt->gguf, &bq_ne, "blk.%d.attn_q.bias", l);
                if (!L->bq) { lt_set_err(err, err_cap, "tripi_lora_train: OOM loading attn_q.bias"); goto fail; }
            }
            if (t_bk) {
                L->bk = tripi_gguf_alloc_f32_fmt(mt->gguf, &bk_ne, "blk.%d.attn_k.bias", l);
                if (!L->bk) { lt_set_err(err, err_cap, "tripi_lora_train: OOM loading attn_k.bias"); goto fail; }
            }
            if (t_bv) {
                L->bv = tripi_gguf_alloc_f32_fmt(mt->gguf, &bv_ne, "blk.%d.attn_v.bias", l);
                if (!L->bv) { lt_set_err(err, err_cap, "tripi_lora_train: OOM loading attn_v.bias"); goto fail; }
            }
            if (t_bo) {
                L->bo = tripi_gguf_alloc_f32_fmt(mt->gguf, &bo_ne, "blk.%d.attn_output.bias", l);
                if (!L->bo) { lt_set_err(err, err_cap, "tripi_lora_train: OOM loading attn_output.bias"); goto fail; }
            }

            const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_q.weight", l);
            const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_k.weight", l);
            const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_v.weight", l);
            const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.attn_output.weight", l);

            int32_t q_out = q_dim;
            if (fam == TRIPI_LORA_MODEL_HYBRID_GDN && tq && tripi_gguf_tensor_eff_ndims(tq) == 2u &&
                (int64_t)tq->dims[1] == 2LL * (int64_t)q_dim) {
                L->attn_q_gated = true;
                q_out = 2 * q_dim;
            }
            if (lt_bind_mat(tq, q_out,  H,     L->bq, bq_ne, &L->wq, "attn_q.weight",      err, err_cap) != 0 ||
                lt_bind_mat(tk, kv_dim, H,     L->bk, bk_ne, &L->wk, "attn_k.weight",      err, err_cap) != 0 ||
                lt_bind_mat(tv, kv_dim, H,     L->bv, bv_ne, &L->wv, "attn_v.weight",      err, err_cap) != 0 ||
                lt_bind_mat(to, H,      q_dim, L->bo, bo_ne, &L->wo, "attn_output.weight", err, err_cap) != 0) {
                goto fail;
            }
        }

        const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ffn_gate.weight", l);
        const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ffn_up.weight", l);
        const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(mt->gguf, "blk.%d.ffn_down.weight", l);
        if (lt_bind_mat(tg, FF, H,  NULL, 0u, &L->w_gate, "ffn_gate.weight", err, err_cap) != 0 ||
            lt_bind_mat(tu, FF, H,  NULL, 0u, &L->w_up,   "ffn_up.weight",   err, err_cap) != 0 ||
            lt_bind_mat(td, H,  FF, NULL, 0u, &L->w_down, "ffn_down.weight", err, err_cap) != 0) {
            goto fail;
        }
    }

    /* Allocate and initialize trainable LoRA pairs deterministically */
    mt->pairs = (LtLoraPair *)calloc((size_t)n_pairs, sizeof(LtLoraPair));
    if (!mt->pairs) {
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating LoRA pair table");
        goto fail;
    }
    mt->n_pairs = n_pairs;

    uint64_t rng = cfg->seed ? cfg->seed : 0x5452495049354400ULL;
    float scale = compute_scale(cfg->rank, cfg->alpha, cfg->use_rslora);
    int32_t pi = 0;
    for (int32_t l = l_start; l <= l_end; l++) {
        LtModelLayer *L = &mt->layers[l];
        const TriPiLoraSlot slots_order[] = {
            TRIPI_LORA_Q, TRIPI_LORA_K, TRIPI_LORA_V, TRIPI_LORA_O,
            TRIPI_LORA_ALPHA, TRIPI_LORA_BETA,
            TRIPI_LORA_FFN_GATE, TRIPI_LORA_FFN_UP, TRIPI_LORA_FFN_DOWN
        };
        for (size_t si = 0; si < sizeof(slots_order) / sizeof(slots_order[0]); si++) {
            TriPiLoraSlot s = slots_order[si];
            if ((cfg->target_slot_mask & (1u << (unsigned)s)) == 0u) continue;
            const char *mod = lt_pair_peft_module_name(L->is_gdn, s);
            if (!mod) continue;

            int32_t in_d = 0, out_d = 0;
            if (L->is_gdn) {
                switch (s) {
                    case TRIPI_LORA_Q:        in_d = H;     out_d = gdn_c;  break;
                    case TRIPI_LORA_K:        in_d = H;     out_d = gdn_z;  break;
                    case TRIPI_LORA_ALPHA:    in_d = H;     out_d = gdn_nv; break;
                    case TRIPI_LORA_BETA:     in_d = H;     out_d = gdn_nv; break;
                    case TRIPI_LORA_O:        in_d = gdn_z; out_d = H;      break;
                    case TRIPI_LORA_FFN_GATE: in_d = H;     out_d = FF;     break;
                    case TRIPI_LORA_FFN_UP:   in_d = H;     out_d = FF;     break;
                    case TRIPI_LORA_FFN_DOWN: in_d = FF;    out_d = H;      break;
                    default: continue;
                }
            } else {
                switch (s) {
                    case TRIPI_LORA_Q:        in_d = H;     out_d = L->attn_q_gated ? (2 * q_dim) : q_dim; break;
                    case TRIPI_LORA_K:        in_d = H;     out_d = kv_dim; break;
                    case TRIPI_LORA_V:        in_d = H;     out_d = kv_dim; break;
                    case TRIPI_LORA_O:        in_d = q_dim; out_d = H;      break;
                    case TRIPI_LORA_FFN_GATE: in_d = H;     out_d = FF;     break;
                    case TRIPI_LORA_FFN_UP:   in_d = H;     out_d = FF;     break;
                    case TRIPI_LORA_FFN_DOWN: in_d = FF;    out_d = H;      break;
                    default: continue;
                }
            }

            LtLoraPair *lp = &mt->pairs[pi];
            lp->layer_idx    = l;
            lp->slot         = s;
            lp->is_gdn_layer = L->is_gdn;
            lp->in_dim       = in_d;
            lp->out_dim      = out_d;
            lp->rank         = cfg->rank;
            lp->scale        = scale;
            snprintf(lp->peft_module, sizeof(lp->peft_module), "%s", mod);

            size_t na = (size_t)cfg->rank * (size_t)in_d;
            size_t nb = (size_t)out_d * (size_t)cfg->rank;
            lp->a  = alloc_zero_f32(na);
            lp->b  = alloc_zero_f32(nb);
            lp->da = alloc_zero_f32(na);
            lp->db = alloc_zero_f32(nb);
            lp->ma = alloc_zero_f32(na);
            lp->va = alloc_zero_f32(na);
            lp->mb = alloc_zero_f32(nb);
            lp->vb = alloc_zero_f32(nb);
            if (!lp->a || !lp->b || !lp->da || !lp->db ||
                !lp->ma || !lp->va || !lp->mb || !lp->vb) {
                lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating LoRA buffers");
                goto fail;
            }
            double bound = 1.0 / sqrt((double)in_d);
            for (size_t k = 0; k < na; k++) {
                lp->a[k] = (float)((rng_uniform_open(&rng) * 2.0 - 1.0) * bound);
            }
            L->lora_idx[s] = pi;
            pi++;
        }
    }

    /* Allocate activation, checkpoint, and backward scratch buffers */
    mt->ckpt_x    = alloc_zero_f32((size_t)(nl + 1) * (size_t)Tmax * (size_t)H);
    mt->x_mid     = alloc_zero_f32((size_t)Tmax * (size_t)H);
    mt->h_norm    = alloc_zero_f32((size_t)Tmax * (size_t)H);
    mt->o_proj    = alloc_zero_f32((size_t)Tmax * (size_t)H);
    mt->d_x       = alloc_zero_f32((size_t)Tmax * (size_t)H);
    mt->d_h       = alloc_zero_f32((size_t)Tmax * (size_t)H);
    mt->d_o       = alloc_zero_f32((size_t)Tmax * (size_t)H);
    mt->ff_gate   = alloc_zero_f32((size_t)Tmax * (size_t)FF);
    mt->ff_up     = alloc_zero_f32((size_t)Tmax * (size_t)FF);
    mt->ff_mid    = alloc_zero_f32((size_t)Tmax * (size_t)FF);
    mt->d_ff_gate = alloc_zero_f32((size_t)Tmax * (size_t)FF);
    mt->d_ff_up   = alloc_zero_f32((size_t)Tmax * (size_t)FF);
    mt->d_ff_mid  = alloc_zero_f32((size_t)Tmax * (size_t)FF);
    mt->lora_mid  = alloc_zero_f32((size_t)Tmax * (size_t)cfg->rank);
    mt->lora_dmid = alloc_zero_f32((size_t)Tmax * (size_t)cfg->rank);
    mt->row_stride = (size_t)max_K;
    mt->row_pool  = alloc_zero_f32((size_t)mt->n_threads * mt->row_stride);
    mt->w_tile    = alloc_zero_f32((size_t)LT_BWD_ROW_TILE * (size_t)max_K);
    mt->head_logits = alloc_zero_f32((size_t)LT_HEAD_TOK_CHUNK * (size_t)V);
    mt->head_h      = alloc_zero_f32((size_t)LT_HEAD_TOK_CHUNK * (size_t)H);
    mt->head_dh     = alloc_zero_f32((size_t)LT_HEAD_TOK_CHUNK * (size_t)H);

    if (!mt->ckpt_x || !mt->x_mid || !mt->h_norm || !mt->o_proj ||
        !mt->d_x || !mt->d_h || !mt->d_o ||
        !mt->ff_gate || !mt->ff_up || !mt->ff_mid ||
        !mt->d_ff_gate || !mt->d_ff_up || !mt->d_ff_mid ||
        !mt->lora_mid || !mt->lora_dmid || !mt->row_pool || !mt->w_tile ||
        !mt->head_logits || !mt->head_h || !mt->head_dh) {
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating shared activation scratch");
        goto fail;
    }

    if (mt->info.n_attn_layers > 0) {
        mt->rope_cos = alloc_zero_f32((size_t)Tmax * (size_t)(rope_dim / 2));
        mt->rope_sin = alloc_zero_f32((size_t)Tmax * (size_t)(rope_dim / 2));
        mt->q_pre    = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
        mt->k_pre    = alloc_zero_f32((size_t)Tmax * (size_t)kv_dim);
        mt->q_rot    = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
        mt->k_rot    = alloc_zero_f32((size_t)Tmax * (size_t)kv_dim);
        mt->v_buf    = alloc_zero_f32((size_t)Tmax * (size_t)kv_dim);
        mt->attn_out = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
        mt->d_q      = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
        mt->d_k      = alloc_zero_f32((size_t)Tmax * (size_t)kv_dim);
        mt->d_v      = alloc_zero_f32((size_t)Tmax * (size_t)kv_dim);
        mt->d_attn   = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
        mt->attn_norm_tmp = alloc_zero_f32((size_t)HD);
        if (!mt->rope_cos || !mt->rope_sin || !mt->q_pre || !mt->k_pre ||
            !mt->q_rot || !mt->k_rot || !mt->v_buf || !mt->attn_out ||
            !mt->d_q || !mt->d_k || !mt->d_v || !mt->d_attn || !mt->attn_norm_tmp) {
            lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating GQA scratch");
            goto fail;
        }
        lt_build_rope_table(Tmax, rope_dim, (double)mt->rope_theta, mt->rope_cos, mt->rope_sin);

        if (any_attn_gated) {
            mt->qg_buf     = alloc_zero_f32((size_t)Tmax * (size_t)(2 * q_dim));
            mt->d_qg       = alloc_zero_f32((size_t)Tmax * (size_t)(2 * q_dim));
            mt->gate_q     = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
            mt->attn_gated = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
            mt->d_gate_q   = alloc_zero_f32((size_t)Tmax * (size_t)q_dim);
            if (!mt->qg_buf || !mt->d_qg || !mt->gate_q || !mt->attn_gated || !mt->d_gate_q) {
                lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating gated-Q scratch");
                goto fail;
            }
        }
    }

    if (mt->info.n_gdn_layers > 0) {
        mt->gdn_u        = alloc_zero_f32((size_t)Tmax * (size_t)gdn_c);
        mt->gdn_yconv    = alloc_zero_f32((size_t)Tmax * (size_t)gdn_c);
        mt->gdn_utilde   = alloc_zero_f32((size_t)Tmax * (size_t)gdn_c);
        mt->gdn_qkv_norm = alloc_zero_f32((size_t)Tmax * (size_t)gdn_c);
        mt->gdn_z        = alloc_zero_f32((size_t)Tmax * (size_t)gdn_z);
        mt->gdn_a        = alloc_zero_f32((size_t)Tmax * (size_t)gdn_nv);
        mt->gdn_b        = alloc_zero_f32((size_t)Tmax * (size_t)gdn_nv);
        mt->gdn_y        = alloc_zero_f32((size_t)Tmax * (size_t)gdn_z);
        mt->d_gdn_u      = alloc_zero_f32((size_t)Tmax * (size_t)gdn_c);
        mt->d_gdn_qkv    = alloc_zero_f32((size_t)Tmax * (size_t)gdn_c);
        mt->d_gdn_z      = alloc_zero_f32((size_t)Tmax * (size_t)gdn_z);
        mt->d_gdn_a      = alloc_zero_f32((size_t)Tmax * (size_t)gdn_nv);
        mt->d_gdn_b      = alloc_zero_f32((size_t)Tmax * (size_t)gdn_nv);
        mt->d_gdn_y      = alloc_zero_f32((size_t)Tmax * (size_t)gdn_z);
        mt->gdn_norm_tmp = alloc_zero_f32((size_t)gdn_dk);
        mt->gdn_state_pool = alloc_zero_f32((size_t)mt->n_threads * mt->gdn_thread_floats);
        if (!mt->gdn_u || !mt->gdn_yconv || !mt->gdn_utilde || !mt->gdn_qkv_norm ||
            !mt->gdn_z || !mt->gdn_a || !mt->gdn_b || !mt->gdn_y ||
            !mt->d_gdn_u || !mt->d_gdn_qkv || !mt->d_gdn_z ||
            !mt->d_gdn_a || !mt->d_gdn_b || !mt->d_gdn_y ||
            !mt->gdn_norm_tmp || !mt->gdn_state_pool) {
            lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating GDN scratch");
            goto fail;
        }
    }

    if (mt->n_threads > 1) {
        TriPiExecutorConfig ecfg;
        tripi_executor_config_default(&ecfg);
        ecfg.n_threads = mt->n_threads;
        ecfg.pin_caller = false;
        mt->exec = tripi_executor_create(&ecfg);
        if (!mt->exec) {
            lt_set_err(err, err_cap, "tripi_lora_train: failed creating TriPiExecutor");
            goto fail;
        }
    }

    return mt;

fail:
    tripi_lora_model_destroy(mt);
    return NULL;
}

const TriPiLoraModelInfo *tripi_lora_model_info(const TriPiLoraModelTrainer *mt) {
    return mt ? &mt->info : NULL;
}

uint32_t tripi_lora_model_step_count(const TriPiLoraModelTrainer *mt) {
    return mt ? mt->step : 0u;
}

int32_t tripi_lora_model_pair_count(const TriPiLoraModelTrainer *mt) {
    return mt ? mt->n_pairs : 0;
}

int tripi_lora_model_pair_meta(const TriPiLoraModelTrainer *mt, int32_t pair_idx,
                               TriPiLoraPairMeta *out) {
    if (!mt || !out || pair_idx < 0 || pair_idx >= mt->n_pairs) return -1;
    const LtLoraPair *lp = &mt->pairs[pair_idx];
    memset(out, 0, sizeof(*out));
    out->layer_idx    = lp->layer_idx;
    out->slot         = lp->slot;
    out->is_gdn_layer = lp->is_gdn_layer;
    out->in_dim       = lp->in_dim;
    out->out_dim      = lp->out_dim;
    out->rank         = lp->rank;
    out->scale        = lp->scale;
    snprintf(out->peft_module, sizeof(out->peft_module), "%s", lp->peft_module);
    return 0;
}

const float *tripi_lora_model_pair_a(const TriPiLoraModelTrainer *mt, int32_t idx) {
    return (mt && idx >= 0 && idx < mt->n_pairs) ? mt->pairs[idx].a : NULL;
}
const float *tripi_lora_model_pair_b(const TriPiLoraModelTrainer *mt, int32_t idx) {
    return (mt && idx >= 0 && idx < mt->n_pairs) ? mt->pairs[idx].b : NULL;
}
float *tripi_lora_model_pair_a_mut(TriPiLoraModelTrainer *mt, int32_t idx) {
    return (mt && idx >= 0 && idx < mt->n_pairs) ? mt->pairs[idx].a : NULL;
}
float *tripi_lora_model_pair_b_mut(TriPiLoraModelTrainer *mt, int32_t idx) {
    return (mt && idx >= 0 && idx < mt->n_pairs) ? mt->pairs[idx].b : NULL;
}
const float *tripi_lora_model_pair_grad_a(const TriPiLoraModelTrainer *mt, int32_t idx) {
    return (mt && idx >= 0 && idx < mt->n_pairs) ? mt->pairs[idx].da : NULL;
}
const float *tripi_lora_model_pair_grad_b(const TriPiLoraModelTrainer *mt, int32_t idx) {
    return (mt && idx >= 0 && idx < mt->n_pairs) ? mt->pairs[idx].db : NULL;
}

/* ============================================================================
 * Part 2D: JSONL Dataset Loader (text / messages / prompt+completion)
 * ============================================================================ */

typedef struct {
    int32_t *ids;
    uint8_t *is_tgt;
    int32_t  len;
    int32_t  cap;
} LtTokVec;

static int lt_tokvec_append(LtTokVec *tv, const int32_t *ids, int32_t n, uint8_t target_flag,
                            int32_t max_len) {
    if (n <= 0 || tv->len >= max_len) return 0;
    int32_t take = n;
    if (tv->len + take > max_len) take = max_len - tv->len;
    if (tv->len + take > tv->cap) {
        int32_t ncap = tv->cap ? tv->cap * 2 : 128;
        while (ncap < tv->len + take) ncap *= 2;
        int32_t *ni = (int32_t *)realloc(tv->ids, (size_t)ncap * sizeof(int32_t));
        uint8_t *nt = (uint8_t *)realloc(tv->is_tgt, (size_t)ncap * sizeof(uint8_t));
        if (!ni || !nt) {
            if (ni) tv->ids = ni;
            if (nt) tv->is_tgt = nt;
            return -1;
        }
        tv->ids = ni;
        tv->is_tgt = nt;
        tv->cap = ncap;
    }
    memcpy(tv->ids + tv->len, ids, (size_t)take * sizeof(int32_t));
    memset(tv->is_tgt + tv->len, target_flag, (size_t)take);
    tv->len += take;
    return 0;
}

static int lt_encode_append(const TriPiTokenizer *tok, LtTokVec *tv, const char *s, size_t slen,
                            int add_bos, uint8_t target_flag, int32_t max_len) {
    if (!s || slen == 0 || tv->len >= max_len) return 0;
    int32_t *ids = NULL;
    int32_t n = tripi_tok_encode(tok, s, slen, add_bos, true, &ids);
    if (n < 0) return -1;
    int rc = lt_tokvec_append(tv, ids, n, target_flag, max_len);
    free(ids);
    return rc;
}

static int lt_build_sample_from_json(const TriPiLoraModelTrainer *mt, const TriPiJson *obj,
                                     int32_t max_seq_len, bool assistant_only_loss,
                                     TriPiLoraSample *out_s, char *err, size_t err_cap) {
    memset(out_s, 0, sizeof(*out_s));
    if (!obj || obj->type != TRIPI_JSON_OBJECT) {
        lt_set_err(err, err_cap, "tripi_lora_train: JSONL line is not a JSON object");
        return -1;
    }

    const int32_t max_toks = max_seq_len + 1;
    const TriPiTokenizer *tok = mt->tok;
    int32_t eos_id = tripi_tok_eos_id(tok);
    LtTokVec tv;
    memset(&tv, 0, sizeof(tv));

    const TriPiJson *j_text = tripi_json_get(obj, "text");
    const TriPiJson *j_msgs = tripi_json_get(obj, "messages");
    const TriPiJson *j_prmp = tripi_json_get(obj, "prompt");
    const TriPiJson *j_comp = tripi_json_get(obj, "completion");

    if (j_text && j_text->type == TRIPI_JSON_STRING) {
        if (lt_encode_append(tok, &tv, j_text->v.str.s, j_text->v.str.len, -1, 1u, max_toks) != 0) {
            goto fail;
        }
        if (eos_id >= 0 && tv.len > 0 && tv.len < max_toks && tv.ids[tv.len - 1] != eos_id) {
            if (lt_tokvec_append(&tv, &eos_id, 1, 1u, max_toks) != 0) goto fail;
        }
    } else if (j_prmp && j_prmp->type == TRIPI_JSON_STRING &&
               j_comp && j_comp->type == TRIPI_JSON_STRING) {
        uint8_t p_mask = assistant_only_loss ? 0u : 1u;
        if (lt_encode_append(tok, &tv, j_prmp->v.str.s, j_prmp->v.str.len, -1, p_mask, max_toks) != 0 ||
            lt_encode_append(tok, &tv, j_comp->v.str.s, j_comp->v.str.len, 0,  1u,     max_toks) != 0) {
            goto fail;
        }
        if (eos_id >= 0 && tv.len > 0 && tv.len < max_toks && tv.ids[tv.len - 1] != eos_id) {
            if (lt_tokvec_append(&tv, &eos_id, 1, 1u, max_toks) != 0) goto fail;
        }
    } else if (j_msgs && j_msgs->type == TRIPI_JSON_ARRAY) {
        size_t nm = tripi_json_len(j_msgs);
        if (nm == 0) {
            lt_set_err(err, err_cap, "tripi_lora_train: empty messages array in JSONL");
            goto fail;
        }
        bool first_seg = true;
        for (size_t i = 0; i < nm; i++) {
            const TriPiJson *m = tripi_json_at(j_msgs, i);
            if (!m || m->type != TRIPI_JSON_OBJECT) {
                lt_set_err(err, err_cap, "tripi_lora_train: invalid message entry in JSONL");
                goto fail;
            }
            const char *role = tripi_json_get_str(m, "role", "user");
            const TriPiJson *jc = tripi_json_get(m, "content");
            const char *content = (jc && jc->type == TRIPI_JSON_STRING && jc->v.str.s) ? jc->v.str.s : "";
            size_t clen = (jc && jc->type == TRIPI_JSON_STRING) ? jc->v.str.len : 0u;
            bool is_asst = (strcmp(role, "assistant") == 0);
            uint8_t hdr_mask = assistant_only_loss ? 0u : 1u;
            uint8_t body_mask = (!assistant_only_loss || is_asst) ? 1u : 0u;

            char hdr[128];
            const char *sfx = "\n";
            if (strcmp(mt->info.arch, "qwen2") == 0 ||
                strcmp(mt->info.arch, "qwen3") == 0 ||
                strcmp(mt->info.arch, "qwen35") == 0) {
                snprintf(hdr, sizeof(hdr), "<|im_start|>%s\n", role);
                sfx = "<|im_end|>\n";
            } else if (strcmp(mt->info.arch, "ernie4_5") == 0) {
                if (is_asst) { snprintf(hdr, sizeof(hdr), "Assistant: "); sfx = "</s>\n"; }
                else if (strcmp(role, "system") == 0) { hdr[0] = '\0'; sfx = "\n"; }
                else { snprintf(hdr, sizeof(hdr), "User: "); sfx = "\n"; }
            } else {
                snprintf(hdr, sizeof(hdr), "%s: ", role);
                sfx = "\n";
            }

            if (hdr[0]) {
                if (lt_encode_append(tok, &tv, hdr, strlen(hdr), first_seg ? -1 : 0, hdr_mask, max_toks) != 0) goto fail;
                first_seg = false;
            }
            if (clen > 0) {
                if (lt_encode_append(tok, &tv, content, clen, first_seg ? -1 : 0, body_mask, max_toks) != 0) goto fail;
                first_seg = false;
            }
            if (sfx[0]) {
                if (lt_encode_append(tok, &tv, sfx, strlen(sfx), 0, body_mask, max_toks) != 0) goto fail;
            }
        }
    } else {
        lt_set_err(err, err_cap,
                   "tripi_lora_train: JSONL object must contain 'text', 'messages', or 'prompt'+'completion'");
        goto fail;
    }

    if (tv.len < 2) {
        free(tv.ids);
        free(tv.is_tgt);
        return 1; /* skip too-short sample */
    }
    for (int32_t i = 0; i < tv.len; i++) {
        if (tv.ids[i] < 0 || tv.ids[i] >= mt->info.vocab) {
            lt_set_err(err, err_cap, "tripi_lora_train: token id %d out of vocab [0,%d)",
                       tv.ids[i], mt->info.vocab);
            goto fail;
        }
    }

    int32_t n_loss_pos = tv.len - 1;
    uint8_t *mask = (uint8_t *)malloc((size_t)n_loss_pos);
    if (!mask) goto fail;
    int32_t active = 0;
    for (int32_t t = 0; t < n_loss_pos; t++) {
        mask[t] = tv.is_tgt[t + 1] ? 1u : 0u;
        if (mask[t]) active++;
    }
    free(tv.is_tgt);
    if (active == 0) {
        free(tv.ids);
        free(mask);
        return 1; /* skip sample with no supervised targets after truncation */
    }

    out_s->tokens        = tv.ids;
    out_s->loss_mask     = mask;
    out_s->n_tokens      = tv.len;
    out_s->n_active_loss = active;
    return 0;

fail:
    free(tv.ids);
    free(tv.is_tgt);
    return -1;
}

void tripi_lora_dataset_free(TriPiLoraDataset *ds) {
    if (!ds) return;
    if (ds->samples) {
        for (int32_t i = 0; i < ds->n_samples; i++) {
            free(ds->samples[i].tokens);
            free(ds->samples[i].loss_mask);
        }
        free(ds->samples);
    }
    memset(ds, 0, sizeof(*ds));
}

int tripi_lora_dataset_load_jsonl(const TriPiLoraModelTrainer *mt,
                                  const char *jsonl_path,
                                  int32_t max_seq_len,
                                  bool assistant_only_loss,
                                  TriPiLoraDataset *out,
                                  char *err, size_t err_cap) {
    if (out) memset(out, 0, sizeof(*out));
    if (!mt || !jsonl_path || !jsonl_path[0] || !out) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid dataset load arguments");
        return -1;
    }
    if (max_seq_len <= 0 || max_seq_len > mt->cfg.seq_len) {
        max_seq_len = mt->cfg.seq_len;
    }

    FILE *fp = fopen(jsonl_path, "rb");
    if (!fp) {
        lt_set_err(err, err_cap, "tripi_lora_train: cannot open dataset '%s': %s",
                   jsonl_path, strerror(errno));
        return -1;
    }

    int32_t cap = 16;
    out->samples = (TriPiLoraSample *)calloc((size_t)cap, sizeof(TriPiLoraSample));
    if (!out->samples) {
        fclose(fp);
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating dataset");
        return -1;
    }

    char *line = NULL;
    size_t lcap = 0;
    ssize_t llen = 0;
    size_t line_no = 0;
    for (;;) {
        errno = 0;
        llen = getline(&line, &lcap, fp);
        if (llen == -1) break;
        line_no++;
        size_t start = 0, end = (size_t)llen;
        while (start < end && isspace((unsigned char)line[start])) start++;
        while (end > start && isspace((unsigned char)line[end - 1])) end--;
        if (start == end) continue;

        TriPiJson *j = tripi_json_parse(line + start, end - start);
        if (!j) {
            lt_set_err(err, err_cap, "tripi_lora_train: JSON parse error in '%s' line %zu",
                       jsonl_path, line_no);
            free(line);
            fclose(fp);
            tripi_lora_dataset_free(out);
            return -1;
        }
        TriPiLoraSample s;
        int rc = lt_build_sample_from_json(mt, j, max_seq_len, assistant_only_loss, &s, err, err_cap);
        tripi_json_free(j);
        if (rc < 0) {
            free(line);
            fclose(fp);
            tripi_lora_dataset_free(out);
            return -1;
        }
        if (rc > 0) continue; /* skipped short/unmasked sample */

        if (out->n_samples == cap) {
            int32_t ncap = cap * 2;
            TriPiLoraSample *ns = (TriPiLoraSample *)realloc(out->samples, (size_t)ncap * sizeof(TriPiLoraSample));
            if (!ns) {
                free(s.tokens);
                free(s.loss_mask);
                free(line);
                fclose(fp);
                tripi_lora_dataset_free(out);
                lt_set_err(err, err_cap, "tripi_lora_train: OOM growing dataset");
                return -1;
            }
            out->samples = ns;
            cap = ncap;
        }
        out->samples[out->n_samples++] = s;
        out->total_tokens      += (uint64_t)s.n_tokens;
        out->total_loss_tokens += (uint64_t)s.n_active_loss;
    }

    int io_err = ferror(fp);
    int saved_errno = errno;
    bool hit_eof = (feof(fp) != 0);
    free(line);
    fclose(fp);
    if (io_err || (!hit_eof && saved_errno != 0)) {
        tripi_lora_dataset_free(out);
        lt_set_err(err, err_cap, "tripi_lora_train: I/O error reading dataset '%s' after line %zu: %s",
                   jsonl_path, line_no, saved_errno ? strerror(saved_errno) : "read error");
        return -1;
    }
    if (out->n_samples == 0) {
        tripi_lora_dataset_free(out);
        lt_set_err(err, err_cap, "tripi_lora_train: dataset '%s' contained 0 valid training samples", jsonl_path);
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Part 2E: Full-Model Forward, Per-Layer Checkpointed Backward, AdamW & Gradcheck
 * ============================================================================ */

static inline LtLoraPair *lt_layer_pair(TriPiLoraModelTrainer *mt, const LtModelLayer *L, TriPiLoraSlot s) {
    int32_t idx = L->lora_idx[s];
    return (idx >= 0) ? &mt->pairs[idx] : NULL;
}

static void lt_rmsnorm_batch_fwd(const float *X, const float *W, int32_t T, int32_t D, float eps, float *Y) {
    for (int32_t t = 0; t < T; t++) {
        lt_rmsnorm_fwd_vec(X + (size_t)t * (size_t)D, W, D, eps, Y + (size_t)t * (size_t)D);
    }
}

/* Run attention or GDN mixer forward for layer `l`, writing `mt->x_mid = x_in + o_proj` */
static void lt_mixer_forward(TriPiLoraModelTrainer *mt, int32_t l, const float *x_in, int32_t T) {
    const LtModelLayer *L = &mt->layers[l];
    const int32_t H = mt->info.H;
    const float eps = mt->norm_eps;

    lt_rmsnorm_batch_fwd(x_in, L->attn_norm, T, H, eps, mt->h_norm);

    if (L->is_gdn) {
        const int32_t NK = mt->info.gdn_nk, NV = mt->info.gdn_nv;
        const int32_t DK = mt->info.gdn_dk, DV = mt->info.gdn_dv;
        const int32_t C = 2 * NK * DK + NV * DV;
        const int32_t Z = NV * DV;
        const int32_t dconv = mt->info.gdn_dconv;

        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_qkv,   mt->h_norm, T, mt->gdn_u);
        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_z,     mt->h_norm, T, mt->gdn_z);
        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_alpha, mt->h_norm, T, mt->gdn_a);
        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_beta,  mt->h_norm, T, mt->gdn_b);

        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_Q),     mt->h_norm, T, mt->lora_mid, mt->gdn_u);
        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_K),     mt->h_norm, T, mt->lora_mid, mt->gdn_z);
        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_ALPHA), mt->h_norm, T, mt->lora_mid, mt->gdn_a);
        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_BETA),  mt->h_norm, T, mt->lora_mid, mt->gdn_b);

        /* Causal depthwise Conv1d + SiLU */
        for (int32_t t = 0; t < T; t++) {
            float *yc = mt->gdn_yconv  + (size_t)t * (size_t)C;
            float *ut = mt->gdn_utilde + (size_t)t * (size_t)C;
            for (int32_t c = 0; c < C; c++) {
                double acc = 0.0;
                for (int32_t k = 0; k < dconv; k++) {
                    int32_t tau = t - (dconv - 1 - k);
                    if (tau >= 0) {
                        acc += (double)mt->gdn_u[(size_t)tau * (size_t)C + (size_t)c] *
                               (double)L->conv_w[(size_t)k * (size_t)C + (size_t)c];
                    }
                }
                yc[c] = (float)acc;
                ut[c] = (float)lt_silu_d(acc);
            }
        }

        /* L2-normalize Q and K heads; copy V unchanged */
        for (int32_t t = 0; t < T; t++) {
            const float *ut = mt->gdn_utilde   + (size_t)t * (size_t)C;
            float       *qn = mt->gdn_qkv_norm + (size_t)t * (size_t)C;
            for (int32_t hk = 0; hk < NK; hk++) {
                lt_l2norm_fwd_vec(ut + (size_t)hk * (size_t)DK, DK, eps,
                                  qn + (size_t)hk * (size_t)DK);
                lt_l2norm_fwd_vec(ut + (size_t)(NK + hk) * (size_t)DK, DK, eps,
                                  qn + (size_t)(NK + hk) * (size_t)DK);
            }
            memcpy(qn + (size_t)(2 * NK * DK), ut + (size_t)(2 * NK * DK), (size_t)Z * sizeof(float));
        }

        /* Gated DeltaNet recurrence + RMSNorm + SiLU(z) gate */
        LtGdnRecCtx gc;
        memset(&gc, 0, sizeof(gc));
        gc.ex            = mt->exec;
        gc.qkv_norm      = mt->gdn_qkv_norm;
        gc.z_all         = mt->gdn_z;
        gc.a_in          = mt->gdn_a;
        gc.b_in          = mt->gdn_b;
        gc.ssm_a         = L->ssm_a;
        gc.ssm_dt_b      = L->ssm_dt_bias;
        gc.ssm_norm      = L->ssm_norm;
        gc.y_gated       = mt->gdn_y;
        gc.state_pool    = mt->gdn_state_pool;
        gc.thread_floats = mt->gdn_thread_floats;
        gc.T             = T;
        gc.NK            = NK;
        gc.NV            = NV;
        gc.DK            = DK;
        gc.DV            = DV;
        gc.C             = C;
        gc.chunk_size    = mt->cfg.gdn_chunk_size;
        gc.eps           = eps;
        if (mt->exec && tripi_executor_get_active_threads(mt->exec) > 1 && NK >= 2) {
            tripi_executor_dispatch(mt->exec, lt_gdn_rec_fwd_task, &gc);
        } else {
            lt_gdn_rec_fwd_task(0, 1, &gc);
        }

        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_out, mt->gdn_y, T, mt->o_proj);
        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_O), mt->gdn_y, T, mt->lora_mid, mt->o_proj);
    } else {
        const int32_t NH = mt->info.NH, NKV = mt->info.NKV, HD = mt->info.HD;
        const int32_t q_dim = NH * HD, kv_dim = NKV * HD;
        const int32_t rot_dim = mt->info.rope_dim, rtype = mt->info.rope_type;
        const int32_t half_rot = rot_dim / 2;

        if (L->attn_q_gated) {
            lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->wq, mt->h_norm, T, mt->qg_buf);
            lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_Q), mt->h_norm, T, mt->lora_mid, mt->qg_buf);
            for (int32_t t = 0; t < T; t++) {
                const float *qg = mt->qg_buf + (size_t)t * (size_t)(2 * q_dim);
                float *qt = mt->q_pre  + (size_t)t * (size_t)q_dim;
                float *gt = mt->gate_q + (size_t)t * (size_t)q_dim;
                for (int32_t h = 0; h < NH; h++) {
                    memcpy(qt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD),      (size_t)HD * sizeof(float));
                    memcpy(gt + (size_t)h * (size_t)HD, qg + (size_t)h * (size_t)(2 * HD) + HD, (size_t)HD * sizeof(float));
                }
            }
        } else {
            lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->wq, mt->h_norm, T, mt->q_pre);
            lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_Q), mt->h_norm, T, mt->lora_mid, mt->q_pre);
        }

        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->wk, mt->h_norm, T, mt->k_pre);
        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->wv, mt->h_norm, T, mt->v_buf);
        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_K), mt->h_norm, T, mt->lora_mid, mt->k_pre);
        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_V), mt->h_norm, T, mt->lora_mid, mt->v_buf);

        /* QK-norm + RoPE */
        for (int32_t t = 0; t < T; t++) {
            const float *cs = mt->rope_cos + (size_t)t * (size_t)half_rot;
            const float *sn = mt->rope_sin + (size_t)t * (size_t)half_rot;
            const float *qp = mt->q_pre + (size_t)t * (size_t)q_dim;
            float       *qr = mt->q_rot + (size_t)t * (size_t)q_dim;
            for (int32_t h = 0; h < NH; h++) {
                if (L->q_norm) {
                    lt_rmsnorm_fwd_vec(qp + (size_t)h * (size_t)HD, L->q_norm, HD, eps,
                                       qr + (size_t)h * (size_t)HD);
                } else {
                    memcpy(qr + (size_t)h * (size_t)HD, qp + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
                }
                lt_rope_apply_vec(qr + (size_t)h * (size_t)HD, rot_dim, rtype, cs, sn, false);
            }
            const float *kp = mt->k_pre + (size_t)t * (size_t)kv_dim;
            float       *kr = mt->k_rot + (size_t)t * (size_t)kv_dim;
            for (int32_t kv = 0; kv < NKV; kv++) {
                if (L->k_norm) {
                    lt_rmsnorm_fwd_vec(kp + (size_t)kv * (size_t)HD, L->k_norm, HD, eps,
                                       kr + (size_t)kv * (size_t)HD);
                } else {
                    memcpy(kr + (size_t)kv * (size_t)HD, kp + (size_t)kv * (size_t)HD, (size_t)HD * sizeof(float));
                }
                lt_rope_apply_vec(kr + (size_t)kv * (size_t)HD, rot_dim, rtype, cs, sn, false);
            }
        }

        LtGqaAttnCtx ac = { mt->exec, mt->q_rot, mt->k_rot, mt->v_buf, mt->attn_out,
                            NULL, NULL, NULL, NULL, T, NH, NKV, HD };
        if (mt->exec && tripi_executor_get_active_threads(mt->exec) > 1 && NKV >= 2) {
            tripi_executor_dispatch(mt->exec, lt_gqa_attn_fwd_task, &ac);
        } else {
            lt_gqa_attn_fwd_task(0, 1, &ac);
        }

        const float *o_in = mt->attn_out;
        if (L->attn_q_gated) {
            size_t tot = (size_t)T * (size_t)q_dim;
            for (size_t i = 0; i < tot; i++) {
                mt->attn_gated[i] = (float)((double)mt->attn_out[i] * lt_sigmoid_d((double)mt->gate_q[i]));
            }
            o_in = mt->attn_gated;
        }
        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->wo, o_in, T, mt->o_proj);
        lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_O), o_in, T, mt->lora_mid, mt->o_proj);
    }

    size_t th = (size_t)T * (size_t)H;
    for (size_t i = 0; i < th; i++) mt->x_mid[i] = x_in[i] + mt->o_proj[i];
}

/* Run SwiGLU FFN forward for layer `l` from `mt->x_mid` into `x_out` */
static void lt_ffn_forward(TriPiLoraModelTrainer *mt, int32_t l, float *x_out, int32_t T) {
    const LtModelLayer *L = &mt->layers[l];
    const int32_t H = mt->info.H, FF = mt->info.FF;

    lt_rmsnorm_batch_fwd(mt->x_mid, L->ffn_norm, T, H, mt->norm_eps, mt->h_norm);
    lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_gate, mt->h_norm, T, mt->ff_gate);
    lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_up,   mt->h_norm, T, mt->ff_up);
    lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_FFN_GATE), mt->h_norm, T, mt->lora_mid, mt->ff_gate);
    lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_FFN_UP),   mt->h_norm, T, mt->lora_mid, mt->ff_up);

    size_t tf = (size_t)T * (size_t)FF;
    for (size_t i = 0; i < tf; i++) {
        mt->ff_mid[i] = (float)(lt_silu_d((double)mt->ff_gate[i]) * (double)mt->ff_up[i]);
    }

    lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &L->w_down, mt->ff_mid, T, mt->o_proj);
    lt_lora_pair_fwd(lt_layer_pair(mt, L, TRIPI_LORA_FFN_DOWN), mt->ff_mid, T, mt->lora_mid, mt->o_proj);

    if (x_out) {
        size_t th = (size_t)T * (size_t)H;
        for (size_t i = 0; i < th; i++) x_out[i] = mt->x_mid[i] + mt->o_proj[i];
    }
}

/* Forward through all layers saving ONLY layer-boundary checkpoints ckpt_x[0..nl] */
static int lt_forward_backbone(TriPiLoraModelTrainer *mt, const int32_t *tokens, int32_t T,
                               char *err, size_t err_cap) {
    const int32_t H = mt->info.H;
    const size_t layer_stride = (size_t)mt->cfg.seq_len * (size_t)H;
    float *x0 = mt->ckpt_x;

    for (int32_t t = 0; t < T; t++) {
        int32_t tok = tokens[t];
        if (tok < 0 || tok >= mt->info.vocab) {
            lt_set_err(err, err_cap, "tripi_lora_train: token id %d out of range [0,%d)",
                       tok, mt->info.vocab);
            return -1;
        }
        lt_dequant_row(mt->tok_embd.ptr + (size_t)tok * mt->tok_embd.row_bytes,
                       mt->tok_embd.ggml_type, H, x0 + (size_t)t * (size_t)H);
    }

    for (int32_t l = 0; l < mt->info.nl; l++) {
        const float *x_in  = mt->ckpt_x + (size_t)l * layer_stride;
        float       *x_out = mt->ckpt_x + (size_t)(l + 1) * layer_stride;
        lt_mixer_forward(mt, l, x_in, T);
        lt_ffn_forward(mt, l, x_out, T);
    }
    return 0;
}

/* Chunked LM head + masked causal cross-entropy (computes loss and optional d_x_L) */
static int lt_lm_head_ce(TriPiLoraModelTrainer *mt, const int32_t *targets,
                         const uint8_t *loss_mask_opt, int32_t T,
                         bool compute_grad, float grad_scale,
                         double *out_nll_sum, uint64_t *out_loss_tokens,
                         char *err, size_t err_cap) {
    const int32_t H = mt->info.H, V = mt->info.vocab;
    const size_t layer_stride = (size_t)mt->cfg.seq_len * (size_t)H;
    const float *x_L = mt->ckpt_x + (size_t)mt->info.nl * layer_stride;

    int32_t active_idx[TRIPI_LORA_MODEL_MAX_SEQ_LEN];
    int32_t n_active = 0;
    for (int32_t t = 0; t < T; t++) {
        if (!loss_mask_opt || loss_mask_opt[t]) {
            if (targets[t] < 0 || targets[t] >= V) {
                lt_set_err(err, err_cap, "tripi_lora_train: target id %d out of vocab [0,%d)",
                           targets[t], V);
                return -1;
            }
            active_idx[n_active++] = t;
        }
    }
    if (n_active == 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: sample has 0 active loss tokens");
        return -1;
    }

    if (compute_grad) {
        memset(mt->d_x, 0, (size_t)T * (size_t)H * sizeof(float));
    }

    const double loss_scale = ((double)grad_scale) / (double)n_active;
    double nll_sum = 0.0;

    for (int32_t a0 = 0; a0 < n_active; a0 += LT_HEAD_TOK_CHUNK) {
        int32_t nc = n_active - a0;
        if (nc > LT_HEAD_TOK_CHUNK) nc = LT_HEAD_TOK_CHUNK;

        for (int32_t c = 0; c < nc; c++) {
            int32_t t = active_idx[a0 + c];
            lt_rmsnorm_fwd_vec(x_L + (size_t)t * (size_t)H, mt->out_norm, H, mt->norm_eps,
                               mt->head_h + (size_t)c * (size_t)H);
        }

        lt_qlinear_fwd(mt->exec, mt->row_pool, mt->row_stride, &mt->lm_head,
                       mt->head_h, nc, mt->head_logits);

        for (int32_t c = 0; c < nc; c++) {
            int32_t t   = active_idx[a0 + c];
            int32_t tgt = targets[t];
            float *row = mt->head_logits + (size_t)c * (size_t)V;
            double max_v = -INFINITY;
            for (int32_t v = 0; v < V; v++) {
                if (!isfinite(row[v])) {
                    lt_set_err(err, err_cap, "tripi_lora_train: non-finite logit at t=%d v=%d", t, v);
                    return -1;
                }
                if ((double)row[v] > max_v) max_v = (double)row[v];
            }
            double sum_e = 0.0;
            for (int32_t v = 0; v < V; v++) sum_e += exp((double)row[v] - max_v);
            if (!isfinite(sum_e) || sum_e <= 0.0) {
                lt_set_err(err, err_cap, "tripi_lora_train: non-finite softmax denom at t=%d", t);
                return -1;
            }
            double log_z = max_v + log(sum_e);
            nll_sum += -((double)row[tgt] - log_z);

            if (compute_grad) {
                for (int32_t v = 0; v < V; v++) {
                    double p = exp((double)row[v] - log_z);
                    row[v] = (float)((p - ((v == tgt) ? 1.0 : 0.0)) * loss_scale);
                }
            }
        }

        if (compute_grad) {
            memset(mt->head_dh, 0, (size_t)nc * (size_t)H * sizeof(float));
            lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &mt->lm_head, mt->head_logits, nc, mt->head_dh);
            for (int32_t c = 0; c < nc; c++) {
                int32_t t = active_idx[a0 + c];
                lt_rmsnorm_bwd_vec_add(mt->head_dh + (size_t)c * (size_t)H,
                                       x_L + (size_t)t * (size_t)H,
                                       mt->out_norm, H, mt->norm_eps,
                                       mt->d_x + (size_t)t * (size_t)H);
            }
        }
    }

    if (out_nll_sum) *out_nll_sum = nll_sum;
    if (out_loss_tokens) *out_loss_tokens = (uint64_t)n_active;
    return isfinite(nll_sum) ? 0 : -1;
}

/* Reverse-mode backward for single layer `l`: transforms mt->d_x from d(x_out) to d(x_in) */
static void lt_layer_backward(TriPiLoraModelTrainer *mt, int32_t l, int32_t T) {
    const LtModelLayer *L = &mt->layers[l];
    const int32_t H = mt->info.H, FF = mt->info.FF;
    const float eps = mt->norm_eps;
    const size_t layer_stride = (size_t)mt->cfg.seq_len * (size_t)H;
    const float *x_in = mt->ckpt_x + (size_t)l * layer_stride;
    const size_t th = (size_t)T * (size_t)H;

    /* 1. Recompute layer forward from checkpoint x_in (mixer -> x_mid, FFN -> ff_gate/up/mid) */
    lt_mixer_forward(mt, l, x_in, T);
    lt_ffn_forward(mt, l, NULL, T);

    /* 2. FFN backward: mt->d_x is d(x_out); mt->d_o accumulates d(x_mid) = d(x_out) + d_ffn_in */
    memcpy(mt->d_o, mt->d_x, th * sizeof(float));

    memset(mt->d_ff_mid, 0, (size_t)T * (size_t)FF * sizeof(float));
    lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_down, mt->d_x, T, mt->d_ff_mid);
    lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_FFN_DOWN),
                     mt->ff_mid, mt->d_x, T, mt->lora_mid, mt->lora_dmid, mt->d_ff_mid);

    size_t tf = (size_t)T * (size_t)FF;
    for (size_t i = 0; i < tf; i++) {
        double g  = (double)mt->ff_gate[i];
        double u  = (double)mt->ff_up[i];
        double dm = (double)mt->d_ff_mid[i];
        mt->d_ff_up[i]   = (float)(dm * lt_silu_d(g));
        mt->d_ff_gate[i] = (float)(dm * u * lt_silu_deriv_d(g));
    }

    memset(mt->d_h, 0, th * sizeof(float));
    lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_gate, mt->d_ff_gate, T, mt->d_h);
    lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_FFN_GATE),
                     mt->h_norm, mt->d_ff_gate, T, mt->lora_mid, mt->lora_dmid, mt->d_h);
    lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_up,   mt->d_ff_up,   T, mt->d_h);
    lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_FFN_UP),
                     mt->h_norm, mt->d_ff_up,   T, mt->lora_mid, mt->lora_dmid, mt->d_h);

    for (int32_t t = 0; t < T; t++) {
        lt_rmsnorm_bwd_vec_add(mt->d_h + (size_t)t * (size_t)H,
                               mt->x_mid + (size_t)t * (size_t)H,
                               L->ffn_norm, H, eps,
                               mt->d_o + (size_t)t * (size_t)H);
    }

    /* 3. Mixer backward: mt->d_o is d(x_mid); mt->d_x accumulates d(x_in) = d(x_mid) + d_mixer_in */
    lt_rmsnorm_batch_fwd(x_in, L->attn_norm, T, H, eps, mt->h_norm);
    memcpy(mt->d_x, mt->d_o, th * sizeof(float));

    if (L->is_gdn) {
        const int32_t NK = mt->info.gdn_nk, NV = mt->info.gdn_nv;
        const int32_t DK = mt->info.gdn_dk, DV = mt->info.gdn_dv;
        const int32_t C = 2 * NK * DK + NV * DV;
        const int32_t Z = NV * DV;
        const int32_t dconv = mt->info.gdn_dconv;

        /* Step 8 backward: o_proj = gdn_y @ W_out^T + LoRA_O */
        memset(mt->d_gdn_y, 0, (size_t)T * (size_t)Z * sizeof(float));
        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_out, mt->d_o, T, mt->d_gdn_y);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_O),
                         mt->gdn_y, mt->d_o, T, mt->lora_mid, mt->lora_dmid, mt->d_gdn_y);

        /* Steps 7 -> 5 backward: Chunked State Sub-Checkpointed BPTT */
        LtGdnRecCtx gc;
        memset(&gc, 0, sizeof(gc));
        gc.ex            = mt->exec;
        gc.qkv_norm      = mt->gdn_qkv_norm;
        gc.z_all         = mt->gdn_z;
        gc.a_in          = mt->gdn_a;
        gc.b_in          = mt->gdn_b;
        gc.ssm_a         = L->ssm_a;
        gc.ssm_dt_b      = L->ssm_dt_bias;
        gc.ssm_norm      = L->ssm_norm;
        gc.d_y_gated     = mt->d_gdn_y;
        gc.d_qkv_norm    = mt->d_gdn_qkv;
        gc.d_z           = mt->d_gdn_z;
        gc.d_a_in        = mt->d_gdn_a;
        gc.d_b_in        = mt->d_gdn_b;
        gc.state_pool    = mt->gdn_state_pool;
        gc.thread_floats = mt->gdn_thread_floats;
        gc.T             = T;
        gc.NK            = NK;
        gc.NV            = NV;
        gc.DK            = DK;
        gc.DV            = DV;
        gc.C             = C;
        gc.chunk_size    = mt->cfg.gdn_chunk_size;
        gc.eps           = eps;
        if (mt->exec && tripi_executor_get_active_threads(mt->exec) > 1 && NK >= 2) {
            tripi_executor_dispatch(mt->exec, lt_gdn_rec_bwd_chunked_task, &gc);
        } else {
            lt_gdn_rec_bwd_chunked_task(0, 1, &gc);
        }

        /* Step 4 backward: L2-norm on Q & K -> d_utilde (stored in d_gdn_qkv) */
        float *dst = mt->gdn_norm_tmp;
        for (int32_t t = 0; t < T; t++) {
            const float *ut = mt->gdn_utilde + (size_t)t * (size_t)C;
            float       *dq = mt->d_gdn_qkv  + (size_t)t * (size_t)C;
            for (int32_t hk = 0; hk < NK; hk++) {
                lt_l2norm_bwd_vec(dq + (size_t)hk * (size_t)DK, ut + (size_t)hk * (size_t)DK, DK, eps, dst);
                memcpy(dq + (size_t)hk * (size_t)DK, dst, (size_t)DK * sizeof(float));
                lt_l2norm_bwd_vec(dq + (size_t)(NK + hk) * (size_t)DK, ut + (size_t)(NK + hk) * (size_t)DK, DK, eps, dst);
                memcpy(dq + (size_t)(NK + hk) * (size_t)DK, dst, (size_t)DK * sizeof(float));
            }
        }

        /* Step 3 backward: SiLU -> Causal depthwise Conv1d backward */
        size_t tc = (size_t)T * (size_t)C;
        for (size_t i = 0; i < tc; i++) {
            mt->d_gdn_qkv[i] = (float)((double)mt->d_gdn_qkv[i] * lt_silu_deriv_d((double)mt->gdn_yconv[i]));
        }
        for (int32_t tau = 0; tau < T; tau++) {
            float *du = mt->d_gdn_u + (size_t)tau * (size_t)C;
            int32_t max_delta = dconv - 1;
            if (tau + max_delta >= T) max_delta = T - 1 - tau;
            for (int32_t c = 0; c < C; c++) {
                double acc = 0.0;
                for (int32_t delta = 0; delta <= max_delta; delta++) {
                    int32_t k = dconv - 1 - delta;
                    acc += (double)mt->d_gdn_qkv[(size_t)(tau + delta) * (size_t)C + (size_t)c] *
                           (double)L->conv_w[(size_t)k * (size_t)C + (size_t)c];
                }
                du[c] = (float)acc;
            }
        }

        /* Step 2 backward: Input projections QKV / Z / Alpha / Beta + LoRA */
        memset(mt->d_h, 0, th * sizeof(float));
        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_qkv,   mt->d_gdn_u, T, mt->d_h);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_Q),
                         mt->h_norm, mt->d_gdn_u, T, mt->lora_mid, mt->lora_dmid, mt->d_h);

        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_z,     mt->d_gdn_z, T, mt->d_h);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_K),
                         mt->h_norm, mt->d_gdn_z, T, mt->lora_mid, mt->lora_dmid, mt->d_h);

        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_alpha, mt->d_gdn_a, T, mt->d_h);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_ALPHA),
                         mt->h_norm, mt->d_gdn_a, T, mt->lora_mid, mt->lora_dmid, mt->d_h);

        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->w_beta,  mt->d_gdn_b, T, mt->d_h);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_BETA),
                         mt->h_norm, mt->d_gdn_b, T, mt->lora_mid, mt->lora_dmid, mt->d_h);
    } else {
        const int32_t NH = mt->info.NH, NKV = mt->info.NKV, HD = mt->info.HD;
        const int32_t q_dim = NH * HD, kv_dim = NKV * HD;
        const int32_t rot_dim = mt->info.rope_dim, rtype = mt->info.rope_type;
        const int32_t half_rot = rot_dim / 2;

        const float *o_in = L->attn_q_gated ? mt->attn_gated : mt->attn_out;
        memset(mt->d_attn, 0, (size_t)T * (size_t)q_dim * sizeof(float));
        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->wo, mt->d_o, T, mt->d_attn);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_O),
                         o_in, mt->d_o, T, mt->lora_mid, mt->lora_dmid, mt->d_attn);

        if (L->attn_q_gated) {
            size_t tot = (size_t)T * (size_t)q_dim;
            for (size_t i = 0; i < tot; i++) {
                double sg = lt_sigmoid_d((double)mt->gate_q[i]);
                double d_ag = (double)mt->d_attn[i];
                mt->d_gate_q[i] = (float)(d_ag * (double)mt->attn_out[i] * sg * (1.0 - sg));
                mt->d_attn[i]   = (float)(d_ag * sg);
            }
        }

        LtGqaAttnCtx ac = { mt->exec, mt->q_rot, mt->k_rot, mt->v_buf, NULL,
                            mt->d_attn, mt->d_q, mt->d_k, mt->d_v, T, NH, NKV, HD };
        if (mt->exec && tripi_executor_get_active_threads(mt->exec) > 1 && NKV >= 2) {
            tripi_executor_dispatch(mt->exec, lt_gqa_attn_bwd_task, &ac);
        } else {
            lt_gqa_attn_bwd_task(0, 1, &ac);
        }

        /* Inverse RoPE + optional QK-norm backward (uses pre-allocated attn_norm_tmp) */
        float *hd_tmp = mt->attn_norm_tmp;
        for (int32_t t = 0; t < T; t++) {
            const float *cs = mt->rope_cos + (size_t)t * (size_t)half_rot;
            const float *sn = mt->rope_sin + (size_t)t * (size_t)half_rot;
            float       *dqt = mt->d_q   + (size_t)t * (size_t)q_dim;
            const float *qpt = mt->q_pre + (size_t)t * (size_t)q_dim;
            for (int32_t h = 0; h < NH; h++) {
                lt_rope_apply_vec(dqt + (size_t)h * (size_t)HD, rot_dim, rtype, cs, sn, true);
                if (L->q_norm) {
                    memset(hd_tmp, 0, (size_t)HD * sizeof(float));
                    lt_rmsnorm_bwd_vec_add(dqt + (size_t)h * (size_t)HD,
                                           qpt + (size_t)h * (size_t)HD,
                                           L->q_norm, HD, eps, hd_tmp);
                    memcpy(dqt + (size_t)h * (size_t)HD, hd_tmp, (size_t)HD * sizeof(float));
                }
            }
            float       *dkt = mt->d_k   + (size_t)t * (size_t)kv_dim;
            const float *kpt = mt->k_pre + (size_t)t * (size_t)kv_dim;
            for (int32_t kv = 0; kv < NKV; kv++) {
                lt_rope_apply_vec(dkt + (size_t)kv * (size_t)HD, rot_dim, rtype, cs, sn, true);
                if (L->k_norm) {
                    memset(hd_tmp, 0, (size_t)HD * sizeof(float));
                    lt_rmsnorm_bwd_vec_add(dkt + (size_t)kv * (size_t)HD,
                                           kpt + (size_t)kv * (size_t)HD,
                                           L->k_norm, HD, eps, hd_tmp);
                    memcpy(dkt + (size_t)kv * (size_t)HD, hd_tmp, (size_t)HD * sizeof(float));
                }
            }
        }

        memset(mt->d_h, 0, th * sizeof(float));
        if (L->attn_q_gated) {
            for (int32_t t = 0; t < T; t++) {
                float       *dqg = mt->d_qg     + (size_t)t * (size_t)(2 * q_dim);
                const float *dqt = mt->d_q      + (size_t)t * (size_t)q_dim;
                const float *dgt = mt->d_gate_q + (size_t)t * (size_t)q_dim;
                for (int32_t h = 0; h < NH; h++) {
                    memcpy(dqg + (size_t)h * (size_t)(2 * HD),      dqt + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
                    memcpy(dqg + (size_t)h * (size_t)(2 * HD) + HD, dgt + (size_t)h * (size_t)HD, (size_t)HD * sizeof(float));
                }
            }
            lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->wq, mt->d_qg, T, mt->d_h);
            lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_Q),
                             mt->h_norm, mt->d_qg, T, mt->lora_mid, mt->lora_dmid, mt->d_h);
        } else {
            lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->wq, mt->d_q, T, mt->d_h);
            lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_Q),
                             mt->h_norm, mt->d_q, T, mt->lora_mid, mt->lora_dmid, mt->d_h);
        }

        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->wk, mt->d_k, T, mt->d_h);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_K),
                         mt->h_norm, mt->d_k, T, mt->lora_mid, mt->lora_dmid, mt->d_h);

        lt_qlinear_bwd_dx_add(mt->exec, mt->w_tile, &L->wv, mt->d_v, T, mt->d_h);
        lt_lora_pair_bwd(lt_layer_pair(mt, L, TRIPI_LORA_V),
                         mt->h_norm, mt->d_v, T, mt->lora_mid, mt->lora_dmid, mt->d_h);
    }

    /* Step 1 backward: attn_norm -> add into mt->d_x (d_x_in) */
    for (int32_t t = 0; t < T; t++) {
        lt_rmsnorm_bwd_vec_add(mt->d_h + (size_t)t * (size_t)H,
                               x_in + (size_t)t * (size_t)H,
                               L->attn_norm, H, eps,
                               mt->d_x + (size_t)t * (size_t)H);
    }
}

void tripi_lora_model_zero_grad(TriPiLoraModelTrainer *mt) {
    if (!mt || !mt->pairs) return;
    for (int32_t i = 0; i < mt->n_pairs; i++) {
        LtLoraPair *lp = &mt->pairs[i];
        memset(lp->da, 0, (size_t)lp->rank * (size_t)lp->in_dim * sizeof(float));
        memset(lp->db, 0, (size_t)lp->out_dim * (size_t)lp->rank * sizeof(float));
    }
}

int tripi_lora_model_eval_sample(TriPiLoraModelTrainer *mt,
                                 const int32_t *tokens,
                                 const uint8_t *loss_mask_opt,
                                 int32_t n_tokens,
                                 double *out_nll_sum,
                                 uint64_t *out_loss_tokens,
                                 char *err, size_t err_cap) {
    if (!mt || !tokens || n_tokens < 2 || n_tokens - 1 > mt->cfg.seq_len) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid sample length %d (max %d)",
                   n_tokens, mt ? mt->cfg.seq_len + 1 : 0);
        return -1;
    }
    int32_t T = n_tokens - 1;
    if (lt_forward_backbone(mt, tokens, T, err, err_cap) != 0) return -1;
    return lt_lm_head_ce(mt, tokens + 1, loss_mask_opt, T, false, 1.0f,
                         out_nll_sum, out_loss_tokens, err, err_cap);
}

int tripi_lora_model_forward_backward_sample(TriPiLoraModelTrainer *mt,
                                             const int32_t *tokens,
                                             const uint8_t *loss_mask_opt,
                                             int32_t n_tokens,
                                             float grad_scale,
                                             double *out_nll_sum,
                                             uint64_t *out_loss_tokens,
                                             char *err, size_t err_cap) {
    if (!mt || !tokens || n_tokens < 2 || n_tokens - 1 > mt->cfg.seq_len || !isfinite(grad_scale)) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid forward_backward arguments");
        return -1;
    }
    int32_t T = n_tokens - 1;
    if (lt_forward_backbone(mt, tokens, T, err, err_cap) != 0) return -1;
    if (lt_lm_head_ce(mt, tokens + 1, loss_mask_opt, T, true, grad_scale,
                      out_nll_sum, out_loss_tokens, err, err_cap) != 0) {
        return -1;
    }
    for (int32_t l = mt->info.nl - 1; l >= 0; l--) {
        lt_layer_backward(mt, l, T);
    }
    return 0;
}

int tripi_lora_model_eval_dataset(TriPiLoraModelTrainer *mt,
                                  const TriPiLoraDataset *ds,
                                  TriPiLoraEvalMetrics *out,
                                  char *err, size_t err_cap) {
    if (out) memset(out, 0, sizeof(*out));
    if (!mt || !ds || ds->n_samples <= 0 || !out) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid eval dataset arguments");
        return -1;
    }
    double total_nll = 0.0;
    uint64_t total_tok = 0;
    for (int32_t i = 0; i < ds->n_samples; i++) {
        double snll = 0.0;
        uint64_t stok = 0;
        if (tripi_lora_model_eval_sample(mt, ds->samples[i].tokens, ds->samples[i].loss_mask,
                                         ds->samples[i].n_tokens, &snll, &stok, err, err_cap) != 0) {
            return -1;
        }
        total_nll += snll;
        total_tok += stok;
    }
    if (total_tok == 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: 0 active loss tokens during eval");
        return -1;
    }
    out->loss         = total_nll / (double)total_tok;
    out->perplexity   = exp(fmin(out->loss, 80.0));
    out->loss_tokens  = total_tok;
    out->samples_eval = ds->n_samples;
    return 0;
}

int tripi_lora_model_step(TriPiLoraModelTrainer *mt, TriPiLoraStepMetrics *out_metrics_opt) {
    if (!mt || !mt->pairs || mt->n_pairs <= 0) return -1;

    double sum_sq = 0.0;
    for (int32_t i = 0; i < mt->n_pairs; i++) {
        const LtLoraPair *lp = &mt->pairs[i];
        size_t na = (size_t)lp->rank * (size_t)lp->in_dim;
        size_t nb = (size_t)lp->out_dim * (size_t)lp->rank;
        for (size_t k = 0; k < na; k++) {
            if (!isfinite(lp->da[k]) || !isfinite(lp->a[k])) return -1;
            sum_sq += (double)lp->da[k] * (double)lp->da[k];
        }
        for (size_t k = 0; k < nb; k++) {
            if (!isfinite(lp->db[k]) || !isfinite(lp->b[k])) return -1;
            sum_sq += (double)lp->db[k] * (double)lp->db[k];
        }
    }
    if (!isfinite(sum_sq)) return -1;

    double gnorm = sqrt(sum_sq);
    double clip_scale = 1.0;
    bool clipped = false;
    if (mt->cfg.grad_clip_norm > 0.0f && gnorm > (double)mt->cfg.grad_clip_norm) {
        clip_scale = (double)mt->cfg.grad_clip_norm / gnorm;
        clipped = true;
    }

    float lr_f = lt_lr_compute(mt->cfg.lr_schedule, mt->cfg.lr, mt->cfg.min_lr,
                               mt->cfg.warmup_steps, mt->cfg.total_steps, mt->step);
    uint32_t next_step = mt->step + 1u;
    double beta1 = (double)mt->cfg.beta1;
    double beta2 = (double)mt->cfg.beta2;
    double bc1 = 1.0 - pow(beta1, (double)next_step);
    double bc2 = 1.0 - pow(beta2, (double)next_step);
    if (bc1 <= 0.0 || bc2 <= 0.0) return -1;

    for (int32_t i = 0; i < mt->n_pairs; i++) {
        LtLoraPair *lp = &mt->pairs[i];
        size_t na = (size_t)lp->rank * (size_t)lp->in_dim;
        size_t nb = (size_t)lp->out_dim * (size_t)lp->rank;
        adamw_update_vec(lp->a, lp->da, lp->ma, lp->va, na,
                         clip_scale, (double)lr_f, beta1, beta2, bc1, bc2,
                         (double)mt->cfg.eps, (double)mt->cfg.weight_decay);
        adamw_update_vec(lp->b, lp->db, lp->mb, lp->vb, nb,
                         clip_scale, (double)lr_f, beta1, beta2, bc1, bc2,
                         (double)mt->cfg.eps, (double)mt->cfg.weight_decay);
    }

    mt->step = next_step;
    if (out_metrics_opt) {
        out_metrics_opt->step      = mt->step;
        out_metrics_opt->lr_used   = lr_f;
        out_metrics_opt->grad_norm = gnorm;
        out_metrics_opt->clipped   = clipped;
    }
    return 0;
}

int tripi_lora_model_train(TriPiLoraModelTrainer *mt,
                           const TriPiLoraDataset *train_ds,
                           const TriPiLoraDataset *val_ds_opt,
                           int32_t epochs,
                           uint32_t max_steps,
                           TriPiLoraTrainRunSummary *out,
                           char *err, size_t err_cap) {
    if (out) memset(out, 0, sizeof(*out));
    if (!mt || !train_ds || train_ds->n_samples <= 0) {
        lt_set_err(err, err_cap, "tripi_lora_train: invalid train arguments");
        return -1;
    }
    if (epochs <= 0 && max_steps == 0) epochs = 1;

    int32_t ga = mt->cfg.grad_accum_steps;
    if (ga <= 0) ga = 1;

    /* Determine planned total steps for LR schedule */
    uint32_t planned_steps = max_steps;
    if (planned_steps == 0) {
        uint64_t total_samples = (uint64_t)epochs * (uint64_t)train_ds->n_samples;
        uint64_t s = (total_samples + (uint64_t)ga - 1ULL) / (uint64_t)ga;
        planned_steps = (s > 0 && s <= UINT32_MAX) ? (uint32_t)s : 1u;
    }
    mt->cfg.total_steps = planned_steps;

    TriPiLoraEvalMetrics init_tr, init_va;
    memset(&init_tr, 0, sizeof(init_tr));
    memset(&init_va, 0, sizeof(init_va));
    if (tripi_lora_model_eval_dataset(mt, train_ds, &init_tr, err, err_cap) != 0) return -1;
    if (val_ds_opt && val_ds_opt->n_samples > 0) {
        if (tripi_lora_model_eval_dataset(mt, val_ds_opt, &init_va, err, err_cap) != 0) return -1;
    }

    int32_t *order = (int32_t *)malloc((size_t)train_ds->n_samples * sizeof(int32_t));
    if (!order) {
        lt_set_err(err, err_cap, "tripi_lora_train: OOM allocating sample shuffle buffer");
        return -1;
    }
    for (int32_t i = 0; i < train_ds->n_samples; i++) order[i] = i;

    uint64_t rng = mt->cfg.seed ^ 0xD1B54A32D192ED03ULL;
    uint32_t steps_done = 0;
    int32_t epochs_done = 0;
    TriPiLoraStepMetrics last_m;
    memset(&last_m, 0, sizeof(last_m));

    int32_t max_ep = (epochs > 0) ? epochs : INT32_MAX;
    for (int32_t ep = 0; ep < max_ep; ep++) {
        /* Deterministic Fisher-Yates shuffle each epoch */
        for (int32_t i = train_ds->n_samples - 1; i > 0; i--) {
            int32_t j = (int32_t)(xorshift64star(&rng) % (uint64_t)(i + 1));
            int32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }

        int32_t idx = 0;
        while (idx < train_ds->n_samples) {
            if (max_steps > 0 && steps_done >= max_steps) break;
            int32_t cur_ga = train_ds->n_samples - idx;
            if (cur_ga > ga) cur_ga = ga;

            uint64_t batch_toks = 0;
            for (int32_t k = 0; k < cur_ga; k++) {
                batch_toks += (uint64_t)train_ds->samples[order[idx + k]].n_active_loss;
            }
            if (batch_toks == 0) { idx += cur_ga; continue; }

            tripi_lora_model_zero_grad(mt);
            for (int32_t k = 0; k < cur_ga; k++) {
                const TriPiLoraSample *sp = &train_ds->samples[order[idx + k]];
                float gscale = (float)((double)sp->n_active_loss / (double)batch_toks);
                double snll = 0.0;
                uint64_t stok = 0;
                if (tripi_lora_model_forward_backward_sample(mt, sp->tokens, sp->loss_mask,
                                                             sp->n_tokens, gscale,
                                                             &snll, &stok, err, err_cap) != 0) {
                    free(order);
                    return -1;
                }
            }
            if (tripi_lora_model_step(mt, &last_m) != 0) {
                free(order);
                lt_set_err(err, err_cap, "tripi_lora_train: optimizer step failed (non-finite grad/param)");
                return -1;
            }
            steps_done++;
            idx += cur_ga;
        }
        epochs_done = ep + 1;
        if (max_steps > 0 && steps_done >= max_steps) break;
    }
    free(order);

    TriPiLoraEvalMetrics fin_tr, fin_va;
    memset(&fin_tr, 0, sizeof(fin_tr));
    memset(&fin_va, 0, sizeof(fin_va));
    if (tripi_lora_model_eval_dataset(mt, train_ds, &fin_tr, err, err_cap) != 0) return -1;
    if (val_ds_opt && val_ds_opt->n_samples > 0) {
        if (tripi_lora_model_eval_dataset(mt, val_ds_opt, &fin_va, err, err_cap) != 0) return -1;
    }

    if (out) {
        out->steps_run        = steps_done;
        out->epochs_run       = epochs_done;
        out->init_train_loss  = init_tr.loss;
        out->init_train_ppl   = init_tr.perplexity;
        out->final_train_loss = fin_tr.loss;
        out->final_train_ppl  = fin_tr.perplexity;
        out->has_val          = (val_ds_opt && val_ds_opt->n_samples > 0);
        out->init_val_loss    = init_va.loss;
        out->init_val_ppl     = init_va.perplexity;
        out->final_val_loss   = fin_va.loss;
        out->final_val_ppl    = fin_va.perplexity;
        out->last_grad_norm   = last_m.grad_norm;
        out->last_lr          = last_m.lr_used;
    }
    return 0;
}

/* FP64 forward-only reference oracle for noise-free central finite-difference gradcheck. */
typedef struct {
    double  *x;        /* [T * H] */
    double  *h;        /* [T * H] */
    double  *o;        /* [T * H] */
    double  *fg;       /* [T * FF] */
    double  *fu;       /* [T * FF] */
    double  *qg;       /* [T * 2 * q_dim] */
    double  *q;        /* [T * q_dim] */
    double  *k;        /* [T * kv_dim] */
    double  *v;        /* [T * kv_dim] */
    double  *gq;       /* [T * q_dim] */
    double  *ao;       /* [T * q_dim] */
    double  *gu;       /* [T * gdn_c] */
    double  *gqkv;     /* [T * gdn_c] */
    double  *gz;       /* [T * gdn_z] */
    double  *ga;       /* [T * gdn_nv] */
    double  *gb;       /* [T * gdn_nv] */
    double  *gy;       /* [T * gdn_z] */
    double  *gS;       /* [DV * DK] */
    double  *go;       /* [DV] */
    double  *lmid;     /* [T * rank] */
    double  *logits;   /* [V] */
    float   *wrow_f32; /* [max_K] */
    double **a_d;      /* [n_pairs] */
    double **b_d;      /* [n_pairs] */
    int32_t  n_pairs;
} LtOracleF64;

static void lt_oracle_free(LtOracleF64 *orac) {
    if (!orac) return;
    free(orac->x); free(orac->h); free(orac->o);
    free(orac->fg); free(orac->fu);
    free(orac->qg); free(orac->q); free(orac->k); free(orac->v);
    free(orac->gq); free(orac->ao);
    free(orac->gu); free(orac->gqkv); free(orac->gz);
    free(orac->ga); free(orac->gb); free(orac->gy);
    free(orac->gS); free(orac->go);
    free(orac->lmid); free(orac->logits); free(orac->wrow_f32);
    if (orac->a_d) {
        for (int32_t i = 0; i < orac->n_pairs; i++) free(orac->a_d[i]);
        free(orac->a_d);
    }
    if (orac->b_d) {
        for (int32_t i = 0; i < orac->n_pairs; i++) free(orac->b_d[i]);
        free(orac->b_d);
    }
    memset(orac, 0, sizeof(*orac));
}

static int lt_oracle_init(const TriPiLoraModelTrainer *mt, int32_t T, LtOracleF64 *orac) {
    memset(orac, 0, sizeof(*orac));
    const int32_t H = mt->info.H, FF = mt->info.FF, V = mt->info.vocab;
    const int32_t q_dim = mt->info.NH * mt->info.HD, kv_dim = mt->info.NKV * mt->info.HD;
    const int32_t gdn_c = 2 * mt->info.gdn_nk * mt->info.gdn_dk + mt->info.gdn_nv * mt->info.gdn_dv;
    const int32_t gdn_z = mt->info.gdn_nv * mt->info.gdn_dv;
    orac->n_pairs = mt->n_pairs;

    orac->x        = (double *)calloc((size_t)T * (size_t)H, sizeof(double));
    orac->h        = (double *)calloc((size_t)T * (size_t)H, sizeof(double));
    orac->o        = (double *)calloc((size_t)T * (size_t)H, sizeof(double));
    orac->fg       = (double *)calloc((size_t)T * (size_t)FF, sizeof(double));
    orac->fu       = (double *)calloc((size_t)T * (size_t)FF, sizeof(double));
    orac->lmid     = (double *)calloc((size_t)T * (size_t)mt->cfg.rank, sizeof(double));
    orac->logits   = (double *)calloc((size_t)V, sizeof(double));
    orac->wrow_f32 = (float *)calloc(mt->row_stride, sizeof(float));
    orac->a_d      = (double **)calloc((size_t)mt->n_pairs, sizeof(double *));
    orac->b_d      = (double **)calloc((size_t)mt->n_pairs, sizeof(double *));
    if (!orac->x || !orac->h || !orac->o || !orac->fg || !orac->fu ||
        !orac->lmid || !orac->logits || !orac->wrow_f32 || !orac->a_d || !orac->b_d) {
        goto fail;
    }

    if (mt->info.n_attn_layers > 0) {
        orac->qg = (double *)calloc((size_t)T * (size_t)(2 * q_dim), sizeof(double));
        orac->q  = (double *)calloc((size_t)T * (size_t)q_dim, sizeof(double));
        orac->k  = (double *)calloc((size_t)T * (size_t)kv_dim, sizeof(double));
        orac->v  = (double *)calloc((size_t)T * (size_t)kv_dim, sizeof(double));
        orac->gq = (double *)calloc((size_t)T * (size_t)q_dim, sizeof(double));
        orac->ao = (double *)calloc((size_t)T * (size_t)q_dim, sizeof(double));
        if (!orac->qg || !orac->q || !orac->k || !orac->v || !orac->gq || !orac->ao) goto fail;
    }
    if (mt->info.n_gdn_layers > 0) {
        orac->gu   = (double *)calloc((size_t)T * (size_t)gdn_c, sizeof(double));
        orac->gqkv = (double *)calloc((size_t)T * (size_t)gdn_c, sizeof(double));
        orac->gz   = (double *)calloc((size_t)T * (size_t)gdn_z, sizeof(double));
        orac->ga   = (double *)calloc((size_t)T * (size_t)mt->info.gdn_nv, sizeof(double));
        orac->gb   = (double *)calloc((size_t)T * (size_t)mt->info.gdn_nv, sizeof(double));
        orac->gy   = (double *)calloc((size_t)T * (size_t)gdn_z, sizeof(double));
        orac->gS   = (double *)calloc((size_t)mt->info.gdn_dv * (size_t)mt->info.gdn_dk, sizeof(double));
        orac->go   = (double *)calloc((size_t)mt->info.gdn_dv, sizeof(double));
        if (!orac->gu || !orac->gqkv || !orac->gz || !orac->ga ||
            !orac->gb || !orac->gy || !orac->gS || !orac->go) goto fail;
    }
    for (int32_t i = 0; i < mt->n_pairs; i++) {
        size_t na = (size_t)mt->pairs[i].rank * (size_t)mt->pairs[i].in_dim;
        size_t nb = (size_t)mt->pairs[i].out_dim * (size_t)mt->pairs[i].rank;
        orac->a_d[i] = (double *)malloc(na * sizeof(double));
        orac->b_d[i] = (double *)malloc(nb * sizeof(double));
        if (!orac->a_d[i] || !orac->b_d[i]) goto fail;
        for (size_t k = 0; k < na; k++) orac->a_d[i][k] = (double)mt->pairs[i].a[k];
        for (size_t k = 0; k < nb; k++) orac->b_d[i][k] = (double)mt->pairs[i].b[k];
    }
    return 0;
fail:
    lt_oracle_free(orac);
    return -1;
}

static void lt_qlinear_d(const LtFrozenMat *W, const double *X, int32_t T,
                         float *wrow_f32, double *Y) {
    const int32_t K = W->in_dim, N = W->out_dim;
    for (int32_t o = 0; o < N; o++) {
        const float *w_use = NULL;
        if (W->ggml_type == 0) {
            w_use = (const float *)(W->ptr + (size_t)o * W->row_bytes);
        } else {
            lt_dequant_row(W->ptr + (size_t)o * W->row_bytes, W->ggml_type, K, wrow_f32);
            w_use = wrow_f32;
        }
        double bv = W->bias_f32 ? (double)W->bias_f32[o] : 0.0;
        for (int32_t t = 0; t < T; t++) {
            const double *xt = X + (size_t)t * (size_t)K;
            double acc = bv;
            for (int32_t k = 0; k < K; k++) acc += xt[k] * (double)w_use[k];
            Y[(size_t)t * (size_t)N + (size_t)o] = acc;
        }
    }
}

static void lt_lora_d_add(const TriPiLoraModelTrainer *mt, const LtOracleF64 *orac,
                          int32_t pair_idx, const double *X, int32_t T, double *Y) {
    if (pair_idx < 0) return;
    const LtLoraPair *lp = &mt->pairs[pair_idx];
    const double *ad = orac->a_d[pair_idx];
    const double *bd = orac->b_d[pair_idx];
    const int32_t K = lp->in_dim, N = lp->out_dim, r = lp->rank;
    const double sc = (double)lp->scale;
    for (int32_t t = 0; t < T; t++) {
        const double *xt = X + (size_t)t * (size_t)K;
        double *mt_row = orac->lmid + (size_t)t * (size_t)r;
        double *yt = Y + (size_t)t * (size_t)N;
        for (int32_t j = 0; j < r; j++) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; k++) acc += ad[(size_t)j * (size_t)K + (size_t)k] * xt[k];
            mt_row[j] = acc;
        }
        for (int32_t o = 0; o < N; o++) {
            double d = 0.0;
            for (int32_t j = 0; j < r; j++) d += bd[(size_t)o * (size_t)r + (size_t)j] * mt_row[j];
            yt[o] += sc * d;
        }
    }
}

static void lt_rmsnorm_d_vec(const double *x, const float *w, int32_t D, double eps, double *y) {
    double ss = 0.0;
    for (int32_t i = 0; i < D; i++) ss += x[i] * x[i];
    double r = 1.0 / sqrt(ss / (double)D + eps);
    for (int32_t i = 0; i < D; i++) y[i] = x[i] * r * (w ? (double)w[i] : 1.0);
}

static void lt_rope_d_vec(double *v, int32_t rot_dim, int32_t rope_type,
                          const float *cs, const float *sn) {
    const int32_t half = rot_dim / 2;
    if (rope_type == 0) {
        for (int32_t i = 0; i < half; i++) {
            double x0 = v[2 * i], x1 = v[2 * i + 1];
            double c = (double)cs[i], s = (double)sn[i];
            v[2 * i]     = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    } else {
        for (int32_t i = 0; i < half; i++) {
            double x0 = v[i], x1 = v[i + half];
            double c = (double)cs[i], s = (double)sn[i];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
}

static int lt_eval_f64_oracle(const TriPiLoraModelTrainer *mt, LtOracleF64 *orac,
                              const int32_t *tokens, const uint8_t *loss_mask_opt,
                              int32_t n_tokens, double *out_loss) {
    const int32_t T = n_tokens - 1;
    const int32_t H = mt->info.H, FF = mt->info.FF, V = mt->info.vocab;
    const double eps = (double)mt->norm_eps;

    for (int32_t t = 0; t < T; t++) {
        int32_t tok = tokens[t];
        if (tok < 0 || tok >= V) return -1;
        lt_dequant_row(mt->tok_embd.ptr + (size_t)tok * mt->tok_embd.row_bytes,
                       mt->tok_embd.ggml_type, H, orac->wrow_f32);
        for (int32_t i = 0; i < H; i++) orac->x[(size_t)t * (size_t)H + (size_t)i] = (double)orac->wrow_f32[i];
    }

    for (int32_t l = 0; l < mt->info.nl; l++) {
        const LtModelLayer *L = &mt->layers[l];
        for (int32_t t = 0; t < T; t++) {
            lt_rmsnorm_d_vec(orac->x + (size_t)t * (size_t)H, L->attn_norm, H, eps,
                             orac->h + (size_t)t * (size_t)H);
        }

        if (L->is_gdn) {
            const int32_t NK = mt->info.gdn_nk, NV = mt->info.gdn_nv;
            const int32_t DK = mt->info.gdn_dk, DV = mt->info.gdn_dv;
            const int32_t C = 2 * NK * DK + NV * DV, Z = NV * DV, dconv = mt->info.gdn_dconv;
            const double scale = 1.0 / sqrt((double)DK);

            lt_qlinear_d(&L->w_qkv,   orac->h, T, orac->wrow_f32, orac->gu);
            lt_qlinear_d(&L->w_z,     orac->h, T, orac->wrow_f32, orac->gz);
            lt_qlinear_d(&L->w_alpha, orac->h, T, orac->wrow_f32, orac->ga);
            lt_qlinear_d(&L->w_beta,  orac->h, T, orac->wrow_f32, orac->gb);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_Q],     orac->h, T, orac->gu);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_K],     orac->h, T, orac->gz);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_ALPHA], orac->h, T, orac->ga);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_BETA],  orac->h, T, orac->gb);

            for (int32_t t = 0; t < T; t++) {
                for (int32_t c = 0; c < C; c++) {
                    double acc = 0.0;
                    for (int32_t k = 0; k < dconv; k++) {
                        int32_t tau = t - (dconv - 1 - k);
                        if (tau >= 0) acc += orac->gu[(size_t)tau * (size_t)C + (size_t)c] * (double)L->conv_w[(size_t)k * (size_t)C + (size_t)c];
                    }
                    orac->gqkv[(size_t)t * (size_t)C + (size_t)c] = lt_silu_d(acc);
                }
                double *qt = orac->gqkv + (size_t)t * (size_t)C;
                double *kt = qt + (size_t)NK * (size_t)DK;
                for (int32_t hk = 0; hk < NK; hk++) {
                    double *qh = qt + (size_t)hk * (size_t)DK;
                    double *kh = kt + (size_t)hk * (size_t)DK;
                    double sq = 0.0, sk = 0.0;
                    for (int32_t i = 0; i < DK; i++) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                    double rq = 1.0 / sqrt(sq + eps), rk = 1.0 / sqrt(sk + eps);
                    for (int32_t i = 0; i < DK; i++) { qh[i] *= rq; kh[i] *= rk; }
                }
            }

            for (int32_t hv = 0; hv < NV; hv++) {
                int32_t hk = hv % NK;
                memset(orac->gS, 0, (size_t)DV * (size_t)DK * sizeof(double));
                double a_val = (double)L->ssm_a[hv], dt_b = (double)L->ssm_dt_bias[hv];
                for (int32_t t = 0; t < T; t++) {
                    const double *q = orac->gqkv + (size_t)t * (size_t)C + (size_t)hk * (size_t)DK;
                    const double *k = orac->gqkv + (size_t)t * (size_t)C + (size_t)(NK + hk) * (size_t)DK;
                    const double *v = orac->gqkv + (size_t)t * (size_t)C + (size_t)(2 * NK * DK) + (size_t)hv * (size_t)DV;
                    const double *z = orac->gz   + (size_t)t * (size_t)Z + (size_t)hv * (size_t)DV;
                    double       *y = orac->gy   + (size_t)t * (size_t)Z + (size_t)hv * (size_t)DV;
                    double g_t = exp(a_val * lt_softplus_d(orac->ga[(size_t)t * (size_t)NV + (size_t)hv] + dt_b));
                    double b_t = lt_sigmoid_d(orac->gb[(size_t)t * (size_t)NV + (size_t)hv]);
                    for (int32_t j = 0; j < DV; j++) {
                        double *sj = orac->gS + (size_t)j * (size_t)DK;
                        double pj = 0.0;
                        for (int32_t i = 0; i < DK; i++) pj += sj[i] * k[i];
                        double dj = b_t * (v[j] - g_t * pj);
                        double oj = 0.0;
                        for (int32_t i = 0; i < DK; i++) {
                            sj[i] = g_t * sj[i] + dj * k[i];
                            oj += sj[i] * q[i];
                        }
                        orac->go[j] = oj * scale;
                    }
                    lt_rmsnorm_d_vec(orac->go, L->ssm_norm, DV, eps, y);
                    for (int32_t j = 0; j < DV; j++) y[j] *= lt_silu_d(z[j]);
                }
            }
            lt_qlinear_d(&L->w_out, orac->gy, T, orac->wrow_f32, orac->o);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_O], orac->gy, T, orac->o);
        } else {
            const int32_t NH = mt->info.NH, NKV = mt->info.NKV, HD = mt->info.HD;
            const int32_t q_dim = NH * HD, kv_dim = NKV * HD, gqa = NH / NKV;
            const int32_t rot_dim = mt->info.rope_dim, rtype = mt->info.rope_type, half_rot = rot_dim / 2;
            const double scale = 1.0 / sqrt((double)HD);

            if (L->attn_q_gated) {
                lt_qlinear_d(&L->wq, orac->h, T, orac->wrow_f32, orac->qg);
                lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_Q], orac->h, T, orac->qg);
                for (int32_t t = 0; t < T; t++) {
                    for (int32_t h = 0; h < NH; h++) {
                        memcpy(orac->q  + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD,
                               orac->qg + (size_t)t * (size_t)(2 * q_dim) + (size_t)h * (size_t)(2 * HD),
                               (size_t)HD * sizeof(double));
                        memcpy(orac->gq + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD,
                               orac->qg + (size_t)t * (size_t)(2 * q_dim) + (size_t)h * (size_t)(2 * HD) + HD,
                               (size_t)HD * sizeof(double));
                    }
                }
            } else {
                lt_qlinear_d(&L->wq, orac->h, T, orac->wrow_f32, orac->q);
                lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_Q], orac->h, T, orac->q);
            }
            lt_qlinear_d(&L->wk, orac->h, T, orac->wrow_f32, orac->k);
            lt_qlinear_d(&L->wv, orac->h, T, orac->wrow_f32, orac->v);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_K], orac->h, T, orac->k);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_V], orac->h, T, orac->v);

            for (int32_t t = 0; t < T; t++) {
                const float *cs = mt->rope_cos + (size_t)t * (size_t)half_rot;
                const float *sn = mt->rope_sin + (size_t)t * (size_t)half_rot;
                for (int32_t h = 0; h < NH; h++) {
                    double *qh = orac->q + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;
                    if (L->q_norm) lt_rmsnorm_d_vec(qh, L->q_norm, HD, eps, qh);
                    lt_rope_d_vec(qh, rot_dim, rtype, cs, sn);
                }
                for (int32_t kv = 0; kv < NKV; kv++) {
                    double *kh = orac->k + (size_t)t * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                    if (L->k_norm) lt_rmsnorm_d_vec(kh, L->k_norm, HD, eps, kh);
                    lt_rope_d_vec(kh, rot_dim, rtype, cs, sn);
                }
            }

            double sc_buf[TRIPI_LORA_MODEL_MAX_SEQ_LEN];
            for (int32_t h = 0; h < NH; h++) {
                int32_t kv = h / gqa;
                for (int32_t t = 0; t < T; t++) {
                    const double *qt = orac->q + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;
                    double ms = -INFINITY;
                    for (int32_t s = 0; s <= t; s++) {
                        const double *ks = orac->k + (size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD;
                        double dot = 0.0;
                        for (int32_t d = 0; d < HD; d++) dot += qt[d] * ks[d];
                        sc_buf[s] = dot * scale;
                        if (sc_buf[s] > ms) ms = sc_buf[s];
                    }
                    double se = 0.0;
                    for (int32_t s = 0; s <= t; s++) { sc_buf[s] = exp(sc_buf[s] - ms); se += sc_buf[s]; }
                    double ie = 1.0 / se;
                    double *ot = orac->ao + (size_t)t * (size_t)q_dim + (size_t)h * (size_t)HD;
                    for (int32_t d = 0; d < HD; d++) {
                        double acc = 0.0;
                        for (int32_t s = 0; s <= t; s++) {
                            acc += (sc_buf[s] * ie) * orac->v[(size_t)s * (size_t)kv_dim + (size_t)kv * (size_t)HD + (size_t)d];
                        }
                        ot[d] = acc;
                    }
                }
            }
            if (L->attn_q_gated) {
                for (size_t i = 0; i < (size_t)T * (size_t)q_dim; i++) {
                    orac->ao[i] *= lt_sigmoid_d(orac->gq[i]);
                }
            }
            lt_qlinear_d(&L->wo, orac->ao, T, orac->wrow_f32, orac->o);
            lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_O], orac->ao, T, orac->o);
        }

        for (size_t i = 0; i < (size_t)T * (size_t)H; i++) orac->x[i] += orac->o[i];

        for (int32_t t = 0; t < T; t++) {
            lt_rmsnorm_d_vec(orac->x + (size_t)t * (size_t)H, L->ffn_norm, H, eps,
                             orac->h + (size_t)t * (size_t)H);
        }
        lt_qlinear_d(&L->w_gate, orac->h, T, orac->wrow_f32, orac->fg);
        lt_qlinear_d(&L->w_up,   orac->h, T, orac->wrow_f32, orac->fu);
        lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_FFN_GATE], orac->h, T, orac->fg);
        lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_FFN_UP],   orac->h, T, orac->fu);
        for (size_t i = 0; i < (size_t)T * (size_t)FF; i++) orac->fg[i] = lt_silu_d(orac->fg[i]) * orac->fu[i];
        lt_qlinear_d(&L->w_down, orac->fg, T, orac->wrow_f32, orac->o);
        lt_lora_d_add(mt, orac, L->lora_idx[TRIPI_LORA_FFN_DOWN], orac->fg, T, orac->o);
        for (size_t i = 0; i < (size_t)T * (size_t)H; i++) orac->x[i] += orac->o[i];
    }

    double nll_sum = 0.0;
    int32_t n_act = 0;
    for (int32_t t = 0; t < T; t++) {
        if (loss_mask_opt && !loss_mask_opt[t]) continue;
        int32_t tgt = tokens[t + 1];
        if (tgt < 0 || tgt >= V) return -1;
        lt_rmsnorm_d_vec(orac->x + (size_t)t * (size_t)H, mt->out_norm, H, eps, orac->h);
        lt_qlinear_d(&mt->lm_head, orac->h, 1, orac->wrow_f32, orac->logits);
        double mv = -INFINITY;
        for (int32_t v = 0; v < V; v++) if (orac->logits[v] > mv) mv = orac->logits[v];
        double se = 0.0;
        for (int32_t v = 0; v < V; v++) se += exp(orac->logits[v] - mv);
        nll_sum += -(orac->logits[tgt] - (mv + log(se)));
        n_act++;
    }
    if (n_act == 0) return -1;
    *out_loss = nll_sum / (double)n_act;
    return isfinite(*out_loss) ? 0 : -1;
}

static void accum_model_grad_err(double analytic, double numeric, double *max_abs, double *max_rel) {
    double abs_e = fabs(analytic - numeric);
    /* Deep FP32 backward carries ~1e-7 rounding floor on intermediate activations;
     * 5e-5 denominator floor (2x stricter than PyTorch float32 gradcheck atol=1e-4)
     * prevents 2e-8 ULP noise on near-zero entries from dominating relative error. */
    double denom = fmax(5e-5, fmax(fabs(analytic), fabs(numeric)));
    double rel_e = abs_e / denom;
    if (abs_e > *max_abs) *max_abs = abs_e;
    if (rel_e > *max_rel) *max_rel = rel_e;
}

int tripi_lora_model_gradcheck(TriPiLoraModelTrainer *mt,
                               const int32_t *tokens,
                               const uint8_t *loss_mask_opt,
                               int32_t n_tokens,
                               double eps,
                               double tol_rel,
                               int32_t max_elems_per_mat,
                               TriPiLoraModelGradCheckResult *out,
                               char *err, size_t err_cap) {
    if (out) memset(out, 0, sizeof(*out));
    if (!mt || !tokens || !out || n_tokens < 2 || n_tokens - 1 > mt->cfg.seq_len) {
        lt_set_err(err, err_cap, "tripi_lora_model_gradcheck: invalid arguments");
        return -1;
    }
    if (!isfinite(eps) || eps <= 0.0) eps = 1e-6;
    if (!isfinite(tol_rel) || tol_rel <= 0.0) tol_rel = 1e-3;

    /* Save existing gradients so gradcheck leaves trainer state completely unchanged */
    float **saved_da = (float **)calloc((size_t)mt->n_pairs, sizeof(float *));
    float **saved_db = (float **)calloc((size_t)mt->n_pairs, sizeof(float *));
    LtOracleF64 orac;
    memset(&orac, 0, sizeof(orac));
    int rc = -1;
    if (!saved_da || !saved_db) {
        lt_set_err(err, err_cap, "tripi_lora_model_gradcheck: OOM");
        goto cleanup;
    }
    for (int32_t i = 0; i < mt->n_pairs; i++) {
        size_t na = (size_t)mt->pairs[i].rank * (size_t)mt->pairs[i].in_dim;
        size_t nb = (size_t)mt->pairs[i].out_dim * (size_t)mt->pairs[i].rank;
        saved_da[i] = (float *)malloc(na * sizeof(float));
        saved_db[i] = (float *)malloc(nb * sizeof(float));
        if (!saved_da[i] || !saved_db[i]) {
            lt_set_err(err, err_cap, "tripi_lora_model_gradcheck: OOM saving grads");
            goto cleanup;
        }
        memcpy(saved_da[i], mt->pairs[i].da, na * sizeof(float));
        memcpy(saved_db[i], mt->pairs[i].db, nb * sizeof(float));
    }

    if (lt_oracle_init(mt, n_tokens - 1, &orac) != 0) {
        lt_set_err(err, err_cap, "tripi_lora_model_gradcheck: OOM initializing FP64 oracle");
        goto cleanup;
    }

    tripi_lora_model_zero_grad(mt);
    double base_nll = 0.0;
    uint64_t base_tok = 0;
    if (tripi_lora_model_forward_backward_sample(mt, tokens, loss_mask_opt, n_tokens, 1.0f,
                                                 &base_nll, &base_tok, err, err_cap) != 0) {
        goto restore;
    }

    for (int32_t i = 0; i < mt->n_pairs; i++) {
        LtLoraPair *lp = &mt->pairs[i];
        size_t na = (size_t)lp->rank * (size_t)lp->in_dim;
        size_t nb = (size_t)lp->out_dim * (size_t)lp->rank;
        size_t step_a = (max_elems_per_mat > 0 && (size_t)max_elems_per_mat < na)
                        ? (na / (size_t)max_elems_per_mat) : 1u;
        size_t step_b = (max_elems_per_mat > 0 && (size_t)max_elems_per_mat < nb)
                        ? (nb / (size_t)max_elems_per_mat) : 1u;
        if (step_a == 0) step_a = 1u;
        if (step_b == 0) step_b = 1u;

        for (size_t k = 0; k < na; k += step_a) {
            double orig = orac.a_d[i][k], lp_val = 0.0, lm_val = 0.0;
            orac.a_d[i][k] = orig + eps;
            if (lt_eval_f64_oracle(mt, &orac, tokens, loss_mask_opt, n_tokens, &lp_val) != 0) {
                orac.a_d[i][k] = orig;
                goto restore;
            }
            orac.a_d[i][k] = orig - eps;
            if (lt_eval_f64_oracle(mt, &orac, tokens, loss_mask_opt, n_tokens, &lm_val) != 0) {
                orac.a_d[i][k] = orig;
                goto restore;
            }
            orac.a_d[i][k] = orig;
            double num_g = (lp_val - lm_val) / (2.0 * eps);
            double abs_e = 0.0, rel_e = 0.0;
            accum_model_grad_err((double)lp->da[k], num_g, &abs_e, &rel_e);
            if (abs_e > out->max_abs_err)   out->max_abs_err   = abs_e;
            if (rel_e > out->max_rel_err_a) out->max_rel_err_a = rel_e;
            if (rel_e > out->max_rel_err)   out->max_rel_err   = rel_e;
            out->elems_checked++;
        }

        for (size_t k = 0; k < nb; k += step_b) {
            double orig = orac.b_d[i][k], lp_val = 0.0, lm_val = 0.0;
            orac.b_d[i][k] = orig + eps;
            if (lt_eval_f64_oracle(mt, &orac, tokens, loss_mask_opt, n_tokens, &lp_val) != 0) {
                orac.b_d[i][k] = orig;
                goto restore;
            }
            orac.b_d[i][k] = orig - eps;
            if (lt_eval_f64_oracle(mt, &orac, tokens, loss_mask_opt, n_tokens, &lm_val) != 0) {
                orac.b_d[i][k] = orig;
                goto restore;
            }
            orac.b_d[i][k] = orig;
            double num_g = (lp_val - lm_val) / (2.0 * eps);
            double abs_e = 0.0, rel_e = 0.0;
            accum_model_grad_err((double)lp->db[k], num_g, &abs_e, &rel_e);
            if (abs_e > out->max_abs_err)   out->max_abs_err   = abs_e;
            if (rel_e > out->max_rel_err_b) out->max_rel_err_b = rel_e;
            if (rel_e > out->max_rel_err)   out->max_rel_err   = rel_e;
            out->elems_checked++;
        }
        out->pairs_checked++;
    }

    out->passed = (out->max_rel_err < tol_rel);
    rc = 0;

restore:
    for (int32_t i = 0; i < mt->n_pairs; i++) {
        size_t na = (size_t)mt->pairs[i].rank * (size_t)mt->pairs[i].in_dim;
        size_t nb = (size_t)mt->pairs[i].out_dim * (size_t)mt->pairs[i].rank;
        memcpy(mt->pairs[i].da, saved_da[i], na * sizeof(float));
        memcpy(mt->pairs[i].db, saved_db[i], nb * sizeof(float));
    }
cleanup:
    lt_oracle_free(&orac);
    if (saved_da) {
        for (int32_t i = 0; i < mt->n_pairs; i++) free(saved_da[i]);
        free(saved_da);
    }
    if (saved_db) {
        for (int32_t i = 0; i < mt->n_pairs; i++) free(saved_db[i]);
        free(saved_db);
    }
    return rc;
}

/* ============================================================================
 * Part 2F: Multi-Layer PEFT SafeTensors & adapter_config.json Atomic Export
 *          (with exact qwen35 GGUF-tiled -> PEFT-grouped V-head permutation)
 * ============================================================================ */

/* Inverse of v4_lora_reorder_rows_f32 (GGUF tiled [v_sub*nk + k_h] -> PEFT grouped [k_h*n_vpk + v_sub]) */
static void lt_gdn_rows_gguf_to_peft(const float *src, float *dst,
                                     int32_t rows, int32_t cols, int32_t row_off,
                                     int32_t nk, int32_t n_vpk, int32_t hd) {
    if (row_off > 0) {
        memcpy(dst, src, (size_t)row_off * (size_t)cols * sizeof(float));
    }
    int32_t nv = nk * n_vpk;
    for (int32_t v_sub = 0; v_sub < n_vpk; v_sub++) {
        for (int32_t k_h = 0; k_h < nk; k_h++) {
            int32_t gguf_h = v_sub * nk + k_h;
            int32_t peft_h = k_h * n_vpk + v_sub;
            memcpy(dst + (size_t)(row_off + peft_h * hd) * (size_t)cols,
                   src + (size_t)(row_off + gguf_h * hd) * (size_t)cols,
                   (size_t)hd * (size_t)cols * sizeof(float));
        }
    }
    int32_t tail = row_off + nv * hd;
    if (tail < rows) {
        memcpy(dst + (size_t)tail * (size_t)cols,
               src + (size_t)tail * (size_t)cols,
               (size_t)(rows - tail) * (size_t)cols * sizeof(float));
    }
}

/* Inverse of v4_lora_reorder_cols_f32 (GGUF tiled -> PEFT grouped) */
static void lt_gdn_cols_gguf_to_peft(const float *src, float *dst,
                                     int32_t rows, int32_t cols,
                                     int32_t nk, int32_t n_vpk, int32_t hd) {
    for (int32_t r = 0; r < rows; r++) {
        const float *sr = src + (size_t)r * (size_t)cols;
        float       *dr = dst + (size_t)r * (size_t)cols;
        for (int32_t v_sub = 0; v_sub < n_vpk; v_sub++) {
            for (int32_t k_h = 0; k_h < nk; k_h++) {
                int32_t gguf_h = v_sub * nk + k_h;
                int32_t peft_h = k_h * n_vpk + v_sub;
                memcpy(dr + (size_t)peft_h * (size_t)hd,
                       sr + (size_t)gguf_h * (size_t)hd,
                       (size_t)hd * sizeof(float));
            }
        }
    }
}

int tripi_lora_model_export_safetensors(const TriPiLoraModelTrainer *mt,
                                        uint8_t **out_buf, size_t *out_len,
                                        char *err, size_t err_cap) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    if (!mt || !mt->pairs || mt->n_pairs <= 0 || !out_buf || !out_len) {
        lt_set_err(err, err_cap, "tripi_lora_model_export: invalid arguments");
        return -1;
    }

    /* Validate finiteness and compute total payload size */
    uint64_t payload_bytes = 0;
    for (int32_t i = 0; i < mt->n_pairs; i++) {
        const LtLoraPair *lp = &mt->pairs[i];
        size_t na = (size_t)lp->rank * (size_t)lp->in_dim;
        size_t nb = (size_t)lp->out_dim * (size_t)lp->rank;
        for (size_t k = 0; k < na; k++) {
            if (!isfinite(lp->a[k])) {
                lt_set_err(err, err_cap, "tripi_lora_model_export: non-finite lora_A at pair %d", i);
                return -1;
            }
        }
        for (size_t k = 0; k < nb; k++) {
            if (!isfinite(lp->b[k])) {
                lt_set_err(err, err_cap, "tripi_lora_model_export: non-finite lora_B at pair %d", i);
                return -1;
            }
        }
        uint64_t pb = 0;
        if (u64_mul_ovf((uint64_t)(na + nb), sizeof(float), &pb) ||
            u64_add_ovf(payload_bytes, pb, &payload_bytes)) {
            lt_set_err(err, err_cap, "tripi_lora_model_export: payload size overflow");
            return -1;
        }
    }

    /* Serialize SafeTensors JSON header */
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, (size_t)mt->n_pairs * 256u + 512u);
    tripi_jb_printf(&jb,
                    "{\"__metadata__\":{"
                    "\"format\":\"pt\","
                    "\"trainer\":\"tripi_lora_train\","
                    "\"arch\":\"%s\","
                    "\"alpha\":\"%.6f\","
                    "\"rank\":\"%d\","
                    "\"use_rslora\":\"%d\","
                    "\"num_pairs\":\"%d\""
                    "}",
                    mt->info.arch, (double)mt->cfg.alpha, mt->cfg.rank,
                    mt->cfg.use_rslora ? 1 : 0, mt->n_pairs);

    uint64_t off = 0;
    for (int32_t i = 0; i < mt->n_pairs; i++) {
        const LtLoraPair *lp = &mt->pairs[i];
        uint64_t ab = (uint64_t)lp->rank * (uint64_t)lp->in_dim * sizeof(float);
        uint64_t bb = (uint64_t)lp->out_dim * (uint64_t)lp->rank * sizeof(float);
        char name_a[160], name_b[160];
        snprintf(name_a, sizeof(name_a), "base_model.model.model.layers.%d.%s.lora_A.weight",
                 lp->layer_idx, lp->peft_module);
        snprintf(name_b, sizeof(name_b), "base_model.model.model.layers.%d.%s.lora_B.weight",
                 lp->layer_idx, lp->peft_module);
        tripi_jb_printf(&jb,
                        ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]}"
                        ",\"%s\":{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]}",
                        name_a, lp->rank, lp->in_dim,
                        (unsigned long long)off, (unsigned long long)(off + ab),
                        name_b, lp->out_dim, lp->rank,
                        (unsigned long long)(off + ab), (unsigned long long)(off + ab + bb));
        off += ab + bb;
    }
    tripi_jb_putc(&jb, '}');
    while ((jb.len & 7u) != 0u) tripi_jb_putc(&jb, ' ');

    uint64_t total_u64 = 0;
    if (u64_add_ovf(8ULL + (uint64_t)jb.len, payload_bytes, &total_u64) ||
        total_u64 > (uint64_t)SIZE_MAX) {
        tripi_jb_free(&jb);
        lt_set_err(err, err_cap, "tripi_lora_model_export: total file size overflow");
        return -1;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)total_u64);
    if (!buf) {
        tripi_jb_free(&jb);
        lt_set_err(err, err_cap, "tripi_lora_model_export: OOM allocating %llu bytes",
                   (unsigned long long)total_u64);
        return -1;
    }

    write_u64_le(buf, (uint64_t)jb.len);
    memcpy(buf + 8u, jb.buf, jb.len);
    uint8_t *dst = buf + 8u + jb.len;
    tripi_jb_free(&jb);

    const int32_t nk = mt->info.gdn_nk, nv = mt->info.gdn_nv;
    const int32_t dk = mt->info.gdn_dk, dv = mt->info.gdn_dv;
    const bool do_v_reorder = (mt->info.family == TRIPI_LORA_MODEL_HYBRID_GDN &&
                               nk > 0 && nv > nk && (nv % nk) == 0);
    const int32_t n_vpk = do_v_reorder ? (nv / nk) : 1;

    for (int32_t i = 0; i < mt->n_pairs; i++) {
        const LtLoraPair *lp = &mt->pairs[i];
        size_t na = (size_t)lp->rank * (size_t)lp->in_dim;
        size_t nb = (size_t)lp->out_dim * (size_t)lp->rank;
        const float *src_a = lp->a;
        const float *src_b = lp->b;
        float *tmp_a = NULL, *tmp_b = NULL;

        if (do_v_reorder && lp->is_gdn_layer) {
            if (lp->slot == TRIPI_LORA_Q && lp->out_dim == 2 * nk * dk + nv * dv) {
                tmp_b = (float *)malloc(nb * sizeof(float));
                if (!tmp_b) { free(buf); lt_set_err(err, err_cap, "tripi_lora_model_export: OOM"); return -1; }
                lt_gdn_rows_gguf_to_peft(lp->b, tmp_b, lp->out_dim, lp->rank, 2 * nk * dk, nk, n_vpk, dv);
                src_b = tmp_b;
            } else if (lp->slot == TRIPI_LORA_K && lp->out_dim == nv * dv) {
                tmp_b = (float *)malloc(nb * sizeof(float));
                if (!tmp_b) { free(buf); lt_set_err(err, err_cap, "tripi_lora_model_export: OOM"); return -1; }
                lt_gdn_rows_gguf_to_peft(lp->b, tmp_b, lp->out_dim, lp->rank, 0, nk, n_vpk, dv);
                src_b = tmp_b;
            } else if ((lp->slot == TRIPI_LORA_ALPHA || lp->slot == TRIPI_LORA_BETA) && lp->out_dim == nv) {
                tmp_b = (float *)malloc(nb * sizeof(float));
                if (!tmp_b) { free(buf); lt_set_err(err, err_cap, "tripi_lora_model_export: OOM"); return -1; }
                lt_gdn_rows_gguf_to_peft(lp->b, tmp_b, lp->out_dim, lp->rank, 0, nk, n_vpk, 1);
                src_b = tmp_b;
            } else if (lp->slot == TRIPI_LORA_O && lp->in_dim == nv * dv) {
                tmp_a = (float *)malloc(na * sizeof(float));
                if (!tmp_a) { free(buf); lt_set_err(err, err_cap, "tripi_lora_model_export: OOM"); return -1; }
                lt_gdn_cols_gguf_to_peft(lp->a, tmp_a, lp->rank, lp->in_dim, nk, n_vpk, dv);
                src_a = tmp_a;
            }
        }

        for (size_t k = 0; k < na; k++) { write_f32_le(dst, src_a[k]); dst += 4u; }
        for (size_t k = 0; k < nb; k++) { write_f32_le(dst, src_b[k]); dst += 4u; }
        free(tmp_a);
        free(tmp_b);
    }

    *out_buf = buf;
    *out_len = (size_t)total_u64;
    return 0;
}

int tripi_lora_model_save_atomic(const TriPiLoraModelTrainer *mt,
                                 const char *out_path,
                                 bool write_adapter_config,
                                 char *err, size_t err_cap) {
    uint8_t *buf = NULL;
    size_t len = 0;
    if (tripi_lora_model_export_safetensors(mt, &buf, &len, err, err_cap) != 0) return -1;

    int rc = write_all_atomic(out_path, buf, len, err, err_cap);
    free(buf);
    if (rc != 0) return -1;

    if (write_adapter_config) {
        char cfg_path[PATH_MAX];
        if (sibling_config_path(out_path, cfg_path, err, err_cap) != 0) return -1;

        /* Collect unique target module names across all trained pairs */
        const char *uniq[32];
        int n_uniq = 0;
        for (int32_t i = 0; i < mt->n_pairs; i++) {
            const char *m = mt->pairs[i].peft_module;
            bool dup = false;
            for (int u = 0; u < n_uniq; u++) {
                if (strcmp(uniq[u], m) == 0) { dup = true; break; }
            }
            if (!dup && n_uniq < 32) uniq[n_uniq++] = m;
        }

        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        tripi_jb_printf(&jb,
                        "{\n"
                        "  \"peft_type\": \"LORA\",\n"
                        "  \"base_model_arch\": \"%s\",\n"
                        "  \"r\": %d,\n"
                        "  \"lora_alpha\": %.6f,\n"
                        "  \"use_rslora\": %s,\n"
                        "  \"target_modules\": [",
                        mt->info.arch, mt->cfg.rank, (double)mt->cfg.alpha,
                        mt->cfg.use_rslora ? "true" : "false");
        for (int u = 0; u < n_uniq; u++) {
            if (u > 0) tripi_jb_puts(&jb, ", ");
            tripi_jb_cstr(&jb, uniq[u]);
        }
        tripi_jb_puts(&jb, "]\n}\n");

        int crc = write_all_atomic(cfg_path, (const uint8_t *)jb.buf, jb.len, err, err_cap);
        tripi_jb_free(&jb);
        if (crc != 0) return -1;
    }
    return 0;
}
