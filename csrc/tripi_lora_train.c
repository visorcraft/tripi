/*
 * tripi_lora_train.c - Offline Frozen-Backbone LoRA Trainer & SafeTensors Exporter (X6).
 *
 * Pure GNU C11, library-safe error returns (never terminates process), fail-closed budgeting.
 */
#define _GNU_SOURCE

#include "tripi_lora_train.h"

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

#define TRIPI_LORA_TRAIN_DEFAULT_MAX_RAM (512ULL * 1024ULL * 1024ULL)
#define TRIPI_LORA_TRAIN_MAX_RANK        1024
#define TRIPI_LORA_TRAIN_MAX_LAYER       255
#define TRIPI_LORA_TRAIN_PI              3.14159265358979323846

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

/* ============================================================================
 * Public Configuration & Slot Taxonomy
 * ============================================================================ */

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
        { "k",                           TRIPI_LORA_K },
        { "k_proj",                      TRIPI_LORA_K },
        { "self_attn.k_proj",            TRIPI_LORA_K },
        { "v",                           TRIPI_LORA_V },
        { "v_proj",                      TRIPI_LORA_V },
        { "self_attn.v_proj",            TRIPI_LORA_V },
        { "o",                           TRIPI_LORA_O },
        { "o_proj",                      TRIPI_LORA_O },
        { "self_attn.o_proj",            TRIPI_LORA_O },
        { "qkv",                         TRIPI_LORA_QKV },
        { "self_attn.qkv_proj",          TRIPI_LORA_QKV },
        { "attn_gate",                   TRIPI_LORA_ATTN_GATE },
        { "self_attn.g_proj",            TRIPI_LORA_ATTN_GATE },
        { "alpha",                       TRIPI_LORA_ALPHA },
        { "linear_attn.in_proj_a",       TRIPI_LORA_ALPHA },
        { "beta",                        TRIPI_LORA_BETA },
        { "linear_attn.in_proj_b",       TRIPI_LORA_BETA },
        { "ffn_gate",                    TRIPI_LORA_FFN_GATE },
        { "mlp.gate_proj",               TRIPI_LORA_FFN_GATE },
        { "ffn_up",                      TRIPI_LORA_FFN_UP },
        { "mlp.up_proj",                 TRIPI_LORA_FFN_UP },
        { "ffn_gate_up",                 TRIPI_LORA_FFN_GATE_UP },
        { "mlp.gate_up_proj",            TRIPI_LORA_FFN_GATE_UP },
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

/* ============================================================================
 * Resource Budgeter
 * ============================================================================ */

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

    /* Activations cached by trainer: act_x [B, K] + act_mid [B, r] + act_dmid [B, r]
     * plus caller forward/backward y/dy [2 * B * N] accounting for full step footprint. */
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
    /* params + grads + AdamW m + AdamW v = 4 * param_bytes */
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

/* ============================================================================
 * Lifecycle
 * ============================================================================ */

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

    /* Deterministic Kaiming-uniform init for A: U(-bound, +bound), bound = 1 / sqrt(in_dim).
     * B starts at exact 0 (standard LoRA: initial delta is identically zero). */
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

/* ============================================================================
 * LR Schedule
 * ============================================================================ */

float tripi_lora_train_lr_at_step(const TriPiLoraTrainConfig *cfg, uint32_t step) {
    if (!cfg || !isfinite(cfg->lr) || cfg->lr <= 0.0f) return 0.0f;
    double peak = (double)cfg->lr;
    double floor_lr = (double)cfg->min_lr;
    if (floor_lr < 0.0) floor_lr = 0.0;
    if (floor_lr > peak) floor_lr = peak;

    if (cfg->warmup_steps > 0 && step < cfg->warmup_steps) {
        double frac = (double)(step + 1u) / (double)cfg->warmup_steps;
        return (float)(peak * frac);
    }

    if (cfg->lr_schedule == TRIPI_LORA_LR_CONSTANT) {
        return (float)peak;
    }

    uint32_t total = (cfg->total_steps > cfg->warmup_steps) ? cfg->total_steps : (cfg->warmup_steps + 1u);
    uint32_t decay_steps = total - cfg->warmup_steps;
    uint32_t elapsed = (step >= cfg->warmup_steps) ? (step - cfg->warmup_steps) : 0u;
    if (elapsed >= decay_steps) return (float)floor_lr;

    double progress = (double)elapsed / (double)decay_steps;
    if (cfg->lr_schedule == TRIPI_LORA_LR_LINEAR) {
        return (float)(peak - (peak - floor_lr) * progress);
    }
    /* Cosine annealing */
    double c = 0.5 * (1.0 + cos(TRIPI_LORA_TRAIN_PI * progress));
    return (float)(floor_lr + (peak - floor_lr) * c);
}

/* ============================================================================
 * Forward, Loss, Exact Analytic Backward, AdamW Step
 * ============================================================================ */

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

    /* 1. dB[o, j] += scale * sum_b dy[b, o] * mid[b, j] */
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

    /* 2. dmid[b, j] = scale * sum_o dy[b, o] * B[o, j] */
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

    /* 3. dA[j, k] += sum_b dmid[b, j] * x[b, k] */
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

    /* 4. Optional dx[b, k] = (dy[b] @ W_frozen)[k] + (dmid[b] @ A)[k] */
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

/* ============================================================================
 * Finite-Difference Numerical Gradient Self-Check (f64 Reference Oracle)
 * ============================================================================ */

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

static void accum_grad_err(double analytic, double numeric, double *max_abs, double *max_rel) {
    double abs_e = fabs(analytic - numeric);
    double denom = fmax(1e-6, fmax(fabs(analytic), fabs(numeric)));
    double rel_e = abs_e / denom;
    if (abs_e > *max_abs) *max_abs = abs_e;
    if (rel_e > *max_rel) *max_rel = rel_e;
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

/* ============================================================================
 * Validated PEFT SafeTensors Export & Atomic Disk Save
 * ============================================================================ */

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
        const char *slash = strrchr(out_path, '/');
        if (slash && slash > out_path) {
            size_t dlen = (size_t)(slash - out_path);
            if (dlen + 21u >= sizeof(cfg_path)) {
                lt_set_err(err, err_cap, "tripi_lora_train: adapter_config.json path too long");
                return -1;
            }
            memcpy(cfg_path, out_path, dlen);
            snprintf(cfg_path + dlen, sizeof(cfg_path) - dlen, "/adapter_config.json");
        } else if (slash == out_path) {
            snprintf(cfg_path, sizeof(cfg_path), "/adapter_config.json");
        } else {
            snprintf(cfg_path, sizeof(cfg_path), "adapter_config.json");
        }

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
