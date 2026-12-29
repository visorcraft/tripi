/*
 * tripi_lora.c - Universal Modular Runtime LoRA Loader, Stacker & Kernel (Pure GNU C11).
 *
 * Supports:
 *   - HuggingFace PEFT SafeTensors (.safetensors / dir + adapter_config.json / alpha_pattern / rslora)
 *   - llama.cpp GGUF LoRA adapters (.gguf: adapter.lora.alpha, blk.<l>.<name>.weight.lora_a/b)
 *   - Multi-adapter stacking via rank concatenation (A = vstack, B = hstack)
 *   - Cross-architecture module aliasing across all TriPi GGUF model families
 */
#define _GNU_SOURCE
#include "tripi_lora.h"
#include "tripi_gguf.h"
#include "tripi_safetensors.h"
#include "tripi_json.h"

#include <ctype.h>
#include <dirent.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

struct TriPiLoraAdapter {
    TriPiLoraSpec   spec;
    TriPiLoraLayer *layers;
    int             num_pairs;
};

typedef struct {
    char   key[96];
    double alpha;
} LoraAlphaPatternEntry;

typedef struct {
    double                alpha;
    int                   use_rslora;
    LoraAlphaPatternEntry *patterns;
    int                   n_patterns;
} LoraConfigMeta;

static void lora_cfg_free(LoraConfigMeta *c) {
    if (!c) return;
    free(c->patterns);
    memset(c, 0, sizeof(*c));
}

static void lora_set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static int file_exists_regular(const char *path) {
    struct stat st;
    return (path && path[0] && stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

static int path_exists_any(const char *path) {
    struct stat st;
    return (path && path[0] && stat(path, &st) == 0);
}

static int ends_with(const char *s, const char *sfx) {
    size_t sl = strlen(s), xl = strlen(sfx);
    return (sl >= xl && memcmp(s + sl - xl, sfx, xl) == 0);
}

static int is_gguf_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint8_t magic[4] = {0};
    size_t n = fread(magic, 1, 4, f);
    fclose(f);
    return (n == 4 && magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F');
}

static float *alloc_aligned64_f32(size_t n_elems) {
    void *p = NULL;
    size_t bytes = n_elems * sizeof(float);
    if (bytes == 0) bytes = 64;
    bytes = ((bytes + 63u) / 64u) * 64u;
    if (posix_memalign(&p, 64, bytes) != 0) return NULL;
    return (float *)p;
}

static int is_ffn_or_shexp_slot(int s) {
    return (s == TRIPI_LORA_FFN_GATE || s == TRIPI_LORA_FFN_UP ||
            s == TRIPI_LORA_FFN_GATE_UP || s == TRIPI_LORA_FFN_DOWN ||
            s == TRIPI_LORA_SHEXP_GATE || s == TRIPI_LORA_SHEXP_UP ||
            s == TRIPI_LORA_SHEXP_DOWN);
}

/* ============================================================================
 * CLI "<path>[:<scale>]" Parser
 * ============================================================================ */

int tripi_lora_parse_cli_arg(const char *arg, char *out_path, size_t out_cap,
                             float *out_scale, bool *has_scale) {
    if (!arg || !arg[0] || !out_path || out_cap == 0) return -1;
    if (out_scale) *out_scale = 1.0f;
    if (has_scale) *has_scale = false;

    /* If the full string already exists on disk, treat it as a literal path */
    if (path_exists_any(arg)) {
        if (strlen(arg) >= out_cap) return -1;
        snprintf(out_path, out_cap, "%s", arg);
        return 0;
    }

    const char *colon = strrchr(arg, ':');
    if (colon && colon > arg && colon[1] != '\0') {
        char *endp = NULL;
        float sc = strtof(colon + 1, &endp);
        if (endp && *endp == '\0' && isfinite(sc)) {
            size_t plen = (size_t)(colon - arg);
            if (plen == 0 || plen >= out_cap) return -1;
            memcpy(out_path, arg, plen);
            out_path[plen] = '\0';
            if (out_scale) *out_scale = sc;
            if (has_scale) *has_scale = true;
            return 0;
        }
    }

    if (strlen(arg) >= out_cap) return -1;
    snprintf(out_path, out_cap, "%s", arg);
    return 0;
}

/* ============================================================================
 * Universal PEFT & GGUF Key Mapping
 * ============================================================================ */

static int match_peft_module(const char *mod, size_t len) {
    /* Q / GDN QKV / ShortConv in_proj */
    if ((len == 16 && memcmp(mod, "self_attn.q_proj", 16) == 0) ||
        (len == 11 && memcmp(mod, "attn.q_proj", 11) == 0) ||
        (len == 12 && memcmp(mod, "attention.wq", 12) == 0) ||
        (len == 23 && memcmp(mod, "linear_attn.in_proj_qkv", 23) == 0) ||
        (len == 12 && memcmp(mod, "conv.in_proj", 12) == 0) ||
        (len == 17 && memcmp(mod, "shortconv.in_proj", 17) == 0)) {
        return TRIPI_LORA_Q;
    }
    /* K / GDN Z */
    if ((len == 16 && memcmp(mod, "self_attn.k_proj", 16) == 0) ||
        (len == 11 && memcmp(mod, "attn.k_proj", 11) == 0) ||
        (len == 12 && memcmp(mod, "attention.wk", 12) == 0) ||
        (len == 21 && memcmp(mod, "linear_attn.in_proj_z", 21) == 0)) {
        return TRIPI_LORA_K;
    }
    /* V */
    if ((len == 16 && memcmp(mod, "self_attn.v_proj", 16) == 0) ||
        (len == 11 && memcmp(mod, "attn.v_proj", 11) == 0) ||
        (len == 12 && memcmp(mod, "attention.wv", 12) == 0)) {
        return TRIPI_LORA_V;
    }
    /* O / GDN out_proj / ShortConv out_proj */
    if ((len == 16 && memcmp(mod, "self_attn.o_proj", 16) == 0) ||
        (len == 11 && memcmp(mod, "attn.o_proj", 11) == 0) ||
        (len == 12 && memcmp(mod, "attention.wo", 12) == 0) ||
        (len == 20 && memcmp(mod, "linear_attn.out_proj", 20) == 0) ||
        (len == 13 && memcmp(mod, "conv.out_proj", 13) == 0) ||
        (len == 18 && memcmp(mod, "shortconv.out_proj", 18) == 0)) {
        return TRIPI_LORA_O;
    }
    /* Fused QKV */
    if ((len == 18 && memcmp(mod, "self_attn.qkv_proj", 18) == 0) ||
        (len == 13 && memcmp(mod, "attn.qkv_proj", 13) == 0) ||
        (len == 14 && memcmp(mod, "self_attn.Wqkv", 14) == 0) ||
        (len == 14 && memcmp(mod, "attention.wqkv", 14) == 0)) {
        return TRIPI_LORA_QKV;
    }
    /* Separate Attention Gate */
    if ((len == 16 && memcmp(mod, "self_attn.g_proj", 16) == 0) ||
        (len == 11 && memcmp(mod, "attn.g_proj", 11) == 0) ||
        (len == 19 && memcmp(mod, "self_attn.gate_proj", 19) == 0)) {
        return TRIPI_LORA_ATTN_GATE;
    }
    /* GDN Alpha / Beta */
    if (len == 21 && memcmp(mod, "linear_attn.in_proj_a", 21) == 0) return TRIPI_LORA_ALPHA;
    if (len == 21 && memcmp(mod, "linear_attn.in_proj_b", 21) == 0) return TRIPI_LORA_BETA;
    /* Dense FFN Gate / Up / GateUp / Down */
    if ((len == 13 && memcmp(mod, "mlp.gate_proj", 13) == 0) ||
        (len == 15 && memcmp(mod, "feed_forward.w1", 15) == 0) ||
        (len == 13 && memcmp(mod, "ffn.gate_proj", 13) == 0)) {
        return TRIPI_LORA_FFN_GATE;
    }
    if ((len == 11 && memcmp(mod, "mlp.up_proj", 11) == 0) ||
        (len == 15 && memcmp(mod, "feed_forward.w3", 15) == 0) ||
        (len == 11 && memcmp(mod, "ffn.up_proj", 11) == 0)) {
        return TRIPI_LORA_FFN_UP;
    }
    if ((len == 16 && memcmp(mod, "mlp.gate_up_proj", 16) == 0) ||
        (len == 16 && memcmp(mod, "ffn.gate_up_proj", 16) == 0) ||
        (len == 16 && memcmp(mod, "feed_forward.w13", 16) == 0)) {
        return TRIPI_LORA_FFN_GATE_UP;
    }
    if ((len == 13 && memcmp(mod, "mlp.down_proj", 13) == 0) ||
        (len == 15 && memcmp(mod, "feed_forward.w2", 15) == 0) ||
        (len == 13 && memcmp(mod, "ffn.down_proj", 13) == 0)) {
        return TRIPI_LORA_FFN_DOWN;
    }
    /* MoE Shared Expert Gate / Up / Down */
    if ((len == 27 && memcmp(mod, "mlp.shared_expert.gate_proj", 27) == 0) ||
        (len == 28 && memcmp(mod, "mlp.shared_experts.gate_proj", 28) == 0)) {
        return TRIPI_LORA_SHEXP_GATE;
    }
    if ((len == 25 && memcmp(mod, "mlp.shared_expert.up_proj", 25) == 0) ||
        (len == 26 && memcmp(mod, "mlp.shared_experts.up_proj", 26) == 0)) {
        return TRIPI_LORA_SHEXP_UP;
    }
    if ((len == 27 && memcmp(mod, "mlp.shared_expert.down_proj", 27) == 0) ||
        (len == 28 && memcmp(mod, "mlp.shared_experts.down_proj", 28) == 0)) {
        return TRIPI_LORA_SHEXP_DOWN;
    }
    return -1;
}

static int match_gguf_module(const char *mod, size_t len) {
    if ((len == 6  && memcmp(mod, "attn_q", 6) == 0) ||
        (len == 6  && memcmp(mod, "ssm_in", 6) == 0) ||
        (len == 17 && memcmp(mod, "shortconv.in_proj", 17) == 0)) {
        return TRIPI_LORA_Q;
    }
    if (len == 6  && memcmp(mod, "attn_k", 6) == 0)      return TRIPI_LORA_K;
    if (len == 6  && memcmp(mod, "attn_v", 6) == 0)      return TRIPI_LORA_V;
    if ((len == 11 && memcmp(mod, "attn_output", 11) == 0) ||
        (len == 7  && memcmp(mod, "ssm_out", 7) == 0) ||
        (len == 18 && memcmp(mod, "shortconv.out_proj", 18) == 0)) {
        return TRIPI_LORA_O;
    }
    if (len == 8  && memcmp(mod, "attn_qkv", 8) == 0)    return TRIPI_LORA_QKV;
    if (len == 9  && memcmp(mod, "attn_gate", 9) == 0)   return TRIPI_LORA_ATTN_GATE;
    if (len == 9  && memcmp(mod, "ssm_alpha", 9) == 0)   return TRIPI_LORA_ALPHA;
    if (len == 8  && memcmp(mod, "ssm_beta", 8) == 0)    return TRIPI_LORA_BETA;
    if (len == 8  && memcmp(mod, "ffn_gate", 8) == 0)    return TRIPI_LORA_FFN_GATE;
    if (len == 6  && memcmp(mod, "ffn_up", 6) == 0)      return TRIPI_LORA_FFN_UP;
    if (len == 11 && memcmp(mod, "ffn_gate_up", 11) == 0) return TRIPI_LORA_FFN_GATE_UP;
    if (len == 8  && memcmp(mod, "ffn_down", 8) == 0)    return TRIPI_LORA_FFN_DOWN;
    if (len == 14 && memcmp(mod, "ffn_gate_shexp", 14) == 0) return TRIPI_LORA_SHEXP_GATE;
    if (len == 12 && memcmp(mod, "ffn_up_shexp", 12) == 0)   return TRIPI_LORA_SHEXP_UP;
    if (len == 14 && memcmp(mod, "ffn_down_shexp", 14) == 0) return TRIPI_LORA_SHEXP_DOWN;
    return -1;
}

static const char *strip_layer_prefix(const char *name) {
    static const char *const k_prefixes[] = {
        "base_model.model.model.layers.",
        "base_model.model.transformer.h.",
        "base_model.model.layers.",
        "model.layers.",
        "transformer.h.",
        "backbone.layers.",
        "body.layers.",
        "layers.",
        "blk.",
    };
    for (size_t i = 0; i < sizeof(k_prefixes) / sizeof(k_prefixes[0]); i++) {
        size_t plen = strlen(k_prefixes[i]);
        if (strncmp(name, k_prefixes[i], plen) == 0) {
            return name + plen;
        }
    }
    return NULL;
}

static double resolve_alpha_for_key(const LoraConfigMeta *cfg, const char *full_name, int32_t rank) {
    if (cfg && cfg->n_patterns > 0 && full_name) {
        /* Prefer longest matching key substring from PEFT alpha_pattern */
        size_t best_len = 0;
        double best_alpha = 0.0;
        for (int i = 0; i < cfg->n_patterns; i++) {
            const char *k = cfg->patterns[i].key;
            size_t kl = strlen(k);
            if (kl > best_len && strstr(full_name, k) != NULL) {
                best_len = kl;
                best_alpha = cfg->patterns[i].alpha;
            }
        }
        if (best_len > 0 && best_alpha > 0.0) return best_alpha;
    }
    if (cfg && cfg->alpha > 0.0) return cfg->alpha;
    return (double)rank;
}

static int validate_slot_dims(int l, int s, int32_t in_dim, int32_t out_dim,
                              int expected_H, int expected_FF,
                              char *err_buf, size_t err_cap) {
    if (expected_H > 0) {
        if (s == TRIPI_LORA_Q || s == TRIPI_LORA_K || s == TRIPI_LORA_V ||
            s == TRIPI_LORA_QKV || s == TRIPI_LORA_ATTN_GATE ||
            s == TRIPI_LORA_ALPHA || s == TRIPI_LORA_BETA ||
            s == TRIPI_LORA_FFN_GATE || s == TRIPI_LORA_FFN_UP ||
            s == TRIPI_LORA_FFN_GATE_UP ||
            s == TRIPI_LORA_SHEXP_GATE || s == TRIPI_LORA_SHEXP_UP) {
            if (in_dim != expected_H) {
                lora_set_err(err_buf, err_cap,
                             "tripi_lora: layer %d slot %d in_dim=%d != expected H=%d",
                             l, s, in_dim, expected_H);
                return -1;
            }
        }
        if (s == TRIPI_LORA_O || s == TRIPI_LORA_FFN_DOWN || s == TRIPI_LORA_SHEXP_DOWN) {
            if (out_dim != expected_H) {
                lora_set_err(err_buf, err_cap,
                             "tripi_lora: layer %d slot %d out_dim=%d != expected H=%d",
                             l, s, out_dim, expected_H);
                return -1;
            }
        }
    }
    if (expected_FF > 0) {
        if ((s == TRIPI_LORA_FFN_GATE || s == TRIPI_LORA_FFN_UP) && out_dim != expected_FF) {
            lora_set_err(err_buf, err_cap,
                         "tripi_lora: layer %d slot %d out_dim=%d != expected FF=%d",
                         l, s, out_dim, expected_FF);
            return -1;
        }
        if (s == TRIPI_LORA_FFN_GATE_UP && out_dim != 2 * expected_FF) {
            lora_set_err(err_buf, err_cap,
                         "tripi_lora: layer %d slot %d out_dim=%d != expected 2*FF=%d",
                         l, s, out_dim, 2 * expected_FF);
            return -1;
        }
        if (s == TRIPI_LORA_FFN_DOWN && in_dim != expected_FF) {
            lora_set_err(err_buf, err_cap,
                         "tripi_lora: layer %d slot %d in_dim=%d != expected FF=%d",
                         l, s, in_dim, expected_FF);
            return -1;
        }
    }
    return 0;
}

/* ============================================================================
 * PEFT SafeTensors Loader
 * ============================================================================ */

static int parse_peft_key(const char *name, int expected_nl,
                          int *out_layer, int *out_slot, int *out_is_b,
                          char *err_buf, size_t err_cap) {
    const char *pa = strstr(name, ".lora_A.");
    const char *pb = strstr(name, ".lora_B.");
    if (!pa && !pb) return 0;
    if (pa && pb) {
        lora_set_err(err_buf, err_cap, "tripi_lora: ambiguous key '%s'", name);
        return -1;
    }

    const char *tag = pa ? pa : pb;
    int is_b = pb ? 1 : 0;

    if (!ends_with(name, ".weight")) return 0;

    const char *after_prefix = strip_layer_prefix(name);
    if (!after_prefix || after_prefix >= tag) {
        lora_set_err(err_buf, err_cap, "tripi_lora: unrecognized layer prefix in '%s'", name);
        return -1;
    }
    if (!isdigit((unsigned char)after_prefix[0])) {
        lora_set_err(err_buf, err_cap, "tripi_lora: invalid layer index in '%s'", name);
        return -1;
    }
    char *endp = NULL;
    long lval = strtol(after_prefix, &endp, 10);
    if (!endp || *endp != '.' || lval < 0 || lval >= expected_nl) {
        lora_set_err(err_buf, err_cap, "tripi_lora: layer index %ld out of range [0, %d) in '%s'",
                     lval, expected_nl, name);
        return -1;
    }

    const char *mod_start = endp + 1;
    if (mod_start >= tag) {
        lora_set_err(err_buf, err_cap, "tripi_lora: missing module name in '%s'", name);
        return -1;
    }
    size_t mod_len = (size_t)(tag - mod_start);
    int slot = match_peft_module(mod_start, mod_len);
    if (slot < 0) {
        lora_set_err(err_buf, err_cap, "tripi_lora: unsupported LoRA module '%.*s' in '%s'",
                     (int)mod_len, mod_start, name);
        return -1;
    }

    *out_layer = (int)lval;
    *out_slot  = slot;
    *out_is_b  = is_b;
    return 1;
}

static TriPiLoraAdapter *lora_build_from_st(const TriPiSafetensors *st,
                                            const LoraConfigMeta *cfg,
                                            float scale_override,
                                            int expected_nl, int expected_H, int expected_FF,
                                            char *err_buf, size_t err_cap) {
    if (!st || expected_nl <= 0 || expected_nl > 256) {
        lora_set_err(err_buf, err_cap, "tripi_lora: invalid expected_nl=%d", expected_nl);
        return NULL;
    }
    if (!isfinite(scale_override)) {
        lora_set_err(err_buf, err_cap, "tripi_lora: non-finite scale_override");
        return NULL;
    }

    size_t n_slots = (size_t)expected_nl * TRIPI_LORA_SLOT_COUNT;
    const TriPiStTensor **t_a = (const TriPiStTensor **)calloc(n_slots, sizeof(*t_a));
    const TriPiStTensor **t_b = (const TriPiStTensor **)calloc(n_slots, sizeof(*t_b));
    if (!t_a || !t_b) {
        free(t_a); free(t_b);
        lora_set_err(err_buf, err_cap, "tripi_lora: OOM allocating tensor table");
        return NULL;
    }

    uint64_t nt = tripi_st_num_tensors(st);
    for (uint64_t i = 0; i < nt; i++) {
        const TriPiStTensor *t = tripi_st_tensor_at(st, i);
        if (!t || !t->name) continue;
        int layer = 0, slot = 0, is_b = 0;
        int rc = parse_peft_key(t->name, expected_nl, &layer, &slot, &is_b, err_buf, err_cap);
        if (rc < 0) { free(t_a); free(t_b); return NULL; }
        if (rc == 0) continue;

        if (t->ndims != 2 || t->dims[0] == 0 || t->dims[1] == 0) {
            lora_set_err(err_buf, err_cap, "tripi_lora: tensor '%s' must be 2D non-empty", t->name);
            free(t_a); free(t_b); return NULL;
        }
        if (t->dtype != TRIPI_ST_F32 && t->dtype != TRIPI_ST_F16 && t->dtype != TRIPI_ST_BF16) {
            lora_set_err(err_buf, err_cap, "tripi_lora: unsupported dtype %d for '%s'",
                         (int)t->dtype, t->name);
            free(t_a); free(t_b); return NULL;
        }

        size_t idx = (size_t)layer * TRIPI_LORA_SLOT_COUNT + (size_t)slot;
        const TriPiStTensor **dst = is_b ? &t_b[idx] : &t_a[idx];
        if (*dst != NULL) {
            lora_set_err(err_buf, err_cap, "tripi_lora: duplicate tensor for layer %d slot %d (%s)",
                         layer, slot, t->name);
            free(t_a); free(t_b); return NULL;
        }
        *dst = t;
    }

    TriPiLoraAdapter *ad = (TriPiLoraAdapter *)calloc(1, sizeof(*ad));
    if (!ad) { free(t_a); free(t_b); lora_set_err(err_buf, err_cap, "tripi_lora: OOM"); return NULL; }
    ad->layers = (TriPiLoraLayer *)calloc((size_t)expected_nl, sizeof(*ad->layers));
    if (!ad->layers) { free(ad); free(t_a); free(t_b); lora_set_err(err_buf, err_cap, "tripi_lora: OOM"); return NULL; }
    ad->spec.nl = expected_nl;
    ad->spec.source_is_peft = 1;
    ad->spec.layers = ad->layers;

    for (int l = 0; l < expected_nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            size_t idx = (size_t)l * TRIPI_LORA_SLOT_COUNT + (size_t)s;
            const TriPiStTensor *ta = t_a[idx];
            const TriPiStTensor *tb = t_b[idx];
            if (!ta && !tb) continue;
            if (!ta || !tb) {
                lora_set_err(err_buf, err_cap, "tripi_lora: incomplete LoRA pair at layer %d slot %d", l, s);
                goto fail;
            }
            if (ta->dims[0] != tb->dims[1]) {
                lora_set_err(err_buf, err_cap,
                             "tripi_lora: rank mismatch at layer %d slot %d (A=[%llu,%llu] B=[%llu,%llu])",
                             l, s,
                             (unsigned long long)ta->dims[0], (unsigned long long)ta->dims[1],
                             (unsigned long long)tb->dims[0], (unsigned long long)tb->dims[1]);
                goto fail;
            }
            if (ta->dims[0] > 1024 || ta->dims[1] > INT_MAX || tb->dims[0] > INT_MAX) {
                lora_set_err(err_buf, err_cap, "tripi_lora: dimension out of bounds at layer %d slot %d", l, s);
                goto fail;
            }

            int32_t rank    = (int32_t)ta->dims[0];
            int32_t in_dim  = (int32_t)ta->dims[1];
            int32_t out_dim = (int32_t)tb->dims[0];
            if (validate_slot_dims(l, s, in_dim, out_dim, expected_H, expected_FF, err_buf, err_cap) != 0) {
                goto fail;
            }

            float *a_f32 = tripi_st_alloc_f32(ta);
            float *b_f32 = tripi_st_alloc_f32(tb);
            if (!a_f32 || !b_f32) {
                free(a_f32); free(b_f32);
                lora_set_err(err_buf, err_cap, "tripi_lora: OOM converting layer %d slot %d", l, s);
                goto fail;
            }

            double alpha = resolve_alpha_for_key(cfg, ta->name, rank);
            double denom = (cfg && cfg->use_rslora) ? sqrt((double)rank) : (double)rank;
            float  eff_scale = (float)((alpha / denom) * (double)scale_override);
            if (eff_scale != 1.0f) {
                size_t nb = (size_t)out_dim * (size_t)rank;
                for (size_t k = 0; k < nb; k++) b_f32[k] *= eff_scale;
            }

            TriPiLoraMatrix *lm = &ad->layers[l].slot[s];
            lm->rank    = rank;
            lm->in_dim  = in_dim;
            lm->out_dim = out_dim;
            lm->fmt     = 0; /* F32 */
            lm->a       = (const uint8_t *)a_f32;
            lm->b       = (const uint8_t *)b_f32;

            ad->spec.active_slot_mask |= (1u << (unsigned)s);
            if (is_ffn_or_shexp_slot(s)) ad->spec.has_ffn_lora = 1;
            ad->num_pairs++;
        }
    }

    free(t_a); free(t_b);
    if (ad->num_pairs == 0) {
        lora_set_err(err_buf, err_cap, "tripi_lora: no LoRA weight pairs found");
        tripi_lora_close(ad);
        return NULL;
    }
    return ad;

fail:
    free(t_a); free(t_b);
    tripi_lora_close(ad);
    return NULL;
}

/* ============================================================================
 * GGUF LoRA Loader (llama.cpp convert_lora_to_gguf.py format)
 * ============================================================================ */

static int parse_gguf_lora_key(const char *name, int expected_nl,
                               int *out_layer, int *out_slot, int *out_is_b,
                               char *err_buf, size_t err_cap) {
    int is_b = 0;
    size_t nlen = strlen(name);
    size_t sfx_len = 0;
    if (ends_with(name, ".lora_a"))      { is_b = 0; sfx_len = 7; }
    else if (ends_with(name, ".lora_b")) { is_b = 1; sfx_len = 7; }
    else return 0;

    if (strncmp(name, "blk.", 4) != 0) {
        lora_set_err(err_buf, err_cap, "tripi_lora: unsupported non-block GGUF LoRA tensor '%s'", name);
        return -1;
    }
    const char *p = name + 4;
    if (!isdigit((unsigned char)p[0])) {
        lora_set_err(err_buf, err_cap, "tripi_lora: invalid GGUF layer index in '%s'", name);
        return -1;
    }
    char *endp = NULL;
    long lval = strtol(p, &endp, 10);
    if (!endp || *endp != '.' || lval < 0 || lval >= expected_nl) {
        lora_set_err(err_buf, err_cap, "tripi_lora: GGUF layer index %ld out of range [0, %d) in '%s'",
                     lval, expected_nl, name);
        return -1;
    }

    const char *mod_start = endp + 1;
    size_t base_end = nlen - sfx_len;
    if (base_end > (size_t)(mod_start - name) + 7u &&
        memcmp(name + base_end - 7u, ".weight", 7u) == 0) {
        base_end -= 7u;
    }
    if (base_end <= (size_t)(mod_start - name)) {
        lora_set_err(err_buf, err_cap, "tripi_lora: empty GGUF module name in '%s'", name);
        return -1;
    }
    size_t mod_len = base_end - (size_t)(mod_start - name);
    int slot = match_gguf_module(mod_start, mod_len);
    if (slot < 0) {
        lora_set_err(err_buf, err_cap, "tripi_lora: unsupported GGUF LoRA module '%.*s' in '%s'",
                     (int)mod_len, mod_start, name);
        return -1;
    }

    *out_layer = (int)lval;
    *out_slot  = slot;
    *out_is_b  = is_b;
    return 1;
}

static TriPiLoraAdapter *lora_open_gguf(const char *path, float scale_override,
                                        int expected_nl, int expected_H, int expected_FF,
                                        char *err_buf, size_t err_cap) {
    if (expected_nl <= 0 || expected_nl > 256 || !isfinite(scale_override)) {
        lora_set_err(err_buf, err_cap, "tripi_lora: invalid GGUF open parameters");
        return NULL;
    }

    TriPiGguf *g = tripi_gguf_open(path);
    if (!g) {
        lora_set_err(err_buf, err_cap, "tripi_lora: failed to open GGUF adapter '%s'", path);
        return NULL;
    }

    double g_alpha  = tripi_gguf_get_f64(g, "adapter.lora.alpha", 0.0);
    bool   g_rslora = tripi_gguf_get_bool(g, "adapter.lora.use_rslora", false);

    size_t n_slots = (size_t)expected_nl * TRIPI_LORA_SLOT_COUNT;
    const TriPiGgufTensor **t_a = (const TriPiGgufTensor **)calloc(n_slots, sizeof(*t_a));
    const TriPiGgufTensor **t_b = (const TriPiGgufTensor **)calloc(n_slots, sizeof(*t_b));
    if (!t_a || !t_b) {
        free(t_a); free(t_b); tripi_gguf_close(g);
        lora_set_err(err_buf, err_cap, "tripi_lora: OOM");
        return NULL;
    }

    uint64_t nt = tripi_gguf_num_tensors(g);
    for (uint64_t i = 0; i < nt; i++) {
        const TriPiGgufTensor *t = tripi_gguf_tensor_at(g, i);
        if (!t || !t->name) continue;
        int layer = 0, slot = 0, is_b = 0;
        int rc = parse_gguf_lora_key(t->name, expected_nl, &layer, &slot, &is_b, err_buf, err_cap);
        if (rc < 0) { free(t_a); free(t_b); tripi_gguf_close(g); return NULL; }
        if (rc == 0) continue;

        uint32_t eff = tripi_gguf_tensor_eff_ndims(t);
        if (eff == 0u || eff > 2u || t->dims[0] == 0) {
            lora_set_err(err_buf, err_cap, "tripi_lora: GGUF tensor '%s' must be 2D non-empty", t->name);
            free(t_a); free(t_b); tripi_gguf_close(g); return NULL;
        }
        /* Promote fused GGUF ffn_up [2*FF, H] (e.g. FLUNG/Phi) to TRIPI_LORA_FFN_GATE_UP */
        if (slot == TRIPI_LORA_FFN_UP && expected_FF > 0 && is_b &&
            tripi_gguf_tensor_dim(t, 1u) == (uint64_t)(2 * expected_FF)) {
            slot = TRIPI_LORA_FFN_GATE_UP;
        }
        size_t idx = (size_t)layer * TRIPI_LORA_SLOT_COUNT + (size_t)slot;
        const TriPiGgufTensor **dst = is_b ? &t_b[idx] : &t_a[idx];
        if (*dst != NULL) {
            lora_set_err(err_buf, err_cap, "tripi_lora: duplicate GGUF tensor for layer %d slot %d (%s)",
                         layer, slot, t->name);
            free(t_a); free(t_b); tripi_gguf_close(g); return NULL;
        }
        *dst = t;
    }

    /* If ffn_up.lora_b was promoted to FFN_GATE_UP, also move its paired ffn_up.lora_a */
    for (int l = 0; l < expected_nl; l++) {
        size_t idx_up = (size_t)l * TRIPI_LORA_SLOT_COUNT + TRIPI_LORA_FFN_UP;
        size_t idx_gu = (size_t)l * TRIPI_LORA_SLOT_COUNT + TRIPI_LORA_FFN_GATE_UP;
        if (t_b[idx_gu] && !t_a[idx_gu] && t_a[idx_up] && !t_b[idx_up]) {
            t_a[idx_gu] = t_a[idx_up];
            t_a[idx_up] = NULL;
        }
    }

    TriPiLoraAdapter *ad = (TriPiLoraAdapter *)calloc(1, sizeof(*ad));
    if (!ad) { free(t_a); free(t_b); tripi_gguf_close(g); lora_set_err(err_buf, err_cap, "tripi_lora: OOM"); return NULL; }
    ad->layers = (TriPiLoraLayer *)calloc((size_t)expected_nl, sizeof(*ad->layers));
    if (!ad->layers) { free(ad); free(t_a); free(t_b); tripi_gguf_close(g); lora_set_err(err_buf, err_cap, "tripi_lora: OOM"); return NULL; }
    ad->spec.nl = expected_nl;
    ad->spec.source_is_peft = 0;
    ad->spec.layers = ad->layers;

    for (int l = 0; l < expected_nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            size_t idx = (size_t)l * TRIPI_LORA_SLOT_COUNT + (size_t)s;
            const TriPiGgufTensor *ta = t_a[idx];
            const TriPiGgufTensor *tb = t_b[idx];
            if (!ta && !tb) continue;
            if (!ta || !tb) {
                lora_set_err(err_buf, err_cap, "tripi_lora: incomplete GGUF LoRA pair at layer %d slot %d", l, s);
                goto fail;
            }
            /* GGUF 2D layout: ta->dims = [K, r] (r rows of K), tb->dims = [r, N] (N rows of r) */
            uint64_t ta_d0 = tripi_gguf_tensor_dim(ta, 0u);
            uint64_t ta_d1 = tripi_gguf_tensor_dim(ta, 1u);
            uint64_t tb_d0 = tripi_gguf_tensor_dim(tb, 0u);
            uint64_t tb_d1 = tripi_gguf_tensor_dim(tb, 1u);
            if (ta_d1 != tb_d0) {
                lora_set_err(err_buf, err_cap,
                             "tripi_lora: GGUF rank mismatch at layer %d slot %d (A=[%llu,%llu] B=[%llu,%llu])",
                             l, s,
                             (unsigned long long)ta_d0, (unsigned long long)ta_d1,
                             (unsigned long long)tb_d0, (unsigned long long)tb_d1);
                goto fail;
            }
            if (ta_d1 > 1024 || ta_d0 > INT_MAX || tb_d1 > INT_MAX) {
                lora_set_err(err_buf, err_cap, "tripi_lora: GGUF dimension out of bounds at layer %d slot %d", l, s);
                goto fail;
            }

            int32_t rank    = (int32_t)ta_d1;
            int32_t in_dim  = (int32_t)ta_d0;
            int32_t out_dim = (int32_t)tb_d1;
            if (validate_slot_dims(l, s, in_dim, out_dim, expected_H, expected_FF, err_buf, err_cap) != 0) {
                goto fail;
            }

            size_t na = (size_t)rank * (size_t)in_dim;
            size_t nb = (size_t)out_dim * (size_t)rank;
            float *a_f32 = alloc_aligned64_f32(na);
            float *b_f32 = alloc_aligned64_f32(nb);
            if (!a_f32 || !b_f32 ||
                tripi_gguf_dequant_f32(ta, a_f32) != 0 ||
                tripi_gguf_dequant_f32(tb, b_f32) != 0) {
                free(a_f32); free(b_f32);
                lora_set_err(err_buf, err_cap, "tripi_lora: failed to dequantize GGUF layer %d slot %d", l, s);
                goto fail;
            }

            double alpha = (g_alpha > 0.0) ? g_alpha : (double)rank;
            double denom = g_rslora ? sqrt((double)rank) : (double)rank;
            float  eff_scale = (float)((alpha / denom) * (double)scale_override);
            if (eff_scale != 1.0f) {
                for (size_t k = 0; k < nb; k++) b_f32[k] *= eff_scale;
            }

            TriPiLoraMatrix *lm = &ad->layers[l].slot[s];
            lm->rank    = rank;
            lm->in_dim  = in_dim;
            lm->out_dim = out_dim;
            lm->fmt     = 0; /* F32 */
            lm->a       = (const uint8_t *)a_f32;
            lm->b       = (const uint8_t *)b_f32;

            ad->spec.active_slot_mask |= (1u << (unsigned)s);
            if (is_ffn_or_shexp_slot(s)) ad->spec.has_ffn_lora = 1;
            ad->num_pairs++;
        }
    }

    free(t_a); free(t_b);
    tripi_gguf_close(g);
    if (ad->num_pairs == 0) {
        lora_set_err(err_buf, err_cap, "tripi_lora: no GGUF LoRA weight pairs found");
        tripi_lora_close(ad);
        return NULL;
    }
    return ad;

fail:
    free(t_a); free(t_b);
    tripi_gguf_close(g);
    tripi_lora_close(ad);
    return NULL;
}

/* ============================================================================
 * Config Discovery & Generic Directory Resolution (Zero Model Hardcoding)
 * ============================================================================ */

static bool read_sibling_lora_config(const char *dir, LoraConfigMeta *out) {
    memset(out, 0, sizeof(*out));
    if (!dir || !dir[0]) return false;

    static const char *const k_cfgs[] = { "adapter_config.json", "meta.json" };
    char path[PATH_MAX];
    for (size_t i = 0; i < sizeof(k_cfgs) / sizeof(k_cfgs[0]); i++) {
        int n = snprintf(path, sizeof(path), "%s/%s", dir, k_cfgs[i]);
        if (n <= 0 || (size_t)n >= sizeof(path) || !file_exists_regular(path)) continue;
        TriPiJson *j = tripi_json_parse_file(path);
        if (!j) continue;

        double alpha = tripi_json_get_num(j, "lora_alpha", 0.0);
        if (alpha <= 0.0) alpha = tripi_json_get_num(j, "alpha", 0.0);
        bool has_rslora = (tripi_json_get(j, "use_rslora") != NULL);
        bool rslora = tripi_json_get_bool(j, "use_rslora", false);
        const TriPiJson *ap = tripi_json_get(j, "alpha_pattern");
        if (ap && ap->type == TRIPI_JSON_OBJECT && ap->v.obj.len > 0) {
            out->patterns = (LoraAlphaPatternEntry *)calloc(ap->v.obj.len, sizeof(*out->patterns));
            if (out->patterns) {
                for (size_t k = 0; k < ap->v.obj.len; k++) {
                    const TriPiJson *v = ap->v.obj.vals[k];
                    if (ap->v.obj.keys[k] && v && v->type == TRIPI_JSON_NUMBER && v->v.num > 0.0) {
                        snprintf(out->patterns[out->n_patterns].key,
                                 sizeof(out->patterns[out->n_patterns].key),
                                 "%s", ap->v.obj.keys[k]);
                        out->patterns[out->n_patterns].alpha = v->v.num;
                        out->n_patterns++;
                    }
                }
            }
        }
        tripi_json_free(j);
        if (alpha > 0.0 || out->n_patterns > 0 || has_rslora) {
            out->alpha = alpha;
            out->use_rslora = rslora ? 1 : 0;
            return true;
        }
    }
    return false;
}

static bool parse_st_meta_positive_double(const TriPiJson *v, double *out_val) {
    if (!v || !out_val) return false;
    if (v->type == TRIPI_JSON_NUMBER) {
        if (isfinite(v->v.num) && v->v.num > 0.0) {
            *out_val = v->v.num;
            return true;
        }
        return false;
    }
    if (v->type == TRIPI_JSON_STRING && v->v.str.s && v->v.str.len > 0) {
        const char *p = v->v.str.s;
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) return false;
        char *endp = NULL;
        double d = strtod(p, &endp);
        if (!endp || endp == p) return false;
        while (*endp && isspace((unsigned char)*endp)) endp++;
        if (*endp != '\0' || !isfinite(d) || d <= 0.0) return false;
        *out_val = d;
        return true;
    }
    return false;
}

static bool parse_st_meta_bool(const TriPiJson *v, bool *out_val) {
    if (!v || !out_val) return false;
    if (v->type == TRIPI_JSON_BOOL) {
        *out_val = v->v.b;
        return true;
    }
    if (v->type == TRIPI_JSON_NUMBER && isfinite(v->v.num)) {
        *out_val = (v->v.num != 0.0);
        return true;
    }
    if (v->type == TRIPI_JSON_STRING && v->v.str.s && v->v.str.len > 0) {
        const char *s = v->v.str.s;
        size_t len = v->v.str.len;
        while (len > 0 && isspace((unsigned char)*s)) { s++; len--; }
        while (len > 0 && isspace((unsigned char)s[len - 1])) len--;
        if (len == 1 && s[0] == '1') { *out_val = true; return true; }
        if (len == 1 && s[0] == '0') { *out_val = false; return true; }
        if (len == 4 &&
            tolower((unsigned char)s[0]) == 't' && tolower((unsigned char)s[1]) == 'r' &&
            tolower((unsigned char)s[2]) == 'u' && tolower((unsigned char)s[3]) == 'e') {
            *out_val = true;
            return true;
        }
        if (len == 5 &&
            tolower((unsigned char)s[0]) == 'f' && tolower((unsigned char)s[1]) == 'a' &&
            tolower((unsigned char)s[2]) == 'l' && tolower((unsigned char)s[3]) == 's' &&
            tolower((unsigned char)s[4]) == 'e') {
            *out_val = false;
            return true;
        }
        if (len == 3 &&
            tolower((unsigned char)s[0]) == 'y' && tolower((unsigned char)s[1]) == 'e' &&
            tolower((unsigned char)s[2]) == 's') {
            *out_val = true;
            return true;
        }
        if (len == 2 &&
            tolower((unsigned char)s[0]) == 'n' && tolower((unsigned char)s[1]) == 'o') {
            *out_val = false;
            return true;
        }
    }
    return false;
}

static bool parse_st_header_lora_metadata(const char *hdr_json, size_t hdr_len, LoraConfigMeta *out) {
    if (!hdr_json || hdr_len == 0 || !out) return false;
    TriPiJson *j = tripi_json_parse(hdr_json, hdr_len);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        return false;
    }
    bool found = false;
    const TriPiJson *meta = tripi_json_get(j, "__metadata__");
    if (meta && meta->type == TRIPI_JSON_OBJECT) {
        double alpha = 0.0;
        if (parse_st_meta_positive_double(tripi_json_get(meta, "lora_alpha"), &alpha) ||
            parse_st_meta_positive_double(tripi_json_get(meta, "alpha"), &alpha)) {
            out->alpha = alpha;
            found = true;
        }
        bool rslora = false;
        if (parse_st_meta_bool(tripi_json_get(meta, "use_rslora"), &rslora)) {
            out->use_rslora = rslora ? 1 : 0;
            found = true;
        }
    }
    tripi_json_free(j);
    return found;
}

static bool read_safetensors_lora_metadata_buf(const uint8_t *buf, size_t size, LoraConfigMeta *out) {
    if (!buf || size < 8u || !out) return false;
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; i++) hdr_len |= ((uint64_t)buf[i]) << (i * 8);
    if (hdr_len == 0 || hdr_len > (64ULL * 1024ULL * 1024ULL) || hdr_len > (uint64_t)(size - 8u)) {
        return false;
    }
    return parse_st_header_lora_metadata((const char *)(buf + 8u), (size_t)hdr_len, out);
}

static bool read_safetensors_lora_metadata_file(const char *path, LoraConfigMeta *out) {
    if (!path || !out || !file_exists_regular(path)) return false;
    FILE *f = fopen(path, "rb");
    if (!f) return false;

    uint8_t len_le[8];
    if (fread(len_le, 1, 8, f) != 8) {
        fclose(f);
        return false;
    }
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; i++) hdr_len |= ((uint64_t)len_le[i]) << (i * 8);

    struct stat fst;
    if (hdr_len == 0 || hdr_len > (64ULL * 1024ULL * 1024ULL) ||
        fstat(fileno(f), &fst) != 0 || fst.st_size < 8 ||
        hdr_len > (uint64_t)fst.st_size - 8ULL) {
        fclose(f);
        return false;
    }

    char *hdr = (char *)malloc((size_t)hdr_len);
    if (!hdr) {
        fclose(f);
        return false;
    }
    size_t nread = fread(hdr, 1, (size_t)hdr_len, f);
    fclose(f);
    bool ok = (nread == (size_t)hdr_len) && parse_st_header_lora_metadata(hdr, (size_t)hdr_len, out);
    free(hdr);
    return ok;
}

static int discover_adapter_in_dir(const char *dir, char *out_path, size_t out_cap) {
    static const char *const k_cands[] = {
        "adapter_model.safetensors",
        "lora.safetensors",
        "adapter_model.gguf",
        "lora.gguf",
        "model.safetensors",
    };
    for (size_t i = 0; i < sizeof(k_cands) / sizeof(k_cands[0]); i++) {
        char cand[PATH_MAX];
        int n = snprintf(cand, sizeof(cand), "%s/%s", dir, k_cands[i]);
        if (n > 0 && (size_t)n < sizeof(cand) && file_exists_regular(cand)) {
            snprintf(out_path, out_cap, "%s", cand);
            return 0;
        }
    }

    /* Generic fallback: if the directory contains a unique .safetensors or .gguf file, use it */
    DIR *dp = opendir(dir);
    if (!dp) return -1;
    char found[PATH_MAX] = {0};
    int count = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        if (!ends_with(de->d_name, ".safetensors") && !ends_with(de->d_name, ".gguf")) continue;
        char cand[PATH_MAX];
        int n = snprintf(cand, sizeof(cand), "%s/%s", dir, de->d_name);
        if (n > 0 && (size_t)n < sizeof(cand) && file_exists_regular(cand)) {
            snprintf(found, sizeof(found), "%s", cand);
            count++;
        }
    }
    closedir(dp);
    if (count == 1) {
        snprintf(out_path, out_cap, "%s", found);
        return 0;
    }
    return -1;
}

static TriPiLoraAdapter *lora_open_single(const char *path_or_dir, float scale_override,
                                          int expected_nl, int expected_H, int expected_FF,
                                          char *err_buf, size_t err_cap) {
    if (!path_or_dir || !path_or_dir[0]) {
        lora_set_err(err_buf, err_cap, "tripi_lora: empty path");
        return NULL;
    }

    struct stat st_info;
    if (stat(path_or_dir, &st_info) != 0) {
        lora_set_err(err_buf, err_cap, "tripi_lora: cannot stat '%s'", path_or_dir);
        return NULL;
    }

    char file_path[PATH_MAX];
    char cfg_dir[PATH_MAX];
    if (S_ISDIR(st_info.st_mode)) {
        snprintf(cfg_dir, sizeof(cfg_dir), "%s", path_or_dir);
        if (discover_adapter_in_dir(path_or_dir, file_path, sizeof(file_path)) != 0) {
            snprintf(file_path, sizeof(file_path), "%s", path_or_dir);
        }
    } else {
        snprintf(file_path, sizeof(file_path), "%s", path_or_dir);
        const char *slash = strrchr(path_or_dir, '/');
        if (slash && slash > path_or_dir) {
            size_t dlen = (size_t)(slash - path_or_dir);
            if (dlen >= sizeof(cfg_dir)) dlen = sizeof(cfg_dir) - 1;
            memcpy(cfg_dir, path_or_dir, dlen);
            cfg_dir[dlen] = '\0';
        } else if (slash == path_or_dir) {
            snprintf(cfg_dir, sizeof(cfg_dir), "/");
        } else {
            snprintf(cfg_dir, sizeof(cfg_dir), ".");
        }
    }

    if (file_exists_regular(file_path) && is_gguf_file(file_path)) {
        return lora_open_gguf(file_path, scale_override, expected_nl, expected_H, expected_FF,
                              err_buf, err_cap);
    }

    LoraConfigMeta cfg;
    if (!read_sibling_lora_config(cfg_dir, &cfg)) {
        (void)read_safetensors_lora_metadata_file(file_path, &cfg);
    }

    TriPiSafetensors *st = tripi_st_open(file_path, err_buf, err_cap);
    if (!st) {
        lora_cfg_free(&cfg);
        return NULL;
    }

    TriPiLoraAdapter *ad = lora_build_from_st(st, &cfg, scale_override,
                                              expected_nl, expected_H, expected_FF,
                                              err_buf, err_cap);
    tripi_st_close(st);
    lora_cfg_free(&cfg);
    return ad;
}

/* ============================================================================
 * Public Open / Stack / Buffer / Close / Portable Kernel
 * ============================================================================ */

TriPiLoraAdapter *tripi_lora_open(const char *path_or_dir, float scale_override,
                                  int expected_nl, int expected_H, int expected_FF,
                                  char *err_buf, size_t err_cap) {
    TriPiLoraLoadItem item = { path_or_dir, scale_override };
    return tripi_lora_open_stack(&item, 1, expected_nl, expected_H, expected_FF, err_buf, err_cap);
}

TriPiLoraAdapter *tripi_lora_open_stack(const TriPiLoraLoadItem *items, int n_items,
                                        int expected_nl, int expected_H, int expected_FF,
                                        char *err_buf, size_t err_cap) {
    if (!items || n_items <= 0 || n_items > TRIPI_MAX_LORAS) {
        lora_set_err(err_buf, err_cap, "tripi_lora: invalid stack count %d (must be 1..%d)",
                     n_items, TRIPI_MAX_LORAS);
        return NULL;
    }
    if (n_items == 1) {
        return lora_open_single(items[0].path_or_dir, items[0].scale,
                                expected_nl, expected_H, expected_FF, err_buf, err_cap);
    }

    TriPiLoraAdapter *subs[TRIPI_MAX_LORAS];
    memset(subs, 0, sizeof(subs));
    for (int i = 0; i < n_items; i++) {
        subs[i] = lora_open_single(items[i].path_or_dir, items[i].scale,
                                   expected_nl, expected_H, expected_FF, err_buf, err_cap);
        if (!subs[i]) {
            for (int k = 0; k < i; k++) tripi_lora_close(subs[k]);
            return NULL;
        }
    }

    TriPiLoraAdapter *merged = (TriPiLoraAdapter *)calloc(1, sizeof(*merged));
    if (!merged) {
        for (int k = 0; k < n_items; k++) tripi_lora_close(subs[k]);
        lora_set_err(err_buf, err_cap, "tripi_lora: OOM allocating stacked adapter");
        return NULL;
    }
    merged->layers = (TriPiLoraLayer *)calloc((size_t)expected_nl, sizeof(*merged->layers));
    if (!merged->layers) {
        free(merged);
        for (int k = 0; k < n_items; k++) tripi_lora_close(subs[k]);
        lora_set_err(err_buf, err_cap, "tripi_lora: OOM allocating stacked layers");
        return NULL;
    }
    merged->spec.nl = expected_nl;
    merged->spec.layers = merged->layers;
    int n_peft = 0;
    for (int i = 0; i < n_items; i++) {
        if (subs[i]->spec.source_is_peft) n_peft++;
    }
    merged->spec.source_is_peft = (n_peft == n_items) ? 1 : 0;

    for (int l = 0; l < expected_nl; l++) {
        for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
            int32_t total_r = 0, in_dim = 0, out_dim = 0;
            for (int i = 0; i < n_items; i++) {
                const TriPiLoraMatrix *m = &subs[i]->layers[l].slot[s];
                if (m->rank <= 0) continue;
                if (total_r == 0) {
                    in_dim  = m->in_dim;
                    out_dim = m->out_dim;
                } else if (m->in_dim != in_dim || m->out_dim != out_dim) {
                    lora_set_err(err_buf, err_cap,
                                 "tripi_lora: stacked adapter dim mismatch at layer %d slot %d", l, s);
                    goto fail_stack;
                }
                total_r += m->rank;
            }
            if (total_r == 0) continue;
            if (total_r > 2048) {
                lora_set_err(err_buf, err_cap,
                             "tripi_lora: stacked rank %d exceeds 2048 at layer %d slot %d",
                             total_r, l, s);
                goto fail_stack;
            }

            float *a_cat = alloc_aligned64_f32((size_t)total_r * (size_t)in_dim);
            float *b_cat = alloc_aligned64_f32((size_t)out_dim * (size_t)total_r);
            if (!a_cat || !b_cat) {
                free(a_cat); free(b_cat);
                lora_set_err(err_buf, err_cap, "tripi_lora: OOM stacking layer %d slot %d", l, s);
                goto fail_stack;
            }

            int32_t r_off = 0;
            for (int i = 0; i < n_items; i++) {
                const TriPiLoraMatrix *m = &subs[i]->layers[l].slot[s];
                if (m->rank <= 0) continue;
                const float *ai = (const float *)m->a;
                const float *bi = (const float *)m->b;
                /* A = vstack(A_i): rows [r_off .. r_off + m->rank) */
                memcpy(a_cat + (size_t)r_off * (size_t)in_dim, ai,
                       (size_t)m->rank * (size_t)in_dim * sizeof(float));
                /* B = hstack(B_i): cols [r_off .. r_off + m->rank) per output row */
                for (int32_t row = 0; row < out_dim; row++) {
                    memcpy(b_cat + (size_t)row * (size_t)total_r + (size_t)r_off,
                           bi + (size_t)row * (size_t)m->rank,
                           (size_t)m->rank * sizeof(float));
                }
                r_off += m->rank;
            }

            TriPiLoraMatrix *dst = &merged->layers[l].slot[s];
            dst->rank    = total_r;
            dst->in_dim  = in_dim;
            dst->out_dim = out_dim;
            dst->fmt     = 0;
            dst->a       = (const uint8_t *)a_cat;
            dst->b       = (const uint8_t *)b_cat;

            merged->spec.active_slot_mask |= (1u << (unsigned)s);
            if (is_ffn_or_shexp_slot(s)) merged->spec.has_ffn_lora = 1;
            merged->num_pairs++;
        }
    }

    for (int k = 0; k < n_items; k++) tripi_lora_close(subs[k]);
    return merged;

fail_stack:
    for (int k = 0; k < n_items; k++) tripi_lora_close(subs[k]);
    tripi_lora_close(merged);
    return NULL;
}

TriPiLoraAdapter *tripi_lora_open_buffer(const uint8_t *st_buf, size_t st_size,
                                         float alpha_override, int rslora,
                                         float scale_override,
                                         int expected_nl, int expected_H, int expected_FF,
                                         char *err_buf, size_t err_cap) {
    TriPiSafetensors *st = tripi_st_open_buffer(st_buf, st_size, err_buf, err_cap);
    if (!st) return NULL;

    LoraConfigMeta cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (alpha_override > 0.0f) {
        cfg.alpha = (double)alpha_override;
        cfg.use_rslora = rslora ? 1 : 0;
    } else {
        (void)read_safetensors_lora_metadata_buf(st_buf, st_size, &cfg);
        if (rslora) cfg.use_rslora = 1;
    }

    TriPiLoraAdapter *ad = lora_build_from_st(st, &cfg, scale_override,
                                              expected_nl, expected_H, expected_FF,
                                              err_buf, err_cap);
    tripi_st_close(st);
    return ad;
}

void tripi_lora_close(TriPiLoraAdapter *ad) {
    if (!ad) return;
    if (ad->layers) {
        for (int l = 0; l < ad->spec.nl; l++) {
            for (int s = 0; s < TRIPI_LORA_SLOT_COUNT; s++) {
                free((void *)ad->layers[l].slot[s].a);
                free((void *)ad->layers[l].slot[s].b);
            }
        }
        free(ad->layers);
    }
    free(ad);
}

const TriPiLoraSpec *tripi_lora_spec(const TriPiLoraAdapter *ad) {
    return ad ? &ad->spec : NULL;
}

int tripi_lora_num_pairs(const TriPiLoraAdapter *ad) {
    return ad ? ad->num_pairs : 0;
}

static inline float lora_dot_f32(const float *a, const float *b, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc0);
#else
    float sum = 0.0f;
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void tripi_lora_apply_f32_scaled(const TriPiLoraMatrix *lm, const float *x, int n,
                                 float *dst, int dst_stride, int dst_col_off,
                                 float scale_mult, float *mid_scratch) {
    if (!lm || lm->rank <= 0 || !lm->a || !lm->b || !x || !dst || n <= 0) return;
    if (!isfinite(scale_mult) || scale_mult == 0.0f) return;
    if (dst_col_off < 0 || dst_col_off + lm->out_dim > dst_stride) return;
    const int r = lm->rank;
    const int K = lm->in_dim;
    const int N = lm->out_dim;
    const float *af = (const float *)lm->a;
    const float *bf = (const float *)lm->b;

    float stack_mid[128];
    float *mid = mid_scratch ? mid_scratch : ((r <= 128) ? stack_mid : (float *)malloc((size_t)r * sizeof(float)));
    if (!mid) return;

    const bool unscaled = (scale_mult == 1.0f);
    for (int t = 0; t < n; t++) {
        const float *xt = x + (size_t)t * (size_t)K;
        for (int j = 0; j < r; j++) {
            mid[j] = lora_dot_f32(af + (size_t)j * (size_t)K, xt, K);
        }
        float *dt = dst + (size_t)t * (size_t)dst_stride + (size_t)dst_col_off;
        if (unscaled) {
            for (int o = 0; o < N; o++) {
                dt[o] += lora_dot_f32(bf + (size_t)o * (size_t)r, mid, r);
            }
        } else {
            for (int o = 0; o < N; o++) {
                dt[o] += scale_mult * lora_dot_f32(bf + (size_t)o * (size_t)r, mid, r);
            }
        }
    }

    if (!mid_scratch && r > 128) free(mid);
}

void tripi_lora_apply_f32(const TriPiLoraMatrix *lm, const float *x, int n,
                          float *dst, int dst_stride, int dst_col_off,
                          float *mid_scratch) {
    tripi_lora_apply_f32_scaled(lm, x, n, dst, dst_stride, dst_col_off, 1.0f, mid_scratch);
}
