/*
 * tripi_registry.c - Model architecture registry, W6a KV policy, and coarse
 *                    backend operations facade (R7).
 */
#include "tripi_registry.h"

#include <pthread.h>
#include <string.h>

/* Family constants mirror TriPiModelFamily in tripi_engine_c.h without creating
 * a circular header dependency so tripi_registry.c can also be linked standalone. */
enum {
    REG_FAM_DENSE      = 0,
    REG_FAM_MOE        = 1,
    REG_FAM_QWEN4      = 2,
    REG_FAM_GPTOSS     = 3,
    REG_FAM_GEMMA4     = 4,
    REG_FAM_FLUNG      = 5,
    REG_FAM_PIXELLM    = 6,
    REG_FAM_NEMOTRON_H = 7,
};

/* Forward declarations for first-class Nemotron-H loader/ops and Ideogram 4 diagnostic loader
 * implemented in tripi_engine_c.c (automatically stubbed in standalone registry unit tests). */
extern int  tripi_eng_load_nemotron_h(struct TriPiEngine *eng);
extern int  tripi_eng_load_ideogram4_diag(struct TriPiEngine *eng);
extern void tripi_eng_nh_ops_destroy(void *ctx);
extern void tripi_eng_nh_ops_reset(void *ctx);
extern int  tripi_eng_nh_ops_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                                     int n, int pos0, bool do_head, float *out_h, int32_t *out_tok);
extern int  tripi_eng_nh_ops_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok);
extern int  tripi_eng_nh_ops_body_step(void *ctx, int32_t tok, int pos, float *out_h);
extern int  tripi_eng_nh_ops_logits(void *ctx, const float *h, float *out_logits);

static bool arch_eq(const TriPiArchProbe *p, const char *s) {
    return (p && p->arch && strcmp(p->arch, s) == 0);
}

/* ---- Built-in architecture matchers (strict, no broad wildcards) ---- */

static bool match_gemma4(const TriPiArchProbe *p) {
    if (!p || !p->arch || p->expert_count > 0) return false;
    return arch_eq(p, "gemma4") || arch_eq(p, "gemma3n");
}

static bool match_flung(const TriPiArchProbe *p) {
    if (!p || !p->arch || p->expert_count > 0) return false;
    return arch_eq(p, "flung");
}

static bool match_qwen4(const TriPiArchProbe *p) {
    return arch_eq(p, "qwen4exp");
}

static bool match_gptoss(const TriPiArchProbe *p) {
    return arch_eq(p, "gpt-oss");
}

static bool match_pixellm(const TriPiArchProbe *p) {
    if (!p || !p->arch || p->expert_count > 0) return false;
    return arch_eq(p, "pixellm");
}

static bool match_nemotron_h(const TriPiArchProbe *p) {
    return arch_eq(p, "nemotron_h_moe") || arch_eq(p, "nemotron_h");
}

static bool match_ideogram4(const TriPiArchProbe *p) {
    return arch_eq(p, "ideogram4") || arch_eq(p, "ideogram4-dit");
}

static bool match_moe_family(const TriPiArchProbe *p) {
    if (!p || !p->arch) return false;
    /* Explicitly supported MoE architectures (never wildcard expert_count > 0). */
    if (arch_eq(p, "qwen3moe")     || arch_eq(p, "qwen35moe") ||
        arch_eq(p, "smallthinker") || arch_eq(p, "lfm2moe")   ||
        arch_eq(p, "minicpm5_moe") || arch_eq(p, "zaya1")) {
        return true;
    }
    /* Explicitly supported non-expert hybrid / recurrent / dense-27B architectures
     * routed through tripi_eng_load_moe_family (must not carry routed experts). */
    if (p->expert_count <= 0 &&
        (arch_eq(p, "qwen35")   || arch_eq(p, "lfm3") ||
         arch_eq(p, "nanbeige") || arch_eq(p, "quokka") ||
         arch_eq(p, "muse-glimmer"))) {
        return true;
    }
    return false;
}

static bool match_dense_family(const TriPiArchProbe *p) {
    if (!p || !p->arch || !p->arch[0]) return false;
    if (p->expert_count > 0) return false;
    /* Recognized dense GQA architectures implemented by tripi_eng_load_dense_gqa
     * (positively layout-validated before allocation in tripi_engine_create):
     *   - llama    (NORM RoPE: Llama 1/2/3, SmolLM/SmolLM2, Mistral-7B v0.2/v0.3)
     *   - ernie4_5 (NORM RoPE: ERNIE-4.5 dense)
     *   - qwen3    (NEOX RoPE + optional QK-norm: Qwen3 dense)
     *   - qwen2    (NEOX RoPE: bias-free Qwen2 dense; QKV-biased files rejected at load) */
    return arch_eq(p, "llama")    ||
           arch_eq(p, "ernie4_5") ||
           arch_eq(p, "qwen3")    ||
           arch_eq(p, "qwen2");
}

/* ---- W6a KV default resolvers ---- */

static int32_t resolve_kv_moe_family(const TriPiArchProbe *p) {
    if (!p || !p->arch) return 0;
    if (arch_eq(p, "qwen35moe") || arch_eq(p, "qwen35") ||
        arch_eq(p, "quokka")    || arch_eq(p, "muse-glimmer")) {
        return 1; /* Q8_0 */
    }
    if (arch_eq(p, "qwen3moe") && p->gguf_total_bytes > (10ULL << 30)) {
        return 1; /* Q8_0 for large qwen3moe (>10 GiB) */
    }
    return 0; /* F16 */
}

/* ---- Batchability predicates ---- */

static bool can_batch_moe_family(const TriPiArchProbe *p) {
    if (!p || p->has_stream || p->has_loopres) return false;
    if (p->expert_count > 0) return true;
    return (arch_eq(p, "qwen35") && p->num_loops <= 1);
}

static bool can_batch_qwen4(const TriPiArchProbe *p) {
    return (p && !p->has_stream && !p->has_loopres);
}

static bool can_batch_pixellm(const TriPiArchProbe *p) {
    return (p != NULL);
}

/* ---- Built-in descriptor table (ordered by specificity; no catch-all fallback) ---- */

static const TriPiArchDescriptor g_builtin_descs[] = {
    {
        .name              = "gemma4",
        .family            = REG_FAM_GEMMA4,
        .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_PREFILL_EMBEDS |
                             TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP | TRIPI_CAP_LOGITS |
                             TRIPI_CAP_NPU | TRIPI_CAP_GPU_HEAD,
        .supported_kv_mask = TRIPI_KV_FMT_F16,
        .default_kv_type   = 0,
        .drafter_caps      = TRIPI_DRAFT_CAP_DRAFTER,
        .max_batch         = 8,
        .max_slots         = 8,
        .match             = match_gemma4,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = NULL,
        .load              = NULL,
        .ops               = {0},
    },
    {
        .name              = "flung",
        .family            = REG_FAM_FLUNG,
        .caps              = TRIPI_CAP_LORA | TRIPI_CAP_NPU,
        .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
        .default_kv_type   = 1,
        .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
        .max_batch         = 1,
        .max_slots         = 1,
        .match             = match_flung,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = NULL,
        .load              = NULL,
        .ops               = {0},
    },
    {
        .name              = "qwen4exp",
        .family            = REG_FAM_QWEN4,
        .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_PREFILL_EMBEDS |
                             TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP | TRIPI_CAP_LOGITS |
                             TRIPI_CAP_BATCH_FORWARD | TRIPI_CAP_HEAD_BATCH_ARGMAX |
                             TRIPI_CAP_SAVE_SLOT | TRIPI_CAP_RECURRENT |
                             TRIPI_CAP_LORA | TRIPI_CAP_NPU | TRIPI_CAP_GPU_HEAD |
                             TRIPI_CAP_STREAMING,
        .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
        .default_kv_type   = 1,
        .drafter_caps      = TRIPI_DRAFT_CAP_PLD | TRIPI_DRAFT_CAP_MTP | TRIPI_DRAFT_CAP_DRAFTER,
        .max_batch         = 8,
        .max_slots         = 16,
        .match             = match_qwen4,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = can_batch_qwen4,
        .load              = NULL,
        .ops               = {0},
    },
    {
        .name              = "gpt-oss",
        .family            = REG_FAM_GPTOSS,
        .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP |
                             TRIPI_CAP_LOGITS | TRIPI_CAP_LORA | TRIPI_CAP_STREAMING,
        .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
        .default_kv_type   = 0,
        .drafter_caps      = TRIPI_DRAFT_CAP_PLD | TRIPI_DRAFT_CAP_EAGLE3,
        .max_batch         = 1,
        .max_slots         = 1,
        .match             = match_gptoss,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = NULL,
        .load              = NULL,
        .ops               = {0},
    },
    {
        .name              = "pixellm",
        .family            = REG_FAM_PIXELLM,
        .caps              = TRIPI_CAP_BATCH_FORWARD | TRIPI_CAP_RECURRENT,
        .supported_kv_mask = TRIPI_KV_FMT_NONE,
        .default_kv_type   = 0,
        .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
        .max_batch         = 64,
        .max_slots         = 64,
        .match             = match_pixellm,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = can_batch_pixellm,
        .load              = NULL,
        .ops               = {0},
    },
    {
        .name              = "nemotron_h_moe",
        .family            = REG_FAM_NEMOTRON_H,
        .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP |
                             TRIPI_CAP_LOGITS | TRIPI_CAP_RECURRENT,
        .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
        .default_kv_type   = 1,
        .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
        .max_batch         = 1,
        .max_slots         = 1,
        .match             = match_nemotron_h,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = NULL,
        .load              = tripi_eng_load_nemotron_h,
        .ops               = {
            .destroy   = tripi_eng_nh_ops_destroy,
            .reset     = tripi_eng_nh_ops_reset,
            .prefill   = tripi_eng_nh_ops_prefill,
            .step      = tripi_eng_nh_ops_step,
            .body_step = tripi_eng_nh_ops_body_step,
            .logits    = tripi_eng_nh_ops_logits,
        },
    },
    {
        .name              = "ideogram4",
        .family            = REG_FAM_DENSE,
        .caps              = TRIPI_CAP_STANDALONE,
        .supported_kv_mask = TRIPI_KV_FMT_NONE,
        .default_kv_type   = 0,
        .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
        .max_batch         = 1,
        .max_slots         = 1,
        .match             = match_ideogram4,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = NULL,
        .load              = tripi_eng_load_ideogram4_diag,
        .ops               = {0},
    },
    {
        .name              = "moe",
        .family            = REG_FAM_MOE,
        .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_PREFILL_EMBEDS | TRIPI_CAP_PREFILL_ALL_H |
                             TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP | TRIPI_CAP_LOGITS |
                             TRIPI_CAP_BATCH_FORWARD | TRIPI_CAP_HEAD_BATCH_ARGMAX |
                             TRIPI_CAP_BATCH_MTP_DRAFT | TRIPI_CAP_SAVE_SLOT |
                             TRIPI_CAP_RECURRENT | TRIPI_CAP_LORA | TRIPI_CAP_NPU |
                             TRIPI_CAP_GPU_HEAD | TRIPI_CAP_STREAMING,
        .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
        .default_kv_type   = 0,
        .drafter_caps      = TRIPI_DRAFT_CAP_PLD | TRIPI_DRAFT_CAP_MTP |
                             TRIPI_DRAFT_CAP_DRAFTER | TRIPI_DRAFT_CAP_ZAYA_SF,
        .max_batch         = 8,
        .max_slots         = 16,
        .match             = match_moe_family,
        .resolve_kv_type   = resolve_kv_moe_family,
        .can_batch_probe   = can_batch_moe_family,
        .load              = NULL,
        .ops               = {0},
    },
    {
        .name              = "dense",
        .family            = REG_FAM_DENSE,
        .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_PREFILL_EMBEDS |
                             TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP | TRIPI_CAP_LOGITS |
                             TRIPI_CAP_LORA,
        .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
        .default_kv_type   = 0,
        .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
        .max_batch         = 1,
        .max_slots         = 1,
        .match             = match_dense_family,
        .resolve_kv_type   = NULL,
        .can_batch_probe   = NULL,
        .load              = NULL,
        .ops               = {0},
    },
};

static const size_t g_n_builtins = sizeof(g_builtin_descs) / sizeof(g_builtin_descs[0]);

/* Dynamic custom / synthetic backend registry */
#define TRIPI_REG_MAX_CUSTOM 32

static pthread_mutex_t           g_reg_mu = PTHREAD_MUTEX_INITIALIZER;
static const TriPiArchDescriptor *g_custom_descs[TRIPI_REG_MAX_CUSTOM];
static size_t                    g_n_custom = 0;

int tripi_registry_register(const TriPiArchDescriptor *desc) {
    if (!desc || !desc->name || !desc->name[0]) return TRIPI_OPS_ERR_INVAL;
    pthread_mutex_lock(&g_reg_mu);
    for (size_t i = 0; i < g_n_builtins; i++) {
        if (strcmp(g_builtin_descs[i].name, desc->name) == 0) {
            pthread_mutex_unlock(&g_reg_mu);
            return TRIPI_OPS_ERR_INVAL;
        }
    }
    for (size_t i = 0; i < g_n_custom; i++) {
        if (strcmp(g_custom_descs[i]->name, desc->name) == 0) {
            pthread_mutex_unlock(&g_reg_mu);
            return TRIPI_OPS_ERR_INVAL;
        }
    }
    if (g_n_custom >= TRIPI_REG_MAX_CUSTOM) {
        pthread_mutex_unlock(&g_reg_mu);
        return TRIPI_OPS_ERR_NO_MEMORY;
    }
    g_custom_descs[g_n_custom++] = desc;
    pthread_mutex_unlock(&g_reg_mu);
    return TRIPI_OPS_OK;
}

int tripi_registry_unregister(const char *name) {
    if (!name || !name[0]) return TRIPI_OPS_ERR_INVAL;
    pthread_mutex_lock(&g_reg_mu);
    for (size_t i = 0; i < g_n_custom; i++) {
        if (strcmp(g_custom_descs[i]->name, name) == 0) {
            for (size_t j = i + 1; j < g_n_custom; j++) {
                g_custom_descs[j - 1] = g_custom_descs[j];
            }
            g_custom_descs[--g_n_custom] = NULL;
            pthread_mutex_unlock(&g_reg_mu);
            return TRIPI_OPS_OK;
        }
    }
    pthread_mutex_unlock(&g_reg_mu);
    return TRIPI_OPS_ERR_INVAL;
}

const TriPiArchDescriptor *tripi_registry_find(const TriPiArchProbe *probe) {
    if (!probe || !probe->arch || !probe->arch[0] || probe->expert_count < 0) return NULL;
    /* Check custom / synthetic descriptors first (most recently registered wins). */
    pthread_mutex_lock(&g_reg_mu);
    for (size_t i = g_n_custom; i > 0; i--) {
        const TriPiArchDescriptor *d = g_custom_descs[i - 1];
        if (d && d->match && d->match(probe)) {
            pthread_mutex_unlock(&g_reg_mu);
            return d;
        }
    }
    pthread_mutex_unlock(&g_reg_mu);

    for (size_t i = 0; i < g_n_builtins; i++) {
        if (g_builtin_descs[i].match && g_builtin_descs[i].match(probe)) {
            return &g_builtin_descs[i];
        }
    }
    return NULL;
}

bool tripi_registry_is_builtin(const TriPiArchDescriptor *desc) {
    if (!desc) return false;
    return (desc >= &g_builtin_descs[0] && desc < &g_builtin_descs[g_n_builtins]);
}

const char *tripi_registry_supported_archs_summary(void) {
    return "gemma4, gemma3n, flung, qwen4exp, gpt-oss, pixellm, nemotron_h_moe, nemotron_h, "
           "qwen3moe, qwen35moe, qwen35, smallthinker, lfm2moe, minicpm5_moe, lfm3, nanbeige, "
           "quokka, zaya1, muse-glimmer, llama, ernie4_5, qwen3, qwen2";
}

const TriPiArchDescriptor *tripi_registry_find_by_name(const char *name) {
    if (!name || !name[0]) return NULL;
    pthread_mutex_lock(&g_reg_mu);
    for (size_t i = 0; i < g_n_custom; i++) {
        if (g_custom_descs[i] && strcmp(g_custom_descs[i]->name, name) == 0) {
            const TriPiArchDescriptor *d = g_custom_descs[i];
            pthread_mutex_unlock(&g_reg_mu);
            return d;
        }
    }
    pthread_mutex_unlock(&g_reg_mu);

    for (size_t i = 0; i < g_n_builtins; i++) {
        if (strcmp(g_builtin_descs[i].name, name) == 0) {
            return &g_builtin_descs[i];
        }
    }
    return NULL;
}

size_t tripi_registry_count(void) {
    pthread_mutex_lock(&g_reg_mu);
    size_t total = g_n_builtins + g_n_custom;
    pthread_mutex_unlock(&g_reg_mu);
    return total;
}

const TriPiArchDescriptor *tripi_registry_get(size_t index) {
    if (index < g_n_builtins) return &g_builtin_descs[index];
    pthread_mutex_lock(&g_reg_mu);
    size_t cidx = index - g_n_builtins;
    const TriPiArchDescriptor *d = (cidx < g_n_custom) ? g_custom_descs[cidx] : NULL;
    pthread_mutex_unlock(&g_reg_mu);
    return d;
}

int32_t tripi_registry_resolve_kv_type(const TriPiArchDescriptor *desc, const TriPiArchProbe *probe) {
    if (!desc) return 0;
    if (desc->resolve_kv_type) return desc->resolve_kv_type(probe);
    return desc->default_kv_type;
}

bool tripi_registry_kv_supported(const TriPiArchDescriptor *desc, int32_t kv_type) {
    if (!desc) return false;
    if (kv_type == 0) return (desc->supported_kv_mask & TRIPI_KV_FMT_F16) != 0;
    if (kv_type == 1) return (desc->supported_kv_mask & TRIPI_KV_FMT_Q8_0) != 0;
    return false;
}

bool tripi_registry_can_batch(const TriPiArchDescriptor *desc, const TriPiArchProbe *probe) {
    if (!desc || (desc->caps & TRIPI_CAP_BATCH_FORWARD) == 0 || desc->max_batch <= 1) return false;
    if (desc->can_batch_probe) return desc->can_batch_probe(probe);
    return true;
}

/* ---- Coarse operations facade dispatch ---- */

void tripi_ops_destroy(const TriPiBackendOps *ops, void *ctx) {
    if (ops && ops->destroy) ops->destroy(ctx);
}

void tripi_ops_reset(const TriPiBackendOps *ops, void *ctx) {
    if (ops && ops->reset) ops->reset(ctx);
}

int tripi_ops_prefill(const TriPiBackendOps *ops, void *ctx,
                      const int32_t *ids, const float *embeds_opt,
                      int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    if (!ops || !ids || n <= 0) return TRIPI_OPS_ERR_INVAL;
    if (!ops->prefill) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->prefill(ctx, ids, embeds_opt, n, pos0, do_head, out_h, out_tok);
}

int tripi_ops_prefill_all_h(const TriPiBackendOps *ops, void *ctx,
                            const int32_t *ids, int n, int pos0, float *out_all_h) {
    if (!ops || !ids || n <= 0 || !out_all_h) return TRIPI_OPS_ERR_INVAL;
    if (!ops->prefill_all_h) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->prefill_all_h(ctx, ids, n, pos0, out_all_h);
}

int tripi_ops_step(const TriPiBackendOps *ops, void *ctx,
                   int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    if (!ops) return TRIPI_OPS_ERR_INVAL;
    if (!ops->step) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->step(ctx, tok, pos, out_h, out_tok);
}

int tripi_ops_body_step(const TriPiBackendOps *ops, void *ctx,
                        int32_t tok, int pos, float *out_h) {
    if (!ops) return TRIPI_OPS_ERR_INVAL;
    if (!ops->body_step) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->body_step(ctx, tok, pos, out_h);
}

int tripi_ops_logits(const TriPiBackendOps *ops, void *ctx,
                     const float *h, float *out_logits) {
    if (!ops || !h || !out_logits) return TRIPI_OPS_ERR_INVAL;
    if (!ops->logits) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->logits(ctx, h, out_logits);
}

int tripi_ops_batch_forward(const TriPiBackendOps *ops, void *ctx,
                            int B, const int *slot_ids, const int *pos0s,
                            const int *lens, const int32_t *flat_ids, int is_verify,
                            int32_t *out_argmax_opt, float *out_h_final_opt) {
    if (!ops || B <= 0 || !slot_ids || !pos0s || !lens || !flat_ids) return TRIPI_OPS_ERR_INVAL;
    if (!ops->batch_forward) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->batch_forward(ctx, B, slot_ids, pos0s, lens, flat_ids, is_verify,
                              out_argmax_opt, out_h_final_opt);
}

int tripi_ops_head_batch_argmax(const TriPiBackendOps *ops, void *ctx,
                                const float *h_rows, int M_tok, int32_t *out_ids) {
    if (!ops || !h_rows || M_tok <= 0 || !out_ids) return TRIPI_OPS_ERR_INVAL;
    if (!ops->head_batch_argmax) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->head_batch_argmax(ctx, h_rows, M_tok, out_ids);
}

int tripi_ops_batch_mtp_draft(const TriPiBackendOps *ops, void *ctx,
                              int B, const int *slot_ids, const float *last_h,
                              const int32_t *last_toks, int k,
                              int32_t *out_drafts, int *out_n_drafts) {
    if (!ops || B <= 0 || !slot_ids || !last_h || !last_toks || k <= 0 ||
        !out_drafts || !out_n_drafts) {
        return TRIPI_OPS_ERR_INVAL;
    }
    if (!ops->batch_mtp_draft) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->batch_mtp_draft(ctx, B, slot_ids, last_h, last_toks, k, out_drafts, out_n_drafts);
}

int tripi_ops_save_live_slot(const TriPiBackendOps *ops, void *ctx, int slot_id, int n_pos) {
    if (!ops || slot_id < 0 || n_pos < 0) return TRIPI_OPS_ERR_INVAL;
    if (!ops->save_live_slot) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->save_live_slot(ctx, slot_id, n_pos);
}

int tripi_ops_verify_batch(const TriPiBackendOps *ops, void *ctx,
                           const int32_t *toks, int m_ver, int pos,
                           int32_t *out_ids, float *out_h_all) {
    if (!ops || !toks || m_ver <= 0) return TRIPI_OPS_ERR_INVAL;
    if (!ops->verify_batch) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->verify_batch(ctx, toks, m_ver, pos, out_ids, out_h_all);
}

int tripi_ops_checkpoint_save(const TriPiBackendOps *ops, void *ctx,
                              int slot_id, void *buf, size_t cap, size_t *out_len) {
    if (!ops || slot_id < 0 || !out_len) return TRIPI_OPS_ERR_INVAL;
    if (!ops->checkpoint_save) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->checkpoint_save(ctx, slot_id, buf, cap, out_len);
}

int tripi_ops_checkpoint_load(const TriPiBackendOps *ops, void *ctx,
                              int slot_id, const void *buf, size_t len) {
    if (!ops || slot_id < 0 || (!buf && len > 0)) return TRIPI_OPS_ERR_INVAL;
    if (!ops->checkpoint_load) return TRIPI_OPS_ERR_UNSUPPORTED;
    return ops->checkpoint_load(ctx, slot_id, buf, len);
}
