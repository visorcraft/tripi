/*
 * test_registry.c - R7 model registry, W6a KV defaults, coarse ops facade,
 *                   synthetic backend conformance, and typed config precedence tests.
 */
#define _GNU_SOURCE
#include "tripi_config.h"
#include "tripi_engine_c.h"
#include "tripi_registry.h"

#ifdef TRIPI_TEST_REGISTRY_STANDALONE
#include <stdio.h>
#define EXPECT(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        return -1; \
    } \
} while (0)
#else
#include "test_harness.h"
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Full-featured synthetic backend ---- */

#define SYN_MAX_SLOTS 4
#define SYN_H         8
#define SYN_VOCAB     32

typedef struct {
    int32_t slot_pos[SYN_MAX_SLOTS];
    int32_t slot_state[SYN_MAX_SLOTS];
    int32_t live_pos;
    int32_t live_state;
    int     resets;
    int     destroys;
    int     prefills;
    int     steps;
    int     batches;
    int     ckpt_saves;
    int     ckpt_loads;
} SynBackend;

typedef struct {
    uint32_t magic;
    int32_t  slot_pos;
    int32_t  slot_state;
} SynCkptWire;

#define SYN_CKPT_MAGIC 0x53594E43u

static void syn_destroy(void *ctx) {
    SynBackend *b = (SynBackend *)ctx;
    if (b) b->destroys++;
}

static void syn_reset(void *ctx) {
    SynBackend *b = (SynBackend *)ctx;
    if (!b) return;
    b->live_pos = 0;
    b->live_state = 0;
    b->resets++;
}

static int syn_prefill(void *ctx, const int32_t *ids, const float *embeds_opt,
                       int n, int pos0, bool do_head, float *out_h, int32_t *out_tok) {
    SynBackend *b = (SynBackend *)ctx;
    if (!b || !ids || n <= 0) return TRIPI_OPS_ERR_INVAL;
    if (pos0 == 0) b->live_state = 0;
    int32_t acc = b->live_state;
    for (int i = 0; i < n; i++) {
        acc = (acc * 7 + ids[i] + (pos0 + i + 1)) % SYN_VOCAB;
        if (acc < 0) acc += SYN_VOCAB;
    }
    if (embeds_opt) {
        acc = (acc + (int32_t)lroundf(embeds_opt[0])) % SYN_VOCAB;
        if (acc < 0) acc += SYN_VOCAB;
    }
    b->live_pos   = pos0 + n;
    b->live_state = acc;
    b->prefills++;
    if (out_h) {
        for (int j = 0; j < SYN_H; j++) out_h[j] = (float)(acc + j);
    }
    if (out_tok) *out_tok = do_head ? ((acc + 1) % SYN_VOCAB) : -1;
    return TRIPI_OPS_OK;
}

static int syn_step(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok) {
    SynBackend *b = (SynBackend *)ctx;
    if (!b) return TRIPI_OPS_ERR_INVAL;
    int32_t acc = (b->live_state * 3 + tok + pos + 1) % SYN_VOCAB;
    if (acc < 0) acc += SYN_VOCAB;
    b->live_pos   = pos + 1;
    b->live_state = acc;
    b->steps++;
    if (out_h) {
        for (int j = 0; j < SYN_H; j++) out_h[j] = (float)(acc + j);
    }
    if (out_tok) *out_tok = (acc + 2) % SYN_VOCAB;
    return TRIPI_OPS_OK;
}

static int syn_body_step(void *ctx, int32_t tok, int pos, float *out_h) {
    return syn_step(ctx, tok, pos, out_h, NULL);
}

static int syn_logits(void *ctx, const float *h, float *out_logits) {
    SynBackend *b = (SynBackend *)ctx;
    if (!b || !h || !out_logits) return TRIPI_OPS_ERR_INVAL;
    int target = ((int)lroundf(h[0]) + 2) % SYN_VOCAB;
    if (target < 0) target += SYN_VOCAB;
    for (int v = 0; v < SYN_VOCAB; v++) {
        out_logits[v] = (v == target) ? 10.0f : -1.0f;
    }
    return TRIPI_OPS_OK;
}

static int syn_save_slot(void *ctx, int slot_id, int n_pos) {
    SynBackend *b = (SynBackend *)ctx;
    if (!b || slot_id < 0 || slot_id >= SYN_MAX_SLOTS || n_pos < 0) return TRIPI_OPS_ERR_INVAL;
    b->slot_pos[slot_id]   = n_pos;
    b->slot_state[slot_id] = b->live_state;
    return TRIPI_OPS_OK;
}

static int syn_batch_forward(void *ctx, int B, const int *slot_ids, const int *pos0s,
                             const int *lens, const int32_t *flat_ids, int is_verify,
                             int32_t *out_argmax_opt, float *out_h_final_opt) {
    (void)is_verify;
    SynBackend *b = (SynBackend *)ctx;
    if (!b || B <= 0 || B > SYN_MAX_SLOTS) return TRIPI_OPS_ERR_INVAL;
    int off = 0;
    for (int i = 0; i < B; i++) {
        int sid = slot_ids[i];
        if (sid < 0 || sid >= SYN_MAX_SLOTS || lens[i] <= 0) return TRIPI_OPS_ERR_INVAL;
        int32_t acc = (pos0s[i] == 0) ? 0 : b->slot_state[sid];
        for (int t = 0; t < lens[i]; t++) {
            acc = (acc * 3 + flat_ids[off + t] + pos0s[i] + t + 1) % SYN_VOCAB;
            if (acc < 0) acc += SYN_VOCAB;
            if (out_argmax_opt) out_argmax_opt[off + t] = (acc + 2) % SYN_VOCAB;
            if (out_h_final_opt) {
                for (int j = 0; j < SYN_H; j++) {
                    out_h_final_opt[(size_t)(off + t) * SYN_H + (size_t)j] = (float)(acc + j);
                }
            }
        }
        b->slot_pos[sid]   = pos0s[i] + lens[i];
        b->slot_state[sid] = acc;
        off += lens[i];
    }
    b->batches++;
    return TRIPI_OPS_OK;
}

static int syn_head_batch_argmax(void *ctx, const float *h_rows, int M_tok, int32_t *out_ids) {
    (void)ctx;
    if (!h_rows || M_tok <= 0 || !out_ids) return TRIPI_OPS_ERR_INVAL;
    for (int m = 0; m < M_tok; m++) {
        int v = ((int)lroundf(h_rows[(size_t)m * SYN_H]) + 2) % SYN_VOCAB;
        if (v < 0) v += SYN_VOCAB;
        out_ids[m] = v;
    }
    return TRIPI_OPS_OK;
}

static int syn_ckpt_save(void *ctx, int slot_id, void *buf, size_t cap, size_t *out_len) {
    SynBackend *b = (SynBackend *)ctx;
    if (!b || slot_id < 0 || slot_id >= SYN_MAX_SLOTS || !out_len) return TRIPI_OPS_ERR_INVAL;
    *out_len = sizeof(SynCkptWire);
    if (!buf) return TRIPI_OPS_OK;
    if (cap < sizeof(SynCkptWire)) return TRIPI_OPS_ERR_NO_MEMORY;
    SynCkptWire w = {
        .magic      = SYN_CKPT_MAGIC,
        .slot_pos   = b->slot_pos[slot_id],
        .slot_state = b->slot_state[slot_id],
    };
    memcpy(buf, &w, sizeof(w));
    b->ckpt_saves++;
    return TRIPI_OPS_OK;
}

static int syn_ckpt_load(void *ctx, int slot_id, const void *buf, size_t len) {
    SynBackend *b = (SynBackend *)ctx;
    if (!b || slot_id < 0 || slot_id >= SYN_MAX_SLOTS || !buf || len != sizeof(SynCkptWire)) {
        return TRIPI_OPS_ERR_INVAL;
    }
    SynCkptWire w;
    memcpy(&w, buf, sizeof(w));
    if (w.magic != SYN_CKPT_MAGIC) return TRIPI_OPS_ERR_BACKEND;
    b->slot_pos[slot_id]   = w.slot_pos;
    b->slot_state[slot_id] = w.slot_state;
    b->ckpt_loads++;
    return TRIPI_OPS_OK;
}

static bool match_syn_full(const TriPiArchProbe *p) {
    return (p && p->arch && strcmp(p->arch, "synthetic-full") == 0);
}

static bool match_syn_minimal(const TriPiArchProbe *p) {
    return (p && p->arch && strcmp(p->arch, "synthetic-minimal") == 0);
}

static const TriPiArchDescriptor g_syn_full_desc = {
    .name              = "synthetic-full",
    .family            = 100,
    .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_PREFILL_EMBEDS |
                         TRIPI_CAP_STEP | TRIPI_CAP_BODY_STEP | TRIPI_CAP_LOGITS |
                         TRIPI_CAP_BATCH_FORWARD | TRIPI_CAP_HEAD_BATCH_ARGMAX |
                         TRIPI_CAP_SAVE_SLOT | TRIPI_CAP_CHECKPOINT | TRIPI_CAP_SYNTHETIC,
    .supported_kv_mask = TRIPI_KV_FMT_F16 | TRIPI_KV_FMT_Q8_0,
    .default_kv_type   = 1,
    .drafter_caps      = TRIPI_DRAFT_CAP_PLD,
    .max_batch         = SYN_MAX_SLOTS,
    .max_slots         = SYN_MAX_SLOTS,
    .match             = match_syn_full,
    .ops               = {
        .destroy           = syn_destroy,
        .reset             = syn_reset,
        .prefill           = syn_prefill,
        .step              = syn_step,
        .body_step         = syn_body_step,
        .logits            = syn_logits,
        .batch_forward     = syn_batch_forward,
        .head_batch_argmax = syn_head_batch_argmax,
        .save_live_slot    = syn_save_slot,
        .checkpoint_save   = syn_ckpt_save,
        .checkpoint_load   = syn_ckpt_load,
    },
};

/* Minimal synthetic backend: only prefill & step; batch/checkpoint/logits/all_h unsupported */
static const TriPiArchDescriptor g_syn_minimal_desc = {
    .name              = "synthetic-minimal",
    .family            = 101,
    .caps              = TRIPI_CAP_PREFILL | TRIPI_CAP_STEP | TRIPI_CAP_SYNTHETIC,
    .supported_kv_mask = TRIPI_KV_FMT_F16,
    .default_kv_type   = 0,
    .drafter_caps      = TRIPI_DRAFT_CAP_NONE,
    .max_batch         = 1,
    .max_slots         = 1,
    .match             = match_syn_minimal,
    .ops               = {
        .destroy = syn_destroy,
        .prefill = syn_prefill,
        .step    = syn_step,
    },
};

/* ---- Helpers for env save/restore ---- */

static void env_save(const char *k, char *buf, size_t cap, bool *had) {
    const char *v = getenv(k);
    if (v) {
        *had = true;
        snprintf(buf, cap, "%s", v);
    } else {
        *had = false;
        buf[0] = '\0';
    }
}

static void env_restore(const char *k, const char *buf, bool had) {
    if (had) setenv(k, buf, 1);
    else unsetenv(k);
}

int test_registry_conformance(void) {
    /* 1. Built-in registry lookup + W6a KV defaults + batch/slot limits */
    {
        TriPiArchProbe p;
        const TriPiArchDescriptor *d;

        memset(&p, 0, sizeof(p));
        p.arch = "qwen35";
        d = tripi_registry_find(&p);
        EXPECT(d != NULL && strcmp(d->name, "moe") == 0, "qwen35 should match moe descriptor");
        EXPECT(tripi_registry_resolve_kv_type(d, &p) == 1, "W6a: qwen35 default KV must be Q8_0 (1)");
        EXPECT(tripi_registry_kv_supported(d, 0) && tripi_registry_kv_supported(d, 1),
               "W6a: moe must support F16 and Q8_0");
        EXPECT(tripi_registry_can_batch(d, &p), "qwen35 non-looping must be batchable");
        p.has_loopres = true;
        EXPECT(!tripi_registry_can_batch(d, &p), "qwen35 loopres must not be batchable");

        memset(&p, 0, sizeof(p));
        p.arch = "qwen3moe";
        p.gguf_total_bytes = 4ULL << 30;
        d = tripi_registry_find(&p);
        EXPECT(d != NULL && tripi_registry_resolve_kv_type(d, &p) == 0,
               "W6a: small qwen3moe (<=10GiB) default KV must be F16");
        p.gguf_total_bytes = 16ULL << 30;
        EXPECT(tripi_registry_resolve_kv_type(d, &p) == 1,
               "W6a: large qwen3moe (>10GiB) default KV must be Q8_0");

        memset(&p, 0, sizeof(p));
        p.arch = "gemma4";
        d = tripi_registry_find(&p);
        EXPECT(d != NULL && strcmp(d->name, "gemma4") == 0, "gemma4 descriptor mismatch");
        EXPECT(tripi_registry_resolve_kv_type(d, &p) == 0, "W6a: gemma4 default KV must be F16");
        EXPECT(tripi_registry_kv_supported(d, 0) && !tripi_registry_kv_supported(d, 1),
               "W6a: gemma4 currently supports F16 only");

        memset(&p, 0, sizeof(p));
        p.arch = "qwen4exp";
        d = tripi_registry_find(&p);
        EXPECT(d != NULL && strcmp(d->name, "qwen4exp") == 0, "qwen4exp descriptor mismatch");
        EXPECT(tripi_registry_resolve_kv_type(d, &p) == 1, "W6a: qwen4exp default KV must be Q8_0");
        EXPECT(d->max_batch == 8 && d->max_slots == 16, "qwen4exp batch/slot limits");

        memset(&p, 0, sizeof(p));
        p.arch = "pixellm";
        d = tripi_registry_find(&p);
        EXPECT(d != NULL && d->max_batch == 64 && d->max_slots == 64, "pixellm B=64 limits");

        memset(&p, 0, sizeof(p));
        p.arch = "gpt-oss";
        d = tripi_registry_find(&p);
        EXPECT(d != NULL && (d->drafter_caps & TRIPI_DRAFT_CAP_EAGLE3) != 0, "gpt-oss Eagle3 cap");

        memset(&p, 0, sizeof(p));
        p.arch = "llama";
        d = tripi_registry_find(&p);
        EXPECT(d != NULL && strcmp(d->name, "dense") == 0, "llama matches dense descriptor");
        EXPECT(tripi_registry_resolve_kv_type(d, &p) == 0, "W6a: dense default KV must be F16");
        EXPECT(tripi_registry_is_builtin(d), "dense must report builtin");
        EXPECT(tripi_registry_supported_archs_summary() != NULL &&
               strstr(tripi_registry_supported_archs_summary(), "llama") != NULL,
               "supported archs summary lists llama");

        /* E1: All recognized built-in architectures and aliases retain exact routing */
        static const struct {
            const char *arch;
            int32_t     ne;
            const char *want_desc;
        } kKnown[] = {
            { "gemma4",         0,   "gemma4" },
            { "gemma3n",        0,   "gemma4" },
            { "flung",          0,   "flung" },
            { "qwen4exp",       256, "qwen4exp" },
            { "gpt-oss",        128, "gpt-oss" },
            { "pixellm",        0,   "pixellm" },
            { "nemotron_h_moe", 128, "nemotron_h_moe" },
            { "nemotron_h",     0,   "nemotron_h_moe" },
            { "ideogram4",      0,   "ideogram4" },
            { "ideogram4-dit",  0,   "ideogram4" },
            { "qwen3moe",       128, "moe" },
            { "qwen35moe",      256, "moe" },
            { "smallthinker",   32,  "moe" },
            { "lfm2moe",        32,  "moe" },
            { "minicpm5_moe",   128, "moe" },
            { "zaya1",          16,  "moe" },
            { "qwen35",         0,   "moe" },
            { "lfm3",           0,   "moe" },
            { "nanbeige",       0,   "moe" },
            { "quokka",         0,   "moe" },
            { "muse-glimmer",   0,   "moe" },
            { "llama",          0,   "dense" },
            { "ernie4_5",       0,   "dense" },
            { "qwen3",          0,   "dense" },
            { "qwen2",          0,   "dense" },
        };
        for (size_t i = 0; i < sizeof(kKnown) / sizeof(kKnown[0]); i++) {
            memset(&p, 0, sizeof(p));
            p.arch         = kKnown[i].arch;
            p.expert_count = kKnown[i].ne;
            d = tripi_registry_find(&p);
            EXPECT(d != NULL && strcmp(d->name, kKnown[i].want_desc) == 0,
                   "E1 known arch '%s' (NE=%d) expected '%s'",
                   kKnown[i].arch, kKnown[i].ne, kKnown[i].want_desc);
            EXPECT(tripi_registry_is_builtin(d), "known arch '%s' must be builtin", kKnown[i].arch);
        }

        /* E1: Missing, unknown, ambiguous, and unknown expert architectures MUST return NULL */
        EXPECT(tripi_registry_find(NULL) == NULL, "NULL probe must return NULL");
        static const struct {
            const char *arch;
            int32_t     ne;
        } kRejected[] = {
            { NULL,           0  },
            { "",             0  },
            { "llama",       -1  },
            { "qwen3moe",    -1  },
            { "unknown_arch", 0  },
            { "bert",         0  },
            { "nomic-bert",   0  },
            { "mamba",        0  },
            { "rwkv6",        0  },
            { "gemma",        0  },
            { "gemma2",       0  },
            { "gemma3",       0  },
            { "phi2",         0  },
            { "phi3",         0  },
            { "mistral",      0  },
            { "mistral3",     0  },
            { "smollm3",      0  },
            { "deepseek",     0  },
            { "lfm2",         0  },
            { "olmo2",        0  },
            { "granite",      0  },
            { "command-r",    0  },
            { "glm4",         0  },
            { "starcoder2",   0  },
            { "LLAMA",        0  },
            { "muse_glimmer", 0  },
            /* Unknown MoE architectures (must NOT match wildcard expert_count > 0) */
            { "deepseek2",    64 },
            { "qwen2moe",     60 },
            { "mixtral",      8  },
            { "unknown_moe",  16 },
            { "phimoe",       16 },
            { "olmoe",        64 },
            { "glm4moe",      128 },
            /* Known non-MoE archs carrying unexpected routed experts */
            { "llama",        8  },
            { "ernie4_5",     8  },
            { "qwen3",        8  },
            { "qwen2",        8  },
            { "qwen35",       8  },
            { "lfm3",         8  },
            { "nanbeige",     4  },
            { "quokka",       4  },
            { "muse-glimmer", 4  },
            { "gemma4",       4  },
            { "flung",        4  },
            { "pixellm",      4  },
        };
        for (size_t i = 0; i < sizeof(kRejected) / sizeof(kRejected[0]); i++) {
            memset(&p, 0, sizeof(p));
            p.arch         = kRejected[i].arch;
            p.expert_count = kRejected[i].ne;
            d = tripi_registry_find(&p);
            EXPECT(d == NULL, "E1 rejected arch='%s' (NE=%d) must return NULL (got '%s')",
                   kRejected[i].arch ? kRejected[i].arch : "(null)",
                   kRejected[i].ne, d ? d->name : "(null)");
        }
        EXPECT(!tripi_registry_is_builtin(NULL), "NULL is not builtin");
    }

    /* 2. Dynamic synthetic backend registration + duplicate rejection */
    size_t base_count = tripi_registry_count();
    EXPECT(tripi_registry_register(&g_syn_full_desc) == 0, "register synthetic-full");
    EXPECT(tripi_registry_register(&g_syn_full_desc) != 0, "duplicate register must fail");
    EXPECT(tripi_registry_register(&g_syn_minimal_desc) == 0, "register synthetic-minimal");
    EXPECT(tripi_registry_count() == base_count + 2, "registry count after custom register");

    TriPiArchProbe sp = { .arch = "synthetic-full" };
    const TriPiArchDescriptor *fd = tripi_registry_find(&sp);
    EXPECT(fd == &g_syn_full_desc, "lookup synthetic-full failed");
    EXPECT(!tripi_registry_is_builtin(fd), "custom dynamic descriptor must not report builtin");

    /* 3. Full synthetic backend conformance via TriPiEngine facade */
    {
        SynBackend syn;
        memset(&syn, 0, sizeof(syn));
        TriPiEngineInfo einfo;
        memset(&einfo, 0, sizeof(einfo));
        einfo.family = (TriPiModelFamily)fd->family;
        snprintf(einfo.arch, sizeof(einfo.arch), "synthetic-full");
        einfo.H     = SYN_H;
        einfo.vocab = SYN_VOCAB;
        einfo.tmax  = 128;

        TriPiEngineConfig ecfg;
        tripi_engine_config_default(&ecfg);
        ecfg.kv_type = -1; /* auto -> should resolve to descriptor default (1 = Q8_0) */

        TriPiEngine *eng = tripi_engine_create_synthetic(fd, &syn, &einfo, &ecfg);
        EXPECT(eng != NULL, "tripi_engine_create_synthetic failed");
        EXPECT(tripi_engine_descriptor(eng) == fd, "engine descriptor getter");

        TriPiEngineInfo got_info;
        tripi_engine_info(eng, &got_info);
        EXPECT(got_info.kv_type == 1, "synthetic auto kv_type should resolve to descriptor default Q8_0");
        EXPECT(got_info.can_batch, "synthetic-full should be batchable");

        /* Prefill + decode step + logits */
        int32_t prompt[3] = { 2, 5, 9 };
        float h[SYN_H];
        int32_t tok = -1;
        EXPECT(tripi_engine_prefill_ex(eng, prompt, 3, 0, true, h, &tok) == 0 && tok >= 0,
               "synthetic prefill_ex failed");
        EXPECT(syn.prefills == 1 && syn.live_pos == 3, "synthetic prefill state");

        int32_t nt = -1;
        EXPECT(tripi_engine_step_ex(eng, tok, 3, h, &nt) == 0 && nt >= 0, "synthetic step_ex failed");
        EXPECT(syn.steps == 1 && syn.live_pos == 4, "synthetic step state");

        float logits[SYN_VOCAB];
        EXPECT(tripi_engine_logits(eng, h, logits) == 0, "synthetic logits failed");
        int best_v = 0;
        for (int v = 1; v < SYN_VOCAB; v++) {
            if (logits[v] > logits[best_v]) best_v = v;
        }
        EXPECT(best_v == nt, "synthetic logits argmax must match step_ex token");

        /* Save live slot + partial batch forward (B=2 with different lengths) */
        EXPECT(tripi_engine_save_live_slot(eng, 0, 4) == 0, "synthetic save_live_slot");
        int slots[2] = { 0, 1 };
        int pos0s[2] = { 4, 0 };
        int lens[2]  = { 1, 2 }; /* partial / uneven batch */
        int32_t flat_ids[3] = { nt, 4, 7 };
        int32_t out_arg[3]  = { -1, -1, -1 };
        float   out_h[3 * SYN_H];
        EXPECT(tripi_engine_batch_forward(eng, 2, slots, pos0s, lens, flat_ids, 0, out_arg, out_h) == 0,
               "synthetic batch_forward failed");
        EXPECT(syn.batches == 1 && syn.slot_pos[0] == 5 && syn.slot_pos[1] == 2,
               "synthetic partial batch slot positions");

        int32_t head_ids[3] = { -1, -1, -1 };
        EXPECT(tripi_engine_head_batch_argmax(eng, out_h, 3, head_ids) == 0, "head_batch_argmax");
        for (int i = 0; i < 3; i++) {
            EXPECT(head_ids[i] == out_arg[i], "head_batch_argmax parity");
        }

        /* Checkpoint size query + save + corrupt/mutate + restore */
        size_t ck_len = 0;
        EXPECT(tripi_engine_checkpoint_save(eng, 0, NULL, 0, &ck_len) == 0 && ck_len == sizeof(SynCkptWire),
               "checkpoint size query");
        uint8_t ck_buf[64];
        EXPECT(tripi_engine_checkpoint_save(eng, 0, ck_buf, sizeof(ck_buf), &ck_len) == 0,
               "checkpoint save");
        int32_t saved_pos = syn.slot_pos[0];
        int32_t saved_st  = syn.slot_state[0];
        syn.slot_pos[0]   = 99;
        syn.slot_state[0] = 0;
        EXPECT(tripi_engine_checkpoint_load(eng, 0, ck_buf, ck_len) == 0, "checkpoint load");
        EXPECT(syn.slot_pos[0] == saved_pos && syn.slot_state[0] == saved_st,
               "checkpoint restore state mismatch");
        EXPECT(syn.ckpt_saves == 1 && syn.ckpt_loads == 1, "checkpoint counters");

        /* Reset & destroy */
        tripi_engine_reset(eng);
        EXPECT(syn.resets == 1 && syn.live_pos == 0, "synthetic reset");
        tripi_engine_destroy(eng);
        EXPECT(syn.destroys == 1, "synthetic destroy");
    }

    /* 4. Minimal synthetic backend: unsupported-op error conformance */
    {
        SynBackend syn;
        memset(&syn, 0, sizeof(syn));
        TriPiEngineInfo einfo;
        memset(&einfo, 0, sizeof(einfo));
        einfo.H     = SYN_H;
        einfo.vocab = SYN_VOCAB;
        einfo.tmax  = 64;

        TriPiEngine *eng = tripi_engine_create_synthetic(&g_syn_minimal_desc, &syn, &einfo, NULL);
        EXPECT(eng != NULL, "create minimal synthetic engine");

        int32_t ids[2] = { 1, 2 };
        int32_t tok = -1;
        EXPECT(tripi_engine_prefill_ex(eng, ids, 2, 0, true, NULL, &tok) == 0, "minimal prefill");
        EXPECT(tripi_engine_step_ex(eng, tok, 2, NULL, &tok) == 0, "minimal step");

        /* Unsupported ops must fail cleanly with TRIPI_OPS_ERR_UNSUPPORTED (or -1 for non-batchable) */
        float h[SYN_H] = {0};
        float logits[SYN_VOCAB] = {0};
        EXPECT(tripi_engine_body_step_ex(eng, 1, 3, h) == TRIPI_OPS_ERR_UNSUPPORTED,
               "minimal body_step must return UNSUPPORTED");
        EXPECT(tripi_engine_logits(eng, h, logits) == TRIPI_OPS_ERR_UNSUPPORTED,
               "minimal logits must return UNSUPPORTED");
        EXPECT(tripi_engine_save_live_slot(eng, 0, 2) == TRIPI_OPS_ERR_UNSUPPORTED,
               "minimal save_live_slot must return UNSUPPORTED");
        size_t ck_len = 0;
        EXPECT(tripi_engine_checkpoint_save(eng, 0, NULL, 0, &ck_len) == TRIPI_OPS_ERR_UNSUPPORTED,
               "minimal checkpoint_save must return UNSUPPORTED");
        EXPECT(tripi_engine_checkpoint_load(eng, 0, h, sizeof(h)) == TRIPI_OPS_ERR_UNSUPPORTED,
               "minimal checkpoint_load must return UNSUPPORTED");
        int s = 0, p0 = 0, l = 1;
        EXPECT(tripi_engine_batch_forward(eng, 1, &s, &p0, &l, ids, 0, NULL, NULL) < 0,
               "minimal batch_forward must fail");

        tripi_engine_destroy(eng);
        EXPECT(syn.destroys == 1, "minimal destroy");
    }

    EXPECT(tripi_registry_unregister("synthetic-full") == 0, "unregister synthetic-full");
    EXPECT(tripi_registry_unregister("synthetic-minimal") == 0, "unregister synthetic-minimal");
    EXPECT(tripi_registry_count() == base_count, "registry count restored");

    /* 5. Typed config precedence: explicit API/CLI > env > arch default */
    {
        char sv_kv[64], sv_nt[64], sv_sg[64], sv_spv[256];
        bool h_kv, h_nt, h_sg, h_spv;
        env_save("TRIPI_KV_TYPE", sv_kv, sizeof(sv_kv), &h_kv);
        env_save("TRIPI_N_THREADS", sv_nt, sizeof(sv_nt), &h_nt);
        env_save("TRIPI_SPEC_GATE", sv_sg, sizeof(sv_sg), &h_sg);
        env_save("TRIPI_SPV_DIR", sv_spv, sizeof(sv_spv), &h_spv);

        setenv("TRIPI_KV_TYPE", "0", 1);
        setenv("TRIPI_N_THREADS", "6", 1);
        setenv("TRIPI_SPEC_GATE", "0", 1);
        setenv("TRIPI_SPV_DIR", "/env/shaders", 1);

        /* Env beats arch default (arch default = 1) */
        TriPiResolvedConfig rc;
        tripi_config_resolve_all(NULL, NULL, 1, NULL, &rc);
        EXPECT(rc.initialized, "resolved config initialized");
        EXPECT(rc.model.kv_type == 0 && rc.model.src_kv_type == TRIPI_CFG_SRC_ENV,
               "env KV_TYPE must beat arch default");
        EXPECT(rc.model.n_threads == 6 && rc.model.src_n_threads == TRIPI_CFG_SRC_ENV,
               "env N_THREADS must apply");
        EXPECT(!rc.request.spec_gate && rc.request.src_spec_gate == TRIPI_CFG_SRC_ENV,
               "env SPEC_GATE=0 must apply");
        EXPECT(strcmp(rc.runtime.spv_dir, "/env/shaders") == 0 &&
               rc.runtime.src_spv_dir == TRIPI_CFG_SRC_ENV,
               "env SPV_DIR must apply");

        /* Explicit API/CLI values MUST beat env */
        TriPiConfigModelInput minp = {
            .n_threads     = 8,
            .tmax          = 8192,
            .kv_type       = 1,
            .kv_window     = 2048,
            .kv_sinks      = 64,
            .gpu_head_frac = 0.25f,
            .spv_dir       = "/explicit/shaders",
        };
        TriPiConfigRequestInput rinp = {
            .spec_gate       = 1,
            .spec_profile    = 1,
            .zaya_sf         = 0,
            .g4_tail_aux     = 64,
            .eagle3_stream_k = 2,
            .has_stream      = true,
        };
        tripi_config_resolve_all(NULL, &minp, 0, &rinp, &rc);
        EXPECT(rc.model.kv_type == 1 && rc.model.src_kv_type == TRIPI_CFG_SRC_EXPLICIT,
               "explicit kv_type must beat env");
        EXPECT(rc.model.n_threads == 8 && rc.model.src_n_threads == TRIPI_CFG_SRC_EXPLICIT,
               "explicit n_threads must beat env");
        EXPECT(rc.request.spec_gate && rc.request.src_spec_gate == TRIPI_CFG_SRC_EXPLICIT,
               "explicit spec_gate must beat env");
        EXPECT(strcmp(rc.runtime.spv_dir, "/explicit/shaders") == 0 &&
               rc.runtime.src_spv_dir == TRIPI_CFG_SRC_EXPLICIT,
               "explicit spv_dir must beat env");

        /* JSON formatting check */
        char jbuf[1024];
        size_t jlen = tripi_config_format_json(&rc, jbuf, sizeof(jbuf));
        EXPECT(jlen > 20 && jbuf[0] == '{' && jbuf[jlen - 1] == '}', "resolved config JSON braces");
        EXPECT(strstr(jbuf, "\"kv_type\":\"q8_0\"") != NULL, "JSON kv_type");
        EXPECT(strstr(jbuf, "\"kv_src\":\"explicit\"") != NULL, "JSON kv_src");
        EXPECT(strstr(jbuf, "\"spec_gate\":true") != NULL, "JSON spec_gate");

        env_restore("TRIPI_KV_TYPE", sv_kv, h_kv);
        env_restore("TRIPI_N_THREADS", sv_nt, h_nt);
        env_restore("TRIPI_SPEC_GATE", sv_sg, h_sg);
        env_restore("TRIPI_SPV_DIR", sv_spv, h_spv);
    }

    return 0;
}

#ifdef TRIPI_TEST_REGISTRY_STANDALONE
int main(void) {
    int rc = test_registry_conformance();
    if (rc == 0) {
        printf("test_registry_conformance: PASS\n");
    } else {
        fprintf(stderr, "test_registry_conformance: FAIL (%d)\n", rc);
    }
    return rc == 0 ? 0 : 1;
}
#endif
