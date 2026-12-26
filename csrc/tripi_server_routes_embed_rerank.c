/*
 * tripi_server_routes_embed_rerank.c - Phase 4.2 (V2+V3+V4+V5+V7) Contextual/BERT
 *                                      Embeddings, Cross-Encoder Reranking & Recall
 *                                      Vector Migration; Phase 4.4 (S8) Opt-In
 *                                      Ollama Hub; Phase 4.6 KV-Profile & Batch
 *                                      Backend Eligibility Wiring.
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in this module.
 */
#define _GNU_SOURCE

#ifndef TRIPI_SERVER_RERANK_HEAD_HELPERS_ONLY
#define TRIPI_SERVER_ROUTES_NO_ARTIFACTS_H 1
#include "tripi_engine_c.h"
#include "tripi_server_routes_int.h"
#endif

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_gguf.h"

#ifndef TRIPI_SERVER_RERANK_HEAD_HELPERS_ONLY
#include "tripi_batch_backends.h"
#include "tripi_ollama.h"
#include "tripi_rerank.h"
#include "tripi_strict_cfg.h"
#include "tripi_time.h"
#endif

/* ============================================================================
 * Bidirectional Cross-Encoder Head & Family-Matched Pooler Selection Helpers
 * ============================================================================ */

static int p4_load_gguf_f32_tensor(const TriPiGguf *g, const char *name,
                                   float **out_buf, size_t *out_elems) {
    if (out_buf) *out_buf = NULL;
    if (out_elems) *out_elems = 0u;
    const TriPiGgufTensor *t = tripi_gguf_find_tensor(g, name);
    if (!t || !t->ptr) return -1;
    size_t n = 1u;
    for (uint32_t d = 0u; d < t->ndims && d < 4u; d++) {
        if (t->dims[d] == 0u || n > SIZE_MAX / (size_t)t->dims[d]) return -1;
        n *= (size_t)t->dims[d];
    }
    if (n == 0u || n > (64u * 1024u * 1024u)) return -1;
    float *buf = (float *)malloc(n * sizeof(float));
    if (!buf) return -1;
    if (tripi_gguf_dequant_f32(t, buf) != 0) {
        free(buf);
        return -1;
    }
    if (out_buf) *out_buf = buf;
    if (out_elems) *out_elems = n;
    return 0;
}

typedef struct {
    const char *weight_name;
    const char *bias_name;
} P4TensorPairName;

/* Load classification head (1-class or 2-class) and its family-matched optional
 * dense pooler projection (tanh(W * h_cls + b)):
 *   - RoBERTa / XLM-R (`classifier.out_proj.weight`) pairs strictly with
 *     `classifier.dense.{weight,bias}` (never backbone `pooler.dense.*`).
 *   - llama.cpp `cls.output.weight` prefers `cls.dense.*` / `cls.weight` [H,H] /
 *     `cls_pooler.*` before BERT/RoBERTa `pooler.dense.*`.
 *   - BERT `classifier.weight`, `cls.weight`, `score.weight`, `output.weight`
 *     pair with `pooler.dense.*` / `bert.pooler.dense.*` (never `classifier.dense.*`). */
static int p4_select_rerank_bert_head_and_pooler(
    const TriPiGguf *g,
    int32_t H,
    float **out_head_w,
    float **out_head_b,
    size_t *out_head_b_elems,
    int32_t *out_n_classes,
    const char **out_head_name_opt,
    float **out_pooler_w,
    float **out_pooler_b,
    const char **out_pooler_name_opt
) {
    if (out_head_w) *out_head_w = NULL;
    if (out_head_b) *out_head_b = NULL;
    if (out_head_b_elems) *out_head_b_elems = 0u;
    if (out_n_classes) *out_n_classes = 0;
    if (out_head_name_opt) *out_head_name_opt = NULL;
    if (out_pooler_w) *out_pooler_w = NULL;
    if (out_pooler_b) *out_pooler_b = NULL;
    if (out_pooler_name_opt) *out_pooler_name_opt = NULL;
    if (!g || H <= 0 || !out_head_w || !out_head_b || !out_n_classes ||
        !out_pooler_w || !out_pooler_b) {
        return -1;
    }

    static const P4TensorPairName kHeads[] = {
        { "cls.output.weight",          "cls.output.bias"          },
        { "cls.weight",                 "cls.bias"                 },
        { "classifier.out_proj.weight", "classifier.out_proj.bias" },
        { "classifier.weight",          "classifier.bias"          },
        { "score.weight",               "score.bias"               },
        { "output.weight",              "output.bias"              },
    };

    float *head_w = NULL;
    float *head_b = NULL;
    size_t b_elems = 0u;
    const char *matched_head_w = NULL;
    int32_t n_classes = 0;
    for (size_t i = 0u; i < sizeof(kHeads) / sizeof(kHeads[0]); i++) {
        float *cand_w = NULL;
        size_t cand_elems = 0u;
        if (p4_load_gguf_f32_tensor(g, kHeads[i].weight_name, &cand_w, &cand_elems) == 0) {
            int32_t nc = (cand_elems > 0u && (cand_elems % (size_t)H) == 0u)
                       ? (int32_t)(cand_elems / (size_t)H) : 0;
            if (nc == 1 || nc == 2) {
                head_w         = cand_w;
                n_classes      = nc;
                matched_head_w = kHeads[i].weight_name;
                (void)p4_load_gguf_f32_tensor(g, kHeads[i].bias_name, &head_b, &b_elems);
                break;
            }
            free(cand_w);
        }
    }
    if (!head_w || (n_classes != 1 && n_classes != 2)) {
        free(head_w);
        free(head_b);
        return -1;
    }

    static const P4TensorPairName kRobertaHeadPoolers[] = {
        { "classifier.dense.weight", "classifier.dense.bias" },
    };
    static const P4TensorPairName kClsOutputPoolers[] = {
        { "cls.dense.weight",           "cls.dense.bias"           },
        { "cls.weight",                 "cls.bias"                 },
        { "cls_pooler.weight",          "cls_pooler.bias"          },
        { "pooler.dense.weight",        "pooler.dense.bias"        },
        { "bert.pooler.dense.weight",   "bert.pooler.dense.bias"   },
        { "roberta.pooler.dense.weight","roberta.pooler.dense.bias"},
    };
    static const P4TensorPairName kBertPoolers[] = {
        { "pooler.dense.weight",        "pooler.dense.bias"        },
        { "bert.pooler.dense.weight",   "bert.pooler.dense.bias"   },
        { "cls_pooler.weight",          "cls_pooler.bias"          },
        { "cls.dense.weight",           "cls.dense.bias"           },
        { "roberta.pooler.dense.weight","roberta.pooler.dense.bias"},
    };

    const P4TensorPairName *poolers = kBertPoolers;
    size_t n_poolers = sizeof(kBertPoolers) / sizeof(kBertPoolers[0]);
    if (strcmp(matched_head_w, "classifier.out_proj.weight") == 0) {
        poolers   = kRobertaHeadPoolers;
        n_poolers = sizeof(kRobertaHeadPoolers) / sizeof(kRobertaHeadPoolers[0]);
    } else if (strcmp(matched_head_w, "cls.output.weight") == 0) {
        poolers   = kClsOutputPoolers;
        n_poolers = sizeof(kClsOutputPoolers) / sizeof(kClsOutputPoolers[0]);
    }

    float *pooler_w = NULL;
    float *pooler_b = NULL;
    const char *matched_pooler_w = NULL;
    size_t pw_elems = 0u, pb_elems = 0u;
    size_t expected_pw = (size_t)H * (size_t)H;
    for (size_t i = 0u; i < n_poolers; i++) {
        if (strcmp(poolers[i].weight_name, matched_head_w) == 0) {
            continue;
        }
        const TriPiGgufTensor *pt = tripi_gguf_find_tensor(g, poolers[i].weight_name);
        if (!pt || !pt->ptr || pt->ndims != 2u ||
            (int32_t)pt->dims[0] != H || (int32_t)pt->dims[1] != H) {
            continue;
        }
        if (p4_load_gguf_f32_tensor(g, poolers[i].weight_name, &pooler_w, &pw_elems) == 0) {
            if (pw_elems == expected_pw) {
                matched_pooler_w = poolers[i].weight_name;
                if (p4_load_gguf_f32_tensor(g, poolers[i].bias_name, &pooler_b, &pb_elems) == 0 &&
                    pb_elems != (size_t)H) {
                    free(pooler_b);
                    pooler_b = NULL;
                    pb_elems = 0u;
                }
                break;
            }
            free(pooler_w);
            pooler_w = NULL;
            pw_elems = 0u;
        }
    }

    *out_head_w = head_w;
    *out_head_b = head_b;
    if (out_head_b_elems) *out_head_b_elems = b_elems;
    *out_n_classes = n_classes;
    if (out_head_name_opt) *out_head_name_opt = matched_head_w;
    *out_pooler_w = pooler_w;
    *out_pooler_b = pooler_b;
    if (out_pooler_name_opt) *out_pooler_name_opt = matched_pooler_w;
    return 0;
}

#ifndef TRIPI_SERVER_RERANK_HEAD_HELPERS_ONLY

/* ============================================================================
 * Small Shared Helpers
 * ============================================================================ */

static TriPiServerP4RtExt *p4_rt_ext(TriPiModelRuntime *rt) {
    if (!rt || !rt->user_runtime) return NULL;
    TriPiServerP4RtExt *ext = (TriPiServerP4RtExt *)rt->user_runtime;
    return (ext->magic == TRIPI_P4_RT_EXT_MAGIC) ? ext : NULL;
}

static bool p4_get_principal(TriPiServerP4State *p4,
                             const TriPiHttpConn *conn,
                             TriPiAuthPrincipal *out_princ) {
    memset(out_princ, 0, sizeof(*out_princ));
    out_princ->key_index    = UINT32_MAX;
    out_princ->tenant_index = UINT32_MAX;
    if (p4 && p4->ops.get_principal && p4->ops.get_principal(conn, out_princ)) {
        return true;
    }
    if (p4 && p4->auth) {
        out_princ->mode = tripi_auth_mode(p4->auth);
    }
    return (out_princ->mode == TRIPI_AUTH_MODE_NONE);
}

static bool p4_query_param(const char *query, const char *key, char *out, size_t out_cap) {
    if (out && out_cap > 0u) out[0] = '\0';
    if (!query || !query[0] || !key || !key[0] || !out || out_cap < 2u) return false;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t slen = amp ? (size_t)(amp - p) : strlen(p);
        if (slen > klen && memcmp(p, key, klen) == 0 && p[klen] == '=') {
            size_t vlen = slen - klen - 1u;
            if (vlen >= out_cap) vlen = out_cap - 1u;
            memcpy(out, p + klen + 1u, vlen);
            out[vlen] = '\0';
            return true;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return false;
}

/* ============================================================================
 * 4.2 Production Factory: TRIPI_MODEL_ROLE_EMBED (Contextual LLM + NEON BERT)
 * ============================================================================ */

static bool p4_arch_is_bidirectional_bert(TriPiEmbedArchKind k) {
    return (k == TRIPI_EMBED_ARCH_BERT ||
            k == TRIPI_EMBED_ARCH_NOMIC_BERT ||
            k == TRIPI_EMBED_ARCH_XLM_ROBERTA);
}

int tripi_server_p4_factory_load_embed(const TriPiCatalogModelSpec *spec,
                                       TriPiServerModels *sm_opt,
                                       TriPiModelRuntime *rt,
                                       uint64_t *out_actual_bytes,
                                       char *err_buf, size_t err_cap) {
    if (!spec || !rt || !spec->model_path || !spec->model_path[0]) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid embed model spec");
        return -1;
    }

    /* Inspect GGUF metadata to distinguish bidirectional BERT/XLM-R vs causal contextual LLM */
    TriPiEmbedModelMeta meta;
    memset(&meta, 0, sizeof(meta));
    if (tripi_embed_inspect_gguf_path(spec->model_path, &meta) != 0 || !meta.metadata_valid) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "embed model GGUF inspection failed for '%s': %s",
                     spec->id, meta.diagnostic[0] ? meta.diagnostic : "unsupported architecture");
        }
        return -1;
    }
    if (meta.is_reranker) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "model '%s' has RANK pooling; configure role='rerank' instead of 'embed'",
                     spec->id);
        }
        return -1;
    }

    /* Evaluate V4 co-residency admission check (fail-safe dedicated fallback) */
    {
        TriPiEmbedCoresidencyRequest creq;
        tripi_embed_coresidency_request_init(&creq);
        creq.enable_coresidency      = (sm_opt && !tripi_server_models_is_legacy_single(sm_opt));
        creq.embed_role              = TRIPI_MODEL_ROLE_EMBED;
        creq.embed_device_policy     = spec->device_policy;
        creq.embed_device_domains    = rt->reserved_domains ? rt->reserved_domains : TRIPI_LEASE_DEV_CPU;
        creq.embed_mem.model_resident_bytes = rt->model_file_bytes > 0u ? rt->model_file_bytes : spec->resident_bytes;
        creq.embed_mem.loading_peak_bytes   = creq.embed_mem.model_resident_bytes / 4u;
        TriPiEmbedCoresidencyDecision cdec;
        (void)tripi_embed_coresidency_check(
            sm_opt ? tripi_server_models_manager(sm_opt) : NULL,
            sm_opt ? tripi_server_models_device_registry(sm_opt) : NULL,
            &creq, &cdec);
    }

    TriPiServerP4RtExt *ext = (TriPiServerP4RtExt *)calloc(1u, sizeof(TriPiServerP4RtExt));
    if (!ext) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "out of memory allocating embed extension");
        return -1;
    }
    ext->magic = TRIPI_P4_RT_EXT_MAGIC;
    ext->kind  = TRIPI_P4_RT_EXT_EMBED;

    TriPiEmbedConfig ecfg;
    tripi_embed_config_init(&ecfg);
    ecfg.meta            = meta;
    ecfg.default_dim     = meta.hidden_dim;
    ecfg.probe_on_create = true;
    ecfg.own_backend     = false;

    TriPiEmbedBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    TriPiEmbedBatchBackendOps bops;
    memset(&bops, 0, sizeof(bops));
    void *backend_ctx = NULL;
    const TriPiTokenizer *tok_opt = NULL;

    if (p4_arch_is_bidirectional_bert(meta.arch_kind)) {
        /* Branch A: Genuine bidirectional BERT / RoBERTa / XLM-R encoder (NEON SDOT on ARM64) */
        TriPiBertEncoder *benc = tripi_bert_enc_open_gguf(spec->model_path, err_buf, err_cap);
        if (!benc) {
            free(ext);
            return -1;
        }
        int32_t nt = (spec->n_threads > 0) ? spec->n_threads : 4;
        (void)tripi_bert_enc_set_threads(benc, nt);

        const TriPiBertConfig *bcfg = tripi_bert_enc_config(benc);
        rt->bert_enc               = benc;
        rt->embed_is_bidirectional = true;
        rt->embed_dim              = bcfg ? bcfg->hidden_dim : meta.hidden_dim;
        rt->info.H                 = rt->embed_dim;
        rt->info.vocab             = bcfg ? bcfg->vocab_size : meta.vocab_size;
        rt->info.tmax              = bcfg ? bcfg->max_position_embeddings : meta.context_length;
        snprintf(rt->info.arch, sizeof(rt->info.arch), "%s",
                 bcfg ? tripi_bert_arch_name(bcfg->arch) : meta.arch_name);

        ops.forward_hidden         = tripi_bert_enc_forward_hidden_cb;
        bops.forward_single_hidden = tripi_bert_enc_forward_hidden_cb;
        backend_ctx                = benc;
    } else {
        /* Branch B: Contextual causal transformer embedding model (Qwen3/Qwen2-Embedding) */
        TriPiEngineConfig eng_cfg;
        tripi_engine_config_default(&eng_cfg);
        eng_cfg.gguf_path = spec->model_path;
        eng_cfg.n_threads = spec->n_threads;
        eng_cfg.tmax      = (spec->tmax > 0) ? spec->tmax : 2048;
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU ||
            (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_NPU) == 0u)) {
            eng_cfg.npu_policy    = TRIPI_POLICY_OFF;
            eng_cfg.npu_cache_dir = NULL;
            eng_cfg.eager_npu     = 0;
        }
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU ||
            (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_GPU_MASK) == 0u)) {
            eng_cfg.gpu_head_policy = TRIPI_POLICY_OFF;
            eng_cfg.gpu_head_frac   = 0.0f;
        }

        rt->eng = tripi_engine_create(&eng_cfg);
        if (!rt->eng) {
            free(ext);
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "failed to create contextual embed engine for '%s'", spec->id);
            }
            return -1;
        }
        rt->tok = tripi_engine_tokenizer(rt->eng);
        tripi_engine_info(rt->eng, &rt->info);
        rt->embed_is_bidirectional = false;
        rt->embed_dim              = (rt->info.H > 0) ? rt->info.H : meta.hidden_dim;

        ops                        = tripi_embed_make_engine_ops();
        bops.forward_single_hidden = ops.forward_hidden;
        bops.reset                 = ops.reset;
        backend_ctx                = rt->eng;
        tok_opt                    = rt->tok;
    }

    /* Create V2 contextual provider (runs 0x7FC0BEEF sentinel probe) + single-owner worker */
    rt->embed_ctx = tripi_embed_provider_create(spec->id, tok_opt, &ops, backend_ctx, &ecfg,
                                                err_buf, err_cap);
    if (!rt->embed_ctx) {
        free(ext);
        tripi_server_p4_factory_destroy_embed_rerank(rt);
        return -1;
    }

    TriPiEmbedOwnerConfig ocfg;
    memset(&ocfg, 0, sizeof(ocfg));
    ocfg.max_queue_depth = 64u;
    ocfg.own_provider    = false;
    rt->embed_owner = tripi_embed_owner_create(rt->embed_ctx, &ocfg, err_buf, err_cap);
    if (!rt->embed_owner) {
        free(ext);
        tripi_server_p4_factory_destroy_embed_rerank(rt);
        return -1;
    }

    /* Attach V4 fair micro-batch embedding scheduler */
    TriPiEmbedBatchConfig bcfg;
    tripi_embed_batch_config_init(&bcfg);
    bcfg.meta            = meta;
    bcfg.default_dim     = rt->embed_dim;
    bcfg.exec_mode       = TRIPI_EMBED_BATCH_EXEC_AUTO;
    bcfg.max_batch_slots = (spec->max_batch > 0) ? (size_t)spec->max_batch : TRIPI_EMBED_BATCH_DEFAULT_SLOTS;
    bcfg.own_backend     = false;
    ext->embed_batch_sched = tripi_embed_batch_scheduler_create(
        spec->id, tok_opt, &bops, backend_ctx, &bcfg, err_buf, err_cap);
    if (!ext->embed_batch_sched) {
        free(ext);
        tripi_server_p4_factory_destroy_embed_rerank(rt);
        return -1;
    }

    rt->user_runtime              = ext;
    rt->supports_embed_contextual = true;
    rt->skip_default_sched        = true;
    if (out_actual_bytes) {
        *out_actual_bytes = (rt->model_file_bytes > 0u) ? rt->model_file_bytes : spec->resident_bytes;
    }
    return 0;
}

/* ============================================================================
 * 4.2 Production Factory: TRIPI_MODEL_ROLE_RERANK (Cross-Encoder BERT / Causal)
 * ============================================================================ */

typedef struct {
    TriPiRerankBertCtx ctx; /* MUST remain first member for TriPiRerankScorerFn callback */
    float             *owned_pooler_weight;
    float             *owned_pooler_bias;
} P4OwnedRerankBertCtx;

static void p4_destroy_owned_rerank_bert_ctx(void *p) {
    P4OwnedRerankBertCtx *ow = (P4OwnedRerankBertCtx *)p;
    if (!ow) return;
    free(ow->owned_pooler_weight);
    free(ow->owned_pooler_bias);
    free(ow);
}

int tripi_server_p4_factory_load_rerank(const TriPiCatalogModelSpec *spec,
                                        TriPiModelRuntime *rt,
                                        uint64_t *out_actual_bytes,
                                        char *err_buf, size_t err_cap) {
    if (!spec || !rt || !spec->model_path || !spec->model_path[0]) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid rerank model spec");
        return -1;
    }

    TriPiEmbedModelMeta meta;
    memset(&meta, 0, sizeof(meta));
    (void)tripi_embed_inspect_gguf_path(spec->model_path, &meta);

    TriPiServerP4RtExt *ext = (TriPiServerP4RtExt *)calloc(1u, sizeof(TriPiServerP4RtExt));
    if (!ext) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "out of memory allocating rerank extension");
        return -1;
    }
    ext->magic = TRIPI_P4_RT_EXT_MAGIC;
    ext->kind  = TRIPI_P4_RT_EXT_RERANK;

    if (p4_arch_is_bidirectional_bert(meta.arch_kind)) {
        /* Branch A: Bidirectional BERT / RoBERTa / XLM-R cross-encoder + classification head */
        TriPiBertEncoder *benc = tripi_bert_enc_open_gguf(spec->model_path, err_buf, err_cap);
        if (!benc) {
            free(ext);
            return -1;
        }
        int32_t nt = (spec->n_threads > 0) ? spec->n_threads : 4;
        (void)tripi_bert_enc_set_threads(benc, nt);
        const TriPiBertConfig *bcfg = tripi_bert_enc_config(benc);
        int32_t H = bcfg ? bcfg->hidden_dim : meta.hidden_dim;

        ext->owned_gguf = tripi_gguf_open(spec->model_path);
        if (!ext->owned_gguf) {
            tripi_bert_enc_destroy(benc);
            free(ext);
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "failed opening rerank GGUF '%s'", spec->model_path);
            return -1;
        }

        size_t b_elems = 0u;
        int32_t n_classes = 0;
        float *pooler_w = NULL;
        float *pooler_b = NULL;
        if (p4_select_rerank_bert_head_and_pooler(ext->owned_gguf, H,
                                                  &ext->owned_head_weight,
                                                  &ext->owned_head_bias,
                                                  &b_elems,
                                                  &n_classes,
                                                  NULL,
                                                  &pooler_w,
                                                  &pooler_b,
                                                  NULL) != 0) {
            tripi_bert_enc_destroy(benc);
            tripi_gguf_close(ext->owned_gguf);
            free(ext->owned_head_weight);
            free(ext->owned_head_bias);
            free(ext);
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "rerank model '%s' lacks a valid 1-class or 2-class classification head tensor",
                         spec->id);
            }
            return -1;
        }

        P4OwnedRerankBertCtx *ow = (P4OwnedRerankBertCtx *)calloc(1u, sizeof(P4OwnedRerankBertCtx));
        if (!ow) {
            free(pooler_w);
            free(pooler_b);
            tripi_bert_enc_destroy(benc);
            tripi_gguf_close(ext->owned_gguf);
            free(ext->owned_head_weight);
            free(ext->owned_head_bias);
            free(ext);
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM allocating TriPiRerankBertCtx");
            return -1;
        }
        ow->owned_pooler_weight = pooler_w;
        ow->owned_pooler_bias   = pooler_b;
        ow->ctx.encoder         = benc;
        ow->ctx.vocab_opt       = tripi_bert_enc_vocab(benc);
        ow->ctx.pooling         = TRIPI_BERT_POOL_CLS;
        ow->ctx.head_weight     = ext->owned_head_weight;
        ow->ctx.head_bias_opt   = (b_elems == (size_t)n_classes) ? ext->owned_head_bias : NULL;
        ow->ctx.hidden_dim      = H;
        ow->ctx.num_classes     = n_classes;
        ow->ctx.pooler_weight   = pooler_w;
        ow->ctx.pooler_bias_opt = pooler_b;

        TriPiRerankConfig rcfg;
        tripi_rerank_config_init(&rcfg);
        rcfg.role            = TRIPI_RERANK_ROLE_CROSS_ENCODER;
        rcfg.score_mode      = (n_classes == 2) ? TRIPI_RERANK_SCORE_CLS_SOFTMAX2 : TRIPI_RERANK_SCORE_CLS_SIGMOID;
        rcfg.own_backend     = true;
        rcfg.destroy_backend = p4_destroy_owned_rerank_bert_ctx;

        rt->bert_enc = benc;
        rt->reranker = tripi_reranker_create(spec->id, tripi_rerank_bert_score_fn,
                                             ow, &rcfg, err_buf, err_cap);
        if (!rt->reranker) {
            p4_destroy_owned_rerank_bert_ctx(ow);
            rt->user_runtime = ext;
            tripi_server_p4_factory_destroy_embed_rerank(rt);
            return -1;
        }
        snprintf(rt->info.arch, sizeof(rt->info.arch), "%s",
                 bcfg ? tripi_bert_arch_name(bcfg->arch) : "bert-rerank");
        rt->info.H     = H;
        rt->info.vocab = bcfg ? bcfg->vocab_size : meta.vocab_size;
        rt->info.tmax  = bcfg ? bcfg->max_position_embeddings : 512;
    } else {
        /* Branch B: Causal generative yes/no label-logit cross-encoder (e.g. Qwen3-Reranker) */
        TriPiEngineConfig eng_cfg;
        tripi_engine_config_default(&eng_cfg);
        eng_cfg.gguf_path = spec->model_path;
        eng_cfg.n_threads = spec->n_threads;
        eng_cfg.tmax      = (spec->tmax > 0) ? spec->tmax : 2048;
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU ||
            (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_NPU) == 0u)) {
            eng_cfg.npu_policy    = TRIPI_POLICY_OFF;
            eng_cfg.npu_cache_dir = NULL;
            eng_cfg.eager_npu     = 0;
        }
        if (spec->device_policy == TRIPI_DEV_POLICY_CPU ||
            (rt->reserved_domains != 0u && (rt->reserved_domains & TRIPI_LEASE_DEV_GPU_MASK) == 0u)) {
            eng_cfg.gpu_head_policy = TRIPI_POLICY_OFF;
            eng_cfg.gpu_head_frac   = 0.0f;
        }

        rt->eng = tripi_engine_create(&eng_cfg);
        if (!rt->eng) {
            free(ext);
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "failed creating causal reranker engine for '%s'", spec->id);
            }
            return -1;
        }
        rt->tok = tripi_engine_tokenizer(rt->eng);
        tripi_engine_info(rt->eng, &rt->info);

        int32_t *yes_ids = NULL, *no_ids = NULL;
        int32_t n_yes = rt->tok ? tripi_tok_encode(rt->tok, "yes", 3u, 0, false, &yes_ids) : 0;
        int32_t n_no  = rt->tok ? tripi_tok_encode(rt->tok, "no",  2u, 0, false, &no_ids)  : 0;
        int32_t yes_tok = (n_yes >= 1 && yes_ids) ? yes_ids[0] : -1;
        int32_t no_tok  = (n_no  >= 1 && no_ids)  ? no_ids[0]  : -1;
        free(yes_ids);
        free(no_ids);
        if (yes_tok < 0 || no_tok < 0 || yes_tok == no_tok) {
            free(ext);
            tripi_engine_destroy(rt->eng);
            rt->eng = NULL;
            rt->tok = NULL;
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "causal reranker '%s' could not resolve distinct yes/no label tokens",
                         spec->id);
            }
            return -1;
        }

        TriPiRerankCausalCtx *cctx = (TriPiRerankCausalCtx *)calloc(1u, sizeof(TriPiRerankCausalCtx));
        ext->rerank_causal_ctx = cctx;
        if (!cctx) {
            free(ext);
            tripi_engine_destroy(rt->eng);
            rt->eng = NULL;
            rt->tok = NULL;
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "OOM allocating TriPiRerankCausalCtx");
            return -1;
        }
        cctx->eval_logits_fn  = tripi_rerank_engine_eval_logits_adapter;
        cctx->engine_ctx      = rt->eng;
        cctx->tok             = rt->tok;
        cctx->vocab_size      = rt->info.vocab;
        cctx->yes_token_id    = yes_tok;
        cctx->no_token_id     = no_tok;
        cctx->pair_prefix_opt = "Query: ";
        cctx->pair_sep_opt    = "\nDocument: ";
        cctx->pair_suffix_opt = "\nRelevant (yes/no): ";
        cctx->max_seq_len     = rt->info.tmax > 0 ? rt->info.tmax : 512;

        TriPiRerankConfig rcfg;
        tripi_rerank_config_init(&rcfg);
        rcfg.role         = TRIPI_RERANK_ROLE_LABEL_LOGIT;
        rcfg.score_mode   = TRIPI_RERANK_SCORE_LABEL_YESNO;
        rcfg.yes_token_id = yes_tok;
        rcfg.no_token_id  = no_tok;
        rcfg.own_backend  = false;

        rt->reranker = tripi_reranker_create(spec->id, tripi_rerank_causal_score_fn,
                                             cctx, &rcfg, err_buf, err_cap);
        if (!rt->reranker) {
            rt->user_runtime = ext;
            tripi_server_p4_factory_destroy_embed_rerank(rt);
            return -1;
        }
    }

    rt->user_runtime       = ext;
    rt->supports_rerank    = true;
    rt->skip_default_sched = true;
    if (out_actual_bytes) {
        *out_actual_bytes = (rt->model_file_bytes > 0u) ? rt->model_file_bytes : spec->resident_bytes;
    }
    return 0;
}

void tripi_server_p4_factory_destroy_embed_rerank(TriPiModelRuntime *rt) {
    if (!rt) return;
    /* Strict reverse lifetime order: stop worker threads BEFORE destroying provider/encoder/engine! */
    TriPiServerP4RtExt *ext = p4_rt_ext(rt);
    if (ext && ext->embed_batch_sched) {
        tripi_embed_batch_scheduler_destroy(ext->embed_batch_sched);
        ext->embed_batch_sched = NULL;
    }
    if (rt->embed_owner) {
        tripi_embed_owner_destroy(rt->embed_owner);
        rt->embed_owner = NULL;
    }
    if (rt->embed_ctx) {
        tripi_embed_provider_destroy(rt->embed_ctx);
        rt->embed_ctx = NULL;
    }
    if (rt->reranker) {
        tripi_reranker_destroy(rt->reranker);
        rt->reranker = NULL;
    }
    if (rt->bert_enc) {
        tripi_bert_enc_destroy(rt->bert_enc);
        rt->bert_enc = NULL;
    }
    if (ext) {
        free(ext->rerank_bert_ctx);
        free(ext->rerank_causal_ctx);
        free(ext->owned_head_weight);
        free(ext->owned_head_bias);
        if (ext->owned_gguf) tripi_gguf_close(ext->owned_gguf);
        free(ext);
        rt->user_runtime = NULL;
    }
}

/* ============================================================================
 * 4.2 Contextual / BERT / Batched Embedding Dispatch (OpenAI + Ollama)
 * ============================================================================ */

static int p4_parse_embed_inputs_from_json(const TriPiJson *jinput,
                                           TriPiEmbedInput **out_inputs,
                                           size_t *out_n,
                                           int32_t ***out_tok_arrays,
                                           size_t *out_n_tok_arrays,
                                           char *err_buf, size_t err_cap) {
    *out_inputs       = NULL;
    *out_n            = 0u;
    *out_tok_arrays   = NULL;
    *out_n_tok_arrays = 0u;
    if (!jinput) {
        snprintf(err_buf, err_cap, "missing 'input' field");
        return -1;
    }
    if (jinput->type == TRIPI_JSON_STRING) {
        TriPiEmbedInput *in = (TriPiEmbedInput *)calloc(1u, sizeof(TriPiEmbedInput));
        if (!in) return -1;
        in[0].kind     = TRIPI_EMBED_INPUT_TEXT;
        in[0].text     = jinput->v.str.s;
        in[0].text_len = jinput->v.str.len;
        *out_inputs    = in;
        *out_n         = 1u;
        return 0;
    }
    if (jinput->type != TRIPI_JSON_ARRAY || jinput->v.arr.len == 0u) {
        snprintf(err_buf, err_cap, "'input' must be a non-empty string or array");
        return -1;
    }
    if (jinput->v.arr.len > TRIPI_EMBED_DEFAULT_MAX_INPUTS) {
        snprintf(err_buf, err_cap, "'input' exceeds maximum count");
        return -2;
    }

    /* Check if array of ints (single token sequence) vs array of strings / int arrays */
    const TriPiJson *first = jinput->v.arr.items[0];
    if (first && first->type == TRIPI_JSON_NUMBER) {
        size_t nt = jinput->v.arr.len;
        int32_t *tids = (int32_t *)malloc(nt * sizeof(int32_t));
        TriPiEmbedInput *in = (TriPiEmbedInput *)calloc(1u, sizeof(TriPiEmbedInput));
        int32_t **tarrs = (int32_t **)malloc(sizeof(int32_t *));
        if (!tids || !in || !tarrs) {
            free(tids); free(in); free(tarrs);
            return -1;
        }
        for (size_t i = 0u; i < nt; i++) {
            int64_t v = 0;
            if (!tripi_json_as_i64_exact(jinput->v.arr.items[i], &v) || v < 0 || v > INT32_MAX) {
                free(tids); free(in); free(tarrs);
                snprintf(err_buf, err_cap, "token IDs must be non-negative integers");
                return -1;
            }
            tids[i] = (int32_t)v;
        }
        tarrs[0]          = tids;
        in[0].kind        = TRIPI_EMBED_INPUT_TOKENS;
        in[0].token_ids   = tids;
        in[0].n_tokens    = nt;
        *out_inputs       = in;
        *out_n            = 1u;
        *out_tok_arrays   = tarrs;
        *out_n_tok_arrays = 1u;
        return 0;
    }

    size_t n = jinput->v.arr.len;
    TriPiEmbedInput *in = (TriPiEmbedInput *)calloc(n, sizeof(TriPiEmbedInput));
    int32_t **tarrs = (int32_t **)calloc(n, sizeof(int32_t *));
    if (!in || !tarrs) {
        free(in); free(tarrs);
        return -1;
    }
    size_t nta = 0u;
    for (size_t i = 0u; i < n; i++) {
        const TriPiJson *it = jinput->v.arr.items[i];
        if (!it) goto bad;
        if (it->type == TRIPI_JSON_STRING) {
            in[i].kind     = TRIPI_EMBED_INPUT_TEXT;
            in[i].text     = it->v.str.s;
            in[i].text_len = it->v.str.len;
        } else if (it->type == TRIPI_JSON_ARRAY && it->v.arr.len > 0u) {
            size_t nt = it->v.arr.len;
            int32_t *tids = (int32_t *)malloc(nt * sizeof(int32_t));
            if (!tids) goto bad;
            for (size_t k = 0u; k < nt; k++) {
                int64_t v = 0;
                if (!tripi_json_as_i64_exact(it->v.arr.items[k], &v) || v < 0 || v > INT32_MAX) {
                    free(tids);
                    snprintf(err_buf, err_cap, "token IDs must be non-negative integers");
                    goto bad;
                }
                tids[k] = (int32_t)v;
            }
            tarrs[nta++]      = tids;
            in[i].kind        = TRIPI_EMBED_INPUT_TOKENS;
            in[i].token_ids   = tids;
            in[i].n_tokens    = nt;
        } else {
            snprintf(err_buf, err_cap, "each input item must be a string or non-empty token array");
            goto bad;
        }
    }
    *out_inputs       = in;
    *out_n            = n;
    *out_tok_arrays   = tarrs;
    *out_n_tok_arrays = nta;
    return 0;

bad:
    for (size_t k = 0u; k < nta; k++) free(tarrs[k]);
    free(tarrs);
    free(in);
    return -1;
}

static void p4_free_parsed_embed_inputs(TriPiEmbedInput *in, int32_t **tarrs, size_t nta) {
    for (size_t i = 0u; i < nta; i++) free(tarrs[i]);
    free(tarrs);
    free(in);
}

/* Pre-tokenize TRIPI_EMBED_INPUT_TEXT items for bidirectional BERT/RoBERTa/XLM-R runtimes
 * whose TriPiBertEncoder carries a GGUF WordPiece/Unigram vocabulary (so tok_opt == NULL
 * in TriPiEmbedProvider / TriPiEmbedBatchScheduler). Frames each sequence once with
 * [CLS]...[SEP] (or <s>...</s>) via tripi_bert_prepare_tokens() and converts it to
 * TRIPI_EMBED_INPUT_TOKENS so downstream contextual embedders do NOT double-add BOS/EOS. */
static TriPiEmbedStatus p4_pretokenize_bert_embed_inputs(
    const TriPiModelRuntime *rt,
    TriPiEmbedInput *inputs,
    size_t n_inputs,
    TriPiEmbedTruncation truncation,
    int32_t ***io_tok_arrays,
    size_t *io_n_tok_arrays,
    char *err_buf,
    size_t err_cap) {
    if (!rt || !rt->bert_enc || !inputs || n_inputs == 0u || !io_tok_arrays || !io_n_tok_arrays) {
        return TRIPI_EMBED_OK;
    }
    const TriPiBertVocab  *bvoc = tripi_bert_enc_vocab(rt->bert_enc);
    const TriPiBertConfig *bcfg = tripi_bert_enc_config(rt->bert_enc);
    if (!bvoc || !bcfg) {
        return TRIPI_EMBED_OK;
    }

    size_t n_text = 0u;
    size_t total_text_bytes = 0u;
    for (size_t i = 0u; i < n_inputs; i++) {
        if (inputs[i].kind != TRIPI_EMBED_INPUT_TEXT) continue;
        if (!inputs[i].text || inputs[i].text_len == 0u) {
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "input[%zu] is empty text", i);
            return TRIPI_EMBED_ERR_EMPTY_INPUT;
        }
        if (inputs[i].text_len > TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES) {
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "input[%zu] byte length %zu exceeds limit %u",
                         i, inputs[i].text_len, (unsigned)TRIPI_EMBED_DEFAULT_MAX_INPUT_BYTES);
            }
            return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
        }
        if (inputs[i].text_len > TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES - total_text_bytes) {
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "aggregate input bytes exceed limit %u",
                         (unsigned)TRIPI_EMBED_DEFAULT_MAX_TOTAL_BYTES);
            }
            return TRIPI_EMBED_ERR_BUDGET_EXCEEDED;
        }
        total_text_bytes += inputs[i].text_len;
        n_text++;
    }
    if (n_text == 0u) {
        return TRIPI_EMBED_OK;
    }

    int32_t max_seq = bcfg->max_position_embeddings - bcfg->pos_offset;
    if (rt->embed_ctx) {
        const TriPiEmbedModelMeta *em = tripi_embed_provider_meta(rt->embed_ctx);
        if (em && em->context_length > 0 && em->context_length < max_seq) {
            max_seq = em->context_length;
        }
    }
    if (max_seq > TRIPI_EMBED_CTX_DEFAULT_MAX_TOKENS) {
        max_seq = TRIPI_EMBED_CTX_DEFAULT_MAX_TOKENS;
    }
    if (max_seq < 2) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "BERT max_seq_len=%d too small for special token framing", max_seq);
        }
        return TRIPI_EMBED_ERR_INVALID_ARG;
    }

    size_t cur_nta = *io_n_tok_arrays;
    if (n_text > SIZE_MAX - cur_nta || (cur_nta + n_text) > SIZE_MAX / sizeof(int32_t *)) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "BERT token array count overflow");
        return TRIPI_EMBED_ERR_OOM;
    }
    int32_t **grown = (int32_t **)realloc(*io_tok_arrays, (cur_nta + n_text) * sizeof(int32_t *));
    if (!grown) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "out of memory preparing BERT token arrays");
        return TRIPI_EMBED_ERR_OOM;
    }
    *io_tok_arrays = grown;

    for (size_t i = 0u; i < n_inputs; i++) {
        if (inputs[i].kind != TRIPI_EMBED_INPUT_TEXT) continue;

        int32_t *raw_ids = NULL;
        int32_t n_raw = tripi_bert_vocab_encode(bvoc, inputs[i].text, inputs[i].text_len, &raw_ids);
        if (n_raw < 0) {
            free(raw_ids);
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "BERT tokenization failed for input[%zu]", i);
            }
            return TRIPI_EMBED_ERR_TOKENIZE;
        }
        if (truncation == TRIPI_EMBED_TRUNC_REJECT && (int64_t)n_raw + 2LL > (int64_t)max_seq) {
            free(raw_ids);
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "input[%zu] has %lld tokens (exceeds max_tokens=%d)",
                         i, (long long)n_raw + 2LL, max_seq);
            }
            return TRIPI_EMBED_ERR_TOO_LONG;
        }

        TriPiBertPreparedSeq bseq;
        memset(&bseq, 0, sizeof(bseq));
        char berr[192] = {0};
        TriPiBertStatus bst = tripi_bert_prepare_tokens(
            bcfg, raw_ids, n_raw, NULL, 0, max_seq, 0, &bseq, berr, sizeof(berr));
        free(raw_ids);
        if (bst != TRIPI_BERT_OK || !bseq.token_ids || bseq.seq_len <= 0) {
            tripi_bert_prepared_free(&bseq);
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "BERT token framing failed for input[%zu]: %s",
                         i, berr[0] ? berr : tripi_bert_status_name(bst));
            }
            if (bst == TRIPI_BERT_ERR_OOM)          return TRIPI_EMBED_ERR_OOM;
            if (bst == TRIPI_BERT_ERR_BAD_TOKEN_ID) return TRIPI_EMBED_ERR_INVALID_TOKEN_ID;
            if (bst == TRIPI_BERT_ERR_SEQ_TOO_LONG) return TRIPI_EMBED_ERR_TOO_LONG;
            return TRIPI_EMBED_ERR_TOKENIZE;
        }

        int32_t *framed   = bseq.token_ids;
        size_t   n_framed = (size_t)bseq.seq_len;
        bseq.token_ids    = NULL;
        tripi_bert_prepared_free(&bseq);

        (*io_tok_arrays)[(*io_n_tok_arrays)++] = framed;
        inputs[i].kind      = TRIPI_EMBED_INPUT_TOKENS;
        inputs[i].text      = NULL;
        inputs[i].text_len  = 0u;
        inputs[i].token_ids = framed;
        inputs[i].n_tokens  = n_framed;
    }
    return TRIPI_EMBED_OK;
}

TriPiEmbedStatus tripi_server_p4_handle_contextual_embed_openai(
    TriPiModelRuntime *rt,
    const char *tenant_id_opt,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb) {
    if (!rt || !out_http_status || !out_jb) return TRIPI_EMBED_ERR_INVALID_ARG;

    TriPiServerP4RtExt *ext = p4_rt_ext(rt);
    if ((ext && ext->embed_batch_sched) || (rt->embed_owner && rt->bert_enc)) {
        /* Execute via fair multi-tenant V4 micro-batch scheduler (or single-owner BERT worker) */
        TriPiJson *j = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            *out_http_status = 400;
            tripi_jb_puts(out_jb, "{\"error\":{\"message\":\"invalid JSON body\",\"type\":\"invalid_request_error\"}}");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        const TriPiJson *jinput = tripi_json_get(j, "input");
        if (!jinput) jinput = tripi_json_get(j, "content");
        TriPiEmbedInput *inputs = NULL;
        size_t n_inputs = 0u;
        int32_t **tarrs = NULL;
        size_t nta = 0u;
        char perr[256] = {0};
        int prc = p4_parse_embed_inputs_from_json(jinput, &inputs, &n_inputs, &tarrs, &nta,
                                                  perr, sizeof(perr));
        if (prc != 0) {
            tripi_json_free(j);
            *out_http_status = (prc == -2) ? 413 : 400;
            tripi_jb_puts(out_jb, "{\"error\":{\"message\":");
            tripi_jb_cstr(out_jb, perr[0] ? perr : "invalid embedding input");
            tripi_jb_puts(out_jb, ",\"type\":\"invalid_request_error\"}}");
            return (prc == -2) ? TRIPI_EMBED_ERR_BUDGET_EXCEEDED : TRIPI_EMBED_ERR_INVALID_ARG;
        }

        TriPiEmbedRequest ereq;
        tripi_embed_request_init(&ereq);
        ereq.model         = rt->model_id;
        ereq.required_role = TRIPI_EMBED_ROLE_CONTEXTUAL;
        ereq.inputs        = inputs;
        ereq.n_inputs      = n_inputs;
        ereq.normalize     = true;
        const TriPiJson *jdim = tripi_json_get(j, "dimensions");
        if (jdim && jdim->type != TRIPI_JSON_NULL) {
            int64_t dv = 0;
            if (!tripi_json_as_i64_exact(jdim, &dv) || dv <= 0 || dv > INT32_MAX) {
                p4_free_parsed_embed_inputs(inputs, tarrs, nta);
                tripi_json_free(j);
                *out_http_status = 400;
                tripi_jb_puts(out_jb, "{\"error\":{\"message\":\"dimensions must be a positive integer\",\"type\":\"invalid_request_error\"}}");
                return TRIPI_EMBED_ERR_INVALID_ARG;
            }
            ereq.dimensions = (int32_t)dv;
        }
        const char *efmt = tripi_json_get_str(j, "encoding_format", "float");
        if (strcmp(efmt, "base64") == 0) {
            ereq.encoding_format = TRIPI_EMBED_FORMAT_BASE64;
        } else if (strcmp(efmt, "float") != 0) {
            p4_free_parsed_embed_inputs(inputs, tarrs, nta);
            tripi_json_free(j);
            *out_http_status = 400;
            tripi_jb_puts(out_jb, "{\"error\":{\"message\":\"encoding_format must be 'float' or 'base64'\",\"type\":\"invalid_request_error\"}}");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }

        TriPiEmbedResponse eresp;
        memset(&eresp, 0, sizeof(eresp));
        TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
        char eerr[256] = {0};
        TriPiEmbedStatus est = p4_pretokenize_bert_embed_inputs(
            rt, inputs, n_inputs, ereq.truncation, &tarrs, &nta, eerr, sizeof(eerr));
        if (est == TRIPI_EMBED_OK) {
            if (ext && ext->embed_batch_sched) {
                est = tripi_embed_batch_encode_sync(
                    ext->embed_batch_sched, tenant_id_opt, &ereq, 0u, &eresp, &detail, eerr, sizeof(eerr));
            } else {
                est = tripi_embed_owner_encode_sync(
                    rt->embed_owner, &ereq, 0u, &eresp, &detail, eerr, sizeof(eerr));
            }
        }
        p4_free_parsed_embed_inputs(inputs, tarrs, nta);
        tripi_json_free(j);

        if (est != TRIPI_EMBED_OK) {
            int st = (detail == TRIPI_EMBED_CTX_ERR_QUEUE_FULL ||
                      detail == TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN)
                   ? 503 : tripi_embed_status_http(est);
            *out_http_status = st;
            tripi_jb_puts(out_jb, "{\"error\":{\"message\":");
            tripi_jb_cstr(out_jb, eerr[0] ? eerr : tripi_embed_status_name(est));
            tripi_jb_puts(out_jb, ",\"type\":\"invalid_request_error\"}}");
            tripi_embed_response_free(&eresp);
            return est;
        }
        *out_http_status = 200;
        (void)tripi_embed_format_openai_response(&eresp, out_jb);
        tripi_embed_response_free(&eresp);
        return TRIPI_EMBED_OK;
    }

    /* Fallback: direct V2 single-owner TriPiEmbedOwner handler */
    return tripi_embed_ctx_handle_openai_json(
        rt->embed_owner, rt->model_id,
        rt->embed_owner ? TRIPI_EMBED_ROLE_CONTEXTUAL : TRIPI_EMBED_ROLE_NONE,
        false, body, body_len, out_http_status, out_jb);
}

TriPiEmbedStatus tripi_server_p4_handle_contextual_embed_ollama(
    TriPiModelRuntime *rt,
    const char *tenant_id_opt,
    bool legacy_single,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb) {
    if (!rt || !out_http_status || !out_jb) return TRIPI_EMBED_ERR_INVALID_ARG;

    TriPiServerP4RtExt *ext = p4_rt_ext(rt);
    if ((ext && ext->embed_batch_sched) || (rt->embed_owner && rt->bert_enc)) {
        double t0 = tripi_mono_sec();
        TriPiJson *j = tripi_json_parse_ex(body, body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        if (!j || j->type != TRIPI_JSON_OBJECT) {
            tripi_json_free(j);
            *out_http_status = 400;
            tripi_jb_puts(out_jb, "{\"error\":\"invalid JSON body\"}");
            return TRIPI_EMBED_ERR_INVALID_ARG;
        }
        const TriPiJson *jinput = legacy_single ? tripi_json_get(j, "prompt") : tripi_json_get(j, "input");
        if (!jinput && !legacy_single) jinput = tripi_json_get(j, "prompt");
        TriPiEmbedInput *inputs = NULL;
        size_t n_inputs = 0u;
        int32_t **tarrs = NULL;
        size_t nta = 0u;
        char perr[256] = {0};
        int prc = p4_parse_embed_inputs_from_json(jinput, &inputs, &n_inputs, &tarrs, &nta,
                                                  perr, sizeof(perr));
        if (prc != 0) {
            tripi_json_free(j);
            *out_http_status = (prc == -2) ? 413 : 400;
            tripi_jb_puts(out_jb, "{\"error\":");
            tripi_jb_cstr(out_jb, perr[0] ? perr : "invalid embedding input");
            tripi_jb_putc(out_jb, '}');
            return (prc == -2) ? TRIPI_EMBED_ERR_BUDGET_EXCEEDED : TRIPI_EMBED_ERR_INVALID_ARG;
        }

        TriPiEmbedRequest ereq;
        tripi_embed_request_init(&ereq);
        ereq.model         = rt->model_id;
        ereq.required_role = TRIPI_EMBED_ROLE_CONTEXTUAL;
        ereq.inputs        = inputs;
        ereq.n_inputs      = n_inputs;
        ereq.normalize     = true;
        const TriPiJson *jdim = tripi_json_get(j, "dimensions");
        if (jdim && jdim->type != TRIPI_JSON_NULL) {
            int64_t dv = 0;
            if (tripi_json_as_i64_exact(jdim, &dv) && dv > 0 && dv <= INT32_MAX) {
                ereq.dimensions = (int32_t)dv;
            }
        }
        const TriPiJson *jtr = tripi_json_get(j, "truncate");
        if (jtr && jtr->type == TRIPI_JSON_BOOL && !jtr->v.b) {
            ereq.truncation = TRIPI_EMBED_TRUNC_REJECT;
        }

        TriPiEmbedResponse eresp;
        memset(&eresp, 0, sizeof(eresp));
        TriPiEmbedCtxDetail detail = TRIPI_EMBED_CTX_OK;
        char eerr[256] = {0};
        TriPiEmbedStatus est = p4_pretokenize_bert_embed_inputs(
            rt, inputs, n_inputs, ereq.truncation, &tarrs, &nta, eerr, sizeof(eerr));
        if (est == TRIPI_EMBED_OK) {
            if (ext && ext->embed_batch_sched) {
                est = tripi_embed_batch_encode_sync(
                    ext->embed_batch_sched, tenant_id_opt, &ereq, 0u, &eresp, &detail, eerr, sizeof(eerr));
            } else {
                est = tripi_embed_owner_encode_sync(
                    rt->embed_owner, &ereq, 0u, &eresp, &detail, eerr, sizeof(eerr));
            }
        }
        p4_free_parsed_embed_inputs(inputs, tarrs, nta);
        tripi_json_free(j);

        if (est != TRIPI_EMBED_OK) {
            *out_http_status = (detail == TRIPI_EMBED_CTX_ERR_QUEUE_FULL ||
                                detail == TRIPI_EMBED_CTX_ERR_SHUTTING_DOWN)
                             ? 503 : tripi_embed_status_http(est);
            tripi_jb_puts(out_jb, "{\"error\":");
            tripi_jb_cstr(out_jb, eerr[0] ? eerr : tripi_embed_status_name(est));
            tripi_jb_putc(out_jb, '}');
            tripi_embed_response_free(&eresp);
            return est;
        }
        int64_t total_ns = (int64_t)((tripi_mono_sec() - t0) * 1e9);
        *out_http_status = 200;
        (void)tripi_embed_format_ollama_response(&eresp, legacy_single, total_ns,
                                                 rt->load_duration_ns, out_jb);
        tripi_embed_response_free(&eresp);
        return TRIPI_EMBED_OK;
    }

    return tripi_embed_ctx_handle_ollama_json(
        rt->embed_owner, rt->model_id,
        rt->embed_owner ? TRIPI_EMBED_ROLE_CONTEXTUAL : TRIPI_EMBED_ROLE_NONE,
        legacy_single, rt->load_duration_ns, body, body_len, out_http_status, out_jb);
}

/* ============================================================================
 * 4.2 (V5): POST /v1/rerank and POST /rerank
 * ============================================================================ */

static void handle_rerank_common(TriPiServerP4State *p4,
                                 TriPiHttpConn *conn,
                                 const TriPiHttpReq *req,
                                 bool is_v1) {
    TriPiMetricsGuard *mguard = (p4 && p4->ops.get_mguard) ? p4->ops.get_mguard(conn) : NULL;
    if (mguard) {
        tripi_metrics_guard_set_adapter(mguard, TRIPI_METRICS_API_OPENAI,
                                        is_v1 ? "/v1/rerank" : "/rerank");
    }
    if (!p4 || !p4->models) {
        (void)tripi_http_conn_send_openai_error(conn, 503, "Service Unavailable", "model manager unavailable");
        return;
    }
    if (!req->body || req->body_len == 0u || memchr(req->body, '\0', req->body_len) != NULL) {
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid or empty JSON request body");
        return;
    }

    TriPiJson *j = tripi_json_parse_ex(req->body, req->body_len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid JSON request body");
        return;
    }

    const char *req_model = NULL;
    const TriPiJson *jm = tripi_json_get(j, "model");
    if (jm && jm->type != TRIPI_JSON_NULL) {
        if (jm->type != TRIPI_JSON_STRING || !jm->v.str.s || jm->v.str.len == 0u ||
            tripi_json_str_has_nul(jm)) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "model",
                                                          "'model' must be a non-empty string");
            return;
        }
        req_model = jm->v.str.s;
    }

    /* Explicitly reject embedding-only models with TRIPI_RERANK_ERR_EMBED_NOT_RERANKER (HTTP 400)
     * BEFORE falling through to 501 (NEVER substitute embedding cosine similarity!). */
    if (req_model && req_model[0]) {
        size_t any_idx = 0u;
        int ign_http = 404;
        if (tripi_server_models_resolve_index(p4->models, req_model, TRIPI_SRV_OP_ANY, false,
                                              &any_idx, &ign_http, NULL, 0u) == TRIPI_SRV_MODELS_OK) {
            TriPiModelSnapshot snap;
            if (tripi_model_manager_snapshot_by_index(tripi_server_models_manager(p4->models),
                                                      any_idx, &snap) == TRIPI_MM_OK &&
                snap.role != TRIPI_MODEL_ROLE_RERANK) {
                char rerr[256] = {0};
                TriPiEmbedRole er = (snap.role == TRIPI_MODEL_ROLE_EMBED_STATIC)
                                  ? TRIPI_EMBED_ROLE_STATIC
                                  : ((snap.role == TRIPI_MODEL_ROLE_EMBED)
                                         ? TRIPI_EMBED_ROLE_CONTEXTUAL : TRIPI_EMBED_ROLE_NONE);
                TriPiRerankStatus rst = tripi_rerank_check_catalog_and_embed_role(
                    snap.role, er, rerr, sizeof(rerr));
                tripi_json_free(j);
                int st = tripi_rerank_status_http(rst);
                (void)tripi_http_conn_send_openai_error_param(
                    conn, st, tripi_p4_http_status_text(st), "model",
                    rerr[0] ? rerr : "embedding/generative models cannot be used as cross-encoder rerankers");
                return;
            }
        }
    }

    /* Auto-enabled iff at least one TRIPI_MODEL_ROLE_RERANK model is configured; 501 otherwise */
    if (tripi_server_models_count_by_role(p4->models, TRIPI_MODEL_ROLE_RERANK) == 0u) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error(
            conn, 501, "Not Implemented",
            "no rerank model configured (configure a model with role='rerank' to enable /v1/rerank)");
        return;
    }

    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    char merr[256] = {0};
    if (tripi_server_models_acquire_by_role(
            p4->models, TRIPI_MODEL_ROLE_RERANK, req_model, false,
            &mlease, &mhttp, merr, sizeof(merr)) != TRIPI_SRV_MODELS_OK) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error_param(
            conn, mhttp, tripi_p4_http_status_text(mhttp), "model",
            merr[0] ? merr : "failed to resolve rerank model");
        return;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt || !rt->reranker) {
        (void)tripi_server_models_release_lease(p4->models, &mlease);
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error(conn, 503, "Service Unavailable",
                                                "reranker runtime not initialized");
        return;
    }
    if (mguard) tripi_metrics_guard_set_model(mguard, rt->model_id);

    /* H2: Per-tenant quota check */
    TriPiAuthPrincipal princ;
    TriPiAuthQuotaLease *qlease = (p4->ops.get_quota_lease) ? p4->ops.get_quota_lease(conn) : NULL;
    if (p4_get_principal(p4, conn, &princ) && princ.authenticated && qlease) {
        TriPiAuthQuotaResult qres;
        uint64_t reserve = (uint64_t)(req->body_len / 4u + 1u);
        if (tripi_auth_quota_acquire_for_route(p4->auth, TRIPI_AUTH_ROUTE_INFERENCE,
                                               &princ, reserve, qlease, &qres) != TRIPI_AUTH_QUOTA_OK) {
            (void)tripi_server_models_release_lease(p4->models, &mlease);
            tripi_json_free(j);
            int qst = (qres.http_status >= 400) ? qres.http_status : 429;
            (void)tripi_http_conn_send_openai_error(conn, qst, tripi_p4_http_status_text(qst),
                                                    qres.message[0] ? qres.message : "tenant quota exceeded");
            return;
        }
    }

    /* Rewrite alias model ID to canonical rt->model_id if needed */
    const char *eff_body = req->body;
    size_t eff_len       = req->body_len;
    TriPiJsonBuf canon_jb;
    memset(&canon_jb, 0, sizeof(canon_jb));
    if (req_model && req_model[0] && strcmp(req_model, rt->model_id) != 0) {
        tripi_jb_init(&canon_jb, req->body_len + 128u);
        tripi_jb_putc(&canon_jb, '{');
        for (size_t i = 0u; i < j->v.obj.len; i++) {
            if (i > 0u) tripi_jb_putc(&canon_jb, ',');
            tripi_jb_cstr(&canon_jb, j->v.obj.keys[i]);
            tripi_jb_putc(&canon_jb, ':');
            if (strcmp(j->v.obj.keys[i], "model") == 0) {
                tripi_jb_cstr(&canon_jb, rt->model_id);
            } else {
                tripi_jb_json(&canon_jb, j->v.obj.vals[i]);
            }
        }
        tripi_jb_putc(&canon_jb, '}');
        eff_body = canon_jb.buf;
        eff_len  = canon_jb.len;
    }
    tripi_json_free(j);

    int http_st = 500;
    TriPiJsonBuf out_jb;
    tripi_jb_init(&out_jb, 1024u);
    TriPiRerankStatus rst = tripi_rerank_handle_json(
        rt->reranker, rt->model_id, tripi_reranker_role(rt->reranker),
        false, eff_body, eff_len, NULL, NULL, &http_st, &out_jb);
    tripi_jb_free(&canon_jb);

    tripi_server_models_note_runtime_stats(p4->models, mlease.entry_index, rt, p4->metrics);
    (void)tripi_server_models_release_lease(p4->models, &mlease);

    if (qlease && tripi_auth_quota_lease_is_active(qlease)) {
        (void)tripi_auth_quota_reconcile(qlease, rst == TRIPI_RERANK_OK ? 1u : 0u, 0u);
        (void)tripi_auth_quota_release(qlease);
    }
    if (mguard) {
        TriPiMetricsInferResult ir;
        memset(&ir, 0, sizeof(ir));
        ir.outcome = (rst == TRIPI_RERANK_OK) ? TRIPI_METRICS_INFER_OK : TRIPI_METRICS_INFER_ERROR;
        (void)tripi_metrics_guard_on_infer_complete(mguard, &ir);
        if (out_jb.buf) tripi_metrics_guard_on_wire_chunk(mguard, out_jb.len);
    }
    if (p4->ops.note_req_result) p4->ops.note_req_result(p4->host_ctx, rst == TRIPI_RERANK_OK);

    (void)tripi_http_conn_send_json(conn, http_st, tripi_p4_http_status_text(http_st),
                                    out_jb.buf ? out_jb.buf : "{}", out_jb.buf ? out_jb.len : 2u);
    tripi_jb_free(&out_jb);
}

static void route_v1_rerank(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_rerank_common((TriPiServerP4State *)ctx, conn, req, true);
}

static void route_legacy_rerank(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    handle_rerank_common((TriPiServerP4State *)ctx, conn, req, false);
}

/* ============================================================================
 * 4.2 (V7): POST /v1/admin/recall/migrate (Scoped Admin Auth)
 * ============================================================================ */

typedef struct {
    TriPiServerP4State         *p4;
    TriPiRecallVecProviderKind  provider_kind;
    const char                 *model_id_opt;
} P4MigrateEncCtx;

static int p4_migrate_encoder_cb(void *ctx,
                                 const char *const *texts,
                                 const size_t *text_lens,
                                 size_t n_texts,
                                 uint32_t expected_dim,
                                 float *out_vectors,
                                 char *err_buf, size_t err_cap) {
    P4MigrateEncCtx *mc = (P4MigrateEncCtx *)ctx;
    if (!mc || !texts || !text_lens || n_texts == 0u || expected_dim == 0u || !out_vectors) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid migrate encoder args");
        return -1;
    }

    if (mc->provider_kind == TRIPI_RECALL_VEC_PROV_LEGACY_HASH) {
        for (size_t i = 0u; i < n_texts; i++) {
            tripi_recall_embed_hash(texts[i], text_lens[i],
                                    out_vectors + i * (size_t)expected_dim, (int)expected_dim);
        }
        return 0;
    }

    if (!mc->p4 || !mc->p4->models) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "model manager unavailable for vector migration");
        return -1;
    }

    TriPiModelRole want_role = (mc->provider_kind == TRIPI_RECALL_VEC_PROV_STATIC_TABLE)
                             ? TRIPI_MODEL_ROLE_EMBED_STATIC
                             : TRIPI_MODEL_ROLE_EMBED;
    TriPiModelLease mlease;
    memset(&mlease, 0, sizeof(mlease));
    int mhttp = 500;
    if (tripi_server_models_acquire_by_role(mc->p4->models, want_role, mc->model_id_opt, false,
                                            &mlease, &mhttp, err_buf, err_cap) != TRIPI_SRV_MODELS_OK) {
        return -1;
    }
    TriPiModelRuntime *rt = tripi_server_models_lease_runtime(&mlease);
    if (!rt) {
        (void)tripi_server_models_release_lease(mc->p4->models, &mlease);
        return -1;
    }

    TriPiEmbedInput *inputs = (TriPiEmbedInput *)calloc(n_texts, sizeof(TriPiEmbedInput));
    if (!inputs) {
        (void)tripi_server_models_release_lease(mc->p4->models, &mlease);
        return -1;
    }
    for (size_t i = 0u; i < n_texts; i++) {
        inputs[i].kind     = TRIPI_EMBED_INPUT_TEXT;
        inputs[i].text     = texts[i];
        inputs[i].text_len = text_lens[i];
    }

    TriPiEmbedRequest ereq;
    tripi_embed_request_init(&ereq);
    ereq.model      = rt->model_id;
    ereq.inputs     = inputs;
    ereq.n_inputs   = n_texts;
    ereq.dimensions = (int32_t)expected_dim;
    ereq.normalize  = true;

    TriPiEmbedResponse eresp;
    memset(&eresp, 0, sizeof(eresp));
    TriPiEmbedStatus est = TRIPI_EMBED_ERR_UNSUPPORTED_MODEL;
    int32_t **tarrs = NULL;
    size_t nta = 0u;

    if (want_role == TRIPI_MODEL_ROLE_EMBED_STATIC && rt->embed_static) {
        ereq.required_role = TRIPI_EMBED_ROLE_STATIC;
        est = tripi_embed_static_encode(rt->embed_static, &ereq, &eresp, err_buf, err_cap);
    } else if (want_role == TRIPI_MODEL_ROLE_EMBED) {
        ereq.required_role = TRIPI_EMBED_ROLE_CONTEXTUAL;
        est = p4_pretokenize_bert_embed_inputs(rt, inputs, n_texts, ereq.truncation,
                                               &tarrs, &nta, err_buf, err_cap);
        if (est == TRIPI_EMBED_OK) {
            TriPiServerP4RtExt *ext = p4_rt_ext(rt);
            if (ext && ext->embed_batch_sched) {
                est = tripi_embed_batch_encode_sync(ext->embed_batch_sched, "migrate", &ereq, 0u,
                                                    &eresp, NULL, err_buf, err_cap);
            } else if (rt->embed_owner) {
                est = tripi_embed_owner_encode_sync(rt->embed_owner, &ereq, 0u,
                                                    &eresp, NULL, err_buf, err_cap);
            }
        }
    }

    p4_free_parsed_embed_inputs(inputs, tarrs, nta);
    (void)tripi_server_models_release_lease(mc->p4->models, &mlease);

    if (est != TRIPI_EMBED_OK || !eresp.vectors || (uint32_t)eresp.dim != expected_dim ||
        eresp.n_inputs != n_texts) {
        if (err_buf && err_cap > 0u && !err_buf[0]) {
            snprintf(err_buf, err_cap, "embedding encode failed (%s)", tripi_embed_status_name(est));
        }
        tripi_embed_response_free(&eresp);
        return -1;
    }

    memcpy(out_vectors, eresp.vectors, n_texts * (size_t)expected_dim * sizeof(float));
    tripi_embed_response_free(&eresp);
    return 0;
}

static void p4_jb_append_vec_identity(TriPiJsonBuf *jb, const tripi_recall_vec_identity_t *id) {
    tripi_jb_printf(jb, "{\"schema_version\":%" PRIu32 ",\"provider\":", id->schema_version);
    tripi_jb_cstr(jb, tripi_recall_vec_provider_name(id->provider_kind));
    tripi_jb_printf(jb, ",\"vector_dim\":%" PRIu32 ",\"pooling\":", id->vector_dim);
    tripi_jb_cstr(jb, tripi_recall_vec_pooling_name(id->pooling_rule));
    tripi_jb_puts(jb, ",\"normalization\":");
    tripi_jb_cstr(jb, tripi_recall_vec_norm_name(id->normalization_mode));
    tripi_jb_puts(jb, ",\"model_id\":");
    tripi_jb_cstr(jb, id->model_id);
    tripi_jb_puts(jb, ",\"model_weights_sha256\":");
    tripi_jb_cstr(jb, id->model_weights_sha256);
    tripi_jb_puts(jb, ",\"tokenizer_sha256\":");
    tripi_jb_cstr(jb, id->tokenizer_sha256);
    tripi_jb_puts(jb, ",\"instruction_prefix_sha256\":");
    tripi_jb_cstr(jb, id->instruction_prefix_sha256);
    tripi_jb_putc(jb, '}');
}

static void route_admin_recall_migrate(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->auth) {
        (void)tripi_http_conn_send_openai_error(conn, 503, "Service Unavailable", "auth not initialized");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_principal(p4, conn, &princ) || !tripi_auth_can_mutate_model(p4->auth, &princ)) {
        int st = (!princ.authenticated) ? 401
               : (!tripi_auth_admin_enabled(p4->auth) ? 503 : 403);
        (void)tripi_http_conn_send_openai_error(
            conn, st, tripi_p4_http_status_text(st),
            "recall vector migration requires scoped admin credentials with --enable-admin");
        return;
    }

    char perr[256] = {0};
    TriPiJson *j = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                          2u * 1024u * 1024u, perr, sizeof(perr));
    if (!j || j->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                                perr[0] ? perr : "invalid JSON body");
        return;
    }

    const char *action = tripi_json_get_str(j, "action", "migrate");
    const char *index_root = tripi_json_get_str(j, "index_root", NULL);
    if (!index_root || !index_root[0]) {
        index_root = p4->recall_dir[0] ? p4->recall_dir : NULL;
    }
    if (!index_root || !index_root[0] || strstr(index_root, "..") != NULL) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "index_root",
                                                      "valid 'index_root' path is required");
        return;
    }

    char err[256] = {0};
    if (strcmp(action, "inspect") == 0) {
        TriPiRecallStoreInspect insp;
        memset(&insp, 0, sizeof(insp));
        TriPiRecallMigrateStatus st = tripi_recall_detect_store_kind(index_root, &insp, err, sizeof(err));
        tripi_json_free(j);
        if (st != TRIPI_RECALL_MIG_OK && insp.kind != TRIPI_RECALL_STORE_LEGACY_HASH &&
            insp.kind != TRIPI_RECALL_STORE_LEGACY_STATIC && insp.kind != TRIPI_RECALL_STORE_EMPTY) {
            (void)tripi_http_conn_send_openai_error(conn, 422, "Unprocessable Entity",
                                                    err[0] ? err : tripi_recall_migrate_status_name(st));
            return;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        tripi_jb_puts(&jb, "{\"status\":\"ok\",\"store_kind\":");
        tripi_jb_cstr(&jb, tripi_recall_store_kind_name(insp.kind));
        tripi_jb_printf(&jb, ",\"requires_explicit_rebuild\":%s,\"active_generation\":%" PRIu64
                        ",\"has_previous_generation\":%s,\"previous_generation\":%" PRIu64,
                        insp.requires_explicit_rebuild ? "true" : "false",
                        insp.active_generation,
                        insp.has_previous_generation ? "true" : "false",
                        insp.previous_generation);
        if (insp.has_active_identity) {
            tripi_jb_puts(&jb, ",\"active_identity\":");
            p4_jb_append_vec_identity(&jb, &insp.active_identity);
        }
        tripi_jb_putc(&jb, '}');
        (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
        return;
    }

    if (strcmp(action, "rollback") == 0) {
        uint64_t restored_gen = 0u;
        tripi_recall_vec_identity_t restored_id;
        memset(&restored_id, 0, sizeof(restored_id));
        TriPiRecallMigrateStatus st = tripi_recall_migrate_rollback(
            index_root, &restored_gen, &restored_id, err, sizeof(err));
        tripi_json_free(j);
        if (st != TRIPI_RECALL_MIG_OK) {
            int hst = (st == TRIPI_RECALL_MIG_ERR_NO_PREVIOUS_GEN || st == TRIPI_RECALL_MIG_ERR_NOT_FOUND)
                    ? 404 : 409;
            (void)tripi_http_conn_send_openai_error(conn, hst, tripi_p4_http_status_text(hst),
                                                    err[0] ? err : tripi_recall_migrate_status_name(st));
            return;
        }
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512u);
        tripi_jb_printf(&jb, "{\"status\":\"ok\",\"restored_generation\":%" PRIu64 ",\"identity\":",
                        restored_gen);
        p4_jb_append_vec_identity(&jb, &restored_id);
        tripi_jb_putc(&jb, '}');
        (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
        tripi_jb_free(&jb);
        return;
    }

    if (strcmp(action, "migrate") != 0) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "action",
                                                      "action must be 'inspect', 'migrate', or 'rollback'");
        return;
    }

    const char *prov_s = tripi_json_get_str(j, "provider", "legacy_hash");
    const char *pool_s = tripi_json_get_str(j, "pooling", "hash");
    const char *norm_s = tripi_json_get_str(j, "norm", "l2");
    const char *mid_s  = tripi_json_get_str(j, "model_id", "");
    const char *instr  = tripi_json_get_str(j, "instruction", "");
    int64_t vdim       = tripi_json_get_i64(j, "vector_dim", 128);
    int64_t bsz        = tripi_json_get_i64(j, "batch_size", 32);
    bool read_active   = tripi_json_get_bool(j, "read_from_active_gen", false);

    TriPiRecallVecProviderKind pkind = TRIPI_RECALL_VEC_PROV_UNKNOWN;
    TriPiRecallVecPooling      pool  = TRIPI_RECALL_VEC_POOL_NONE;
    TriPiRecallVecNormMode     norm  = TRIPI_RECALL_VEC_NORM_NONE;
    if (tripi_recall_vec_provider_parse(prov_s, &pkind) != 0 ||
        tripi_recall_vec_pooling_parse(pool_s, &pool) != 0 ||
        tripi_recall_vec_norm_parse(norm_s, &norm) != 0 ||
        vdim <= 0 || (uint64_t)vdim > TRIPI_RECALL_MIG_MAX_VECTOR_DIM) {
        tripi_json_free(j);
        (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                                "invalid provider, pooling, norm, or vector_dim");
        return;
    }

    tripi_recall_vec_identity_t tid;
    tripi_recall_vec_identity_init(&tid);
    tid.provider_kind      = pkind;
    tid.pooling_rule       = pool;
    tid.normalization_mode = norm;
    tid.vector_dim         = (uint32_t)vdim;
    snprintf(tid.model_id, sizeof(tid.model_id), "%s", mid_s[0] ? mid_s : prov_s);
    tripi_sha256_bytes_hex(tid.model_id, strlen(tid.model_id), tid.model_weights_sha256);
    tripi_sha256_bytes_hex(prov_s, strlen(prov_s), tid.tokenizer_sha256);
    tripi_recall_vec_identity_set_instruction(&tid, instr, strlen(instr));

    /* Optional inline source docs array (for fresh / explicit migration) */
    TriPiRecallMigrateDoc *docs = NULL;
    size_t n_docs = 0u;
    const TriPiJson *jdocs = tripi_json_get(j, "docs");
    if (!read_active && jdocs && jdocs->type == TRIPI_JSON_ARRAY && jdocs->v.arr.len > 0u) {
        n_docs = jdocs->v.arr.len;
        docs = (TriPiRecallMigrateDoc *)calloc(n_docs, sizeof(TriPiRecallMigrateDoc));
        if (!docs) {
            tripi_json_free(j);
            (void)tripi_http_conn_send_openai_error(conn, 500, "Internal Server Error", "out of memory");
            return;
        }
        for (size_t i = 0u; i < n_docs; i++) {
            const TriPiJson *d = jdocs->v.arr.items[i];
            if (!d || d->type != TRIPI_JSON_OBJECT) {
                free(docs);
                tripi_json_free(j);
                (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "each doc must be an object");
                return;
            }
            const TriPiJson *jt = tripi_json_get(d, "text");
            const char *did = tripi_json_get_str(d, "doc_id", NULL);
            if (!did || !did[0] || !jt || jt->type != TRIPI_JSON_STRING || jt->v.str.len == 0u) {
                free(docs);
                tripi_json_free(j);
                (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request",
                                                        "each doc requires non-empty 'doc_id' and 'text'");
                return;
            }
            docs[i].doc_id   = did;
            docs[i].chunk_id = tripi_json_get_i64(d, "chunk_id", (int64_t)(i + 1u));
            docs[i].text     = jt->v.str.s;
            docs[i].text_len = jt->v.str.len;
            docs[i].scope    = tripi_recall_scope_repo();

            const TriPiJson *jscp = tripi_json_get(d, "scope");
            if (jscp && jscp->type == TRIPI_JSON_OBJECT) {
                const char *smode = tripi_json_get_str(jscp, "mode", "repo");
                const char *st    = tripi_json_get_str(jscp, "tenant_id", "");
                const char *sc    = tripi_json_get_str(jscp, "conv_id", "");
                int s_rc = 0;
                if (strcmp(smode, "conversation") == 0) {
                    s_rc = tripi_recall_scope_init_conversation(&docs[i].scope, st, sc, false);
                } else if (strcmp(smode, "tenant") == 0) {
                    s_rc = tripi_recall_scope_init_tenant(&docs[i].scope, st, false);
                } else if (strcmp(smode, "repo") != 0) {
                    s_rc = -1;
                }
                if (s_rc != 0) {
                    free(docs);
                    tripi_json_free(j);
                    (void)tripi_http_conn_send_openai_error(conn, 400, "Bad Request", "invalid doc scope");
                    return;
                }
            }
        }
    }

    P4MigrateEncCtx mctx;
    memset(&mctx, 0, sizeof(mctx));
    mctx.p4            = p4;
    mctx.provider_kind = pkind;
    mctx.model_id_opt  = mid_s[0] ? mid_s : NULL;

    TriPiRecallMigrateRequest mreq;
    tripi_recall_migrate_request_init(&mreq);
    mreq.index_root           = index_root;
    mreq.target_identity      = tid;
    mreq.docs                 = docs;
    mreq.n_docs               = n_docs;
    mreq.read_from_active_gen = read_active;
    mreq.encoder_fn           = p4_migrate_encoder_cb;
    mreq.encoder_ctx          = &mctx;
    mreq.encode_batch_size    = (bsz > 0 && bsz <= 256) ? (size_t)bsz : 32u;
    mreq.auto_self_sanity     = true;

    TriPiRecallMigrateReport mrep;
    memset(&mrep, 0, sizeof(mrep));
    TriPiRecallMigrateStatus mst = tripi_recall_migrate_run(&mreq, &mrep, err, sizeof(err));
    free(docs);
    tripi_json_free(j);

    if (mst != TRIPI_RECALL_MIG_OK) {
        int hst = (mst == TRIPI_RECALL_MIG_ERR_INVAL || mst == TRIPI_RECALL_MIG_ERR_SCOPE_VIOLATION)
                ? 400
                : ((mst == TRIPI_RECALL_MIG_ERR_NOT_FOUND) ? 404 : 500);
        (void)tripi_http_conn_send_openai_error(conn, hst, tripi_p4_http_status_text(hst),
                                                err[0] ? err : tripi_recall_migrate_status_name(mst));
        return;
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    tripi_jb_printf(&jb,
        "{\"status\":\"ok\",\"new_generation\":%" PRIu64 ",\"previous_generation\":%" PRIu64
        ",\"had_previous_generation\":%s,\"total_docs_migrated\":%zu,\"total_scopes_migrated\":%zu"
        ",\"repo_docs_migrated\":%zu,\"private_docs_migrated\":%zu,\"sanity_probes_passed\":%zu"
        ",\"swapped_atomically\":%s,\"identity\":",
        mrep.new_generation, mrep.previous_generation,
        mrep.had_previous_generation ? "true" : "false",
        mrep.total_docs_migrated, mrep.total_scopes_migrated,
        mrep.repo_docs_migrated, mrep.private_docs_migrated,
        mrep.sanity_probes_passed, mrep.swapped_atomically ? "true" : "false");
    p4_jb_append_vec_identity(&jb, &tid);
    tripi_jb_putc(&jb, '}');
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

/* ============================================================================
 * 4.4 (S8): Opt-In Ollama Hub (/api/blobs/{digest} streaming + /api/{create,copy,delete,pull,push})
 * ============================================================================ */

static void hub_send_err_resp(TriPiHttpConn *conn, bool is_head, TriPiHubError err, const char *msg) {
    int st = tripi_ollama_hub_error_http_status(err);
    const char *st_txt = tripi_p4_http_status_text(st);
    const char *m = (msg && msg[0]) ? msg : tripi_ollama_hub_error_str(err);
    if (is_head) {
        (void)tripi_http_conn_send_text_ex(conn, st, st_txt, "application/json; charset=utf-8",
                                           NULL, NULL, 0u);
    } else {
        (void)tripi_http_conn_send_ollama_error(conn, st, st_txt, m);
    }
}

static bool hub_require_enabled_and_admin(TriPiServerP4State *p4,
                                          TriPiHttpConn *conn,
                                          bool is_head,
                                          TriPiAuthPrincipal *out_princ) {
    if (!p4 || !p4->enable_ollama_hub || !p4->ollama_hub) {
        hub_send_err_resp(conn, is_head, TRIPI_HUB_ERR_DISABLED,
                          "Ollama model hub is disabled (pass --enable-ollama-hub to enable)");
        return false;
    }
    if (!p4_get_principal(p4, conn, out_princ) || !p4->auth ||
        !tripi_auth_can_mutate_model(p4->auth, out_princ)) {
        TriPiHubError herr = (!out_princ->authenticated)
                           ? TRIPI_HUB_ERR_UNAUTHENTICATED
                           : (!tripi_auth_admin_enabled(p4->auth)
                                  ? TRIPI_HUB_ERR_DISABLED : TRIPI_HUB_ERR_FORBIDDEN);
        hub_send_err_resp(conn, is_head, herr,
                          "Ollama hub operations require scoped admin credentials with --enable-admin");
        return false;
    }
    return true;
}

static void route_hub_blob_head(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    TriPiAuthPrincipal princ;
    if (!hub_require_enabled_and_admin(p4, conn, true, &princ)) return;

    char digest[TRIPI_HUB_DIGEST_BUF], hex[TRIPI_SHA256_HEX], err[256] = {0};
    TriPiHubError perr = tripi_ollama_hub_validate_blob_path(req->path, digest, hex, err, sizeof(err));
    if (perr != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, true, perr, err);
        return;
    }
    TriPiHubBlobInfo info;
    TriPiHubError rc = tripi_ollama_hub_blob_head(p4->ollama_hub, &princ, digest, &info, err, sizeof(err));
    if (rc != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, true, rc, err);
        return;
    }
    char extra[256];
    snprintf(extra, sizeof(extra),
             "Docker-Content-Digest: %s\r\nX-TriPi-Blob-Size: %" PRIu64 "\r\n",
             info.digest, info.size_bytes);
    (void)tripi_http_conn_send_text_ex(conn, 200, "OK", "application/octet-stream",
                                       extra, NULL, 0u);
}

typedef struct {
    TriPiServerP4State     *p4;
    TriPiOllamaBlobSession *bsess;
    bool                    is_chunked;
    bool                    committed;
    bool                    failed;
    TriPiHubError           err_code;
    char                    err_msg[256];
} HubBlobStreamCtx;

static int hub_blob_feed_chunked_wire(HubBlobStreamCtx *sc, const uint8_t *wire, size_t len) {
    size_t off = 0u;
    while (off < len) {
        size_t consumed = 0u;
        TriPiHubError herr = TRIPI_HUB_OK;
        TriPiUploadChunkResult cres = tripi_ollama_hub_blob_feed_chunked(
            sc->bsess, wire + off, len - off, &consumed, &herr, sc->err_msg, sizeof(sc->err_msg));
        if (cres == TRIPI_UPLOAD_CHUNK_ERROR || herr != TRIPI_HUB_OK) {
            sc->failed   = true;
            sc->err_code = (herr != TRIPI_HUB_OK) ? herr : TRIPI_HUB_ERR_INVALID_ARG;
            return -1;
        }
        if (consumed == 0u) {
            sc->failed   = true;
            sc->err_code = TRIPI_HUB_ERR_INVALID_ARG;
            snprintf(sc->err_msg, sizeof(sc->err_msg), "stalled chunked blob upload");
            return -1;
        }
        off += consumed;
    }
    return 0;
}

static int hub_blob_stream_on_begin(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                    void *route_ctx, void **out_stream_ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)route_ctx;
    if (out_stream_ctx) *out_stream_ctx = NULL;

    TriPiAuthPrincipal princ;
    if (!hub_require_enabled_and_admin(p4, conn, false, &princ)) return -1;

    char digest[TRIPI_HUB_DIGEST_BUF], hex[TRIPI_SHA256_HEX], err[256] = {0};
    TriPiHubError perr = tripi_ollama_hub_validate_blob_path(req->path, digest, hex, err, sizeof(err));
    if (perr != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, false, perr, err);
        return -1;
    }

    TriPiUploadFraming framing = req->transfer_encoding_chunked
                               ? TRIPI_UPLOAD_FRAMING_CHUNKED
                               : TRIPI_UPLOAD_FRAMING_FIXED;
    uint64_t decl = req->has_content_length ? (uint64_t)req->content_length : 0u;

    TriPiOllamaBlobSession *bsess = NULL;
    TriPiHubError rc = tripi_ollama_hub_blob_begin(
        p4->ollama_hub, &princ, digest, framing, decl, req->has_content_length, 0u,
        &bsess, err, sizeof(err));
    if (rc != TRIPI_HUB_OK || !bsess) {
        hub_send_err_resp(conn, false, rc, err);
        return -1;
    }

    HubBlobStreamCtx *sc = (HubBlobStreamCtx *)calloc(1u, sizeof(HubBlobStreamCtx));
    if (!sc) {
        tripi_ollama_hub_blob_abort(bsess);
        tripi_ollama_hub_blob_session_destroy(bsess);
        hub_send_err_resp(conn, false, TRIPI_HUB_ERR_OOM, "out of memory");
        return -1;
    }
    sc->p4         = p4;
    sc->bsess      = bsess;
    sc->is_chunked = (framing == TRIPI_UPLOAD_FRAMING_CHUNKED);
    if (out_stream_ctx) *out_stream_ctx = sc;
    return 0;
}

static int hub_blob_stream_on_chunk(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                    const uint8_t *data, size_t len,
                                    void *route_ctx, void *stream_ctx) {
    (void)conn; (void)req; (void)route_ctx;
    HubBlobStreamCtx *sc = (HubBlobStreamCtx *)stream_ctx;
    if (!sc || !sc->bsess || sc->failed) return -1;
    if (len == 0u) return 0;
    if (sc->is_chunked) {
        char chdr[32];
        int hn = snprintf(chdr, sizeof(chdr), "%zx\r\n", len);
        if (hn <= 0 || (size_t)hn >= sizeof(chdr)) {
            sc->failed   = true;
            sc->err_code = TRIPI_HUB_ERR_IO;
            return -1;
        }
        if (hub_blob_feed_chunked_wire(sc, (const uint8_t *)chdr, (size_t)hn) != 0 ||
            hub_blob_feed_chunked_wire(sc, data, len) != 0 ||
            hub_blob_feed_chunked_wire(sc, (const uint8_t *)"\r\n", 2u) != 0) {
            return -1;
        }
        return 0;
    }
    TriPiHubError rc = tripi_ollama_hub_blob_write(sc->bsess, data, len,
                                                   sc->err_msg, sizeof(sc->err_msg));
    if (rc != TRIPI_HUB_OK) {
        sc->failed   = true;
        sc->err_code = rc;
        return -1;
    }
    return 0;
}

static void hub_blob_stream_on_finish(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                      size_t total_body_bytes,
                                      void *route_ctx, void *stream_ctx) {
    (void)req; (void)total_body_bytes; (void)route_ctx;
    HubBlobStreamCtx *sc = (HubBlobStreamCtx *)stream_ctx;
    if (!sc) return;

    if (!sc->failed && sc->is_chunked && sc->bsess) {
        (void)hub_blob_feed_chunked_wire(sc, (const uint8_t *)"0\r\n\r\n", 5u);
    }

    if (sc->failed) {
        tripi_ollama_hub_blob_abort(sc->bsess);
        tripi_ollama_hub_blob_session_destroy(sc->bsess);
        hub_send_err_resp(conn, false, sc->err_code, sc->err_msg);
        free(sc);
        return;
    }

    TriPiHubBlobInfo info;
    char err[256] = {0};
    TriPiHubError rc = tripi_ollama_hub_blob_commit(sc->bsess, &info, err, sizeof(err));
    sc->committed = true;
    tripi_ollama_hub_blob_session_destroy(sc->bsess);
    free(sc);

    if (rc != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, false, rc, err);
        return;
    }

    char extra[160];
    snprintf(extra, sizeof(extra), "Docker-Content-Digest: %s\r\n", info.digest);
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"digest\":");
    tripi_jb_cstr(&jb, info.digest);
    tripi_jb_printf(&jb, ",\"size\":%" PRIu64 ",\"deduplicated\":%s}",
                    info.size_bytes, info.deduplicated ? "true" : "false");
    (void)tripi_http_conn_send_json_ex(conn, 201, "Created", extra, jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void hub_blob_stream_on_abort(TriPiHttpConn *conn, const TriPiHttpReq *req,
                                     TriPiHttpStreamAbortReason reason,
                                     void *route_ctx, void *stream_ctx) {
    (void)req; (void)route_ctx;
    HubBlobStreamCtx *sc = (HubBlobStreamCtx *)stream_ctx;
    if (!sc) return;
    if (sc->bsess) {
        if (!sc->committed) tripi_ollama_hub_blob_abort(sc->bsess);
        tripi_ollama_hub_blob_session_destroy(sc->bsess);
        sc->bsess = NULL;
    }
    if (!conn->headers_sent) {
        if (sc->failed) {
            hub_send_err_resp(conn, false, sc->err_code, sc->err_msg);
        } else if (reason == TRIPI_HTTP_STREAM_ABORT_SINK_ERROR) {
            hub_send_err_resp(conn, false, TRIPI_HUB_ERR_IO, "blob upload aborted");
        }
    }
    free(sc);
}

static const TriPiHttpStreamSink k_hub_blob_stream_sink = {
    .on_begin        = hub_blob_stream_on_begin,
    .on_chunk        = hub_blob_stream_on_chunk,
    .on_finish       = hub_blob_stream_on_finish,
    .on_abort        = hub_blob_stream_on_abort,
    .max_chunks      = 0u,
    .max_wire_bytes  = 0u,
    .body_timeout_ms = 300000,
};

static void route_hub_create(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    TriPiAuthPrincipal princ;
    if (!hub_require_enabled_and_admin(p4, conn, false, &princ)) return;

    char err[256] = {0};
    TriPiHubCreateResult res;
    TriPiHubError rc = tripi_ollama_hub_create_model_json(
        p4->ollama_hub, &princ, req->body ? req->body : "", req->body_len, &res, err, sizeof(err));
    if (rc != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, false, rc, err);
        return;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_puts(&jb, ",\"digest\":");
    tripi_jb_cstr(&jb, res.manifest_digest);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 ",\"blobs_referenced\":%" PRIu32
                    ",\"adapters_registered\":%" PRIu32 "}",
                    res.catalog_version, res.blobs_referenced, res.adapters_registered);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_hub_copy(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    TriPiAuthPrincipal princ;
    if (!hub_require_enabled_and_admin(p4, conn, false, &princ)) return;

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_err_resp(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/copy");
        return;
    }
    const char *src = tripi_json_get_str(root, "source", NULL);
    const char *dst = tripi_json_get_str(root, "destination", NULL);
    if (!src || !src[0] || !dst || !dst[0]) {
        tripi_json_free(root);
        hub_send_err_resp(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          "/api/copy requires 'source' and 'destination'");
        return;
    }
    TriPiHubCopyResult res;
    TriPiHubError rc = tripi_ollama_hub_copy_model(p4->ollama_hub, &princ, src, dst, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, false, rc, err);
        return;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"source\":");
    tripi_jb_cstr(&jb, res.source);
    tripi_jb_puts(&jb, ",\"destination\":");
    tripi_jb_cstr(&jb, res.destination);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 "}", res.catalog_version);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_hub_delete(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    TriPiAuthPrincipal princ;
    if (!hub_require_enabled_and_admin(p4, conn, false, &princ)) return;

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_err_resp(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/delete");
        return;
    }
    const char *mstr = tripi_json_get_str(root, "model", NULL);
    if (!mstr || !mstr[0]) mstr = tripi_json_get_str(root, "name", NULL);
    if (!mstr || !mstr[0]) {
        tripi_json_free(root);
        hub_send_err_resp(conn, false, TRIPI_HUB_ERR_INVALID_ARG, "missing 'model' for /api/delete");
        return;
    }
    TriPiHubDeleteResult res;
    TriPiHubError rc = tripi_ollama_hub_delete_model(p4->ollama_hub, &princ, mstr, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, false, rc, err);
        return;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 256u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 ",\"blobs_reclaimed\":%" PRIu32
                    ",\"blobs_preserved\":%" PRIu32 ",\"bytes_reclaimed\":%" PRIu64 "}",
                    res.catalog_version, res.blobs_reclaimed,
                    res.blobs_preserved, res.bytes_reclaimed);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_hub_pull(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    TriPiAuthPrincipal princ;
    if (!hub_require_enabled_and_admin(p4, conn, false, &princ)) return;

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_err_resp(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/pull");
        return;
    }
    TriPiHubPullRequest preq;
    memset(&preq, 0, sizeof(preq));
    preq.model            = tripi_json_get_str(root, "model", NULL);
    if (!preq.model || !preq.model[0]) preq.model = tripi_json_get_str(root, "name", NULL);
    preq.registry_host    = tripi_json_get_str(root, "registry", NULL);
    preq.pinned_digest    = tripi_json_get_str(root, "digest", NULL);
    if (!preq.pinned_digest || !preq.pinned_digest[0]) preq.pinned_digest = tripi_json_get_str(root, "revision", NULL);
    preq.manifest_url_opt = tripi_json_get_str(root, "manifest_url", NULL);

    TriPiHubPullResult res;
    TriPiHubError rc = tripi_ollama_hub_pull(p4->ollama_hub, &princ, &preq, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, false, rc, err);
        return;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_puts(&jb, ",\"digest\":");
    tripi_jb_cstr(&jb, res.manifest_digest);
    tripi_jb_printf(&jb, ",\"catalog_version\":%" PRIu64 ",\"blobs_downloaded\":%" PRIu32
                    ",\"blobs_reused\":%" PRIu32 ",\"blobs_resumed\":%" PRIu32 "}",
                    res.catalog_version, res.blobs_downloaded, res.blobs_reused, res.blobs_resumed);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

static void route_hub_push(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    TriPiAuthPrincipal princ;
    if (!hub_require_enabled_and_admin(p4, conn, false, &princ)) return;

    char err[256] = {0};
    TriPiJson *root = tripi_strict_cfg_parse(req->body ? req->body : "", req->body_len,
                                             64u * 1024u, err, sizeof(err));
    if (!root || root->type != TRIPI_JSON_OBJECT) {
        tripi_json_free(root);
        hub_send_err_resp(conn, false, TRIPI_HUB_ERR_INVALID_ARG,
                          err[0] ? err : "invalid JSON body for /api/push");
        return;
    }
    TriPiHubPushRequest preq;
    memset(&preq, 0, sizeof(preq));
    preq.model           = tripi_json_get_str(root, "model", NULL);
    if (!preq.model || !preq.model[0]) preq.model = tripi_json_get_str(root, "name", NULL);
    preq.registry_host   = tripi_json_get_str(root, "registry", NULL);
    preq.remote_repo_opt = tripi_json_get_str(root, "remote_repo", NULL);
    preq.base_url_opt    = tripi_json_get_str(root, "base_url", NULL);

    TriPiHubPushResult res;
    TriPiHubError rc = tripi_ollama_hub_push(p4->ollama_hub, &princ, &preq, &res, err, sizeof(err));
    tripi_json_free(root);
    if (rc != TRIPI_HUB_OK) {
        hub_send_err_resp(conn, false, rc, err);
        return;
    }
    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 320u);
    tripi_jb_puts(&jb, "{\"status\":\"success\",\"model\":");
    tripi_jb_cstr(&jb, res.model);
    tripi_jb_puts(&jb, ",\"digest\":");
    tripi_jb_cstr(&jb, res.manifest_digest);
    tripi_jb_printf(&jb, ",\"blobs_pushed\":%" PRIu32 ",\"blobs_skipped\":%" PRIu32
                    ",\"bytes_pushed\":%" PRIu64 "}",
                    res.blobs_pushed, res.blobs_skipped, res.bytes_pushed);
    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

int tripi_server_p4_ollama_hub_init(TriPiServerP4State *p4,
                                    bool enable_hub,
                                    const char *hub_dir,
                                    bool allow_remote,
                                    bool allow_push,
                                    const char *const *allowed_hosts,
                                    size_t n_allowed_hosts,
                                    const TriPiHubRemoteConfig *remote_override,
                                    char *err_buf, size_t err_cap) {
    if (!p4) return -1;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    p4->enable_ollama_hub = enable_hub;
    if (!enable_hub) return 0;

    if (!hub_dir || !hub_dir[0] || strlen(hub_dir) >= sizeof(p4->ollama_hub_dir)) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "--enable-ollama-hub requires a valid --ollama-hub-dir path");
        }
        return -1;
    }
    snprintf(p4->ollama_hub_dir, sizeof(p4->ollama_hub_dir), "%s", hub_dir);

    TriPiOllamaHubConfig hcfg;
    tripi_ollama_hub_config_default(&hcfg, p4->ollama_hub_dir);
    hcfg.auth          = p4->auth;
    hcfg.model_mgr     = p4->models ? tripi_server_models_manager(p4->models) : NULL;
    hcfg.lora_registry = p4->lora_registry;
    hcfg.admin_enabled = p4->auth ? tripi_auth_admin_enabled(p4->auth) : false;

    if (remote_override) {
        hcfg.remote = *remote_override;
    } else {
        hcfg.remote.enabled    = allow_remote;
        hcfg.remote.allow_push = allow_push;
        for (size_t i = 0u; i < n_allowed_hosts && i < TRIPI_HUB_MAX_ALLOWED_HOSTS; i++) {
            if (!allowed_hosts[i] || !allowed_hosts[i][0]) continue;
            snprintf(hcfg.remote.allowed_hosts[hcfg.remote.n_allowed_hosts],
                     sizeof(hcfg.remote.allowed_hosts[0]), "%s", allowed_hosts[i]);
            hcfg.remote.n_allowed_hosts++;
            if (allow_push && hcfg.remote.n_push_allowed_hosts < TRIPI_HUB_MAX_ALLOWED_HOSTS) {
                snprintf(hcfg.remote.push_allowed_hosts[hcfg.remote.n_push_allowed_hosts],
                         sizeof(hcfg.remote.push_allowed_hosts[0]), "%s", allowed_hosts[i]);
                hcfg.remote.n_push_allowed_hosts++;
            }
        }
    }

    /* Wire Phase 4A hardened tripi_tls default ops when no custom TLS ops were injected */
    if (!hcfg.remote.net_hooks.tls_ops.connect_verified) {
        (void)tripi_ollama_hub_default_tls_ops(&hcfg.remote.net_hooks.tls_ops);
    }

    TriPiHubRecoveryStats rec;
    TriPiHubError herr = TRIPI_HUB_OK;
    p4->ollama_hub = tripi_ollama_hub_create(&hcfg, &rec, &herr, err_buf, err_cap);
    if (!p4->ollama_hub) {
        if (err_buf && err_cap > 0u && !err_buf[0]) {
            snprintf(err_buf, err_cap, "failed to initialize Ollama hub (%s)",
                     tripi_ollama_hub_error_str(herr));
        }
        return -1;
    }
    return 0;
}

void tripi_server_p4_ollama_hub_shutdown(TriPiServerP4State *p4) {
    if (!p4) return;
    if (p4->ollama_hub) {
        tripi_ollama_hub_destroy(p4->ollama_hub);
        p4->ollama_hub = NULL;
    }
}

/* ============================================================================
 * 4.6: KV Precision Profiles (tripi_kv_profile.c) & Batch Backend Routing
 *      (tripi_batch_backends.c) Telemetry + Live Eligibility
 * ============================================================================ */

static void p4_build_kv_alloc_from_health(const TriPiServerHealthSummary *hs,
                                          TriPiKvAllocConfig *out_cfg) {
    memset(out_cfg, 0, sizeof(*out_cfg));
    snprintf(out_cfg->model_id, sizeof(out_cfg->model_id), "%.*s",
             (int)(sizeof(out_cfg->model_id) - 1u),
             (hs && hs->has_primary && hs->primary_model_id[0]) ? hs->primary_model_id : "default");

    const TriPiEngineInfo *inf = hs ? &hs->primary_info : NULL;
    out_cfg->n_layers             = (inf && inf->nl > 0) ? (uint32_t)inf->nl : 1u;
    out_cfg->kv_heads             = (inf && inf->NKV > 0) ? (uint32_t)inf->NKV : 4u;
    out_cfg->head_dim             = (inf && inf->HD > 0) ? (uint32_t)inf->HD : 64u;
    out_cfg->max_tmax             = (inf && inf->tmax > 0) ? (uint32_t)inf->tmax : 4096u;
    out_cfg->supported_codec_mask = TRIPI_KV_CODEC_BIT_ALL;

    if (inf && inf->family == TRIPI_FAMILY_GEMMA4 && inf->global_kv_ring > 0) {
        out_cfg->fixed_graph_restricted  = true;
        out_cfg->fixed_graph_flags       = TRIPI_KV_FIXED_GRAPH_RING;
        out_cfg->fixed_profile.codec     = TRIPI_KV_CODEC_Q8_0;
        out_cfg->fixed_profile.tmax      = out_cfg->max_tmax;
        out_cfg->fixed_profile.swa_window = (inf->kv_window > 0) ? (uint32_t)inf->kv_window : 0u;
        out_cfg->fixed_profile.sink_tokens = (inf->kv_sinks > 0) ? (uint32_t)inf->kv_sinks : 0u;
        out_cfg->fixed_profile.layout_flags   = TRIPI_KV_LAYOUT_FLAG_FIXED_RING;
        out_cfg->fixed_profile.layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;
    }
}

static void p4_fill_standard_kv_profiles(const TriPiKvAllocConfig *acfg,
                                         TriPiKvSlotProfile out_profs[5],
                                         size_t *out_n) {
    if (acfg->fixed_graph_restricted) {
        out_profs[0] = acfg->fixed_profile;
        snprintf(out_profs[0].name, sizeof(out_profs[0].name), "fixed_ring");
        *out_n = 1u;
        return;
    }
    static const TriPiKvCodec kCodecs[5] = {
        TRIPI_KV_CODEC_F16, TRIPI_KV_CODEC_Q8_0, TRIPI_KV_CODEC_K8V4_HAD,
        TRIPI_KV_CODEC_HAD4, TRIPI_KV_CODEC_HAD3
    };
    size_t n = 0u;
    for (size_t i = 0u; i < 5u; i++) {
        if ((acfg->supported_codec_mask & tripi_kv_codec_bit(kCodecs[i])) == 0u) continue;
        memset(&out_profs[n], 0, sizeof(out_profs[n]));
        snprintf(out_profs[n].name, sizeof(out_profs[n].name), "%s", tripi_kv_codec_name(kCodecs[i]));
        out_profs[n].codec          = kCodecs[i];
        out_profs[n].tmax           = acfg->max_tmax;
        out_profs[n].layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;
        n++;
    }
    *out_n = n;
}

int tripi_server_p4_kv_init(TriPiServerP4State *p4) {
    if (!p4) return -1;
    pthread_mutex_init(&p4->kv_mu, NULL);
    p4->kv_mu_inited = true;

    TriPiServerHealthSummary hs;
    memset(&hs, 0, sizeof(hs));
    if (p4->ops.get_health_summary) {
        p4->ops.get_health_summary(p4->host_ctx, &hs);
    }
    p4_build_kv_alloc_from_health(&hs, &p4->kv_alloc_cfg);
    if (tripi_kv_alloc_config_validate(&p4->kv_alloc_cfg, NULL, 0u) == TRIPI_KV_OK) {
        TriPiKvSlotPoolConfig pcfg;
        memset(&pcfg, 0, sizeof(pcfg));
        pcfg.max_slots        = 16u;
        pcfg.budget_bytes     = 4ULL * 1024ULL * 1024ULL * 1024ULL;
        pcfg.allocate_backing = false;
        p4->kv_pool = tripi_kv_slot_pool_create(&p4->kv_alloc_cfg, &pcfg, NULL, 0u);
        p4->kv_pool_ready = (p4->kv_pool != NULL);
    }
    return 0;
}

void tripi_server_p4_kv_shutdown(TriPiServerP4State *p4) {
    if (!p4) return;
    if (p4->kv_pool) {
        tripi_kv_slot_pool_destroy(p4->kv_pool);
        p4->kv_pool       = NULL;
        p4->kv_pool_ready = false;
    }
    if (p4->kv_mu_inited) {
        pthread_mutex_destroy(&p4->kv_mu);
        p4->kv_mu_inited = false;
    }
}

bool tripi_server_p4_check_batch_eligibility(TriPiServerP4State *p4,
                                             const TriPiModelRuntime *rt,
                                             bool has_mkkv,
                                             bool has_literal_hints,
                                             bool has_hybrid_state,
                                             int32_t requested_b,
                                             int *out_reason) {
    TriPiBatchRejectReason reason = TRIPI_BATCH_ELIGIBLE;
    if (!rt) {
        if (out_reason) *out_reason = (int)TRIPI_BATCH_REJECT_INVALID_ARG;
        return false;
    }

    TriPiBatchEligibilityQuery q;
    memset(&q, 0, sizeof(q));
    q.requested_batch     = (requested_b > 0) ? requested_b : 1;
    q.backend_max_batch   = (rt->max_batch >= 8) ? 8 : ((rt->max_batch >= 4) ? 4 : ((rt->max_batch >= 2) ? 2 : 1));
    q.max_slots           = (rt->max_batch > 0) ? rt->max_batch * 2 : 4;
    q.has_mkkv            = has_mkkv;
    q.has_literal_hints   = has_literal_hints;
    q.has_hybrid_state    = has_hybrid_state;
    q.hidden_dim          = (rt->info.H > 0) ? rt->info.H : 64;
    q.n_layers            = (rt->info.nl > 0) ? rt->info.nl : 1;

    if (rt->info.has_loopres) {
        q.backend   = TRIPI_BATCH_BACKEND_LOOPRES;
        q.num_loops = (rt->info.loopres_num_loops >= 2) ? rt->info.loopres_num_loops : 2;
    } else if (rt->mm != NULL) {
        q.backend    = TRIPI_BATCH_BACKEND_MM_PREFILL;
        q.proj_dim   = q.hidden_dim;
        q.patch_step = 28;
    } else {
        q.backend   = TRIPI_BATCH_BACKEND_NVME_MOE;
        q.n_experts = 8;
        q.top_k     = 2;
    }

    bool ok = tripi_batch_backend_eligible(&q, &reason, NULL, 0u);
    if (p4 && p4->kv_mu_inited) {
        pthread_mutex_lock(&p4->kv_mu);
        p4->batch_elig_checks++;
        if (ok) p4->batch_elig_accepted++;
        else    p4->batch_elig_rejected++;
        pthread_mutex_unlock(&p4->kv_mu);
    }
    if (out_reason) *out_reason = (int)reason;
    return ok;
}

void tripi_server_p4_append_props_telemetry(TriPiServerP4State *p4,
                                            const TriPiServerHealthSummary *hs,
                                            TriPiJsonBuf *jb) {
    if (!p4 || !jb) return;

    TriPiKvAllocConfig acfg;
    p4_build_kv_alloc_from_health(hs, &acfg);
    TriPiKvSlotProfile profs[5];
    size_t n_profs = 0u;
    p4_fill_standard_kv_profiles(&acfg, profs, &n_profs);

    size_t sel_idx = 0u, sel_bytes = 0u;
    TriPiKvProfileRequest qreq;
    memset(&qreq, 0, sizeof(qreq));
    qreq.required_tmax   = acfg.max_tmax;
    qreq.preferred_codec = (hs && hs->primary_info.kv_type == 1) ? TRIPI_KV_CODEC_Q8_0 : TRIPI_KV_CODEC_F16;
    char digest[TRIPI_SHA256_HEX] = {0};
    bool has_sel = (n_profs > 0u &&
                    tripi_kv_profile_select_prealloc(&acfg, profs, n_profs, &qreq,
                                                     &sel_idx, &sel_bytes, NULL, 0u) == TRIPI_KV_OK);
    if (has_sel) {
        (void)tripi_kv_profile_identity_hash(&acfg, &profs[sel_idx], digest);
    }

    size_t n_inv = 0u;
    (void)tripi_kv_profile_param_inventory(&n_inv);

    tripi_jb_puts(jb, ",\"kv_profile\":{\"active_codec\":");
    tripi_jb_cstr(jb, has_sel ? tripi_kv_codec_name(profs[sel_idx].codec) : "unknown");
    tripi_jb_printf(jb, ",\"slot_bytes\":%zu,\"max_tmax\":%" PRIu32
                    ",\"fixed_graph_restricted\":%s,\"param_inventory_count\":%zu,\"layout_digest\":",
                    sel_bytes, acfg.max_tmax,
                    acfg.fixed_graph_restricted ? "true" : "false", n_inv);
    tripi_jb_cstr(jb, digest);
    tripi_jb_puts(jb, "},\"batch_backends\":{");

    static const TriPiBatchBackendKind kKinds[4] = {
        TRIPI_BATCH_BACKEND_NVME_MOE,
        TRIPI_BATCH_BACKEND_LOOPRES,
        TRIPI_BATCH_BACKEND_FLUNG,
        TRIPI_BATCH_BACKEND_MM_PREFILL,
    };
    int32_t eff_b = (hs && hs->primary_effective_batch_cap > 1) ? hs->primary_effective_batch_cap : 2;
    int32_t bcap  = (eff_b >= 8) ? 8 : ((eff_b >= 4) ? 4 : 2);
    for (size_t i = 0u; i < 4u; i++) {
        if (i > 0u) tripi_jb_putc(jb, ',');
        TriPiBatchEligibilityQuery eq;
        memset(&eq, 0, sizeof(eq));
        eq.backend           = kKinds[i];
        eq.requested_batch   = bcap;
        eq.backend_max_batch = bcap;
        eq.max_slots         = 16;
        eq.hidden_dim        = (hs && hs->primary_info.H > 0) ? hs->primary_info.H : 64;
        eq.n_layers          = (hs && hs->primary_info.nl > 0) ? hs->primary_info.nl : 1;
        eq.n_experts         = 8;
        eq.top_k             = 2;
        eq.num_loops         = 2;
        eq.block_size        = 16;
        eq.flow_steps        = 4;
        eq.proj_dim          = eq.hidden_dim;
        eq.patch_step        = 28;
        TriPiBatchRejectReason rsn = TRIPI_BATCH_ELIGIBLE;
        bool elig = tripi_batch_backend_eligible(&eq, &rsn, NULL, 0u);
        tripi_jb_cstr(jb, tripi_batch_backend_name(kKinds[i]));
        tripi_jb_printf(jb, ":{\"eligible\":%s,\"max_batch\":%d,\"reason\":",
                        elig ? "true" : "false", (int)bcap);
        tripi_jb_cstr(jb, tripi_batch_reject_reason_str(rsn));
        tripi_jb_putc(jb, '}');
    }
    tripi_jb_putc(jb, '}');
}

static void route_admin_kv_profile(TriPiHttpConn *conn, const TriPiHttpReq *req, void *ctx) {
    TriPiServerP4State *p4 = (TriPiServerP4State *)ctx;
    if (!p4 || !p4->auth) {
        (void)tripi_http_conn_send_openai_error(conn, 503, "Service Unavailable", "auth not initialized");
        return;
    }
    TriPiAuthPrincipal princ;
    if (!p4_get_principal(p4, conn, &princ) || !tripi_auth_can_mutate_model(p4->auth, &princ)) {
        int st = (!princ.authenticated) ? 401
               : (!tripi_auth_admin_enabled(p4->auth) ? 503 : 403);
        (void)tripi_http_conn_send_openai_error(
            conn, st, tripi_p4_http_status_text(st),
            "kv-profile admin endpoint requires scoped admin credentials with --enable-admin");
        return;
    }

    TriPiServerHealthSummary hs;
    memset(&hs, 0, sizeof(hs));
    if (p4->ops.get_health_summary) p4->ops.get_health_summary(p4->host_ctx, &hs);

    TriPiKvAllocConfig acfg;
    p4_build_kv_alloc_from_health(&hs, &acfg);
    TriPiKvSlotProfile profs[5];
    size_t n_profs = 0u;
    p4_fill_standard_kv_profiles(&acfg, profs, &n_profs);

    TriPiKvCodec pref = TRIPI_KV_CODEC_Q8_0;
    bool strict_codec = false;
    uint32_t req_tmax = acfg.max_tmax;
    char qval[64];
    if (p4_query_param(req->query, "codec", qval, sizeof(qval)) && qval[0]) {
        if (tripi_kv_codec_parse(qval, &pref) != 0) {
            (void)tripi_http_conn_send_openai_error_param(conn, 400, "Bad Request", "codec",
                                                          "unknown KV codec (expected f16|q8_0|k8v4_had|had4|had3)");
            return;
        }
        strict_codec = true;
    }
    if (p4_query_param(req->query, "tmax", qval, sizeof(qval)) && qval[0]) {
        unsigned long tv = strtoul(qval, NULL, 10);
        if (tv > 0ul && tv <= acfg.max_tmax) req_tmax = (uint32_t)tv;
    }

    TriPiKvProfileRequest qreq;
    memset(&qreq, 0, sizeof(qreq));
    qreq.required_tmax   = req_tmax;
    qreq.preferred_codec = pref;
    qreq.strict_codec    = strict_codec;

    size_t sel_idx = 0u, sel_bytes = 0u;
    char serr[192] = {0};
    int sel_rc = tripi_kv_profile_select_prealloc(&acfg, profs, n_profs, &qreq,
                                                  &sel_idx, &sel_bytes, serr, sizeof(serr));

    TriPiKvSlotPoolStats pstats;
    memset(&pstats, 0, sizeof(pstats));
    uint64_t bchecks = 0u, bacc = 0u, brej = 0u;
    if (p4->kv_mu_inited) {
        pthread_mutex_lock(&p4->kv_mu);
        if (p4->kv_pool) tripi_kv_slot_pool_stats(p4->kv_pool, &pstats);
        bchecks = p4->batch_elig_checks;
        bacc    = p4->batch_elig_accepted;
        brej    = p4->batch_elig_rejected;
        pthread_mutex_unlock(&p4->kv_mu);
    }

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 1536u);
    tripi_jb_puts(&jb, "{\"model_id\":");
    tripi_jb_cstr(&jb, acfg.model_id);
    tripi_jb_printf(&jb, ",\"selection_status\":");
    tripi_jb_cstr(&jb, tripi_kv_profile_status_str((TriPiKvProfileStatus)sel_rc));
    if (sel_rc == TRIPI_KV_OK) {
        char dig[TRIPI_SHA256_HEX] = {0};
        (void)tripi_kv_profile_identity_hash(&acfg, &profs[sel_idx], dig);
        tripi_jb_puts(&jb, ",\"selected_codec\":");
        tripi_jb_cstr(&jb, tripi_kv_codec_name(profs[sel_idx].codec));
        tripi_jb_printf(&jb, ",\"selected_slot_bytes\":%zu,\"layout_digest\":", sel_bytes);
        tripi_jb_cstr(&jb, dig);
    }
    tripi_jb_puts(&jb, ",\"profiles\":[");
    for (size_t i = 0u; i < n_profs; i++) {
        size_t sbytes = 0u;
        (void)tripi_kv_profile_slot_bytes(&acfg, &profs[i], &sbytes);
        char dig[TRIPI_SHA256_HEX] = {0};
        (void)tripi_kv_profile_identity_hash(&acfg, &profs[i], dig);
        if (i > 0u) tripi_jb_putc(&jb, ',');
        tripi_jb_puts(&jb, "{\"codec\":");
        tripi_jb_cstr(&jb, tripi_kv_codec_name(profs[i].codec));
        tripi_jb_printf(&jb, ",\"tmax\":%" PRIu32 ",\"slot_bytes\":%zu,\"cobatch_with_selected\":%s,\"layout_digest\":",
                        profs[i].tmax, sbytes,
                        (sel_rc == TRIPI_KV_OK &&
                         tripi_kv_profiles_batch_compatible(&acfg, &profs[sel_idx], &profs[i]))
                            ? "true" : "false");
        tripi_jb_cstr(&jb, dig);
        tripi_jb_putc(&jb, '}');
    }
    tripi_jb_printf(&jb,
        "],\"slot_pool\":{\"max_slots\":%" PRIu32 ",\"active_slots\":%" PRIu32
        ",\"budget_bytes\":%zu,\"reserved_bytes\":%zu}"
        ",\"batch_eligibility_stats\":{\"checks\":%" PRIu64 ",\"accepted\":%" PRIu64 ",\"rejected\":%" PRIu64 "}",
        pstats.max_slots, pstats.active_slots, pstats.budget_bytes, pstats.reserved_bytes,
        bchecks, bacc, brej);
    tripi_server_p4_append_props_telemetry(p4, &hs, &jb);
    tripi_jb_putc(&jb, '}');

    (void)tripi_http_conn_send_json(conn, 200, "OK", jb.buf, jb.len);
    tripi_jb_free(&jb);
}

/* ============================================================================
 * Route Registration for Phase 4.2 + 4.4 + 4.6
 * ============================================================================ */

int tripi_server_p4_register_embed_rerank_hub_routes(TriPiHttpRouter *router,
                                                     TriPiServerP4State *p4) {
    if (!router || !p4) return -1;

    /* 4.2 (V5): Rerank endpoints (auto-enabled when a RERANK model is configured; 501 otherwise) */
    if (tripi_http_router_add_conn(router, "POST", "/v1/rerank", false, TRIPI_HTTP_ROUTE_INFERENCE, route_v1_rerank,     p4) != 0) return -1;
    if (tripi_http_router_add_conn(router, "POST", "/rerank",    false, TRIPI_HTTP_ROUTE_INFERENCE, route_legacy_rerank, p4) != 0) return -1;

    /* 4.2 (V7) & 4.6: Scoped admin vector migration & KV-profile / batch-backend telemetry */
    const uint32_t adm_flags = TRIPI_HTTP_ROUTE_ADMIN | TRIPI_HTTP_ROUTE_CONTROL;
    if (tripi_http_router_add_conn(router, "POST", "/v1/admin/recall/migrate", false, adm_flags, route_admin_recall_migrate, p4) != 0) return -1;
    if (tripi_http_router_add_conn(router, "GET",  "/v1/admin/kv-profile",     false, adm_flags, route_admin_kv_profile,     p4) != 0) return -1;

    /* 4.4 (S8): Opt-in Ollama Hub routes (scoped admin auth; 503 when --enable-ollama-hub OFF;
     *           O(1)-RSS streaming uploads via tripi_http_router_add_stream for POST/PUT /api/blobs/) */
    const size_t blob_cap = (size_t)(TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES < (uint64_t)SIZE_MAX
                                     ? TRIPI_UPLOAD_DEFAULT_BLOB_MAX_BYTES : (uint64_t)SIZE_MAX);
    if (tripi_http_router_add_conn  (router, "HEAD",   "/api/blobs/", true,  adm_flags,           route_hub_blob_head, p4) != 0) return -1;
    if (tripi_http_router_add_stream(router, "POST",   "/api/blobs/", true,  adm_flags, blob_cap, &k_hub_blob_stream_sink, p4) != 0) return -1;
    if (tripi_http_router_add_stream(router, "PUT",    "/api/blobs/", true,  adm_flags, blob_cap, &k_hub_blob_stream_sink, p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "POST",   "/api/create", false, adm_flags,           route_hub_create,    p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "POST",   "/api/copy",   false, adm_flags,           route_hub_copy,      p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "DELETE", "/api/delete", false, adm_flags,           route_hub_delete,    p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "POST",   "/api/pull",   false, adm_flags,           route_hub_pull,      p4) != 0) return -1;
    if (tripi_http_router_add_conn  (router, "POST",   "/api/push",   false, adm_flags,           route_hub_push,      p4) != 0) return -1;

    return 0;
}

#endif /* !TRIPI_SERVER_RERANK_HEAD_HELPERS_ONLY */
