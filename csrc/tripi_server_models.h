/*
 * tripi_server_models.h - Server-Only Model-Scoped Runtime Bundle, Resolution,
 *                         Lease Lifetime Enforcement, Detached Disconnect Drain,
 *                         Non-Forcing Configured-vs-Loaded Snapshots, and H3
 *                         Per-Model Metrics Sync (Wave 5 Task S5).
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in this module.
 *
 * Lifetime & Isolation Invariants:
 *   1. Each loaded catalog slot owns a self-contained TriPiModelRuntime bundle:
 *      engine, scheduler, tokenizer, defaults, template, media/detection/image
 *      state, prefix-token cache, model-scoped MKKV cache (bound to model_id),
 *      static embedding provider (when role == TRIPI_MODEL_ROLE_EMBED_STATIC),
 *      namespaced persistent checkpoint dir, and model-specific mutexes.
 *   2. Requested model and access compatibility are resolved BEFORE reading
 *      model-specific defaults or triggering lazy loads. Omission is valid ONLY
 *      when a sole compatible default exists (400 ambiguity, 404 unknown,
 *      503 drain/capacity/device conflict, 500 load failure).
 *   3. Generation-checked TriPiModelLease is acquired BEFORE model-dependent
 *      work and held through queued + active execution, final text decode,
 *      stream drain/cancellation, retained MKKV page release, and media cleanup.
 *      Early client disconnects retain operation & lease ownership until
 *      scheduler completion via the detached drainer or synchronous wait.
 *   4. Reverse lifetime teardown order:
 *      scheduler stop & join -> scheduler destroy -> verify MKKV active_refs==0
 *      & destroy MKKV cache -> destroy prefix cache -> destroy aux (det/mm/
 *      embed_static/image) -> destroy engine -> release device reservation.
 *   5. Non-forcing configured-vs-loaded snapshots (/v1/models, /v1/models/{id},
 *      /api/tags, /api/ps, /api/show, /health, /metrics) NEVER trigger lazy
 *      loads and NEVER borrow pointers into TriPiModelRuntime.
 *   6. Bodyless MKKV handle deletion (DELETE /v1/mongrelkv/pages/{id}) resolves an
 *      explicit model (?model=, X-TriPi-Model header, path /{model}/{id},
 *      optional body, or sole compatible default) and NEVER searches other
 *      models for a missing handle.
 */
#ifndef TRIPI_SERVER_MODELS_H
#define TRIPI_SERVER_MODELS_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_anima.h"
#include "tripi_detect.h"
#include "tripi_embed_static.h"
#include "tripi_engine_c.h"
#include "tripi_ideogram4.h"
#include "tripi_json.h"
#include "tripi_metrics.h"
#include "tripi_mkkv_cache.h"
#include "tripi_mm.h"
#include "tripi_model_manager.h"
#include "tripi_prompt.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_tools.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Resolution Status, Operation Kinds & Teardown Audit Events
 * ============================================================================ */

typedef enum {
    TRIPI_SRV_MODELS_OK               =  0,
    TRIPI_SRV_MODELS_ERR_INVALID      = -1, /* HTTP 400: bad args / conflicting selectors */
    TRIPI_SRV_MODELS_ERR_AMBIGUOUS    = -2, /* HTTP 400: omitted model with >1 compatible */
    TRIPI_SRV_MODELS_ERR_INCOMPATIBLE = -3, /* HTTP 400: role incompatible with operation */
    TRIPI_SRV_MODELS_ERR_NOT_FOUND    = -4, /* HTTP 404: unknown model ID or alias */
    TRIPI_SRV_MODELS_ERR_UNAVAILABLE  = -5, /* HTTP 503: draining / capacity / device / shutdown */
    TRIPI_SRV_MODELS_ERR_LOAD_FAILED  = -6, /* HTTP 500: backend load failure / faulted / OOM */
} TriPiServerModelsStatus;

typedef enum {
    TRIPI_SRV_OP_ANY        = 0,
    TRIPI_SRV_OP_CHAT       = 1,
    TRIPI_SRV_OP_COMPLETION = 2,
    TRIPI_SRV_OP_EMBED      = 3,
    TRIPI_SRV_OP_IMAGE      = 4,
    TRIPI_SRV_OP_DETECT     = 5,
    TRIPI_SRV_OP_MKKV       = 6,
    TRIPI_SRV_OP_RECALL     = 7,
    TRIPI_SRV_OP_RERANK     = 8,
} TriPiServerOpKind;

/* Forward declarations for Phase 4.2 contextual/BERT embedder & cross-encoder reranker
 * runtimes (avoids extra link deps in lightweight host model-manager tests). */
struct TriPiEmbedProvider;
struct TriPiEmbedOwner;
struct TriPiBertEncoder;
struct TriPiReranker;

typedef enum {
    TRIPI_TEARDOWN_SCHED_STOP        = 1,
    TRIPI_TEARDOWN_SCHED_DESTROY     = 2,
    TRIPI_TEARDOWN_MKKV_REFS_DRAINED = 3,
    TRIPI_TEARDOWN_MKKV_DESTROY      = 4,
    TRIPI_TEARDOWN_PREFIX_DESTROY    = 5,
    TRIPI_TEARDOWN_AUX_DESTROY       = 6,
    TRIPI_TEARDOWN_ENGINE_DESTROY    = 7,
    TRIPI_TEARDOWN_DEVICE_RELEASE    = 8,
} TriPiTeardownEventKind;

/* ============================================================================
 * Per-Model Runtime Bundle (Owned by TriPiModelManager Slot)
 * ============================================================================ */

typedef struct TriPiModelRuntime {
    /* Identity, catalog metadata & namespacing (immutable once published) */
    char                     model_id[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    char                     model_namespace[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    char                     model_path[TRIPI_CATALOG_PATH_MAX_LEN + 1u];
    char                     checkpoint_dir[TRIPI_CATALOG_PATH_MAX_LEN + 1u];
    char                     tmpl_override[TRIPI_CATALOG_TEMPLATE_MAX_LEN + 1u];
    char                     active_template[64];
    char                     digest[65];
    char                     adapter_digest[65];
    TriPiModelRole           role;
    TriPiDevicePolicy        device_policy;
    size_t                   entry_index;
    uint64_t                 model_file_bytes;
    double                   load_ms;
    int64_t                  load_duration_ns;

    /* Core generative runtime (owned by this model slot) */
    TriPiEngine             *eng;
    TriPiScheduler          *sched;
    const TriPiTokenizer    *tok;          /* borrowed from eng or owned_tok */
    TriPiTokenizer          *owned_tok;    /* optional owned tokenizer (e.g. host mock) */
    TriPiEngineInfo          info;
    int                      prefill_threads; /* effective active prefill threads (0 if non-engine role) */
    int                      decode_threads;  /* effective active decode threads (0 if non-engine role) */
    TriPiGenParams           default_gp;
    TriPiToolParserMode      tool_parser;

    /* Role-specific & auxiliary model-scoped state */
    TriPiEmbedStaticProvider  *embed_static; /* non-NULL when role == TRIPI_MODEL_ROLE_EMBED_STATIC */
    struct TriPiEmbedProvider *embed_ctx;    /* contextual LLM or BERT-backed embed provider (EMBED) */
    struct TriPiEmbedOwner    *embed_owner;  /* single-owner worker for TRIPI_MODEL_ROLE_EMBED */
    struct TriPiBertEncoder   *bert_enc;     /* bidirectional BERT/RoBERTa/XLM-R encoder (EMBED/RERANK) */
    struct TriPiReranker      *reranker;     /* cross-encoder reranker (TRIPI_MODEL_ROLE_RERANK) */
    bool                       embed_is_bidirectional;    /* true when backed by BERT/XLM-R */
    bool                       supports_embed_contextual; /* true when contextual/BERT embed mounted */
    bool                       supports_rerank;           /* true when cross-encoder reranker mounted */
    int32_t                    embed_dim;                 /* native embedding dim for EMBED/EMBED_STATIC */
    TriPiMmContext          *mm;
    TriPiMmInfo              mm_info;
    TriPiDetector           *det;
    bool                     is_anima;
    bool                     is_ideogram4;
    bool                     supports_mkkv;
    bool                     supports_detect;
    bool                     skip_default_sched;
    char                     image_dir[1024];
    TriPiAnimaGenConfig      anima_default_cfg;
    TriPiIdeogram4GenConfig  i4_default_cfg;
    void                    *user_runtime; /* optional backend/mock extension handle */

    /* Model-scoped caches (NEVER shared globally across models) */
    TriPiPromptPrefixCache   prefix_cache;
    TriPiMkkvCache          *mkkv_cache;

    /* Effective S1 queue parameters for this model */
    int32_t                  max_batch;
    int32_t                  max_queued;
    int32_t                  max_queued_per_tenant;
    int32_t                  queue_timeout_ms;

    /* Model-specific synchronization */
    pthread_mutex_t          mm_mu;
    pthread_mutex_t          image_mu;
    pthread_mutex_t          stat_mu;
    bool                     mutexes_inited;

    /* Per-model monotonic H3 metric sync cursors (protected by stat_mu) */
    uint64_t                 sync_prefix_hits;
    uint64_t                 sync_prefix_misses;
    uint64_t                 sync_prefix_saves;
    uint64_t                 sync_prefix_evictions;
    uint64_t                 sync_prefix_evict_blocked;
    uint64_t                 sync_ptok_hits;
    uint64_t                 sync_ptok_misses;
    uint64_t                 sync_disk_hits;
    uint64_t                 sync_disk_saves;
    uint64_t                 sync_disk_rejects;
    uint64_t                 sync_sse_pauses;
    uint64_t                 sync_sse_cancels;
    uint64_t                 sync_spec_passes;
    uint64_t                 sync_spec_committed;
    uint64_t                 sync_spec_skipped;
    uint64_t                 sync_spec_reprobes;
    uint64_t                 sync_spec_off;
    uint64_t                 sync_qrej_global;
    uint64_t                 sync_qrej_tenant;
    uint64_t                 sync_qrej_shutdown;
    uint64_t                 sync_qtimeouts;

    uint64_t                 observed_bytes;
    uint32_t                 reserved_domains; /* Granted TRIPI_LEASE_DEV_* mask (Phase 3A-3) */
} TriPiModelRuntime;

/* ============================================================================
 * Pluggable Backend Runtime Factory & Server Models Config
 * ============================================================================ */

typedef struct TriPiServerRuntimeFactory {
    /* Load role-specific engine/embed_static/mm/det/image fields into `rt`.
     * `rt` already has identity, mutexes, prefix_cache, default_gp, and namespaced
     * checkpoint_dir initialized. Return 0 on success, <0 on failure. */
    int (*load_backend)(const TriPiCatalogModelSpec *spec,
                        void *dev_handle,
                        TriPiModelRuntime *rt,
                        uint64_t *out_actual_bytes,
                        char *err_buf, size_t err_cap,
                        void *user);

    /* Close auxiliary non-engine dependents (det, mm, embed_static, image, owned_tok,
     * user_runtime). Invoked strictly AFTER scheduler stop+destroy and MKKV+prefix
     * cache destroy, and strictly BEFORE destroy_engine. */
    void (*destroy_aux)(const TriPiCatalogModelSpec *spec,
                        TriPiModelRuntime *rt,
                        void *user);

    /* Destroy rt->eng LAST (strictly AFTER scheduler joined and aux destroyed). */
    void (*destroy_engine)(const TriPiCatalogModelSpec *spec,
                           TriPiModelRuntime *rt,
                           void *user);

    /* Optional RAM breakdown probe (delegated from S4 TriPiModelManager). */
    int (*probe_ram)(const TriPiCatalogModelSpec *spec,
                     TriPiModelMemEstimate *out_est,
                     char *err_buf, size_t err_cap,
                     void *user);

    /* Optional custom device reservation override (NULL -> built-in S2-aligned tracker). */
    int  (*device_reserve)(const TriPiCatalogModelSpec *spec,
                           void **out_dev_handle,
                           char *err_buf, size_t err_cap,
                           void *user);
    void (*device_release)(const TriPiCatalogModelSpec *spec,
                           void *dev_handle,
                           void *user);

    /* Optional teardown audit callback verifying strict reverse lifetime order. */
    void (*on_teardown_event)(const char *model_id,
                              TriPiTeardownEventKind ev,
                              size_t detail_val,
                              void *user);

    /* Optional scheduler config hook (legacy CLI slot/watermark/force_batch overrides). */
    void (*customize_sched_cfg)(const TriPiCatalogModelSpec *spec,
                                TriPiSchedulerConfig *io_scfg,
                                void *user);

    /* Optional spec-gate counter reader (NULL when engine C lib is not linked). */
    void (*get_spec_gate_stats)(const TriPiEngine *eng, TriPiSpecGateStats *out, void *user);

    /* Optional hardware domain resolver for device_policy="auto" and explicit policies.
     * When NULL, falls back to tripi_model_spec_default_domains(spec). */
    uint32_t (*resolve_domains)(const TriPiCatalogModelSpec *spec, void *user);

    void *user;
} TriPiServerRuntimeFactory;

typedef struct TriPiServerModelsConfig {
    TriPiModelManagerConfig   mgr_cfg;
    size_t                    mkkv_max_bytes;         /* 0 = default 512 MiB, scaling with MONGRELKV_MAX_BLOB_BYTES */
    size_t                    mkkv_max_entries;       /* default TRIPI_MKKV_CACHE_DEFAULT_MAX_ENTRIES */
    uint32_t                  acquire_wait_timeout_ms;/* 0 = wait for coalesced load completion */
    TriPiToolParserMode       default_tool_parser;    /* default TRIPI_TOOL_PARSER_AUTO */
    bool                      legacy_has_detect_heads;/* true when legacy -m has --detect-heads */
    TriPiDeviceLeaseRegistry *dev_lease_registry;     /* optional external registry (NULL -> owned) */
} TriPiServerModelsConfig;

/* Non-forcing aggregate summary for additive /health fields (zero private fields). */
typedef struct TriPiServerHealthSummary {
    bool            is_legacy_single;
    size_t          models_configured;
    uint32_t        models_loaded;
    uint32_t        models_loading;
    uint32_t        models_draining;
    uint32_t        models_faulted;
    uint32_t        total_active_leases;
    uint32_t        device_reservations;
    uint64_t        ram_budget_bytes;
    uint64_t        ram_reserved_bytes;
    uint64_t        ram_observed_bytes;
    /* Primary / sole model summary for backward-compatible /health fields */
    bool            has_primary;
    char            primary_model_id[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    TriPiEngineInfo primary_info;
    bool            primary_has_mm;
    TriPiMmInfo     primary_mm_info;
    bool            primary_is_image_gen;
    bool            primary_supports_mkkv;
    bool            primary_supports_mkkv_kv_min_pos;
    bool            primary_supports_mkkv_attn_sculpt;
    int             primary_effective_batch_cap;
    char            primary_resolved_cfg_json[1024];
} TriPiServerHealthSummary;

/* Non-forcing role metadata snapshot (Phase 4.2: EMBED / RERANK / etc.). */
typedef struct TriPiServerRoleMeta {
    char            id[TRIPI_CATALOG_ID_MAX_LEN + 1u];
    TriPiModelRole  role;
    TriPiModelState state;
    bool            loaded;
    bool            supports_embeddings;
    bool            supports_rerank;
    bool            embed_is_bidirectional;
    int32_t         embed_dim;
} TriPiServerRoleMeta;

typedef struct TriPiServerModels TriPiServerModels;

/* ============================================================================
 * Lifecycle & Accessors
 * ============================================================================ */

void               tripi_server_models_config_default(TriPiServerModelsConfig *cfg);
TriPiServerModels *tripi_server_models_create(const TriPiModelCatalog *catalog,
                                              const TriPiServerRuntimeFactory *factory,
                                              const TriPiServerModelsConfig *cfg,
                                              char *err_buf, size_t err_cap);
TriPiModelMgrStatus tripi_server_models_preload(TriPiServerModels *sm,
                                                char *err_buf, size_t err_cap);
TriPiModelMgrStatus tripi_server_models_shutdown(TriPiServerModels *sm,
                                                 int32_t drain_timeout_ms);
void               tripi_server_models_destroy(TriPiServerModels *sm);

TriPiModelManager        *tripi_server_models_manager(TriPiServerModels *sm);
TriPiDeviceLeaseRegistry *tripi_server_models_device_registry(TriPiServerModels *sm);
bool               tripi_server_models_is_legacy_single(const TriPiServerModels *sm);
size_t             tripi_server_models_count(const TriPiServerModels *sm);
void               tripi_server_models_set_shutdown_drain_seconds(TriPiServerModels *sm,
                                                                  double seconds);
double             tripi_server_models_shutdown_drain_seconds(TriPiServerModels *sm);
void               tripi_server_models_register_all_metrics(TriPiServerModels *sm,
                                                            TriPiMetrics *metrics);

/* ============================================================================
 * Model Resolution, Role Compatibility & Generation-Checked Leasing
 * ============================================================================ */

const char *tripi_server_models_status_name(TriPiServerModelsStatus st);
int         tripi_server_models_status_http(TriPiServerModelsStatus st);
const char *tripi_server_models_role_name(TriPiModelRole role);
int         tripi_server_models_role_parse(const char *s, TriPiModelRole *out);
bool        tripi_server_models_role_compatible(TriPiModelRole role,
                                                TriPiServerOpKind op,
                                                bool legacy_has_detect);

/* Role inspection & acquisition hooks (Phase 4.2: EMBED contextual/BERT & RERANK). */
size_t tripi_server_models_count_by_role(const TriPiServerModels *sm, TriPiModelRole role);
size_t tripi_server_models_list_by_role(const TriPiServerModels *sm,
                                        TriPiModelRole role,
                                        TriPiServerRoleMeta *out,
                                        size_t cap);

TriPiServerModelsStatus tripi_server_models_resolve_by_role(
    const TriPiServerModels *sm,
    TriPiModelRole role,
    const char *requested_model_opt,
    bool ollama_tag_match,
    size_t *out_index,
    int *out_http_status,
    char *err_buf, size_t err_cap
);

TriPiServerModelsStatus tripi_server_models_acquire_by_role(
    TriPiServerModels *sm,
    TriPiModelRole role,
    const char *requested_model_opt,
    bool ollama_tag_match,
    TriPiModelLease *out_lease,
    int *out_http_status,
    char *err_buf, size_t err_cap
);

/* Direct manager-level acquire-by-role helper: validates exact role match (or sole
 * configured entry for `role` when `id_or_alias_opt` is NULL/empty) before leasing. */
TriPiModelMgrStatus tripi_model_manager_acquire_by_role(
    TriPiModelManager *mgr,
    TriPiModelRole role,
    const char *id_or_alias_opt,
    uint32_t wait_timeout_ms,
    TriPiModelLease *out_lease,
    char *err_buf, size_t err_cap
);

/* Non-forcing catalog resolution (NEVER triggers lazy loads). */
TriPiServerModelsStatus tripi_server_models_resolve_index(
    const TriPiServerModels *sm,
    const char *requested_model,
    TriPiServerOpKind op,
    bool ollama_tag_match,
    size_t *out_index,
    int *out_http_status,
    char *err_buf, size_t err_cap
);

/* Resolve model + check role compatibility + acquire generation-checked TriPiModelLease.
 * Omission (requested_model == NULL or "") succeeds ONLY when a sole compatible default exists.
 * Returns 400 on ambiguity/incompatibility, 404 on unknown, 503 on drain/resource conflict,
 * 500 on load failure. Caller MUST release acquired lease via tripi_server_models_release_lease(). */
TriPiServerModelsStatus tripi_server_models_resolve_and_acquire(
    TriPiServerModels *sm,
    const char *requested_model,
    TriPiServerOpKind op,
    bool ollama_tag_match,
    TriPiModelLease *out_lease,
    int *out_http_status,
    char *err_buf, size_t err_cap
);

TriPiModelRuntime  *tripi_server_models_lease_runtime(const TriPiModelLease *lease);
TriPiModelMgrStatus tripi_server_models_release_lease(TriPiServerModels *sm,
                                                      TriPiModelLease *lease);

/* Populate P1 TriPiPromptModelCtx from a leased TriPiModelRuntime (sets model_namespace!). */
void tripi_server_models_fill_prompt_ctx(const TriPiModelRuntime *rt,
                                         TriPiPromptModelCtx *out);

/* Update cached resolved-config JSON string for a loaded slot (for /health & /metrics). */
void tripi_server_models_set_slot_resolved_cfg(TriPiServerModels *sm,
                                               size_t entry_index,
                                               const char *cfg_json);

/* ============================================================================
 * Active Request Cancellation Registry & Detached Early-Disconnect Drainer
 * ============================================================================ */

/* Register an in-flight TriPiSchedReq while holding a lease so grace-expired server
 * shutdown can safely cancel it without touching any unloaded scheduler. */
uint64_t tripi_server_models_register_active_req(TriPiServerModels *sm, TriPiSchedReq *sreq);
void     tripi_server_models_unregister_active_req(TriPiServerModels *sm, uint64_t reg_id);
void     tripi_server_models_cancel_all_active(TriPiServerModels *sm, const char *reason);

/* Early HTTP client disconnect handoff: cancels `sreq` immediately and transfers ownership
 * of `*io_lease` (zeroing caller's copy), `sreq`, `active_reg_id`, and `cleanup_fn(cleanup_ctx)`
 * to the bounded drainer thread, which waits for scheduler completion, releases `sreq` (draining
 * any retained MKKV page refs), runs `cleanup_fn`, and ONLY THEN releases the model lease. */
int  tripi_server_models_detach_cancelled_op(TriPiServerModels *sm,
                                             TriPiModelLease *io_lease,
                                             TriPiSchedReq *sreq,
                                             uint64_t active_reg_id,
                                             const char *reason,
                                             void (*cleanup_fn)(void *ctx),
                                             void *cleanup_ctx);
void tripi_server_models_wait_detached_ops(TriPiServerModels *sm);
size_t tripi_server_models_pending_detached_ops(TriPiServerModels *sm);

/* ============================================================================
 * Explicit Model Selection for Bodyless MKKV Handle Deletion
 * ============================================================================ */

/* Parse target handle and optional explicit model selector from path, query (?model=),
 * X-TriPi-Model header, or optional JSON body. Supports:
 *   - /v1/mongrelkv/pages/{handle} + ?model=<id>
 *   - /v1/mongrelkv/pages/{handle} + X-TriPi-Model: <id>
 *   - /v1/mongrelkv/pages/{model}/{handle}
 *   - /v1/mongrelkv/pages/{handle} + optional JSON body {"model":"<id>"}
 * Rejects malformed, duplicate, or conflicting selectors with -1 (HTTP 400). */
int tripi_server_models_parse_mkkv_delete_target(
    const char *path,
    const char *query_opt,
    const char *model_hdr_opt,
    const char *body_opt,
    size_t body_len,
    char *out_handle, size_t handle_cap,
    char *out_model, size_t model_cap,
    char *err_buf, size_t err_cap
);

/* Extract handle and optional explicit model from an HTTP DELETE /v1/mongrelkv/pages/... request. */
int tripi_server_models_extract_http_mkkv_delete(
    const TriPiHttpConn *conn,
    const TriPiHttpReq *req,
    char *out_handle, size_t handle_cap,
    char *out_model, size_t model_cap,
    char *err_buf, size_t err_cap
);

/* Delete (tenant_id, handle) strictly from the resolved target model's MKKV cache.
 * NEVER searches other models for a missing handle and NEVER forces a lazy load
 * when the resolved target model is EMPTY/FAULTED. */
TriPiServerModelsStatus tripi_server_models_delete_mkkv_page(
    TriPiServerModels *sm,
    const char *requested_model,
    const char *tenant_id,
    const char *handle,
    bool *out_deleted,
    char *out_resolved_model, size_t out_model_cap,
    int *out_http_status,
    char *err_buf, size_t err_cap
);

/* ============================================================================
 * S1 Queue Control Parsing & Submit Status HTTP Mapping
 * ============================================================================ */

/* Parse optional `tripi_priority` ("batch"|"normal"|"interactive" or -1|0|1) and
 * `tripi_queue_timeout_ms` (exact integer in [0, 300000]) from an OpenAI/Ollama JSON object. */
int tripi_server_models_parse_sched_controls(
    const TriPiJson *jobj,
    TriPiSchedPriority *out_prio,
    uint32_t *out_timeout_ms,
    char *err_buf, size_t err_cap
);

/* Map TriPiSchedSubmitStatus to HTTP code (400/408/429/500/503), Retry-After, and H3 reason. */
int tripi_server_models_sched_submit_http_error(
    TriPiSchedSubmitStatus st,
    int *out_retry_after_s,
    TriPiMetricsQueueRejectReason *out_qrej,
    bool *out_is_timeout,
    const char **out_status_text,
    const char **out_msg
);

/* ============================================================================
 * Non-Forcing Configured-vs-Loaded API Snapshot Formatters (NEVER lazy-load!)
 * ============================================================================ */

int tripi_server_models_format_openai_list(TriPiServerModels *sm, TriPiJsonBuf *jb);

int tripi_server_models_format_openai_get(TriPiServerModels *sm,
                                          const char *id_or_alias,
                                          TriPiJsonBuf *jb,
                                          int *out_http_status,
                                          char *err_buf, size_t err_cap);

int tripi_server_models_format_ollama_tags(TriPiServerModels *sm, TriPiJsonBuf *jb);

int tripi_server_models_format_ollama_ps(TriPiServerModels *sm, TriPiJsonBuf *jb);

int tripi_server_models_format_ollama_show(TriPiServerModels *sm,
                                           const char *req_model_opt,
                                           TriPiJsonBuf *jb,
                                           int *out_http_status,
                                           char *err_buf, size_t err_cap);

/* ============================================================================
 * H3 Per-Model Metrics Sync, Bounded JSON/Prom Extensions & /health Summary
 * ============================================================================ */

/* Refresh value-only cached telemetry for entry_index while caller holds an active lease. */
void tripi_server_models_note_runtime_stats(TriPiServerModels *sm,
                                            size_t entry_index,
                                            TriPiModelRuntime *rt,
                                            TriPiMetrics *metrics_opt);

void tripi_server_models_note_queue_rejection(TriPiServerModels *sm,
                                              size_t entry_index,
                                              bool is_timeout);

/* Synchronize all <=32 model slots & aggregate server RAM/queue/lifecycle gauges into H3
 * without holding any runtime pointers or triggering any lazy loads. */
void tripi_server_models_sync_metrics(TriPiServerModels *sm,
                                      TriPiMetrics *metrics,
                                      const TriPiLifecycleStats *lst_opt,
                                      TriPiMetricsRuntimeGauges *io_gauges);

/* Format additive bounded (<=32 models) JSON fragment (starting with ',') for /metrics.
 * Uses snprintf semantics (returns exact required length excluding NUL). Zero private fields. */
size_t tripi_server_models_format_metrics_json_ext(TriPiServerModels *sm,
                                                   char *out, size_t out_cap);

/* Format additive bounded (<=32 models) Prometheus gauges/counters for /metrics/prometheus.
 * Uses snprintf semantics (returns exact required length excluding NUL). Zero private fields. */
size_t tripi_server_models_format_metrics_prom_ext(TriPiServerModels *sm,
                                                   char *out, size_t out_cap);

/* Capture non-forcing /health summary (zero private fields, zero lazy loads). */
void tripi_server_models_health_summary(TriPiServerModels *sm,
                                        TriPiServerHealthSummary *out);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_MODELS_H */
