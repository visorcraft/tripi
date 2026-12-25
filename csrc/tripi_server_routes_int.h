/*
 * tripi_server_routes_int.h - Internal Server-Only Bridge for Phase 4B Modular
 *                             Route Units (Files/Batches/WebUI, Embed/Rerank/
 *                             Migrate/Ollama-Hub/KV-Profile/Batch-Backends,
 *                             and Guarded Media Fetch/Bounded PDF).
 *
 * Strictly internal to tripi-server and host E2E tests:
 * NEVER exported through libtripi_engine.map, zero abort()/exit().
 */
#ifndef TRIPI_SERVER_ROUTES_INT_H
#define TRIPI_SERVER_ROUTES_INT_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef TRIPI_SERVER_ROUTES_NO_ARTIFACTS_H
#include "tripi_artifacts.h"
#endif
#include "tripi_auth.h"
#include "tripi_bert_enc.h"
#include "tripi_embed.h"
#include "tripi_embed_batch.h"
#include "tripi_episodic_archive.h"
#include "tripi_json.h"
#include "tripi_kv_profile.h"
#include "tripi_lora_registry.h"
#include "tripi_media_fetch.h"
#include "tripi_metrics.h"
#include "tripi_ollama_hub.h"
#include "tripi_pdf.h"
#include "tripi_prompt.h"
#include "tripi_recall_migrate.h"
#include "tripi_recall_plan.h"
#include "tripi_scheduler.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_server_models.h"
#include "tripi_upload.h"

#ifdef __cplusplus
extern "C" {
#endif

struct TriPiArtifactStore;
struct TriPiRerankBertCtx;
struct TriPiRerankCausalCtx;

#define TRIPI_P4_ART_ID_MAX_LEN   64u
#define TRIPI_P4_ART_MODEL_ID_MAX 127u
#define TRIPI_P4_ART_ENDPOINT_MAX 64u

#ifndef TRIPI_SERVER_ROUTES_NO_ARTIFACTS_H
_Static_assert(TRIPI_P4_ART_ID_MAX_LEN == TRIPI_ART_ID_MAX_LEN, "ART_ID_MAX_LEN mismatch");
_Static_assert(TRIPI_P4_ART_MODEL_ID_MAX == TRIPI_ART_MODEL_ID_MAX, "ART_MODEL_ID_MAX mismatch");
_Static_assert(TRIPI_P4_ART_ENDPOINT_MAX == TRIPI_ART_ENDPOINT_MAX, "ART_ENDPOINT_MAX mismatch");
#endif

/* ============================================================================
 * Host Callbacks from csrc/tripi_server_app.c into Phase 4B Route Units
 * ============================================================================ */

typedef struct TriPiServerP4HostOps {
    /* Extract authenticated principal & per-request metrics guard/quota lease. */
    bool (*get_principal)(const TriPiHttpConn *conn, TriPiAuthPrincipal *out_princ);
    TriPiMetricsGuard *(*get_mguard)(const TriPiHttpConn *conn);
    TriPiAuthQuotaLease *(*get_quota_lease)(const TriPiHttpConn *conn);

    /* Record completion into legacy srv->req_ok / srv->req_err counters. */
    void (*note_req_result)(void *host_ctx, bool ok);

    /* Populate TriPiPromptModelCtx from a leased TriPiModelRuntime. */
    void (*fill_prompt_model_ctx)(const TriPiModelRuntime *rt, TriPiPromptModelCtx *out);

    /* Execute one batch item ticket through real TriPiServerModels + TriPiScheduler
     * (at TRIPI_PRIO_BATCH) or embedding runtime. Ticket is const TriPiBatchExecTicket*,
     * out_res is TriPiBatchItemExecResult*, returns TriPiBatchExecOutcome as int. */
    int (*exec_batch_item)(void *host_ctx,
                           const void *ticket_ptr,
                           void *out_res_ptr);

    /* Non-forcing primary model health summary & legacy scheduler config snapshot. */
    void (*get_health_summary)(void *host_ctx, TriPiServerHealthSummary *out);
    void (*get_legacy_sched_cfg)(void *host_ctx, TriPiSchedulerConfig *out);
} TriPiServerP4HostOps;

/* ============================================================================
 * Phase 4B Server Subsystem State (Embedded in ServerState)
 * ============================================================================ */

#define TRIPI_P4_BATCH_QUEUE_CAP 64u

typedef struct TriPiServerP4State {
    /* Borrowed pointers to core server services (owned by ServerState). */
    void                   *host_ctx;
    TriPiServerP4HostOps    ops;
    TriPiServerModels      *models;
    TriPiAuth              *auth;
    TriPiMetrics           *metrics;
    TriPiServerLifecycle   *lifecycle;
    TriPiLoraRegistry      *lora_registry;
    TriPiRecallStore       *recall;
    TriPiEpisodicArchive   *episodic;
    size_t                  max_body_bytes;
    char                    recall_dir[1024];

    /* 4.1 (H7 + D4): Tenant-owned artifact store + durable batch runner */
    struct TriPiArtifactStore *artifacts;
    char                    artifacts_dir[1024];
    uint64_t                artifacts_max_file_bytes;
    pthread_mutex_t         batch_mu;
    pthread_cond_t          batch_cv;
    pthread_t               batch_thread;
    bool                    batch_mu_inited;
    bool                    batch_thread_started;
    bool                    batch_stop;
    char                    batch_queue[TRIPI_P4_BATCH_QUEUE_CAP][TRIPI_P4_ART_ID_MAX_LEN + 1u];
    char                    batch_models[TRIPI_P4_BATCH_QUEUE_CAP][TRIPI_P4_ART_MODEL_ID_MAX + 1u];
    char                    batch_endpoints[TRIPI_P4_BATCH_QUEUE_CAP][TRIPI_P4_ART_ENDPOINT_MAX + 1u];
    size_t                  batch_q_head;
    size_t                  batch_q_tail;
    size_t                  batch_q_count;

    /* 4.3 (D6): Opt-in guarded remote media fetch (always initialized; enabled=false default) */
    TriPiMediaFetcher      *media_fetcher;
    bool                    allow_remote_media;

    /* 4.3 (D7): Opt-in bounded PDF extraction (enabled=false default) */
    TriPiPdfConfig          pdf_cfg;

    /* 4.3: Opt-in static WebUI (enabled=false default) */
    bool                    enable_webui;
    char                    webui_dir[1024];

    /* 4.4 (S8): Opt-in Ollama model hub (enabled=false default) */
    bool                    enable_ollama_hub;
    TriPiOllamaHub         *ollama_hub;
    char                    ollama_hub_dir[1024];

    /* 4.6: KV precision profile pool & batch backend telemetry */
    pthread_mutex_t         kv_mu;
    bool                    kv_mu_inited;
    TriPiKvAllocConfig      kv_alloc_cfg;
    TriPiKvSlotPool        *kv_pool;
    bool                    kv_pool_ready;
    uint64_t                batch_elig_checks;
    uint64_t                batch_elig_accepted;
    uint64_t                batch_elig_rejected;
} TriPiServerP4State;

/* ============================================================================
 * Per-Model Embed/Rerank Extension Blob (Stored in rt->user_runtime by prod factory)
 * ============================================================================ */

typedef enum {
    TRIPI_P4_RT_EXT_NONE   = 0,
    TRIPI_P4_RT_EXT_EMBED  = 1,
    TRIPI_P4_RT_EXT_RERANK = 2,
} TriPiP4RtExtKind;

typedef struct TriPiServerP4RtExt {
    uint32_t                  magic; /* 0x54503452u ("TP4R") */
    TriPiP4RtExtKind          kind;
    TriPiEmbedBatchScheduler *embed_batch_sched;
    void                     *rerank_bert_ctx;
    void                     *rerank_causal_ctx;
    float                    *owned_head_weight;
    float                    *owned_head_bias;
    TriPiGguf                *owned_gguf;
} TriPiServerP4RtExt;

#define TRIPI_P4_RT_EXT_MAGIC 0x54503452u

/* ============================================================================
 * Shared Helpers
 * ============================================================================ */

static inline const char *tripi_p4_http_status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 201: return "Created";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 409: return "Conflict";
        case 410: return "Gone";
        case 413: return "Payload Too Large";
        case 415: return "Unsupported Media Type";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 499: return "Client Closed Request";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 507: return "Insufficient Storage";
        default:  return "Error";
    }
}

/* ============================================================================
 * Unit 1: csrc/tripi_server_routes_files.c (4.1 H7+D4 Files/Batches + 4.3 WebUI)
 * ============================================================================ */

int  tripi_server_p4_files_init(TriPiServerP4State *p4,
                                const char *artifacts_dir,
                                uint64_t max_file_bytes,
                                uint64_t global_quota_bytes,
                                bool cross_tenant_404,
                                bool enable_webui,
                                const char *webui_dir,
                                char *err_buf, size_t err_cap);

void tripi_server_p4_files_stop_workers(TriPiServerP4State *p4);
void tripi_server_p4_files_shutdown(TriPiServerP4State *p4);

int  tripi_server_p4_register_files_and_webui_routes(TriPiHttpRouter *router,
                                                     TriPiServerP4State *p4);

#ifndef TRIPI_SERVER_ROUTES_NO_ARTIFACTS_H
/* Read a tenant-owned PDF artifact by file_id (used by D7 PDF chat/responses/recall). */
int  tripi_server_p4_read_artifact_bytes(TriPiServerP4State *p4,
                                         const TriPiAuthPrincipal *principal,
                                         const char *file_id,
                                         size_t max_bytes,
                                         uint8_t **out_bytes,
                                         size_t *out_len,
                                         TriPiArtifactInfo *out_info,
                                         int *out_http_status,
                                         char *err_buf, size_t err_cap);

/* Publish generated PNG bytes as a tenant-owned expiring img-* artifact for response_format="url". */
int  tripi_server_p4_publish_image_url(TriPiServerP4State *p4,
                                       const TriPiAuthPrincipal *principal,
                                       const uint8_t *png_bytes,
                                       size_t png_len,
                                       int32_t width,
                                       int32_t height,
                                       TriPiArtifactInfo *out_info,
                                       int *out_http_status,
                                       char *err_buf, size_t err_cap);
#endif

/* ============================================================================
 * Unit 2: csrc/tripi_server_routes_embed_rerank.c
 *         (4.2 V2+V3+V4+V5+V7 + 4.4 S8 Ollama Hub + 4.6 KV-Profile & Batch-Backends)
 * ============================================================================ */

int  tripi_server_p4_factory_load_embed(const TriPiCatalogModelSpec *spec,
                                        TriPiServerModels *sm_opt,
                                        TriPiModelRuntime *rt,
                                        uint64_t *out_actual_bytes,
                                        char *err_buf, size_t err_cap);

int  tripi_server_p4_factory_load_rerank(const TriPiCatalogModelSpec *spec,
                                         TriPiModelRuntime *rt,
                                         uint64_t *out_actual_bytes,
                                         char *err_buf, size_t err_cap);

void tripi_server_p4_factory_destroy_embed_rerank(TriPiModelRuntime *rt);

TriPiEmbedStatus tripi_server_p4_handle_contextual_embed_openai(
    TriPiModelRuntime *rt,
    const char *tenant_id_opt,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb);

TriPiEmbedStatus tripi_server_p4_handle_contextual_embed_ollama(
    TriPiModelRuntime *rt,
    const char *tenant_id_opt,
    bool legacy_single,
    const char *body,
    size_t body_len,
    int *out_http_status,
    TriPiJsonBuf *out_jb);

int  tripi_server_p4_ollama_hub_init(TriPiServerP4State *p4,
                                     bool enable_hub,
                                     const char *hub_dir,
                                     bool allow_remote,
                                     bool allow_push,
                                     const char *const *allowed_hosts,
                                     size_t n_allowed_hosts,
                                     const TriPiHubRemoteConfig *remote_override,
                                     char *err_buf, size_t err_cap);

void tripi_server_p4_ollama_hub_shutdown(TriPiServerP4State *p4);

int  tripi_server_p4_kv_init(TriPiServerP4State *p4);
void tripi_server_p4_kv_shutdown(TriPiServerP4State *p4);

void tripi_server_p4_append_props_telemetry(TriPiServerP4State *p4,
                                            const TriPiServerHealthSummary *hs,
                                            TriPiJsonBuf *jb);

bool tripi_server_p4_check_batch_eligibility(TriPiServerP4State *p4,
                                             const TriPiModelRuntime *rt,
                                             bool has_mkkv,
                                             bool has_literal_hints,
                                             bool has_hybrid_state,
                                             int32_t requested_b,
                                             int *out_reason);

int  tripi_server_p4_register_embed_rerank_hub_routes(TriPiHttpRouter *router,
                                                      TriPiServerP4State *p4);

/* ============================================================================
 * Unit 3: csrc/tripi_server_routes_media_pdf.c (4.3 D6 Remote Media + D7 PDF)
 * ============================================================================ */

int  tripi_server_p4_media_pdf_init(TriPiServerP4State *p4,
                                    bool allow_remote_media,
                                    const char *const *allowed_origins,
                                    size_t n_allowed_origins,
                                    const TriPiMediaFetchConfig *media_cfg_override,
                                    bool enable_pdf,
                                    const TriPiPdfConfig *pdf_cfg_opt,
                                    char *err_buf, size_t err_cap);

void tripi_server_p4_media_pdf_shutdown(TriPiServerP4State *p4);

/* Preprocess JSON request bodies for guarded remote media fetch (D6) and bounded PDF
 * extraction (D7). If no rewrite is needed, returns 0 with *out_body = NULL.
 * If rewritten, returns 0 with owned *out_body (caller frees).
 * On policy rejection/fetch/PDF error, returns -1 with *out_http_status and err_buf set. */
int  tripi_server_p4_preprocess_openai_chat(TriPiServerP4State *p4,
                                            const TriPiAuthPrincipal *principal,
                                            const char *body, size_t body_len,
                                            char **out_body, size_t *out_len,
                                            int *out_http_status,
                                            char *err_buf, size_t err_cap);

int  tripi_server_p4_preprocess_responses(TriPiServerP4State *p4,
                                          const TriPiAuthPrincipal *principal,
                                          const char *body, size_t body_len,
                                          char **out_body, size_t *out_len,
                                          int *out_http_status,
                                          char *err_buf, size_t err_cap);

int  tripi_server_p4_preprocess_anthropic(TriPiServerP4State *p4,
                                          const TriPiAuthPrincipal *principal,
                                          const char *body, size_t body_len,
                                          char **out_body, size_t *out_len,
                                          int *out_http_status,
                                          char *err_buf, size_t err_cap);

int  tripi_server_p4_preprocess_gemini(TriPiServerP4State *p4,
                                       const TriPiAuthPrincipal *principal,
                                       const char *body, size_t body_len,
                                       char **out_body, size_t *out_len,
                                       int *out_http_status,
                                       char *err_buf, size_t err_cap);

/* R2 private conversation-scoped PDF chunk ingest for POST /v1/recall/ingest. */
int  tripi_server_p4_ingest_pdf_recall(TriPiServerP4State *p4,
                                       const TriPiRecallScope *scope,
                                       const TriPiAuthPrincipal *principal,
                                       const char *pdf_b64_opt, size_t pdf_b64_len,
                                       const char *pdf_file_id_opt,
                                       const char *doc_label_opt,
                                       int chunk_chars, int overlap_chars,
                                       const TriPiTokenizer *tok_opt,
                                       int *out_chunks,
                                       size_t *out_pages,
                                       int *out_http_status,
                                       char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_ROUTES_INT_H */
