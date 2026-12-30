/*
 * tripi_server_app.h - Reusable Pure-C HTTP/HTTPS Server Application Library API.
 *
 * Separates the testable server application lifecycle (init, route registration,
 * loopback bind/start, serve, graceful shutdown, and injectable backend factory
 * seam) from the thin CLI entrypoint in csrc/tripi_server.c.
 *
 * Strictly server-side: NEVER exported through libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in the library lifecycle paths.
 */
#ifndef TRIPI_SERVER_APP_H
#define TRIPI_SERVER_APP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_episodic_archive.h"
#include "tripi_fanout.h"
#include "tripi_fim_ctx.h"
#include "tripi_media_fetch.h"
#include "tripi_metrics.h"
#include "tripi_mkkv_route.h"
#include "tripi_model_manager.h"
#include "tripi_ollama_hub.h"
#include "tripi_pdf.h"
#include "tripi_recall_arbiter.h"
#include "tripi_server_http.h"
#include "tripi_server_lifecycle.h"
#include "tripi_server_models.h"
#include "tripi_server_routes_audio.h"
#include "tripi_server_routes_ckpt.h"
#include "tripi_server_routes_imgedit.h"
#include "tripi_server_routes_video.h"
#include "tripi_tls.h"
#include "tripi_tools.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Injectable backend factory seam for host-native E2E tests and custom runtimes.
 * Mirrors TriPiServerRuntimeFactory so tests can run the REAL server HTTP/TLS,
 * auth, metrics, lifecycle, scheduler, and protocol layers without ARMv9.2
 * hardware or GGUF weight files. When NULL (or load_backend == NULL), the
 * production TriPiEngine / Anima / Ideogram4 / EmbedStatic factory is used. */
typedef struct TriPiServerBackendFactory {
    int  (*load_backend)(const TriPiCatalogModelSpec *spec,
                         void *dev_handle,
                         TriPiModelRuntime *rt,
                         uint64_t *out_actual_bytes,
                         char *err_buf, size_t err_cap,
                         void *user);
    void (*destroy_aux)(const TriPiCatalogModelSpec *spec,
                        TriPiModelRuntime *rt,
                        void *user);
    void (*destroy_engine)(const TriPiCatalogModelSpec *spec,
                           TriPiModelRuntime *rt,
                           void *user);
    int  (*probe_ram)(const TriPiCatalogModelSpec *spec,
                      TriPiModelMemEstimate *out_est,
                      char *err_buf, size_t err_cap,
                      void *user);
    int  (*device_reserve)(const TriPiCatalogModelSpec *spec,
                           void **out_dev_handle,
                           char *err_buf, size_t err_cap,
                           void *user);
    void (*device_release)(const TriPiCatalogModelSpec *spec,
                           void *dev_handle,
                           void *user);
    void (*on_teardown_event)(const char *model_id,
                              TriPiTeardownEventKind ev,
                              size_t detail_val,
                              void *user);
    void (*customize_sched_cfg)(const TriPiCatalogModelSpec *spec,
                                TriPiSchedulerConfig *io_scfg,
                                void *user);
    void (*get_spec_gate_stats)(const TriPiEngine *eng,
                                TriPiSpecGateStats *out,
                                void *user);
    void *user;
} TriPiServerBackendFactory;

typedef struct TriPiServerAppConfig {
    /* Network bind hints (used by tripi_server_app_bind / _start_loopback). */
    const char                      *host;                   /* default "127.0.0.1" */
    int                              port;                   /* default 0 (ephemeral) in library API */

    /* Model catalog source: supply either pre-built `catalog` (borrowed for init)
     * or `models_catalog_path` (JSON file path). */
    const TriPiModelCatalog         *catalog;
    const char                      *models_catalog_path;
    const TriPiServerBackendFactory *backend_factory;        /* NULL -> production factory */

    /* Auth, CORS & Admin */
    const char                      *api_key;
    const char                      *auth_config_path;
    bool                             ignore_env_auth;        /* default false; true isolates host tests from env */
    bool                             enable_admin;
    const TriPiAuthCorsConfig       *cors_cfg;               /* NULL -> default */

    /* Transport & HTTP */
    TriPiTlsConfig                   tls_cfg;                /* cert/key NULL -> plaintext */
    TriPiHttpServerConfig            http_cfg;
    size_t                           max_body_bytes;         /* default 32 MiB */
    uint32_t                         shutdown_grace_ms;      /* default 30000 ms */
    uint32_t                         model_drain_timeout_ms; /* default 30000 ms */
    uint64_t                         server_headroom_bytes;

    /* Policy / Extension Settings */
    TriPiToolParserMode              tool_parser;
    TriPiRecallArbiterMode           recall_arbiter_mode;
    TriPiContextOverflowMode         ctx_overflow_mode;
    TriPiFanoutPolicy                fanout_policy;
    TriPiEpisodicConfig              episodic_cfg;
    TriPiMkkvRouteMode               mkkv_route_mode;

    const char                      *response_store_dir;
    int64_t                          response_store_ttl_sec;
    const char                      *prefix_index_dir;
    const char                      *lora_registry_path;
    const char                      *model_fingerprint;      /* optional 64-hex SHA-256 */
    const char                      *tokenizer_fingerprint;  /* optional 64-hex SHA-256 */
    float                            lora_memory_scale;
    float                            lora_plain_scale;
    bool                             lora_routing_configured;

    int                              recall_top_k;
    bool                             recall_auto;
    double                           recall_min_score;
    bool                             recall_min_score_explicit;
    bool                             recall_corpus_stats;       /* default false (--recall-corpus-stats) */
    bool                             recall_bm25;               /* default false (--recall-bm25, MongrelDB 0.71.0 in-engine BM25) */
    bool                             default_include_stats;

    /* Runtime lifecycle controls */
    bool                             preload_models;         /* default true */
    bool                             install_signal_handlers;/* default false in library API */
    bool                             pin_workers;            /* default false in library API */
    int                              poll_interval_ms;       /* default 50 ms in library API */

    /* Phase 4.1 (H7 + D4): Opt-in Artifacts & Batches (/v1/files, /v1/batches) */
    const char                      *artifacts_dir;             /* NULL = disabled (503) */
    uint64_t                         artifacts_max_file_bytes;  /* 0 -> default 64 MiB */
    uint64_t                         artifacts_quota_bytes;     /* 0 -> default 2 GiB */
    bool                             artifacts_cross_tenant_404;/* default false (403) */

    /* Phase 4.3 (D6): Opt-in Guarded Remote Media Fetch (default OFF) */
    bool                             allow_remote_media;        /* default false */
    const char                      *remote_media_allowed_origins[TRIPI_MFETCH_MAX_ORIGINS];
    size_t                           n_remote_media_allowed_origins;
    const TriPiMediaFetchConfig     *media_fetch_cfg_override;  /* optional full config/hooks (host E2E) */

    /* Phase 4.3 (D7): Opt-in Bounded PDF Extraction (default OFF) */
    bool                             enable_pdf;                /* default false */
    TriPiPdfConfig                   pdf_cfg;                   /* default via tripi_pdf_config_default() */

    /* Phase 4.3: Opt-in Static WebUI (default OFF) */
    bool                             enable_webui;              /* default false */
    const char                      *webui_dir;                 /* NULL -> auto-resolve ./webui or DATADIR/webui */

    /* Phase 4.4 (S8): Opt-in Ollama Hub (/api/blobs/{digest}, /api/{create,copy,delete,pull,push}) */
    bool                             enable_ollama_hub;         /* default false */
    const char                      *ollama_hub_dir;            /* required when enable_ollama_hub=true */
    bool                             ollama_hub_allow_remote;   /* default false */
    bool                             ollama_hub_allow_push;     /* default false */
    const char                      *ollama_hub_allowed_hosts[TRIPI_HUB_MAX_ALLOWED_HOSTS];
    size_t                           n_ollama_hub_allowed_hosts;
    const TriPiHubRemoteConfig      *ollama_hub_remote_override;/* optional remote config/hooks (host E2E) */

    /* Phase 4.5 (R2 + R3): Optional Recall Store Paths for Programmatic / E2E Server */
    const char                      *recall_dir;                /* NULL = disabled */
    const char                      *recall_index_dir;          /* NULL = none */
    const char                      *recall_mongrel_lib_path;   /* NULL = auto; "@self" for host E2E */
    bool                             recall_overwrite;          /* default false */
    int                              recall_embed_dim;          /* default 0 */
    const char                      *recall_embed_gguf;         /* NULL = none */

    /* Phase 5B (X5): Opt-in Cross-Replica Checkpoint Transfer (/v1/internal/checkpoints/{export,import}) */
    bool                             enable_ckpt_transfer;      /* default false (--enable-ckpt-transfer) */
    const char                      *ckpt_peer_id;              /* optional peer ID (default "tripi-local") */
    const uint8_t                   *ckpt_hmac_secret;          /* required >= 16 B when enabled */
    size_t                           ckpt_hmac_secret_len;
    const char                      *ckpt_allowed_source_peer;  /* optional exact peer allowlist for imports */
    TriPiCkptExportStateFn           ckpt_export_override;      /* optional injectable hook (host E2E) */
    TriPiCkptImportStateFn           ckpt_import_override;      /* optional injectable hook (host E2E) */
    void                            *ckpt_override_user;

    /* Phase 5C (D5): Optional Image Edit / Variation Registry & Resolver Override (/v1/images/{edits,variations}) */
    const TriPiImageEditRegistry    *imgedit_registry;          /* optional borrowed registry (host E2E) */
    TriPiImgEditResolveBackendFn     imgedit_resolve_override;  /* optional dynamic resolver override */
    TriPiImgEditReleaseBackendFn     imgedit_release_override;
    void                            *imgedit_override_user;

    /* Phase 5E-Audio (X7): Opt-in Whisper ASR & Kokoro-82M TTS (/v1/audio/{transcriptions,translations,speech}) */
    const char                      *whisper_model_path;        /* NULL -> unconfigured (503/501) */
    const char                      *kokoro_model_path;         /* NULL -> unconfigured (503/501) */
    const char                      *kokoro_voices_dir;         /* optional voices/ override */
    const char                      *kokoro_lexicon_path;       /* optional external lexicon override */
    int                              audio_threads;             /* 0 = auto */

    /* Phase 5E-Video (X8): Opt-in Wan 2.1 1.3B T2V (/v1/videos/generations*) */
    const char                      *wan21_model_dir;           /* NULL -> unconfigured (501) */
    const char                      *video_output_dir;          /* optional PNG seq / temp MP4 dir */
    bool                             allow_ffmpeg_mux;          /* default false (--allow-ffmpeg-mux) */
    int                              video_threads;             /* 0 = auto */
    TriPiVideoBackendExecFn          video_backend_override;    /* optional backend hook (host E2E) */
    void                            *video_override_ctx;
} TriPiServerAppConfig;

typedef struct TriPiServerApp TriPiServerApp;

/* Populate TriPiServerAppConfig with safe defaults for programmatic / test use. */
void tripi_server_app_config_default(TriPiServerAppConfig *cfg);

/* Allocate and initialize a reusable TriPiServerApp (auth, TLS, metrics, lifecycle,
 * model manager, and optional preload). Does NOT register routes or bind sockets yet.
 * Returns 0 on success, <0 on failure with diagnostic written to err_buf. */
int tripi_server_app_init(TriPiServerApp **out_app,
                          const TriPiServerAppConfig *cfg,
                          char *err_buf, size_t err_cap);

/* Register all OpenAI, Ollama, Responses, Anthropic, Gemini, FIM, Admin, and
 * control/metrics routes on the app's HTTP router. Idempotent once registered.
 * Returns 0 on success, -1 on failure. */
int tripi_server_app_register_routes(TriPiServerApp *app);

/* Create, bind, and listen on a TCP socket (port == 0 selects an ephemeral port),
 * recording the resolved bound port in *out_port and marking the server READY.
 * Automatically registers routes if tripi_server_app_register_routes() was not yet called.
 * Returns 0 on success, -1 on failure. */
int tripi_server_app_bind(TriPiServerApp *app,
                          const char *host,
                          int port,
                          uint16_t *out_port,
                          char *err_buf, size_t err_cap);

/* Blocking accept/serve loop on the app's bound socket (plaintext or TLS).
 * Exits cleanly once shutdown is triggered on the app's lifecycle. */
int tripi_server_app_serve(TriPiServerApp *app);

/* Convenience helper for host E2E tests and embedded servers:
 * registers routes (if needed), binds 127.0.0.1:0 (or pre-bound socket), marks
 * server READY before returning, and launches a joinable background accept thread.
 * Returns 0 on success with the assigned TCP port in *out_port, -1 on failure. */
int tripi_server_app_start_loopback(TriPiServerApp *app,
                                    uint16_t *out_port,
                                    char *err_buf, size_t err_cap);

/* Gracefully trigger shutdown, join the background accept thread (if started via
 * tripi_server_app_start_loopback), drain in-flight requests, shut down models,
 * release all resources, and free `app` (NULL-safe).
 * Returns 0 on clean drain, 1 if shutdown grace timed out, -1 on error. */
int tripi_server_app_shutdown(TriPiServerApp *app);

/* Read-only / subsystem accessors (valid until tripi_server_app_shutdown). */
uint16_t              tripi_server_app_port(const TriPiServerApp *app);
bool                  tripi_server_app_is_tls(const TriPiServerApp *app);
TriPiServerLifecycle *tripi_server_app_lifecycle(TriPiServerApp *app);
TriPiServerModels    *tripi_server_app_models(TriPiServerApp *app);
TriPiMetrics         *tripi_server_app_metrics(TriPiServerApp *app);

/* Seed a validated v4 TriPiSnapshot ("TV4S" v1) blob into the server's live
 * checkpoint transfer store (primarily for embedded callers & host loopback E2E). */
int tripi_server_app_ckpt_seed_v4(TriPiServerApp *app,
                                  const char *tenant_id,
                                  const char *handle,
                                  const char *prefix_digest,
                                  uint64_t page_id,
                                  const TriPiCkptTransferManifest *meta_opt,
                                  const uint8_t *tv4s_blob,
                                  size_t tv4s_len,
                                  char *err_buf, size_t err_cap);

/* Full CLI entrypoint invoked by csrc/tripi_server.c's thin main(). */
int tripi_server_app_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_SERVER_APP_H */
