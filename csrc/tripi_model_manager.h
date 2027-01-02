/*
 * tripi_model_manager.h - Owned Model Catalog Configuration, Parser & S4 Lease/Eviction Manager.
 *
 * S3:
 *   - Pure-C11 strict model catalog parser built on tripi_strict_cfg.{h,c} (A5).
 *   - Zero engine DSO link dependency (server/utility-side; links only tripi_strict_cfg + tripi_json).
 *   - Supports `--models <catalog.json>` (1 MiB bounded read) and synthesizing a preloaded,
 *     pinned legacy single-model catalog from `-m <path>` + `--alias <id>` + legacy server defaults.
 *   - Owns ALL strings in heap-allocated stable storage: freeing source JSON or moving a
 *     TriPiModelCatalog / TriPiCatalogModelSpec never leaves a dangling borrowed pointer.
 *
 * S4:
 *   - Full TriPiModelManager runtime with up to 32 stable entry slots and explicit state machine
 *     (EMPTY, LOADING, READY, DRAINING, RELOADING, FAULTED).
 *   - Pluggable backend ops (load / load_with_device / destroy / probe_ram / device_reserve /
 *     device_release) invoked strictly OUTSIDE the manager mutex.
 *   - Synchronous preload with complete unwind on failure, coalesced concurrent lazy loads,
 *     generation-checked exact-once leases (rejecting stale & copied duplicate releases),
 *     value-owning snapshots, RAM+device pre-load admission with LRU eviction, monotonic TTL
 *     background reaping (CLOCK_MONOTONIC), off-listener slow destruction queue, safe drain/reload
 *     restoration & FAULTED recovery, and clean non-cancelling shutdown.
 *
 * Note on naming: the catalog entry struct is named `TriPiCatalogModelSpec` rather than
 * `TriPiModelSpec` because `csrc/tripi_v4.h` already defines `TriPiModelSpec` for the V4
 * weight-tensor descriptor ABI.
 */
#ifndef TRIPI_MODEL_MANAGER_H
#define TRIPI_MODEL_MANAGER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_device_lease.h"
#include "tripi_planner.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Capacity & Validation Limits
 * ============================================================================ */
#define TRIPI_CATALOG_MAX_MODELS                  32u
#define TRIPI_CATALOG_MAX_ALIASES                 32u
#define TRIPI_CATALOG_MAX_BYTES                   (1024u * 1024u) /* 1 MiB */
#define TRIPI_CATALOG_ID_MAX_LEN                  128u
#define TRIPI_CATALOG_PATH_MAX_LEN                4096u
#define TRIPI_CATALOG_TEMPLATE_MAX_LEN            63u
#define TRIPI_CATALOG_DEFAULT_TTL_S               300LL
#define TRIPI_CATALOG_MAX_TTL_S                   315360000LL     /* 10 years (safe against ns/ms overflow) */
#define TRIPI_CATALOG_LEGACY_FALLBACK_BYTES       (64ULL * 1024ULL * 1024ULL)

/* Scheduler / engine / generation default bounds (aligned with S1/tripi_server/tripi_engine_c) */
#define TRIPI_CATALOG_MAX_THREADS                 256
#define TRIPI_CATALOG_DEFAULT_TMAX                4096
#define TRIPI_CATALOG_MAX_TMAX                    1048576
#define TRIPI_CATALOG_MAX_KV_SINKS                4096
#define TRIPI_CATALOG_DEFAULT_MAX_BATCH           4
#define TRIPI_CATALOG_MAX_BATCH                   64
#define TRIPI_CATALOG_DEFAULT_MAX_QUEUED          64
#define TRIPI_CATALOG_MAX_QUEUED                  256
#define TRIPI_CATALOG_DEFAULT_MAX_QUEUED_TENANT   16
#define TRIPI_CATALOG_MAX_QUEUED_TENANT           64
#define TRIPI_CATALOG_MAX_QUEUE_TIMEOUT_MS        300000
#define TRIPI_CATALOG_DEFAULT_MAX_TOKENS          512
#define TRIPI_CATALOG_DEFAULT_TOP_K               40
#define TRIPI_CATALOG_DEFAULT_TOP_P               0.95f
#define TRIPI_CATALOG_DEFAULT_REPEAT_PENALTY      1.0f

/* ============================================================================
 * Enums: Model Role, Device Policy, and S4 Manager Lifecycle State
 * ============================================================================ */
typedef enum {
    TRIPI_MODEL_ROLE_CHAT         = 0,
    TRIPI_MODEL_ROLE_COMPLETION   = 1,
    TRIPI_MODEL_ROLE_EMBED_STATIC = 2,
    TRIPI_MODEL_ROLE_EMBED        = 3,
    TRIPI_MODEL_ROLE_RERANK       = 4,
    TRIPI_MODEL_ROLE_VISION       = 5,
    TRIPI_MODEL_ROLE_IMAGE        = 6,
    TRIPI_MODEL_ROLE_DETECT       = 7,
} TriPiModelRole;

typedef enum {
    TRIPI_DEV_POLICY_AUTO  = 0, /* planner default / auto-select */
    TRIPI_DEV_POLICY_CPU   = 1, /* strict CPU-only (NPU off, GPU head/shared off) */
    TRIPI_DEV_POLICY_NPU   = 2, /* NPU enabled, GPU off */
    TRIPI_DEV_POLICY_GPU   = 3, /* GPU enabled, NPU off */
    TRIPI_DEV_POLICY_ACCEL = 4, /* heterogeneous acceleration (NPU + GPU eligible) */
} TriPiDevicePolicy;

/* Lifecycle states for S4 model manager entries (stable state machine). */
typedef enum {
    TRIPI_MODEL_STATE_EMPTY     = 0,
    TRIPI_MODEL_STATE_LOADING   = 1,
    TRIPI_MODEL_STATE_READY     = 2,
    TRIPI_MODEL_STATE_DRAINING  = 3,
    TRIPI_MODEL_STATE_RELOADING = 4,
    TRIPI_MODEL_STATE_FAULTED   = 5,
} TriPiModelState;

/* Bitmask tracking which optional overrides were explicitly specified in catalog/CLI. */
enum {
    TRIPI_SPEC_EXP_ROLE               = 1u << 0,
    TRIPI_SPEC_EXP_DEVICE_POLICY      = 1u << 1,
    TRIPI_SPEC_EXP_PRELOAD            = 1u << 2,
    TRIPI_SPEC_EXP_PINNED             = 1u << 3,
    TRIPI_SPEC_EXP_TTL                = 1u << 4,
    TRIPI_SPEC_EXP_N_THREADS          = 1u << 5,
    TRIPI_SPEC_EXP_TMAX               = 1u << 6,
    TRIPI_SPEC_EXP_KV_TYPE            = 1u << 7,
    TRIPI_SPEC_EXP_KV_WINDOW          = 1u << 8,
    TRIPI_SPEC_EXP_KV_SINKS           = 1u << 9,
    TRIPI_SPEC_EXP_GPU_HEAD_FRAC      = 1u << 10,
    TRIPI_SPEC_EXP_MAX_BATCH          = 1u << 11,
    TRIPI_SPEC_EXP_MAX_QUEUED         = 1u << 12,
    TRIPI_SPEC_EXP_MAX_QUEUED_TENANT  = 1u << 13,
    TRIPI_SPEC_EXP_QUEUE_TIMEOUT_MS   = 1u << 14,
    TRIPI_SPEC_EXP_DEFAULT_MAX_TOKENS = 1u << 15,
    TRIPI_SPEC_EXP_DEFAULT_TEMP       = 1u << 16,
    TRIPI_SPEC_EXP_DEFAULT_TOP_K      = 1u << 17,
    TRIPI_SPEC_EXP_DEFAULT_TOP_P      = 1u << 18,
    TRIPI_SPEC_EXP_DEFAULT_REP_PEN    = 1u << 19,
    TRIPI_SPEC_EXP_NPU_POLICY         = 1u << 20,
    TRIPI_SPEC_EXP_GPU_HEAD_POLICY    = 1u << 21,
    TRIPI_SPEC_EXP_BOUNDED_KV_POLICY  = 1u << 22,
    TRIPI_SPEC_EXP_PREFILL_THREADS    = 1u << 23,
    TRIPI_SPEC_EXP_DECODE_THREADS     = 1u << 24,
};

/* ============================================================================
 * Owned Catalog Data Structures (Heap-Allocated Stable Storage, Move-Safe)
 * ============================================================================ */

/* Per-model owned specification. Every non-NULL char* pointer is an independent
 * heap allocation owned by this struct (zero interior/borrowed pointers), so
 * moving the struct or its parent TriPiModelCatalog never invalidates any path. */
typedef struct TriPiCatalogModelSpec {
    /* Identity & aliases (globally unique across the catalog) */
    char              *id;
    char             **aliases;
    size_t             n_aliases;

    /* Owned absolute filesystem paths (primary + optional auxiliary paths) */
    char              *model_path;      /* required (from "model_path" or "gguf_path") */
    char              *drafter_path;    /* optional */
    char              *lora_path;       /* optional */
    char              *stream_path;     /* optional */
    char              *checkpoint_dir;  /* optional */
    char              *mmproj_path;     /* optional */
    char              *tnpu_path;       /* optional */
    char              *npu_cache_dir;   /* optional */
    char              *spv_dir;         /* optional */

    /* Role, template & residency policy */
    TriPiModelRole     role;
    char              *template_name;   /* optional chat template override */
    uint64_t           resident_bytes;  /* strictly > 0 */
    bool               preload;
    bool               pinned;
    TriPiDevicePolicy  device_policy;
    int64_t            ttl_seconds;     /* -1 = pinned, 0 = immediate unload, >0 = idle TTL */

    /* Engine / scheduler / queue / generation overrides */
    int32_t            n_threads;             /* 0 = planner auto, 1..256 */
    int32_t            prefill_threads;       /* 0 = unset/auto, 1..256 (<= n_threads if n_threads > 0) */
    int32_t            decode_threads;        /* 0 = unset/auto, 1..256 (<= n_threads if n_threads > 0) */
    int32_t            tmax;                  /* default 4096 */
    int32_t            kv_type;               /* -1 = auto, 0 = f16, 1 = q8_0 */
    int32_t            kv_window;             /* 0 = unbounded */
    int32_t            kv_sinks;              /* 0..4096 (requires kv_window > kv_sinks) */
    float              gpu_head_frac;         /* [0.0, 1.0] */
    int32_t            max_batch;             /* 1..64 (default 4) */
    int32_t            max_queued;            /* 1..256 (default 64) */
    int32_t            max_queued_per_tenant; /* 1..64 (default 16, <= max_queued) */
    int32_t            queue_timeout_ms;      /* 0..300000 (0 = disabled) */
    int32_t            default_max_tokens;    /* 1..1048576 (default 512) */
    float              default_temperature;   /* [0.0, 100.0] (default 0.0) */
    int32_t            default_top_k;         /* 0..1048576 (default 40) */
    float              default_top_p;         /* (0.0, 1.0] (default 0.95) */
    float              default_repeat_penalty;/* [1.0, 100.0] (default 1.0) */
    TriPiPolicy        npu_policy;            /* -1 = auto, 0 = off, 1 = on */
    TriPiPolicy        gpu_head_policy;       /* -1 = auto, 0 = off, 1 = on */
    TriPiPolicy        bounded_kv_policy;     /* -1 = auto, 0 = off, 1 = on */

    uint32_t           explicit_mask;         /* TRIPI_SPEC_EXP_* bitmask */
} TriPiCatalogModelSpec;

/* Owned model catalog (up to TRIPI_CATALOG_MAX_MODELS entries). */
typedef struct TriPiModelCatalog {
    uint64_t               ram_budget_bytes; /* shared RAM admission budget (> 0) */
    bool                   is_legacy_single; /* true when synthesized from -m/--model */
    size_t                 n_models;
    TriPiCatalogModelSpec *models;           /* heap array of n_models owned entries */
} TriPiModelCatalog;

/* Legacy CLI single-model synthesis options (-m <path> + --alias <id> + server flags).
 * Initialize with tripi_legacy_model_opts_default() before overriding fields. */
typedef struct TriPiLegacyModelOpts {
    const char        *model_path;       /* required absolute path (-m / --model) */
    const char        *alias;            /* optional model ID (--alias / --model-name; else basename) */
    const char        *template_name;    /* optional (--template) */
    TriPiModelRole     role;             /* default TRIPI_MODEL_ROLE_CHAT */
    TriPiDevicePolicy  device_policy;    /* default TRIPI_DEV_POLICY_AUTO */
    uint64_t           resident_bytes;   /* 0 = stat file size or TRIPI_CATALOG_LEGACY_FALLBACK_BYTES */
    uint64_t           ram_budget_bytes; /* 0 = resolved resident_bytes */

    /* Optional auxiliary absolute paths */
    const char        *drafter_path;
    const char        *lora_path;
    const char        *stream_path;
    const char        *checkpoint_dir;
    const char        *mmproj_path;
    const char        *tnpu_path;
    const char        *npu_cache_dir;
    const char        *spv_dir;

    /* Optional engine / scheduler / queue / generation overrides */
    int32_t            n_threads;
    int32_t            prefill_threads;
    int32_t            decode_threads;
    int32_t            tmax;
    int32_t            kv_type;               /* -1 = auto, 0 = f16, 1 = q8_0 */
    int32_t            kv_window;
    int32_t            kv_sinks;
    float              gpu_head_frac;
    int32_t            max_batch;
    int32_t            max_queued;
    int32_t            max_queued_per_tenant;
    int32_t            queue_timeout_ms;
    int32_t            default_max_tokens;
    float              default_temperature;
    int32_t            default_top_k;
    float              default_top_p;
    float              default_repeat_penalty;
    TriPiPolicy        npu_policy;
    TriPiPolicy        gpu_head_policy;
    TriPiPolicy        bounded_kv_policy;
} TriPiLegacyModelOpts;

/* ============================================================================
 * S4 Runtime Contracts: Status Codes, Memory Estimates, Leases, Snapshots & Ops
 * ============================================================================ */

#define TRIPI_MM_DEFAULT_DRAIN_TIMEOUT_MS         30000u
#define TRIPI_MM_DEFAULT_SHUTDOWN_DRAIN_MS        30000u
#define TRIPI_MM_DEFAULT_REAPER_INTERVAL_MS       500u

typedef enum {
    TRIPI_MM_OK                =   0,
    TRIPI_MM_ERR_INVAL         =  -1, /* invalid argument or illegal state for operation */
    TRIPI_MM_ERR_NOT_FOUND     =  -2, /* unknown model ID or alias (HTTP 404) */
    TRIPI_MM_ERR_CAPACITY      =  -3, /* RAM budget exceeded even after LRU eviction (HTTP 503) */
    TRIPI_MM_ERR_DEVICE_BUSY   =  -4, /* device/accelerator conflict or quarantine (HTTP 503) */
    TRIPI_MM_ERR_LOAD_FAILED   =  -5, /* backend load callback failed (HTTP 500) */
    TRIPI_MM_ERR_DRAINING      =  -6, /* model is draining/reloading/pending eviction (HTTP 503) */
    TRIPI_MM_ERR_TIMEOUT       =  -7, /* drain, acquire wait, or shutdown drain timed out (HTTP 503) */
    TRIPI_MM_ERR_ALREADY_EMPTY =  -8, /* unload requested on EMPTY/FAULTED entry (HTTP 409) */
    TRIPI_MM_ERR_BUSY          =  -9, /* another lifecycle op owns this slot (HTTP 503) */
    TRIPI_MM_ERR_SHUTDOWN      = -10, /* manager is shutting down or stopped (HTTP 503) */
    TRIPI_MM_ERR_OOM           = -11, /* internal heap allocation failure (HTTP 500) */
    TRIPI_MM_ERR_STALE_LEASE   = -12, /* stale generation or duplicate/invalid lease release */
    TRIPI_MM_ERR_FAULTED       = -13, /* entry is FAULTED; requires explicit reload/retry */
    TRIPI_MM_ERR_FORBIDDEN     = -14, /* policy mutation denied (admin/policy scope required, HTTP 403) */
} TriPiModelMgrStatus;

typedef struct TriPiModelManager TriPiModelManager;

/* Detailed pre-load RAM reservation breakdown on shared memory.
 * Steady reservation = sum of all fields except loading_peak_bytes.
 * Peak reservation during load = steady + loading_peak_bytes (loading_peak_bytes released on publish). */
typedef struct TriPiModelMemEstimate {
    uint64_t model_resident_bytes;   /* base model weight residency (default: spec->resident_bytes) */
    uint64_t loading_peak_bytes;     /* extra transient peak memory during load only */
    uint64_t kv_slots_bytes;         /* per-slot KV cache footprint across max_batch */
    uint64_t tokenizer_bytes;        /* tokenizer vocab & buffers */
    uint64_t mkkv_bytes;             /* model-scoped MKKV cache footprint */
    uint64_t stream_hot_bytes;       /* NVMe-streamed expert hot-set memory */
    uint64_t device_pinned_bytes;    /* pinned / DMA / NPU / GPU shared memory */
    uint64_t aux_engines_bytes;      /* drafter, vision projector, LoRA, auxiliary engines */
    uint64_t queue_overhead_bytes;   /* scheduler queue & request staging overhead */
} TriPiModelMemEstimate;

/* Generation-checked lease handle returned by S4 acquire and released exactly once. */
typedef struct TriPiModelLease {
    TriPiModelManager *manager;
    size_t             entry_index;
    uint64_t           generation;
    void              *runtime;      /* opaque model-scoped runtime pointer (S5 TriPiModelRuntime*) */
    bool               active;
    uint64_t           lease_id;     /* unique token preventing by-value copied duplicate releases */
} TriPiModelLease;

/* Owned value snapshot of a catalog entry's live S4 state (never borrows runtime pointers). */
typedef struct TriPiModelSnapshot {
    char               id[TRIPI_CATALOG_ID_MAX_LEN + 1];
    TriPiModelRole     role;
    TriPiDevicePolicy  device_policy;
    TriPiModelState    state;
    uint64_t           generation;
    uint64_t           resident_bytes;
    uint64_t           reserved_bytes;
    int64_t            ttl_seconds;
    bool               preload;
    bool               pinned;
    uint32_t           active_leases;
    uint64_t           load_count;
    uint64_t           evict_count;
    uint64_t           fault_count;
    char               last_error[256];
    /* Extended S4 telemetry (pure scalars, zero borrowed pointers) */
    uint64_t           steady_reserved_bytes;
    uint64_t           reserved_high_water_bytes;
    uint64_t           observed_bytes;
    uint64_t           observed_high_water_bytes;
    uint64_t           reload_count;
    uint64_t           lru_evict_count;
    uint64_t           ttl_evict_count;
    uint64_t           unload_count;
    uint64_t           last_used_ns;
    int64_t            ttl_ms;
    bool               has_device_reservation;
    bool               pending_evict;
    uint32_t           reserved_domains; /* Granted TRIPI_LEASE_DEV_* mask (Phase 3A-3 append-only) */
} TriPiModelSnapshot;

/* Manager-wide value-owning aggregate snapshot (for observability, metrics & verification). */
typedef struct TriPiModelManagerStats {
    size_t             n_models;
    uint64_t           ram_budget_bytes;
    uint64_t           server_headroom_bytes;
    uint64_t           total_reserved_bytes;
    uint64_t           reserved_high_water_bytes;
    uint64_t           total_observed_bytes;
    uint64_t           observed_high_water_bytes;
    uint64_t           ram_overrun_count;
    uint32_t           empty_count;
    uint32_t           loading_count;
    uint32_t           ready_count;
    uint32_t           draining_count;
    uint32_t           reloading_count;
    uint32_t           faulted_count;
    uint32_t           total_active_leases;
    uint32_t           pending_destroys;
    uint64_t           total_loads;
    uint64_t           total_load_failures;
    uint64_t           total_evictions;
    uint64_t           total_lru_evictions;
    uint64_t           total_ttl_evictions;
    uint64_t           total_reloads;
    uint64_t           total_capacity_rejections;
    uint64_t           total_device_rejections;
    uint64_t           total_stale_lease_rejections;
    uint64_t           total_duplicate_lease_rejections;
    bool               shutting_down;
} TriPiModelManagerStats;

/* S6 keep_alive policy permission context (kept independent of tripi_auth.h so
 * model manager stays self-contained for lightweight catalog/lease unit tests). */
typedef struct TriPiKeepAlivePolicyCtx {
    bool               shared_scoped_deployment;  /* true in multi-tenant scoped mode (--auth-config) */
    bool               has_policy_mutation_scope; /* true iff caller holds explicit admin/policy scope */
} TriPiKeepAlivePolicyCtx;

/* Value-only outcome of tripi_model_manager_apply_keep_alive[_and_release](). */
typedef struct TriPiKeepAliveResult {
    TriPiModelState    state;
    uint64_t           generation;
    int64_t            effective_ttl_ms;
    bool               pinned;
    bool               pending_evict;
    bool               eviction_enqueued;
    bool               ignored_stale_generation;
    bool               overridden_by_sticky_zero;
} TriPiKeepAliveResult;

/* Pluggable backend hooks invoked strictly OUTSIDE the S4 manager lock. */
typedef struct TriPiModelRuntimeOps {
    /* Primary load hook (used when load_with_device is NULL). Returns opaque runtime or NULL. */
    void *(*load)(const TriPiCatalogModelSpec *spec, void *user,
                  uint64_t *out_actual_bytes, char *err_buf, size_t err_cap);
    /* Required teardown hook. Invoked outside lock and off-listener for evicted/reaped models. */
    void  (*destroy)(const TriPiCatalogModelSpec *spec, void *runtime, void *user);
    void  *user;

    /* Optional load hook that also receives the dev_handle returned by device_reserve. */
    void *(*load_with_device)(const TriPiCatalogModelSpec *spec, void *dev_handle, void *user,
                              uint64_t *out_actual_bytes, char *err_buf, size_t err_cap);
    /* Optional pre-load RAM breakdown probe. Manager pre-fills model_resident_bytes = spec->resident_bytes. */
    int   (*probe_ram)(const TriPiCatalogModelSpec *spec, void *user,
                       TriPiModelMemEstimate *out_est, char *err_buf, size_t err_cap);
    /* Optional device/accelerator reservation before load (e.g. TriPiDeviceLease).
     * Return 0 on success, TRIPI_MM_ERR_DEVICE_BUSY if eviction of an idle model may free capacity,
     * or another negative code (e.g. TRIPI_MM_ERR_LOAD_FAILED) for non-recoverable failure/quarantine. */
    int   (*device_reserve)(const TriPiCatalogModelSpec *spec, void *user,
                            void **out_dev_handle, char *err_buf, size_t err_cap);
    /* Optional device release invoked strictly AFTER destroy completes (or after failed load). */
    void  (*device_release)(const TriPiCatalogModelSpec *spec, void *dev_handle, void *user);

    /* Phase 3A-3 append-only domain-aware hooks (NULL preserves legacy defaults):
     * - resolve_domains: resolve actual hardware domains (TRIPI_LEASE_DEV_*) for `spec` before
     *   admission (especially for device_policy="auto"). NULL -> tripi_model_spec_default_domains().
     * - device_reserve_domains: acquire exact requested domain mask `domains` (which may be
     *   TRIPI_LEASE_DEV_CPU after an AUTO fallback). Preferred over legacy device_reserve.
     * - load_with_domains: load hook receiving both dev_handle and effective_domains. */
    uint32_t (*resolve_domains)(const TriPiCatalogModelSpec *spec, void *user);
    int      (*device_reserve_domains)(const TriPiCatalogModelSpec *spec, uint32_t domains,
                                       void *user, void **out_dev_handle,
                                       uint32_t *out_granted_domains,
                                       char *err_buf, size_t err_cap);
    void    *(*load_with_domains)(const TriPiCatalogModelSpec *spec, void *dev_handle,
                                  uint32_t effective_domains, void *user,
                                  uint64_t *out_actual_bytes, char *err_buf, size_t err_cap);
} TriPiModelRuntimeOps;

/* Manager runtime configuration. Initialize with tripi_model_manager_config_default(). */
typedef struct TriPiModelManagerConfig {
    uint64_t           server_headroom_bytes;     /* permanent shared RAM headroom (default 0) */
    uint32_t           default_drain_timeout_ms;  /* default unload/reload drain timeout (default 30000) */
    uint32_t           shutdown_drain_timeout_ms; /* default shutdown drain timeout (default 30000) */
    uint32_t           reaper_interval_ms;        /* max TTL reaper sleep interval (default 500) */
    bool               disable_reaper_thread;     /* opt-in disable for manual-reap unit tests (default false) */
} TriPiModelManagerConfig;

/* ============================================================================
 * S3 Public API: Enum Helpers, Validation, Parsing, Synthesis & Ownership
 * ============================================================================ */

const char *tripi_model_role_name(TriPiModelRole role);
int         tripi_model_role_parse(const char *s, TriPiModelRole *out);

const char *tripi_device_policy_name(TriPiDevicePolicy policy);
int         tripi_device_policy_parse(const char *s, TriPiDevicePolicy *out);
uint32_t    tripi_model_spec_default_domains(const TriPiCatalogModelSpec *spec);

const char *tripi_model_state_name(TriPiModelState state);

const char *tripi_model_policy_name(TriPiPolicy p);
int         tripi_model_policy_parse(const char *s, bool allow_kv_words, TriPiPolicy *out);

int         tripi_model_id_validate(const char *id, size_t len, char *err_buf, size_t err_cap);
int         tripi_model_path_validate(const char *path, size_t len, char *err_buf, size_t err_cap);

/* Reject mutually conflicting `--models` + `-m/--model` CLI flags (or missing both).
 * Returns 0 if exactly one is non-empty, -1 with diagnostic otherwise. */
int         tripi_model_catalog_validate_cli_flags(const char *models_catalog_path,
                                                   const char *legacy_model_path,
                                                   char *err_buf, size_t err_cap);

/* Per-spec lifecycle helpers */
void        tripi_catalog_spec_init(TriPiCatalogModelSpec *spec);
void        tripi_catalog_spec_move(TriPiCatalogModelSpec *dst, TriPiCatalogModelSpec *src);
int         tripi_catalog_spec_clone(TriPiCatalogModelSpec *dst, const TriPiCatalogModelSpec *src,
                                     char *err_buf, size_t err_cap);
void        tripi_catalog_spec_free(TriPiCatalogModelSpec *spec);

/* Populate TriPiLegacyModelOpts with TriPi legacy server defaults. */
void        tripi_legacy_model_opts_default(TriPiLegacyModelOpts *opts);

/* Catalog lifecycle: callers must initialize a TriPiModelCatalog with
 * tripi_model_catalog_init() (or zero-initialize) before parsing, moving, or freeing.
 * On parse/synth error, *out is left unmodified and err_buf receives a diagnostic. */
void        tripi_model_catalog_init(TriPiModelCatalog *cat);

int         tripi_model_catalog_parse_json(const char *src, size_t len,
                                           TriPiModelCatalog *out,
                                           char *err_buf, size_t err_cap);

int         tripi_model_catalog_parse_file(const char *path,
                                           TriPiModelCatalog *out,
                                           char *err_buf, size_t err_cap);

int         tripi_model_catalog_synth_legacy(const TriPiLegacyModelOpts *opts,
                                             TriPiModelCatalog *out,
                                             char *err_buf, size_t err_cap);

/* Move ownership from src to dst (freeing any prior contents of dst) and reset src to empty.
 * Self-move (dst == src) is a no-op. All owned pointers remain valid and stable. */
void        tripi_model_catalog_move(TriPiModelCatalog *dst, TriPiModelCatalog *src);

/* Deep-copy an owned catalog into dst (replacing any prior contents on success). */
int         tripi_model_catalog_clone(TriPiModelCatalog *dst, const TriPiModelCatalog *src,
                                      char *err_buf, size_t err_cap);

/* Lookup by exact canonical model ID or any registered alias (returns NULL if not found). */
const TriPiCatalogModelSpec *tripi_model_catalog_find_by_id(const TriPiModelCatalog *cat,
                                                            const char *id_or_alias);

int         tripi_model_catalog_find_index(const TriPiModelCatalog *cat,
                                           const char *id_or_alias,
                                           size_t *out_index);

/* Free all owned heap storage and reset cat to empty (idempotent; NULL-safe). */
void        tripi_model_catalog_free(TriPiModelCatalog *cat);

/* ============================================================================
 * S4 Public API: Model Manager Lifecycle, Leases, Admission, Eviction & Reload
 * ============================================================================ */

const char         *tripi_model_mgr_status_name(TriPiModelMgrStatus st);

int                 tripi_model_mem_estimate_steady(const TriPiModelMemEstimate *est,
                                                    uint64_t *out_bytes);
int                 tripi_model_mem_estimate_peak(const TriPiModelMemEstimate *est,
                                                  uint64_t *out_bytes);

void                tripi_model_manager_config_default(TriPiModelManagerConfig *cfg);

TriPiModelManager  *tripi_model_manager_create(const TriPiModelCatalog *catalog,
                                               const TriPiModelRuntimeOps *ops,
                                               const TriPiModelManagerConfig *cfg,
                                               char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_preload_all(TriPiModelManager *mgr,
                                                    char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_acquire(TriPiModelManager *mgr,
                                                const char *id_or_alias,
                                                TriPiModelLease *out_lease,
                                                char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_acquire_ex(TriPiModelManager *mgr,
                                                   const char *id_or_alias,
                                                   uint32_t wait_timeout_ms,
                                                   TriPiModelLease *out_lease,
                                                   char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_acquire_index(TriPiModelManager *mgr,
                                                      size_t entry_index,
                                                      uint32_t wait_timeout_ms,
                                                      TriPiModelLease *out_lease,
                                                      char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_lease_release(TriPiModelLease *lease);

TriPiModelMgrStatus tripi_model_manager_unload(TriPiModelManager *mgr,
                                               const char *id_or_alias,
                                               int32_t drain_timeout_ms,
                                               char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_reload(TriPiModelManager *mgr,
                                               const char *id_or_alias,
                                               int32_t drain_timeout_ms,
                                               uint64_t *out_new_generation,
                                               char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_retry(TriPiModelManager *mgr,
                                              const char *id_or_alias,
                                              uint64_t *out_new_generation,
                                              char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_reset_fault(TriPiModelManager *mgr,
                                                    const char *id_or_alias,
                                                    char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_set_residency_ms(TriPiModelManager *mgr,
                                                         const char *id_or_alias,
                                                         int64_t ttl_ms,
                                                         char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_set_residency(TriPiModelManager *mgr,
                                                      const char *id_or_alias,
                                                      int64_t ttl_seconds,
                                                      char *err_buf, size_t err_cap);

/* S6 Residency / keep_alive policy engine:
 * - Pre-check permission without mutating state (returns TRIPI_MM_ERR_FORBIDDEN when
 *   shared_scoped_deployment && !has_policy_mutation_scope attempts keep_alive=0, -1, or unpin).
 * - apply_keep_alive[_ms]: serialized under manager lock; target_generation > 0 strictly
 *   guards against evicting/mutating a newer replacement generation; ttl==0 sets sticky
 *   pending_evict across overlapping leases (rejecting new acquires with DRAINING/503) and
 *   evicts immediately when idle or on final matching lease release; ttl==-1 pins; ttl>0
 *   updates idle expiry deadline unless sticky 0 is already pending on this generation.
 * - apply_keep_alive_and_release[_ms]: atomically applies policy and releases the lease
 *   under one manager mutex acquisition (always releases a valid lease even if policy fails). */
TriPiModelMgrStatus tripi_model_manager_check_keep_alive_policy(
                                                      TriPiModelManager *mgr,
                                                      const char *id_or_alias,
                                                      int64_t ttl_ms,
                                                      const TriPiKeepAlivePolicyCtx *policy,
                                                      char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive_ms(
                                                      TriPiModelManager *mgr,
                                                      const char *id_or_alias,
                                                      uint64_t target_generation,
                                                      int64_t ttl_ms,
                                                      const TriPiKeepAlivePolicyCtx *policy,
                                                      TriPiKeepAliveResult *out_res,
                                                      char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive(
                                                      TriPiModelManager *mgr,
                                                      const char *id_or_alias,
                                                      uint64_t target_generation,
                                                      int64_t ttl_seconds,
                                                      const TriPiKeepAlivePolicyCtx *policy,
                                                      TriPiKeepAliveResult *out_res,
                                                      char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive_and_release_ms(
                                                      TriPiModelLease *lease,
                                                      int64_t ttl_ms,
                                                      const TriPiKeepAlivePolicyCtx *policy,
                                                      TriPiKeepAliveResult *out_res,
                                                      char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_apply_keep_alive_and_release(
                                                      TriPiModelLease *lease,
                                                      int64_t ttl_seconds,
                                                      const TriPiKeepAlivePolicyCtx *policy,
                                                      TriPiKeepAliveResult *out_res,
                                                      char *err_buf, size_t err_cap);

TriPiModelMgrStatus tripi_model_manager_update_observed_bytes(TriPiModelManager *mgr,
                                                              size_t entry_index,
                                                              uint64_t generation,
                                                              uint64_t observed_bytes);

size_t              tripi_model_manager_reap_expired(TriPiModelManager *mgr);

TriPiModelMgrStatus tripi_model_manager_wait_destroys(TriPiModelManager *mgr,
                                                      int32_t timeout_ms);

TriPiModelMgrStatus tripi_model_manager_snapshot(TriPiModelManager *mgr,
                                                 const char *id_or_alias,
                                                 TriPiModelSnapshot *out);

TriPiModelMgrStatus tripi_model_manager_snapshot_by_index(TriPiModelManager *mgr,
                                                          size_t entry_index,
                                                          TriPiModelSnapshot *out);

size_t              tripi_model_manager_snapshot_all(TriPiModelManager *mgr,
                                                     TriPiModelSnapshot *out,
                                                     size_t cap);

TriPiModelMgrStatus tripi_model_manager_stats(TriPiModelManager *mgr,
                                              TriPiModelManagerStats *out);

size_t                       tripi_model_manager_model_count(const TriPiModelManager *mgr);
const TriPiCatalogModelSpec *tripi_model_manager_spec_by_index(const TriPiModelManager *mgr,
                                                               size_t entry_index);
const TriPiCatalogModelSpec *tripi_model_manager_spec_find(const TriPiModelManager *mgr,
                                                           const char *id_or_alias,
                                                           size_t *out_index);

TriPiModelMgrStatus tripi_model_manager_shutdown(TriPiModelManager *mgr,
                                                 int32_t drain_timeout_ms);

void                tripi_model_manager_destroy(TriPiModelManager *mgr);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MODEL_MANAGER_H */
