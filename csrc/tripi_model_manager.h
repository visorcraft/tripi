/*
 * tripi_model_manager.h - Owned Model Catalog Configuration, Parser & Lifecycle Contracts (S3/S4).
 *
 * S3 (this module):
 *   - Pure-C11 strict model catalog parser built on tripi_strict_cfg.{h,c} (A5).
 *   - Zero engine DSO link dependency (server/utility-side; links only tripi_strict_cfg + tripi_json).
 *   - Supports `--models <catalog.json>` (1 MiB bounded read) and synthesizing a preloaded,
 *     pinned legacy single-model catalog from `-m <path>` + `--alias <id>` + legacy server defaults.
 *   - Owns ALL strings in heap-allocated stable storage: freeing source JSON or moving a
 *     TriPiModelCatalog / TriPiCatalogModelSpec never leaves a dangling borrowed pointer.
 *
 * S4 (Wave 3 extensibility):
 *   - Declares TriPiModelState (EMPTY/LOADING/READY/DRAINING/RELOADING/FAULTED),
 *     TriPiModelManager (opaque), TriPiModelLease, TriPiModelSnapshot, and TriPiModelRuntimeOps
 *     so Wave 3 lease/eviction/reload management extends this header without breaking S3's API.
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
 * S4 Forward Contracts (Implemented in Wave 3 without breaking S3's API)
 * ============================================================================ */

typedef struct TriPiModelManager TriPiModelManager;

/* Generation-checked lease handle returned by S4 acquire and released exactly once. */
typedef struct TriPiModelLease {
    TriPiModelManager *manager;
    size_t             entry_index;
    uint64_t           generation;
    void              *runtime;      /* opaque model-scoped runtime pointer (S5 TriPiModelRuntime*) */
    bool               active;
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
} TriPiModelSnapshot;

/* Pluggable load/destroy hooks invoked outside the S4 manager lock. */
typedef struct TriPiModelRuntimeOps {
    void *(*load)(const TriPiCatalogModelSpec *spec, void *user,
                  uint64_t *out_actual_bytes, char *err_buf, size_t err_cap);
    void  (*destroy)(const TriPiCatalogModelSpec *spec, void *runtime, void *user);
    void  *user;
} TriPiModelRuntimeOps;

/* ============================================================================
 * S3 Public API: Enum Helpers, Validation, Parsing, Synthesis & Ownership
 * ============================================================================ */

const char *tripi_model_role_name(TriPiModelRole role);
int         tripi_model_role_parse(const char *s, TriPiModelRole *out);

const char *tripi_device_policy_name(TriPiDevicePolicy policy);
int         tripi_device_policy_parse(const char *s, TriPiDevicePolicy *out);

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

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MODEL_MANAGER_H */
