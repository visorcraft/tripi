/*
 * tripi_lora_registry.h - Bounded Authorized Request-Selected LoRA Registry,
 *                         Canonical Composition Digests, Refcounted Leases,
 *                         Quiescent Owner Switching & Batching Rules (S7).
 *
 * Pure GNU C11 server/runtime module. Never exported in libtripi_engine.map.
 * Zero abort() or exit() calls anywhere in this module.
 *
 * Security, Concurrency & Correctness Invariants:
 *   1. Bounded registry (up to TRIPI_LORA_REG_MAX_ADAPTERS = 64 adapters)
 *      storing immutable adapter ID, authorized tenant/scope allowlist,
 *      validated absolute filesystem path, immutable SHA-256 weight digest,
 *      default scale, RAM cost, refcount, and LRU load/unload budget.
 *   2. Resolves `base+adapter[+adapter2...]` or structured `adapters: [{id, scale}]`
 *      ONLY AFTER principal authentication & authorization:
 *        - 401 when unauthenticated under configured auth
 *        - 403 when tenant or scope is unauthorized for any selected adapter
 *        - 404 when any adapter ID is unknown (or pending removal)
 *        - 400 on ambiguous model+adapter syntax, duplicate adapters, invalid/
 *              non-finite/out-of-range scales, RAM budget exceeded, or
 *              unsupported model/accelerator family!
 *   3. Computes deterministic composition digests (`adapter_digest` over
 *      ordered weights, `adapter_scale_digest` over ordered weights+scales,
 *      and `canonical_sorted_digest`) feeding directly into E2 v2 `ctx_key`
 *      and `prefix_key` via `tripi_lora_selection_apply_req_opts()`, invalidating
 *      dependent caches on adapter switch, and AUTOMATICALLY disabling
 *      incompatible resident MKKV page reuse whenever any adapter is active.
 *   4. Batching rule (`tripi_lora_can_batch_together`): batches ONLY requests
 *      with byte-identical adapter sets (identical IDs, order, immutable weight
 *      digests, and canonical float32 scales).
 *   5. Refcounted in-flight execution leases: unload or unregister during active
 *      use marks the entry pending and DEFERS weight teardown until refcount
 *      drops to 0 — zero use-after-free (verified under ASan + TSan).
 *   6. Quiescent owner boundary switching (`TriPiLoraOwnerCtx`): refuses to
 *      switch adapters while any request is in flight on the owner, cleans up
 *      completely on attach failure, and rejects unsupported families BEFORE
 *      attach (Gemma-4, PixelLM, Nemotron-H, and dense-27B NPU path).
 */
#ifndef TRIPI_LORA_REGISTRY_H
#define TRIPI_LORA_REGISTRY_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_auth.h"
#include "tripi_engine_c.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_lora_types.h"
#include "tripi_req_opts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Capacity, Bounds & Status Codes
 * ============================================================================ */

#define TRIPI_LORA_REG_MAX_ADAPTERS      64u
#define TRIPI_LORA_REG_MAX_ID_LEN        63u
#define TRIPI_LORA_REG_MAX_PATH_LEN      1023u
#define TRIPI_LORA_REG_MAX_TENANTS       16u
#define TRIPI_LORA_REG_MAX_SELECT        ((size_t)TRIPI_MAX_LORAS) /* 8 */
#define TRIPI_LORA_REG_DEFAULT_MAX_SCALE 16.0f
#define TRIPI_LORA_REG_DEFAULT_RAM_BUDGET (512ULL * 1024ULL * 1024ULL) /* 512 MiB */

typedef enum {
    TRIPI_LORA_REG_OK                     =  0,
    TRIPI_LORA_REG_DEFERRED               =  1, /* Unload/remove deferred until refcount -> 0 */
    TRIPI_LORA_REG_ERR_INVALID            = -1, /* HTTP 400: syntax/args/scale/duplicate/path */
    TRIPI_LORA_REG_ERR_AMBIGUOUS          = -2, /* HTTP 400: ambiguous model name or dual selector */
    TRIPI_LORA_REG_ERR_UNAUTHENTICATED    = -3, /* HTTP 401: missing/invalid credentials */
    TRIPI_LORA_REG_ERR_FORBIDDEN          = -4, /* HTTP 403: tenant or scope not authorized */
    TRIPI_LORA_REG_ERR_NOT_FOUND          = -5, /* HTTP 404: unknown adapter ID */
    TRIPI_LORA_REG_ERR_DUPLICATE_ID       = -6, /* HTTP 409: adapter ID already registered */
    TRIPI_LORA_REG_ERR_CAPACITY           = -7, /* HTTP 400: registry full (>64) */
    TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED    = -8, /* HTTP 400: RAM budget exceeded (even after LRU evict) */
    TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY = -9, /* HTTP 400: Gemma-4 / PixelLM / Nemotron-H / dense-27B NPU */
    TRIPI_LORA_REG_ERR_DIGEST_MISMATCH    = -10,/* HTTP 500: on-disk SHA-256 mismatch vs registered digest */
    TRIPI_LORA_REG_ERR_LOAD_FAILED        = -11,/* HTTP 500: adapter loader returned error */
    TRIPI_LORA_REG_ERR_ATTACH_FAILED      = -12,/* HTTP 500: backend attach failed (cleaned up) */
    TRIPI_LORA_REG_ERR_NOT_QUIESCENT      = -13,/* HTTP 503: cannot switch while requests in flight */
    TRIPI_LORA_REG_ERR_UNLOADING          = -14,/* HTTP 409: adapter is unloading/removing */
    TRIPI_LORA_REG_ERR_SHUTDOWN           = -15,/* HTTP 503: registry shutting down */
    TRIPI_LORA_REG_ERR_OOM                = -16,/* HTTP 500 */
} TriPiLoraRegStatus;

typedef enum {
    TRIPI_LORA_STATE_EMPTY          = 0,
    TRIPI_LORA_STATE_UNLOADED       = 1,
    TRIPI_LORA_STATE_LOADING        = 2,
    TRIPI_LORA_STATE_LOADED         = 3,
    TRIPI_LORA_STATE_UNLOAD_PENDING = 4, /* Active leases still held; will unload at refcount == 0 */
    TRIPI_LORA_STATE_REMOVING       = 5, /* Active leases still held; will unregister at refcount == 0 */
} TriPiLoraEntryState;

/* ============================================================================
 * Descriptor, Backend Target, Selection & Lease Types
 * ============================================================================ */

/* Immutable registration specification for one authorized LoRA adapter. */
typedef struct TriPiLoraRegSpec {
    char            id[TRIPI_LORA_REG_MAX_ID_LEN + 1u];
    char            base_model_id[128]; /* Optional base model constraint ("" = any compatible base) */
    char            path[TRIPI_LORA_REG_MAX_PATH_LEN + 1u];
    char            sha256_hex[TRIPI_SHA256_HEX]; /* Required immutable 64-hex SHA-256 weight digest */
    float           default_scale;                /* Finite (0, max_scale], default 1.0f */
    uint64_t        ram_bytes;                    /* Positive estimated/measured RAM cost */
    TriPiAuthScopes required_scopes;              /* Default TRIPI_AUTH_SCOPE_INFERENCE */
    bool            allow_all_tenants;            /* Explicit opt-in for shared/public adapters */
    char            authorized_tenants[TRIPI_LORA_REG_MAX_TENANTS][TRIPI_AUTH_TENANT_MAX_LEN + 1u];
    size_t          n_authorized_tenants;
} TriPiLoraRegSpec;

/* Value-only thread-safe snapshot of one registered adapter (never holds raw pointers). */
typedef struct TriPiLoraEntrySnapshot {
    TriPiLoraRegSpec    spec;
    TriPiLoraEntryState state;
    uint64_t            generation;
    uint32_t            refcount;
    uint64_t            loaded_bytes;
    uint64_t            last_used_tick;
    uint64_t            total_loads;
    uint64_t            total_evictions;
    uint64_t            total_acquires;
    bool                pending_unload;
    bool                pending_remove;
} TriPiLoraEntrySnapshot;

/* Target backend execution descriptor checked BEFORE LoRA attach. */
typedef struct TriPiLoraBackendTarget {
    TriPiModelFamily family;
    char             arch[64];
    char             base_model_id[128];
    bool             has_npu;
    bool             is_dense27b_npu;       /* True when dense-27B Zhouyi NPU path is active */
    bool             has_fused_npu_proj;    /* True when projections run on fused TNPU graphs */
    int32_t          nl;
    int32_t          H;
    int32_t          FF;
} TriPiLoraBackendTarget;

typedef struct TriPiLoraSelectionItem {
    char     id[TRIPI_LORA_REG_MAX_ID_LEN + 1u];
    char     sha256_hex[TRIPI_SHA256_HEX];
    float    scale;
    uint32_t order_index;
} TriPiLoraSelectionItem;

/* Canonical resolved adapter composition (n_items == 0 represents pure base model). */
typedef struct TriPiLoraSelection {
    char                   base_model_id[128];
    size_t                 n_items;
    TriPiLoraSelectionItem items[TRIPI_LORA_REG_MAX_SELECT];
    /* Ordered weight-only digest ("" when n_items == 0) */
    char                   adapter_digest[TRIPI_SHA256_HEX];
    /* Ordered weight + canonical float32 scale digest ("" when n_items == 0) */
    char                   adapter_scale_digest[TRIPI_SHA256_HEX];
    /* Order-independent sorted digest (for diagnostics/comparison; "" when n_items == 0) */
    char                   canonical_sorted_digest[TRIPI_SHA256_HEX];
    /* Automatically true whenever n_items > 0 to prevent incompatible MKKV reuse */
    bool                   disable_mkkv_reuse;
} TriPiLoraSelection;

/* Active refcounted lease acquired from TriPiLoraRegistry (held across execution). */
typedef struct TriPiLoraLease {
    struct TriPiLoraRegistry *reg;
    bool                      active;
    TriPiLoraSelection        selection;
    size_t                    n_entries;
    uint32_t                  slot_indices[TRIPI_LORA_REG_MAX_SELECT];
    uint64_t                  generations[TRIPI_LORA_REG_MAX_SELECT];
    void                     *handles[TRIPI_LORA_REG_MAX_SELECT];
} TriPiLoraLease;

/* Pluggable loader/attach hooks (allows both real tripi_lora_open and host test harnesses). */
typedef struct TriPiLoraLoaderOps {
    /* Load weights for one adapter outside registry lock. Returns 0 on success. */
    int  (*load_adapter)(const TriPiLoraRegSpec *spec,
                         void **out_handle,
                         uint64_t *out_bytes,
                         char *err_buf,
                         size_t err_cap,
                         void *user);
    /* Unload weights outside registry lock (invoked only after refcount == 0). */
    void (*unload_adapter)(const TriPiLoraRegSpec *spec,
                           void *handle,
                           void *user);
    /* Attach an entire selection at a quiescent owner boundary. Returns 0 on success. */
    int  (*attach_selection)(void *exec_ctx,
                             const TriPiLoraSelection *sel,
                             void *const *handles,
                             size_t n_handles,
                             char *err_buf,
                             size_t err_cap,
                             void *user);
    /* Detach any active adapter from exec_ctx (returning to base model cleanly). */
    void (*detach_selection)(void *exec_ctx, void *user);
    void *user;
} TriPiLoraLoaderOps;

/* Optional catalog probe callback to detect ambiguous base model names containing '+'. */
typedef bool (*TriPiLoraKnownModelFn)(const char *model_name, void *user);

typedef struct TriPiLoraRegistryConfig {
    uint64_t           ram_budget_bytes;      /* Default 512 MiB */
    float              max_scale;             /* Default 16.0f */
    bool               verify_file_on_register;/* Verify path exists as regular file/dir */
    bool               verify_digest_on_load; /* Recompute SHA-256 of regular file on load */
    TriPiLoraLoaderOps ops;
} TriPiLoraRegistryConfig;

typedef struct TriPiLoraRegistryStats {
    size_t   registered_count;
    size_t   loaded_count;
    size_t   unload_pending_count;
    uint64_t ram_budget_bytes;
    uint64_t ram_used_bytes;
    uint64_t total_loads;
    uint64_t total_unloads;
    uint64_t total_deferred_unloads;
    uint64_t total_lru_evictions;
    uint64_t total_acquires;
    uint64_t total_releases;
    uint64_t total_budget_rejections;
    uint64_t total_auth_rejections;
    uint64_t total_family_rejections;
} TriPiLoraRegistryStats;

typedef struct TriPiLoraRegistry TriPiLoraRegistry;

/* ============================================================================
 * Quiescent Owner Boundary Switching Context (Per-Scheduler / Per-Engine)
 * ============================================================================ */

typedef struct TriPiLoraOwnerCtx {
    pthread_mutex_t          mu;
    bool                     inited;
    void                    *exec_ctx;
    TriPiLoraBackendTarget   target;
    TriPiLoraLoaderOps       ops;
    bool                     has_active_binding;
    TriPiLoraSelection       active_selection;
    uint32_t                 in_flight_requests;
    uint64_t                 total_switches;
    uint64_t                 total_cache_invalidations;
    uint64_t                 total_attach_failures;
    uint64_t                 total_quiescence_rejects;
} TriPiLoraOwnerCtx;

/* ============================================================================
 * Registry Lifecycle, Registration & Validation Helpers
 * ============================================================================ */

void        tripi_lora_registry_config_default(TriPiLoraRegistryConfig *cfg);
const char *tripi_lora_reg_status_name(TriPiLoraRegStatus st);
int         tripi_lora_reg_status_http(TriPiLoraRegStatus st);

bool tripi_lora_adapter_id_valid(const char *id, size_t len);
bool tripi_lora_path_valid(const char *path, size_t len);
bool tripi_lora_sha256_hex_valid(const char *hex, size_t len);

/* Populate backend target descriptor from TriPiEngineInfo + dense-27B NPU flag. */
void tripi_lora_backend_target_from_info(
    const TriPiEngineInfo *info,
    const char *base_model_id,
    bool is_dense27b_npu,
    TriPiLoraBackendTarget *out
);

/* Family & accelerator eligibility check (runs BEFORE attach):
 * Rejects Gemma-4, PixelLM, Nemotron-H, and dense-27B NPU / fused NPU projection paths. */
TriPiLoraRegStatus tripi_lora_check_family_support(
    const TriPiLoraBackendTarget *target,
    char *err_buf,
    size_t err_cap
);

TriPiLoraRegistry *tripi_lora_registry_create(const TriPiLoraRegistryConfig *cfg);
void               tripi_lora_registry_destroy(TriPiLoraRegistry *reg);

/* Register an authorized adapter (fails on invalid ID/path/digest/scale, duplicate ID, or >64). */
TriPiLoraRegStatus tripi_lora_registry_register(
    TriPiLoraRegistry *reg,
    const TriPiLoraRegSpec *spec,
    char *err_buf,
    size_t err_cap
);

/* Request unload of a loaded adapter's weights (retaining its registration).
 * If refcount > 0, marks UNLOAD_PENDING and returns TRIPI_LORA_REG_DEFERRED;
 * actual teardown runs cleanly when the last lease releases. */
TriPiLoraRegStatus tripi_lora_registry_unload(
    TriPiLoraRegistry *reg,
    const char *adapter_id,
    char *err_buf,
    size_t err_cap
);

/* Request removal of an adapter registration.
 * If refcount > 0, marks REMOVING and returns TRIPI_LORA_REG_DEFERRED;
 * actual unload & slot release run cleanly when the last lease releases. */
TriPiLoraRegStatus tripi_lora_registry_unregister(
    TriPiLoraRegistry *reg,
    const char *adapter_id,
    char *err_buf,
    size_t err_cap
);

/* Value-only thread-safe inspection snapshots. */
TriPiLoraRegStatus tripi_lora_registry_get_snapshot(
    TriPiLoraRegistry *reg,
    const char *adapter_id,
    TriPiLoraEntrySnapshot *out
);
void tripi_lora_registry_stats(TriPiLoraRegistry *reg, TriPiLoraRegistryStats *out);

/* ============================================================================
 * Post-Auth Selection Resolution, Composition Digests, E2 & MKKV Integration
 * ============================================================================ */

/* Compute canonical ordered & sorted digests on a populated TriPiLoraSelection. */
void tripi_lora_selection_compute_digests(TriPiLoraSelection *sel);

/* Resolve `base+adapter[+adapter2...]` OR structured `adapters: [{id, scale}]`
 * strictly AFTER principal authentication & authorization.
 * Checks ambiguity (including known_model_fn collision), duplicates, scale bounds,
 * authentication (401), unknown adapter (404), tenant/scope authorization (403),
 * base-model compatibility (400), and family eligibility (400) BEFORE attach. */
TriPiLoraRegStatus tripi_lora_registry_resolve(
    TriPiLoraRegistry *reg,
    TriPiAuthMode auth_mode,
    const TriPiAuthPrincipal *principal,
    const char *model_field,
    const TriPiJson *jadapters_opt,
    const TriPiLoraBackendTarget *target,
    TriPiLoraKnownModelFn known_model_fn_opt,
    void *known_model_user_opt,
    TriPiLoraSelection *out_sel,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Feed resolved TriPiLoraSelection directly into E2 TriPiReqOptions (invalidates
 * v2 ctx_key & prefix_key cleanly whenever IDs, order, digests, or scales differ). */
int tripi_lora_selection_apply_req_opts(
    const TriPiLoraSelection *sel,
    TriPiReqOptions *opts
);

/* MKKV page reuse compatibility gate: returns false whenever any LoRA adapter is
 * active (or when page_adapter_digest disagrees with sel->adapter_scale_digest). */
bool tripi_lora_selection_compatible_with_mkkv(
    const TriPiLoraSelection *sel,
    const char *page_adapter_digest_opt
);

/* ============================================================================
 * Refcounted Acquisition, LRU Eviction & Batching Compatibility
 * ============================================================================ */

/* Acquire refcounted leases for all adapters in `sel` (loading unloaded entries under
 * the LRU RAM budget, evicting idle refcount==0 adapters as needed, or returning
 * TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED / HTTP 400). Safe for pure base (n_items == 0). */
TriPiLoraRegStatus tripi_lora_registry_acquire(
    TriPiLoraRegistry *reg,
    const TriPiLoraSelection *sel,
    TriPiLoraLease *out_lease,
    int *out_http_status,
    char *err_buf,
    size_t err_cap
);

/* Release an acquired lease idempotently. If any adapter had a deferred unload/remove
 * pending and its refcount drops to 0, performs teardown safely outside the lock. */
void tripi_lora_registry_release(TriPiLoraLease *lease);

/* Batching compatibility predicate: returns true ONLY when `a` and `b` have
 * byte-identical adapter sets (same count, IDs, order, immutable SHA-256 digests,
 * and canonical float32 scales). */
bool tripi_lora_can_batch_together(
    const TriPiLoraSelection *a,
    const TriPiLoraSelection *b
);

/* Lease-level batching compatibility (also verifies matching loaded generations). */
bool tripi_lora_can_batch_leases(
    const TriPiLoraLease *a,
    const TriPiLoraLease *b
);

/* ============================================================================
 * Quiescent Owner Boundary Switching (Scheduler / Engine Owner)
 * ============================================================================ */

int  tripi_lora_owner_init(
    TriPiLoraOwnerCtx *owner,
    void *exec_ctx,
    const TriPiLoraBackendTarget *target,
    const TriPiLoraLoaderOps *ops
);
void tripi_lora_owner_destroy(TriPiLoraOwnerCtx *owner);

/* Switch active adapter binding on `owner` ONLY at a quiescent boundary (in_flight == 0).
 * - Identical selection: no-op (caches preserved, *out_caches_invalidated = false).
 * - Non-empty selection on unsupported family: rejected BEFORE attach (HTTP 400).
 * - Non-quiescent (in_flight > 0): returns TRIPI_LORA_REG_ERR_NOT_QUIESCENT.
 * - Attach failure: cleanly detaches back to base state with zero dangling handles.
 * - Successful switch: sets *out_caches_invalidated = true so caller invalidates KV/prefix caches. */
TriPiLoraRegStatus tripi_lora_owner_switch_quiescent(
    TriPiLoraOwnerCtx *owner,
    const TriPiLoraLease *lease,
    bool *out_caches_invalidated,
    char *err_buf,
    size_t err_cap
);

/* Track in-flight request execution under the currently bound selection (verifies
 * batch compatibility against the owner's active binding). */
TriPiLoraRegStatus tripi_lora_owner_begin_request(
    TriPiLoraOwnerCtx *owner,
    const TriPiLoraLease *lease,
    char *err_buf,
    size_t err_cap
);
void tripi_lora_owner_end_request(TriPiLoraOwnerCtx *owner);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_LORA_REGISTRY_H */
