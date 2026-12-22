/*
 * tripi_response_store.h - Opt-In Durable Tenant-Owned Continuation Store for
 *                          OpenAI Responses API (/v1/responses) (P6).
 *
 * Server-only module (never exported in libtripi_engine.map, zero abort()/exit()).
 *
 * Key Security, Privacy & Consistency Invariants:
 *   1. Opt-in by default (`--responses-store-dir` unset -> store disabled).
 *      Per-request `store: false` opt-out is strictly honored even when enabled.
 *   2. Opaque response IDs (`resp_<32 hex>`) are strictly validated against path
 *      traversal and bound to `(tenant_id, model_id, config_digest,
 *      parent_response_id, created_at, expires_at)`.
 *   3. Tenant ownership is verified BEFORE expiry, model/config, or ancestor
 *      checks: cross-tenant IDs always return `TRIPI_RESP_STORE_ERR_NOT_FOUND`
 *      (HTTP 404), NEVER leaking existence or metadata.
 *   4. Atomic crash-consistent persistence: each response is written to a unique
 *      sibling temp file with checked write loops, `fsync(fd)`, atomic `rename()`,
 *      and `fsync(dir_fd)`. Both header and payload are SHA-256 checksummed.
 *   5. Enforces TTL retention, per-tenant & global byte quotas (deterministic
 *      FIFO eviction by persisted monotonic sequence), and explicit deletion
 *      (`DELETE /v1/responses/{id}`) which cleanly breaks/invalidates descendants.
 *   6. Persists ONLY completed canonical inputs, outputs, and tool call/result
 *      associations ONCE on completion. Strips provenance-tagged recall blocks
 *      and hidden reasoning tags so private recall evidence or hidden reasoning
 *      is NEVER stored as user text.
 */
#ifndef TRIPI_RESPONSE_STORE_H
#define TRIPI_RESPONSE_STORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_json.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Defaults
 * ============================================================================ */

#define TRIPI_RESP_STORE_FORMAT_VERSION         1u
#define TRIPI_RESP_STORE_ID_MAX_LEN             80u
#define TRIPI_RESP_STORE_TENANT_MAX_LEN         63u
#define TRIPI_RESP_STORE_MODEL_MAX_LEN          127u
#define TRIPI_RESP_STORE_DIGEST_HEX_LEN         64u
#define TRIPI_RESP_STORE_PATH_MAX               1024u

#define TRIPI_RESP_STORE_DEFAULT_TTL_SEC        86400LL           /* 24 hours */
#define TRIPI_RESP_STORE_MAX_TTL_SEC            (30LL * 86400LL)  /* 30 days */
#define TRIPI_RESP_STORE_DEFAULT_TENANT_BYTES   (64ULL * 1024ULL * 1024ULL)
#define TRIPI_RESP_STORE_DEFAULT_GLOBAL_BYTES   (512ULL * 1024ULL * 1024ULL)
#define TRIPI_RESP_STORE_DEFAULT_MAX_REC_BYTES  (4ULL * 1024ULL * 1024ULL)
#define TRIPI_RESP_STORE_HARD_MAX_REC_BYTES     (32ULL * 1024ULL * 1024ULL)
#define TRIPI_RESP_STORE_DEFAULT_MAX_DEPTH      64u
#define TRIPI_RESP_STORE_HARD_MAX_DEPTH         256u

/* ============================================================================
 * Status Codes
 * ============================================================================ */

typedef enum {
    TRIPI_RESP_STORE_OK                  =   0,
    TRIPI_RESP_STORE_ERR_INVALID_ARG     =  -1,
    TRIPI_RESP_STORE_ERR_DISABLED        =  -2,
    TRIPI_RESP_STORE_ERR_NOT_FOUND       =  -3, /* missing OR cross-tenant (never leaks existence) */
    TRIPI_RESP_STORE_ERR_EXPIRED         =  -4, /* record or ancestor TTL expired */
    TRIPI_RESP_STORE_ERR_MODEL_MISMATCH  =  -5, /* model_id differs from bound response/chain */
    TRIPI_RESP_STORE_ERR_CONFIG_MISMATCH =  -6, /* config_digest differs from bound response/chain */
    TRIPI_RESP_STORE_ERR_BROKEN_CHAIN    =  -7, /* missing/deleted/evicted ancestor */
    TRIPI_RESP_STORE_ERR_CYCLE           =  -8, /* cyclic parent_response_id chain */
    TRIPI_RESP_STORE_ERR_DEPTH_EXCEEDED  =  -9, /* ancestor chain exceeds max_depth */
    TRIPI_RESP_STORE_ERR_TOKEN_BUDGET    = -10, /* cumulative chain tokens exceed max_tokens */
    TRIPI_RESP_STORE_ERR_CORRUPT         = -11, /* checksum/version/framing/JSON integrity failure */
    TRIPI_RESP_STORE_ERR_TOO_LARGE       = -12, /* record exceeds max_record_bytes or quota */
    TRIPI_RESP_STORE_ERR_DUPLICATE_ID    = -13, /* response_id already persisted */
    TRIPI_RESP_STORE_ERR_IO              = -14, /* filesystem error */
    TRIPI_RESP_STORE_ERR_OOM             = -15, /* allocation failure */
} TriPiRespStoreStatus;

const char *tripi_response_store_status_str(TriPiRespStoreStatus status);

/* ============================================================================
 * Configuration & Types
 * ============================================================================ */

/* Optional Unix-epoch-seconds clock callback for deterministic TTL testing. */
typedef int64_t (*TriPiRespStoreClockFn)(void *ctx);

typedef struct {
    bool                  enabled;          /* default false (--responses-store-dir OFF) */
    char                  dir[TRIPI_RESP_STORE_PATH_MAX];
    int64_t               ttl_sec;          /* default 86400 (> 0, <= 30 days) */
    uint64_t              tenant_max_bytes; /* default 64 MiB */
    uint64_t              global_max_bytes; /* default 512 MiB */
    uint64_t              max_record_bytes; /* default 4 MiB */
    uint32_t              max_depth;        /* default 64 (<= 256) */
    bool                  disable_fsync;    /* default false (fsync ON for crash safety) */
    TriPiRespStoreClockFn clock_fn;         /* NULL -> time(NULL) */
    void                 *clock_ctx;
} TriPiResponseStoreConfig;

typedef struct {
    const char      *response_id;        /* required opaque resp_<hex> */
    const char      *tenant_id;          /* required authenticated tenant (or "default") */
    const char      *model_id;           /* required logical served model ID */
    const char      *config_digest;      /* required 64-hex SHA-256 config digest */
    const char      *parent_response_id; /* optional previous_response_id (NULL/"" for root) */
    int64_t          created_at;         /* 0 -> store clock now */
    int64_t          ttl_sec_override;   /* 0 -> store default ttl_sec */
    int32_t          turn_tokens;        /* >= 0 canonical delta token count for this turn */
    const char      *instructions;       /* optional turn instructions (sanitized) */
    size_t           instructions_len;
    const TriPiJson *input_msgs;         /* canonical delta input messages array (sanitized) */
    const TriPiJson *output_msgs;        /* canonical assistant output messages array (sanitized) */
    const char      *response_json;      /* full OpenAI Response JSON snapshot for GET */
    size_t           response_json_len;
} TriPiResponseStorePut;

typedef struct {
    char     response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    char     tenant_id[TRIPI_RESP_STORE_TENANT_MAX_LEN + 1u];
    char     model_id[TRIPI_RESP_STORE_MODEL_MAX_LEN + 1u];
    char     config_digest[TRIPI_RESP_STORE_DIGEST_HEX_LEN + 1u];
    char     parent_response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    int64_t  created_at;
    int64_t  expires_at;
    uint64_t seq;
    uint64_t record_bytes;
    int32_t  turn_tokens;
    char    *response_json;     /* owned NUL-terminated JSON; free via record_free */
    size_t   response_json_len;
} TriPiResponseStoreRecord;

typedef struct {
    char  *call_id;
    char  *output;
    size_t output_len;
} TriPiRespAnsweredTool;

typedef struct {
    TriPiJson             *messages;         /* owned canonical OpenAI messages array (root..tip) */
    char                  *instructions;     /* owned effective inherited instructions (or NULL) */
    size_t                 instructions_len;
    uint32_t               depth;            /* number of ancestor responses walked (>= 1) */
    int64_t                history_tokens;   /* sum of turn_tokens across reconstructed chain */
    char                   root_response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    char                   tip_response_id[TRIPI_RESP_STORE_ID_MAX_LEN];
    TriPiRespAnsweredTool *answered_tools;   /* tool call_ids already answered in chain */
    size_t                 n_answered_tools;
} TriPiResponseChain;

typedef struct {
    size_t   live_entries;
    uint64_t total_bytes;
    uint64_t total_puts;
    uint64_t total_gets;
    uint64_t total_deletes;
    uint64_t total_reconstructs;
    uint64_t total_evictions_tenant;
    uint64_t total_evictions_global;
    uint64_t total_expired_purged;
    uint64_t total_corrupt_skipped;
    uint64_t total_orphans_swept;
    uint64_t total_cross_tenant_misses;
} TriPiResponseStoreStats;

typedef struct TriPiResponseStore TriPiResponseStore;

/* ============================================================================
 * Configuration, ID & Sanitization Utilities
 * ============================================================================ */

void tripi_response_store_config_default(TriPiResponseStoreConfig *cfg);
void tripi_response_store_config_from_env(TriPiResponseStoreConfig *cfg);
int  tripi_response_store_config_validate(const TriPiResponseStoreConfig *cfg,
                                          char *err, size_t err_cap);

/* Strictly validate opaque response ID: "resp_" + 16..64 lowercase hex chars. */
bool tripi_response_store_id_valid(const char *id);

/* Generate an opaque cryptographically-mixed hex ID: "<prefix><hex>".
 * e.g. prefix="resp_" -> 32 hex chars; prefix="msg_"/"rs_"/"fc_"/"call_" -> 24 hex chars. */
int  tripi_response_store_generate_id(const char *prefix, char *out, size_t out_cap);

/* Defense-in-depth sanitizer stripping provenance-tagged recall blocks
 * (<tripi_recall>...</tripi_recall>, <!-- tripi:recall:start -->...<!-- tripi:recall:end -->,
 * [tripi:recall:begin]...[tripi:recall:end]) and hidden reasoning blocks
 * (<think>...</think>, <thought>...</thought>, <reasoning>...</reasoning>,
 * <|thought|>...<|/thought|>, <|channel>thought...<channel|>) from user/canonical text.
 * Returns newly allocated NUL-terminated string (caller frees) or NULL on OOM. */
char *tripi_response_store_sanitize_text(const char *src, size_t len,
                                         size_t *out_len,
                                         bool *out_stripped_recall,
                                         bool *out_stripped_reasoning);

/* Sanitize a canonical messages array (returning a newly allocated deep copy with
 * recall provenance blocks & hidden reasoning stripped, and any raw reasoning-role
 * entries excluded from user text). Returns NULL on error/OOM. */
TriPiJson *tripi_response_store_sanitize_messages(const TriPiJson *msgs,
                                                  bool is_assistant_output,
                                                  bool *out_stripped_any);

/* ============================================================================
 * Store Lifecycle & Operations (Thread-Safe)
 * ============================================================================ */

/* Open (or create) durable continuation store on cfg->dir.
 * Sweeps orphan .tmp.* files, validates SHA-256 checksums, purges expired entries,
 * and restores FIFO ordering across restarts. Returns NULL if disabled or on error. */
TriPiResponseStore *tripi_response_store_open(const TriPiResponseStoreConfig *cfg,
                                              char *err, size_t err_cap);
void                tripi_response_store_close(TriPiResponseStore *store);

/* Atomically persist one completed response record (temp + fsync + rename + dir fsync).
 * Enforces TTL, per-tenant & global FIFO byte quotas, tenant/parent binding, and
 * defense-in-depth recall/reasoning sanitization. */
TriPiRespStoreStatus tripi_response_store_put(TriPiResponseStore *store,
                                              const TriPiResponseStorePut *put,
                                              char *err, size_t err_cap);

/* Retrieve a tenant-owned response snapshot (for GET /v1/responses/{id}).
 * Cross-tenant IDs return TRIPI_RESP_STORE_ERR_NOT_FOUND without leaking existence. */
TriPiRespStoreStatus tripi_response_store_get(TriPiResponseStore *store,
                                              const char *tenant_id,
                                              const char *response_id,
                                              TriPiResponseStoreRecord *out,
                                              char *err, size_t err_cap);
void tripi_response_store_record_free(TriPiResponseStoreRecord *rec);

/* Delete a tenant-owned response (for DELETE /v1/responses/{id}).
 * Unlinks atomically, updates quota accounting, and breaks continuation cleanly.
 * Cross-tenant IDs return TRIPI_RESP_STORE_ERR_NOT_FOUND without leaking existence. */
TriPiRespStoreStatus tripi_response_store_delete(TriPiResponseStore *store,
                                                 const char *tenant_id,
                                                 const char *response_id,
                                                 char *err, size_t err_cap);

/* Reconstruct canonical conversation history ending at `prev_id` for P1 exact checkpoint
 * selection. Verifies in strict fail-closed order:
 *   1. ID validity & existence + tenant ownership (cross-tenant -> NOT_FOUND!)
 *   2. TTL expiry
 *   3. Format version & SHA-256 payload integrity
 *   4. Model ID & config_digest compatibility
 *   5. Ancestor existence, ownership, expiry, integrity, cycle & max_depth guard
 *   6. Cumulative token budget (`max_tokens > 0`)
 * Populates chronological `out_chain->messages`, inherited `instructions`, and
 * `answered_tools` so duplicate tool outputs are never re-injected. */
TriPiRespStoreStatus tripi_response_store_reconstruct_chain(
    TriPiResponseStore *store,
    const char *tenant_id,
    const char *model_id,
    const char *config_digest,
    const char *prev_id,
    uint32_t max_depth,
    int64_t max_tokens,
    TriPiResponseChain *out_chain,
    char *err,
    size_t err_cap
);
void tripi_response_chain_free(TriPiResponseChain *chain);

/* Proactively purge expired entries from memory and disk. Returns number purged. */
size_t   tripi_response_store_purge_expired(TriPiResponseStore *store);
void     tripi_response_store_get_stats(TriPiResponseStore *store, TriPiResponseStoreStats *out);
uint64_t tripi_response_store_tenant_bytes(TriPiResponseStore *store, const char *tenant_id);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_RESPONSE_STORE_H */
