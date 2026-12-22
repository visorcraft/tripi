/*
 * tripi_ckpt_transfer.h - Versioned Cross-Board Checkpoint Transfer Manifest
 *                         (TCXT0001), Constant-Time HMAC-SHA256 Peer Auth,
 *                         Thread-Safe Generation Replay Guard, and Transfer-vs-
 *                         Recompute Economics Calculator (Phase 10 X5).
 *
 * Composes cleanly atop:
 *   - csrc/tripi_kv_profile.h (TriPiKvCheckpointHeader / KV layout identity)
 *   - csrc/tripi_hash.h       (SHA-256 primitives)
 *   - csrc/tripi_json.h       (Strict RFC 8259 JSON parser & writer)
 *
 * Security & Safety Invariants:
 *   - Never serializes, accepts, or migrates live device/GPU/Vulkan/AIPU/VPU
 *     pointers or handles (TRIPI_CKPT_FLAG_LIVE_DEVICE_PTR & sibling bits are
 *     strictly forbidden -> TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN).
 *   - Fail-closed whenever checkpoint state is incomplete (state_complete ==
 *     false or required recurrent/aux state missing ->
 *     TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE).
 *   - Constant-time HMAC-SHA256 authentication over canonical serialized header
 *     + payload digest; scrubs secret key buffers before return.
 *   - Zero abort()/exit() calls; all errors return typed negative status codes.
 */
#ifndef TRIPI_CKPT_TRANSFER_H
#define TRIPI_CKPT_TRANSFER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_kv_profile.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_CKPT_XFER_MAGIC              "TCXT0001"
#define TRIPI_CKPT_XFER_MAGIC_LEN          8u
#define TRIPI_CKPT_XFER_VERSION            1u
#define TRIPI_CKPT_XFER_TENANT_MAX         64u
#define TRIPI_CKPT_XFER_PEER_ID_MAX        64u
#define TRIPI_CKPT_XFER_MIN_SECRET_BYTES   16u
#define TRIPI_CKPT_XFER_MAX_JSON_BYTES     (64u * 1024u)
#define TRIPI_CKPT_XFER_DEFAULT_MARGIN     0.15
#define TRIPI_CKPT_XFER_GUARD_DEFAULT_CAP  256u

/* Compatibility alias binding TriPiKvProfileIdentity cleanly to tripi_kv_profile.h. */
typedef TriPiKvCheckpointHeader TriPiKvProfileIdentity;

/* Manifest feature & forbidden device-pointer flags. */
enum {
    TRIPI_CKPT_FLAG_NONE                  = 0u,
    TRIPI_CKPT_FLAG_HAS_ADAPTERS          = (1u << 0),
    TRIPI_CKPT_FLAG_HAS_AUX_STATE         = (1u << 1),
    TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE   = (1u << 2),

    TRIPI_CKPT_FLAG_ALLOWED_MASK          = (TRIPI_CKPT_FLAG_HAS_ADAPTERS |
                                             TRIPI_CKPT_FLAG_HAS_AUX_STATE |
                                             TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE),

    /* STRICTLY FORBIDDEN: live device pointers / accelerator handles must never cross boards. */
    TRIPI_CKPT_FLAG_LIVE_DEVICE_PTR       = (1u << 16),
    TRIPI_CKPT_FLAG_LIVE_VULKAN_HANDLE    = (1u << 17),
    TRIPI_CKPT_FLAG_LIVE_AIPU_HANDLE      = (1u << 18),
    TRIPI_CKPT_FLAG_LIVE_VPU_HANDLE       = (1u << 19),

    TRIPI_CKPT_FLAG_FORBIDDEN_DEVICE_MASK = (TRIPI_CKPT_FLAG_LIVE_DEVICE_PTR |
                                             TRIPI_CKPT_FLAG_LIVE_VULKAN_HANDLE |
                                             TRIPI_CKPT_FLAG_LIVE_AIPU_HANDLE |
                                             TRIPI_CKPT_FLAG_LIVE_VPU_HANDLE),
};

/* Distinct typed error codes (zero = OK, negative = error). */
typedef enum {
    TRIPI_CKPT_XFER_OK                         =   0,
    TRIPI_CKPT_XFER_ERR_INVALID                =  -1,
    TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION       =  -2,
    TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN   =  -3,
    TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE       =  -4,
    TRIPI_CKPT_XFER_ERR_AUTH_FAILED            =  -5,
    TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH  =  -6,
    TRIPI_CKPT_XFER_ERR_MODEL_MISMATCH         =  -7,
    TRIPI_CKPT_XFER_ERR_TOKENIZER_MISMATCH     =  -8,
    TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH       =  -9,
    TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH     = -10,
    TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH        = -11,
    TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH = -12,
    TRIPI_CKPT_XFER_ERR_TENANT_MISMATCH        = -13,
    TRIPI_CKPT_XFER_ERR_STALE_GENERATION       = -14,
    TRIPI_CKPT_XFER_ERR_BUFFER_TOO_SMALL       = -15,
    TRIPI_CKPT_XFER_ERR_OOM                    = -16,
    TRIPI_CKPT_XFER_ERR_UNKNOWN_FLAGS          = -17,
    TRIPI_CKPT_XFER_ERR_PEER_UNTRUSTED         = -18,
} TriPiCkptTransferStatus;

/* Cross-board transfer-vs-recompute recommendation. */
typedef enum {
    TRIPI_CKPT_DECISION_TRANSFER            = 0,
    TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL     = 1,
    TRIPI_CKPT_DECISION_INDEPENDENT_REPLICA = 2,
} TriPiCkptTransferDecision;

/* Single LoRA / runtime adapter entry used to compute canonical adapter_sha256. */
typedef struct {
    char  adapter_sha256[TRIPI_SHA256_HEX];
    float scale;
} TriPiCkptAdapterEntry;

/* Versioned cross-board checkpoint transfer manifest ("TCXT0001"). */
typedef struct {
    char                   magic[TRIPI_CKPT_XFER_MAGIC_LEN + 1u];
    uint32_t               format_version;
    uint32_t               flags;
    bool                   state_complete;

    /* Exact model, tokenizer, and adapter composition identities (64 lowercase hex). */
    char                   model_sha256[TRIPI_SHA256_HEX];
    char                   tokenizer_sha256[TRIPI_SHA256_HEX];
    char                   adapter_sha256[TRIPI_SHA256_HEX];

    /* KV layout, precision codec, window, sink, and geometry identity. */
    TriPiKvProfileIdentity kv_layout;

    /* Exact token prefix identity and committed position. */
    uint32_t               n_tokens;
    char                   prefix_tokens_sha256[TRIPI_SHA256_HEX];

    /* Auxiliary (e.g. drafter/MTP) and recurrent (GDN/ShortConv/Mamba) state hashes & sizes. */
    char                   aux_state_sha256[TRIPI_SHA256_HEX];
    char                   recurrent_state_sha256[TRIPI_SHA256_HEX];
    uint64_t               kv_payload_bytes;
    uint64_t               aux_state_bytes;
    uint64_t               recurrent_state_bytes;

    /* SHA-256 over the full transferable host-serialized payload bytes. */
    char                   payload_sha256[TRIPI_SHA256_HEX];

    /* Isolation, provenance, monotonicity, and freshness metadata. */
    char                   tenant_id[TRIPI_CKPT_XFER_TENANT_MAX];
    char                   source_peer_id[TRIPI_CKPT_XFER_PEER_ID_MAX];
    uint64_t               created_unix_ms;
    uint64_t               generation;
    uint64_t               page_id;

    /* Constant-time HMAC-SHA256 over canonical header + payload digest. */
    char                   hmac_sha256[TRIPI_SHA256_HEX];
} TriPiCkptTransferManifest;

/* Destination peer compatibility, freshness, and isolation expectations. */
typedef struct {
    const char               *expected_model_sha256;          /* Required if non-NULL */
    const char               *expected_tokenizer_sha256;      /* Required if non-NULL */
    const char               *expected_adapter_sha256;        /* Required if non-NULL */

    const TriPiKvAllocConfig *dst_alloc;                      /* Optional KV alloc config */
    const TriPiKvSlotProfile *dst_profile;                    /* Optional KV slot profile (pair with dst_alloc) */

    const int32_t            *expected_prefix_tokens;         /* Optional exact prefix tokens */
    uint32_t                  expected_n_tokens;              /* Required when > 0 or tokens non-NULL */
    const char               *expected_prefix_tokens_sha256;  /* Optional prefix digest override */

    const char               *expected_aux_state_sha256;      /* Optional exact aux state digest */
    const char               *expected_recurrent_state_sha256;/* Optional exact recurrent state digest */

    const char               *expected_tenant_id;             /* Required when require_tenant_match == true */
    bool                      require_tenant_match;

    const char               *expected_source_peer_id;        /* Optional exact peer allowlist check */

    uint64_t                  min_generation;                 /* Reject manifest.generation < min_generation */
    uint64_t                  now_unix_ms;                    /* Current clock in ms (used if max_age_ms or max_future_skew_ms > 0) */
    uint64_t                  max_age_ms;                     /* Reject if now_unix_ms - created_unix_ms > max_age_ms */
    uint64_t                  max_future_skew_ms;             /* Reject if created_unix_ms - now_unix_ms > max_future_skew_ms */
} TriPiCkptTransferExpect;

/* Inputs to transfer-vs-recompute economics evaluation. */
typedef struct {
    uint64_t kv_bytes;                  /* Total checkpoint bytes for prefix_tokens (if > 0, authoritative) */
    double   bytes_per_token;           /* Optional marginal KV bytes/token (derived if <= 0) */
    uint64_t fixed_state_bytes;         /* Optional fixed per-slot recurrent/aux state bytes */
    uint32_t prefix_tokens;             /* Candidate prefix token count (> 0) */
    double   link_bandwidth_mbps;       /* Effective link payload bandwidth in MB/s (10^6 bytes/s, > 0) */
    double   rtt_handshake_ms;          /* RTT + auth/manifest handshake latency in ms (>= 0) */
    double   serdes_ms;                 /* Serialization + checksum + deserialization time in ms (>= 0) */
    double   target_prefill_tps;        /* Target board local prefill throughput in tok/s (> 0) */
    double   local_prefill_overhead_ms; /* Optional local prefill setup overhead in ms (>= 0) */
    double   transfer_win_margin;       /* Required speedup fraction [0, 0.95) to choose TRANSFER; 0 -> 0.15 */
    bool     state_complete;            /* Must be true to permit TRANSFER */
    bool     kv_layout_compatible;      /* Must be true to permit TRANSFER */
    bool     replica_has_warm_prefix;   /* True if an independent replica already has prefix warm locally */
} TriPiCkptEconomicsInput;

/* Outputs of transfer-vs-recompute economics evaluation. */
typedef struct {
    TriPiCkptTransferDecision decision;
    bool                      prefer_independent_replicas;
    bool                      can_break_even;
    bool                      can_break_even_with_margin;

    uint64_t                  effective_total_bytes;
    double                    effective_bytes_per_token;
    double                    wire_transfer_ms;
    double                    total_transfer_ms;
    double                    local_recompute_ms;
    double                    time_saved_ms;
    double                    transfer_speedup_ratio;      /* local_recompute_ms / total_transfer_ms */
    double                    breakeven_prefix_tokens;     /* Parity break-even (0 if !can_break_even) */
    double                    margin_breakeven_tokens;     /* Break-even including win margin (0 if unreachable) */
    const char               *reason;                      /* Stable static machine-readable reason tag */
} TriPiCkptEconomicsResult;

/* Opaque thread-safe per-(tenant, page_id) monotonic generation replay guard. */
typedef struct TriPiCkptGenerationGuard TriPiCkptGenerationGuard;

/* ---- Status & Enum Helpers ---- */

const char *tripi_ckpt_transfer_status_str(TriPiCkptTransferStatus status);
const char *tripi_ckpt_transfer_decision_str(TriPiCkptTransferDecision decision);

/* ---- Cryptographic Primitives (RFC 2104 HMAC-SHA256 & Constant-Time Compare) ---- */

int  tripi_ckpt_hmac_sha256(
    const uint8_t *key,
    size_t key_len,
    const void *msg,
    size_t msg_len,
    uint8_t out[TRIPI_SHA256_BYTES]
);

int  tripi_ckpt_hmac_sha256_hex(
    const uint8_t *key,
    size_t key_len,
    const void *msg,
    size_t msg_len,
    char out_hex[TRIPI_SHA256_HEX]
);

bool tripi_ckpt_ct_eq(const void *a, const void *b, size_t len);

/* ---- Canonical Digests & Manifest Construction ---- */

int tripi_ckpt_transfer_hash_tokens(
    const int32_t *tokens,
    uint32_t n_tokens,
    char out_hex[TRIPI_SHA256_HEX]
);

int tripi_ckpt_transfer_adapter_digest(
    const TriPiCkptAdapterEntry *adapters,
    size_t n_adapters,
    char out_hex[TRIPI_SHA256_HEX]
);

void tripi_ckpt_transfer_empty_state_digest(char out_hex[TRIPI_SHA256_HEX]);

void tripi_ckpt_transfer_manifest_init(TriPiCkptTransferManifest *m);

int tripi_ckpt_transfer_bind_kv_profile(
    TriPiCkptTransferManifest *m,
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    uint32_t n_tokens
);

/* ---- Peer Signing, Verification & Strict JSON Serialization ---- */

int tripi_ckpt_transfer_sign(
    TriPiCkptTransferManifest *m,
    const uint8_t *peer_secret,
    size_t secret_len,
    char *err_buf,
    size_t err_cap
);

int tripi_ckpt_transfer_verify(
    const TriPiCkptTransferManifest *m,
    const uint8_t *peer_secret,
    size_t secret_len,
    const TriPiCkptTransferExpect *expect,
    const void *payload_data,
    size_t payload_len,
    char *err_buf,
    size_t err_cap
);

int tripi_ckpt_transfer_to_json(
    const TriPiCkptTransferManifest *m,
    char *out_buf,
    size_t out_cap,
    size_t *out_len,
    char *err_buf,
    size_t err_cap
);

int tripi_ckpt_transfer_from_json(
    const char *json,
    size_t json_len,
    TriPiCkptTransferManifest *out_m,
    char *err_buf,
    size_t err_cap
);

/* ---- Transfer-vs-Recompute Economics Calculator ---- */

int tripi_ckpt_transfer_eval_economics(
    const TriPiCkptEconomicsInput *in,
    TriPiCkptEconomicsResult *out,
    char *err_buf,
    size_t err_cap
);

/* ---- Thread-Safe Generation / Replay Watermark Guard ---- */

TriPiCkptGenerationGuard *tripi_ckpt_gen_guard_create(size_t max_entries);
void tripi_ckpt_gen_guard_destroy(TriPiCkptGenerationGuard *guard);

/*
 * Atomically checks that `generation` strictly advances past the last accepted
 * generation for `(tenant_id, page_id)` (or creates a new entry if unseen).
 * Returns TRIPI_CKPT_XFER_OK on accept, TRIPI_CKPT_XFER_ERR_STALE_GENERATION
 * on stale/duplicate replay, or TRIPI_CKPT_XFER_ERR_INVALID on bad args.
 */
int tripi_ckpt_gen_guard_check_and_advance(
    TriPiCkptGenerationGuard *guard,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t generation
);

bool tripi_ckpt_gen_guard_peek(
    TriPiCkptGenerationGuard *guard,
    const char *tenant_id,
    uint64_t page_id,
    uint64_t *out_generation
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_CKPT_TRANSFER_H */
