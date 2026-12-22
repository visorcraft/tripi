/*
 * tripi_kv_profile.h - Request-selectable KV precision profiles, allocation-time
 *                      vs per-slot configuration inventory, preallocated profile
 *                      dispatch, heterogeneous per-slot allocator, layout-aware
 *                      batching predicates, and checkpoint layout identity (X3).
 */
#ifndef TRIPI_KV_PROFILE_H
#define TRIPI_KV_PROFILE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tripi_hash.h"
#include "tripi_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_KV_PROFILE_LAYOUT_VERSION 1u
#define TRIPI_KV_CKPT_MAGIC             0x54504B56u /* "TPKV" */
#define TRIPI_KV_PROFILE_MAX_SLOTS      64u

/* Status / error codes (zero = OK, negative = typed error; never abort/exit). */
typedef enum {
    TRIPI_KV_OK              =  0,
    TRIPI_KV_ERR_INVALID     = -1,
    TRIPI_KV_ERR_UNSUPPORTED = -2,
    TRIPI_KV_ERR_FIXED_GRAPH = -3,
    TRIPI_KV_ERR_OVERFLOW    = -4,
    TRIPI_KV_ERR_OOM         = -5,
    TRIPI_KV_ERR_NO_MATCH    = -6,
    TRIPI_KV_ERR_BOUNDS      = -7,
    TRIPI_KV_ERR_STALE       = -8,
    TRIPI_KV_ERR_EVICTED     = -9,
    TRIPI_KV_ERR_LAYOUT_DIFF = -10,
} TriPiKvProfileStatus;

/* Request-selectable KV precision codecs (mapped 1:1 to TriPiKvFormat). */
typedef enum {
    TRIPI_KV_CODEC_F16      = 0,
    TRIPI_KV_CODEC_Q8_0     = 1,
    TRIPI_KV_CODEC_K8V4_HAD = 2,
    TRIPI_KV_CODEC_HAD4     = 3,
    TRIPI_KV_CODEC_HAD3     = 4,
} TriPiKvCodec;

/* Bitmask of supported KV codecs for an allocation-time backend config. */
enum {
    TRIPI_KV_CODEC_BIT_F16      = (1u << TRIPI_KV_CODEC_F16),
    TRIPI_KV_CODEC_BIT_Q8_0     = (1u << TRIPI_KV_CODEC_Q8_0),
    TRIPI_KV_CODEC_BIT_K8V4_HAD = (1u << TRIPI_KV_CODEC_K8V4_HAD),
    TRIPI_KV_CODEC_BIT_HAD4     = (1u << TRIPI_KV_CODEC_HAD4),
    TRIPI_KV_CODEC_BIT_HAD3     = (1u << TRIPI_KV_CODEC_HAD3),
    TRIPI_KV_CODEC_BIT_ALL      = (TRIPI_KV_CODEC_BIT_F16 |
                                   TRIPI_KV_CODEC_BIT_Q8_0 |
                                   TRIPI_KV_CODEC_BIT_K8V4_HAD |
                                   TRIPI_KV_CODEC_BIT_HAD4 |
                                   TRIPI_KV_CODEC_BIT_HAD3),
};

/* Fixed-graph restriction flags (e.g. Gemma-4 .tnpu static compiled ring). */
enum {
    TRIPI_KV_FIXED_GRAPH_NONE   = 0u,
    TRIPI_KV_FIXED_GRAPH_RING   = (1u << 0), /* Static fixed ring (all layout fields locked) */
    TRIPI_KV_FIXED_GRAPH_CODEC  = (1u << 1), /* Codec cannot vary from fixed_profile */
    TRIPI_KV_FIXED_GRAPH_TMAX   = (1u << 2), /* tmax cannot vary from fixed_profile */
    TRIPI_KV_FIXED_GRAPH_WINDOW = (1u << 3), /* swa_window / sink_tokens cannot vary */
    TRIPI_KV_FIXED_GRAPH_RECENT = (1u << 4), /* recent_bf16_cap cannot vary */
};

/* Optional per-slot layout flags (included in layout identity & batching). */
enum {
    TRIPI_KV_LAYOUT_FLAG_NONE       = 0u,
    TRIPI_KV_LAYOUT_FLAG_FIXED_RING = (1u << 0), /* Fixed physical ring layout (e.g. TNPU) */
};

/* Inventory classification of allocation-time vs per-slot KV parameters. */
typedef enum {
    TRIPI_KV_SCOPE_ALLOC_TIME         = 0, /* Fixed at model/engine load */
    TRIPI_KV_SCOPE_PER_SLOT           = 1, /* Selectable per slot when not fixed-graph */
    TRIPI_KV_SCOPE_FIXED_GRAPH_LOCKED = 2, /* Per-slot in dynamic mode; locked in fixed-graph */
} TriPiKvParamScope;

typedef struct {
    const char       *name;
    TriPiKvParamScope scope;
    bool              affects_layout_digest;
    bool              must_match_to_cobatch;
    const char       *description;
} TriPiKvParamInventoryEntry;

/* Per-slot KV precision and context layout profile. */
typedef struct {
    char         name[32];        /* Optional human-readable label (excluded from digest) */
    TriPiKvCodec codec;           /* F16, Q8_0, K8V4_HAD, HAD4, HAD3 */
    uint32_t     tmax;            /* Maximum logical context length (> 0) */
    uint32_t     swa_window;      /* Sliding-window size (0 = full attention) */
    uint32_t     sink_tokens;     /* Pinned attention sink tokens at [0..sink_tokens) */
    uint32_t     recent_bf16_cap; /* Optional exact BF16 recent ring for Hadamard codecs */
    uint32_t     layout_flags;    /* TRIPI_KV_LAYOUT_FLAG_* */
    uint32_t     layout_version;  /* 0 or TRIPI_KV_PROFILE_LAYOUT_VERSION */
} TriPiKvSlotProfile;

/* Allocation-time backend/model KV geometry and capability configuration. */
typedef struct {
    char               model_id[64];          /* Model / arch identifier included in layout hash */
    uint32_t           n_layers;              /* Total attention layers owning KV (> 0) */
    uint32_t           n_swa_layers;          /* Count of SWA layers (<= n_layers; 0 = all if swa_window > 0) */
    uint32_t           kv_heads;              /* Full-attention KV heads (> 0) */
    uint32_t           head_dim;              /* Full-attention head dimension (> 0) */
    uint32_t           swa_kv_heads;          /* Optional SWA KV heads (0 -> kv_heads) */
    uint32_t           swa_head_dim;          /* Optional SWA head dim (0 -> head_dim) */
    uint32_t           supported_codec_mask;  /* Bitmask of TRIPI_KV_CODEC_BIT_* */
    uint32_t           max_tmax;              /* Hard backend ceiling for tmax (> 0) */
    size_t             recurrent_state_bytes; /* Fixed per-slot recurrent (GDN/ShortConv/Mamba) bytes */
    bool               fixed_graph_restricted;/* True if fixed graph (e.g. Gemma-4 .tnpu) locks layout */
    uint32_t           fixed_graph_flags;     /* TRIPI_KV_FIXED_GRAPH_* granular locks */
    TriPiKvSlotProfile fixed_profile;         /* Authoritative layout when fixed-graph locks apply */
    bool               allow_mixed_tmax_batch;/* False (default): co-batching requires equal tmax */
} TriPiKvAllocConfig;

/* Request-level profile selection criteria for preallocated profile dispatch. */
typedef struct {
    uint32_t     required_tmax;        /* Minimum tmax required by request (> 0) */
    TriPiKvCodec preferred_codec;      /* Preferred KV codec */
    bool         strict_codec;         /* If true, reject profiles with codec != preferred_codec */
    uint32_t     required_swa_window;  /* 0 = full attention preferred; >0 = minimum/exact window */
    uint32_t     required_sink_tokens; /* Minimum/exact sink tokens */
    bool         require_exact_window; /* Require exact match on swa_window and sink_tokens */
    size_t       max_bytes_budget;     /* Optional per-slot byte ceiling (0 = unbounded) */
} TriPiKvProfileRequest;

/* Serialized checkpoint layout identity header for cross-layout rejection. */
typedef struct {
    uint32_t     magic;                         /* TRIPI_KV_CKPT_MAGIC */
    uint32_t     layout_version;                /* TRIPI_KV_PROFILE_LAYOUT_VERSION */
    TriPiKvCodec codec;
    uint32_t     tmax;
    uint32_t     swa_window;
    uint32_t     sink_tokens;
    uint32_t     recent_bf16_cap;
    uint32_t     layout_flags;
    uint32_t     n_layers;
    uint32_t     n_swa_layers;
    uint32_t     kv_heads;
    uint32_t     head_dim;
    uint32_t     fixed_graph_flags;
    uint32_t     saved_tokens;                  /* Committed tokens stored in checkpoint */
    char         layout_digest[TRIPI_SHA256_HEX];
} TriPiKvCheckpointHeader;

/* Generation-checked opaque handle for a slot allocated in TriPiKvSlotPool. */
typedef struct {
    uint32_t slot_id;
    uint64_t generation;
} TriPiKvSlotHandle;

/* Optional custom allocator hook (primarily for deterministic OOM injection tests). */
typedef void *(*TriPiKvAllocFn)(size_t nbytes, void *user);
typedef void  (*TriPiKvFreeFn)(void *ptr, void *user);

/* Configuration for heterogeneous per-slot KV pool. */
typedef struct {
    uint32_t       max_slots;        /* 1..TRIPI_KV_PROFILE_MAX_SLOTS */
    size_t         budget_bytes;     /* Hard aggregate KV memory budget in bytes (> 0) */
    bool           allocate_backing; /* If true, allocate actual per-slot backing storage */
    TriPiKvAllocFn custom_alloc;     /* Optional allocator (NULL -> calloc) */
    TriPiKvFreeFn  custom_free;      /* Optional deallocator (NULL -> free) */
    void          *alloc_user;
} TriPiKvSlotPoolConfig;

typedef struct {
    bool               active;
    uint32_t           slot_id;
    uint64_t           generation;
    TriPiKvSlotProfile profile;
    size_t             reserved_bytes;
    uint32_t           cur_pos;
    uint32_t           committed_pos;
    uint32_t           min_valid_pos; /* Lowest rollbackable non-sink position (SWA eviction floor) */
    char               layout_digest[TRIPI_SHA256_HEX];
    bool               has_backing;
} TriPiKvSlotInfo;

typedef struct {
    uint32_t max_slots;
    uint32_t active_slots;
    size_t   budget_bytes;
    size_t   reserved_bytes;
    size_t   high_water_bytes;
    uint64_t total_allocs;
    uint64_t total_frees;
    uint64_t oom_rejections;
    uint64_t fixed_graph_rejections;
    uint64_t bounds_rejections;
    uint64_t rollbacks;
    uint64_t rollback_rejections;
} TriPiKvSlotPoolStats;

typedef struct TriPiKvSlotPool TriPiKvSlotPool;

/* ---- Codec & Inventory Helpers ---- */

const char  *tripi_kv_codec_name(TriPiKvCodec codec);
int          tripi_kv_codec_parse(const char *name, TriPiKvCodec *out_codec);
uint32_t     tripi_kv_codec_bit(TriPiKvCodec codec);
int          tripi_kv_codec_to_format(TriPiKvCodec codec, TriPiKvFormat *out_k, TriPiKvFormat *out_v);
const char  *tripi_kv_profile_status_str(TriPiKvProfileStatus status);

const TriPiKvParamInventoryEntry *tripi_kv_profile_param_inventory(size_t *out_count);

/* ---- Validation, Sizing & Preallocated Profile Dispatch ---- */

int tripi_kv_alloc_config_validate(
    const TriPiKvAllocConfig *alloc,
    char *err_buf,
    size_t err_cap
);

int tripi_kv_profile_validate(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    char *err_buf,
    size_t err_cap
);

int tripi_kv_profile_slot_bytes(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    size_t *out_bytes
);

int tripi_kv_profile_select_prealloc(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *profiles,
    size_t n_profiles,
    const TriPiKvProfileRequest *req,
    size_t *out_index,
    size_t *out_slot_bytes,
    char *err_buf,
    size_t err_cap
);

/* ---- Layout-Aware Batching Predicates ---- */

bool tripi_kv_profiles_batch_compatible(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *a,
    const TriPiKvSlotProfile *b
);

bool tripi_kv_profiles_cobatch_all(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *const *profiles,
    size_t n_profiles
);

/* ---- Checkpoint Layout Identity & Cross-Layout Restore Guard ---- */

int tripi_kv_profile_identity_hash(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    char out_hex[TRIPI_SHA256_HEX]
);

int tripi_kv_profile_make_ckpt_header(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *prof,
    uint32_t saved_tokens,
    TriPiKvCheckpointHeader *out_hdr
);

bool tripi_kv_profile_ckpt_compatible(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotProfile *dst_prof,
    const TriPiKvCheckpointHeader *ckpt,
    char *err_buf,
    size_t err_cap
);

/* ---- Heterogeneous Per-Slot Allocator (TriPiKvSlotPool) ---- */

TriPiKvSlotPool *tripi_kv_slot_pool_create(
    const TriPiKvAllocConfig *alloc,
    const TriPiKvSlotPoolConfig *pool_cfg,
    char *err_buf,
    size_t err_cap
);

void tripi_kv_slot_pool_destroy(TriPiKvSlotPool *pool);

int tripi_kv_slot_pool_alloc(
    TriPiKvSlotPool *pool,
    const TriPiKvSlotProfile *prof,
    TriPiKvSlotHandle *out_handle,
    char *err_buf,
    size_t err_cap
);

int tripi_kv_slot_pool_free(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle
);

/* Advance logical token position with checked boundary validation against tmax.
 * If commit == true, advances committed_pos to the new cur_pos. */
int tripi_kv_slot_pool_advance(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    uint32_t add_tokens,
    bool commit
);

/* Roll back slot to target_pos (validates target_pos <= cur_pos and above SWA eviction floor). */
int tripi_kv_slot_pool_rollback(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    uint32_t target_pos
);

/* Reset slot position to 0 while keeping its reservation and layout intact. */
int tripi_kv_slot_pool_reset_slot(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle
);

/* Write/read a checked test/sentinel byte at a slot backing offset (when allocate_backing=true). */
int tripi_kv_slot_pool_write_byte(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    size_t offset,
    uint8_t value
);

int tripi_kv_slot_pool_read_byte(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    size_t offset,
    uint8_t *out_value
);

int tripi_kv_slot_pool_inspect(
    TriPiKvSlotPool *pool,
    TriPiKvSlotHandle handle,
    TriPiKvSlotInfo *out_info
);

void tripi_kv_slot_pool_stats(
    TriPiKvSlotPool *pool,
    TriPiKvSlotPoolStats *out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_KV_PROFILE_H */
