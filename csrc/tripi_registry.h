/*
 * tripi_registry.h - Model architecture registry, W6a KV policy, and coarse
 *                    backend operations facade (R7).
 *
 * Centralizes per-architecture metadata matching, capability flags, batch/slot
 * limits, supported KV formats & defaults (W6a), drafter capabilities, and a
 * coarse operations vtable wrapping existing backends without changing storage.
 */
#ifndef TRIPI_REGISTRY_H
#define TRIPI_REGISTRY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct TriPiEngine;

/* Coarse ops status codes */
enum {
    TRIPI_OPS_OK              =  0,
    TRIPI_OPS_ERR_INVAL       = -1,
    TRIPI_OPS_ERR_UNSUPPORTED = -2,
    TRIPI_OPS_ERR_NO_MEMORY   = -3,
    TRIPI_OPS_ERR_BACKEND     = -4,
};

/* Supported KV cache format bitmask (W6a) */
enum {
    TRIPI_KV_FMT_NONE = 0u,
    TRIPI_KV_FMT_F16  = (1u << 0),
    TRIPI_KV_FMT_Q8_0 = (1u << 1),
};

/* Drafter / speculation capability bitmask */
enum {
    TRIPI_DRAFT_CAP_NONE    = 0u,
    TRIPI_DRAFT_CAP_PLD     = (1u << 0),
    TRIPI_DRAFT_CAP_MTP     = (1u << 1),
    TRIPI_DRAFT_CAP_EAGLE3  = (1u << 2),
    TRIPI_DRAFT_CAP_DRAFTER = (1u << 3), /* DSpark / DFlash / DFlash2 */
    TRIPI_DRAFT_CAP_ZAYA_SF = (1u << 4),
};

/* Model / backend capability bitmask */
enum {
    TRIPI_CAP_PREFILL           = (1ULL << 0),
    TRIPI_CAP_PREFILL_EMBEDS    = (1ULL << 1),
    TRIPI_CAP_PREFILL_ALL_H     = (1ULL << 2),
    TRIPI_CAP_STEP              = (1ULL << 3),
    TRIPI_CAP_BODY_STEP         = (1ULL << 4),
    TRIPI_CAP_LOGITS            = (1ULL << 5),
    TRIPI_CAP_BATCH_FORWARD     = (1ULL << 6),
    TRIPI_CAP_HEAD_BATCH_ARGMAX = (1ULL << 7),
    TRIPI_CAP_BATCH_MTP_DRAFT   = (1ULL << 8),
    TRIPI_CAP_SAVE_SLOT         = (1ULL << 9),
    TRIPI_CAP_CHECKPOINT        = (1ULL << 10),
    TRIPI_CAP_RECURRENT         = (1ULL << 11),
    TRIPI_CAP_LORA              = (1ULL << 12),
    TRIPI_CAP_NPU               = (1ULL << 13),
    TRIPI_CAP_GPU_HEAD          = (1ULL << 14),
    TRIPI_CAP_STREAMING         = (1ULL << 15),
    TRIPI_CAP_SYNTHETIC         = (1ULL << 16),
    TRIPI_CAP_STANDALONE        = (1ULL << 17), /* dedicated standalone API, not wired into generic GGUF engine */
};

/* Metadata probe used for registry matching and W6a KV default resolution. */
typedef struct {
    const char *arch;
    int32_t     expert_count;
    uint64_t    gguf_total_bytes;
    bool        has_loopres;
    int32_t     num_loops;
    bool        has_stream;
} TriPiArchProbe;

/* Coarse operations vtable (request / pass / batch granularity, never inner loops). */
typedef struct {
    void (*destroy)(void *ctx);
    void (*reset)(void *ctx);

    int  (*prefill)(void *ctx, const int32_t *ids, const float *embeds_opt,
                    int n, int pos0, bool do_head, float *out_h, int32_t *out_tok);
    int  (*prefill_all_h)(void *ctx, const int32_t *ids, int n, int pos0, float *out_all_h);

    int  (*step)(void *ctx, int32_t tok, int pos, float *out_h, int32_t *out_tok);
    int  (*body_step)(void *ctx, int32_t tok, int pos, float *out_h);
    int  (*logits)(void *ctx, const float *h, float *out_logits);

    int  (*batch_forward)(void *ctx, int B, const int *slot_ids, const int *pos0s,
                          const int *lens, const int32_t *flat_ids, int is_verify,
                          int32_t *out_argmax_opt, float *out_h_final_opt);
    int  (*head_batch_argmax)(void *ctx, const float *h_rows, int M_tok, int32_t *out_ids);
    int  (*batch_mtp_draft)(void *ctx, int B, const int *slot_ids, const float *last_h,
                            const int32_t *last_toks, int k, int32_t *out_drafts, int *out_n_drafts);
    int  (*save_live_slot)(void *ctx, int slot_id, int n_pos);
    int  (*verify_batch)(void *ctx, const int32_t *toks, int m_ver, int pos,
                         int32_t *out_ids, float *out_h_all);

    /* Optional sequence checkpoint serialization (buf==NULL queries required size into *out_len). */
    int  (*checkpoint_save)(void *ctx, int slot_id, void *buf, size_t cap, size_t *out_len);
    int  (*checkpoint_load)(void *ctx, int slot_id, const void *buf, size_t len);
} TriPiBackendOps;

typedef struct {
    const char *name;              /* unique canonical descriptor name */
    int         family;            /* TriPiModelFamily value (0..6, or >=100 for custom) */
    uint64_t    caps;              /* TRIPI_CAP_* bitmask */
    uint32_t    supported_kv_mask; /* TRIPI_KV_FMT_* bitmask (W6a) */
    int32_t     default_kv_type;   /* 0 = f16, 1 = q8_0 (W6a) */
    uint32_t    drafter_caps;      /* TRIPI_DRAFT_CAP_* bitmask */
    int32_t     max_batch;         /* max legal batch size (1 if non-batchable) */
    int32_t     max_slots;         /* max concurrent KV slots */

    /* Match predicate; returns true if this descriptor owns the probed model. */
    bool (*match)(const TriPiArchProbe *probe);

    /* Optional dynamic KV default resolver (W6a); falls back to default_kv_type if NULL. */
    int32_t (*resolve_kv_type)(const TriPiArchProbe *probe);

    /* Optional batchability predicate refining caps for instance metadata (stream/loopres). */
    bool (*can_batch_probe)(const TriPiArchProbe *probe);

    /* Optional loader hook for engine creation. */
    int (*load)(struct TriPiEngine *eng);

    /* Coarse operations vtable (NULL entries return TRIPI_OPS_ERR_UNSUPPORTED). */
    TriPiBackendOps ops;
} TriPiArchDescriptor;

/* Registry lookup & introspection */
const TriPiArchDescriptor *tripi_registry_find(const TriPiArchProbe *probe);
const TriPiArchDescriptor *tripi_registry_find_by_name(const char *name);
size_t                     tripi_registry_count(void);
const TriPiArchDescriptor *tripi_registry_get(size_t index);
bool                       tripi_registry_is_builtin(const TriPiArchDescriptor *desc);
const char                *tripi_registry_supported_archs_summary(void);

/* Dynamic registration for custom / synthetic backends (returns 0 on success, <0 on error). */
int tripi_registry_register(const TriPiArchDescriptor *desc);
int tripi_registry_unregister(const char *name);

/* W6a KV policy helpers */
int32_t tripi_registry_resolve_kv_type(const TriPiArchDescriptor *desc, const TriPiArchProbe *probe);
bool    tripi_registry_kv_supported(const TriPiArchDescriptor *desc, int32_t kv_type);
bool    tripi_registry_can_batch(const TriPiArchDescriptor *desc, const TriPiArchProbe *probe);

/* Coarse operations facade wrappers (validate args & return TRIPI_OPS_ERR_UNSUPPORTED if NULL) */
void tripi_ops_destroy(const TriPiBackendOps *ops, void *ctx);
void tripi_ops_reset(const TriPiBackendOps *ops, void *ctx);
int  tripi_ops_prefill(const TriPiBackendOps *ops, void *ctx,
                       const int32_t *ids, const float *embeds_opt,
                       int n, int pos0, bool do_head, float *out_h, int32_t *out_tok);
int  tripi_ops_prefill_all_h(const TriPiBackendOps *ops, void *ctx,
                             const int32_t *ids, int n, int pos0, float *out_all_h);
int  tripi_ops_step(const TriPiBackendOps *ops, void *ctx,
                    int32_t tok, int pos, float *out_h, int32_t *out_tok);
int  tripi_ops_body_step(const TriPiBackendOps *ops, void *ctx,
                         int32_t tok, int pos, float *out_h);
int  tripi_ops_logits(const TriPiBackendOps *ops, void *ctx,
                      const float *h, float *out_logits);
int  tripi_ops_batch_forward(const TriPiBackendOps *ops, void *ctx,
                             int B, const int *slot_ids, const int *pos0s,
                             const int *lens, const int32_t *flat_ids, int is_verify,
                             int32_t *out_argmax_opt, float *out_h_final_opt);
int  tripi_ops_head_batch_argmax(const TriPiBackendOps *ops, void *ctx,
                                 const float *h_rows, int M_tok, int32_t *out_ids);
int  tripi_ops_batch_mtp_draft(const TriPiBackendOps *ops, void *ctx,
                               int B, const int *slot_ids, const float *last_h,
                               const int32_t *last_toks, int k,
                               int32_t *out_drafts, int *out_n_drafts);
int  tripi_ops_save_live_slot(const TriPiBackendOps *ops, void *ctx, int slot_id, int n_pos);
int  tripi_ops_verify_batch(const TriPiBackendOps *ops, void *ctx,
                            const int32_t *toks, int m_ver, int pos,
                            int32_t *out_ids, float *out_h_all);
int  tripi_ops_checkpoint_save(const TriPiBackendOps *ops, void *ctx,
                               int slot_id, void *buf, size_t cap, size_t *out_len);
int  tripi_ops_checkpoint_load(const TriPiBackendOps *ops, void *ctx,
                               int slot_id, const void *buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_REGISTRY_H */
