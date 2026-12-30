/*
 * tripi_backend_bind.h - Centralized, compile-time-checked typed internal
 *                        binding for optional in-tree hardware/service DSOs (R4b)
 *                        and hardened TLS-bound context management (S2).
 *
 * Replaces scattered ad-hoc dlsym() calls across tripi_gemma4.c, tripi_drafter.c,
 * tripi_engine_backend.c, tripi_anima_dit.c, tripi_mm.c, and tripi_recall_plan.c
 * with one header-checked ops table per DSO. Preserves clean runtime absence
 * handling when optional hardware stacks (Vulkan/Mali/VPU/Recall) are unavailable.
 */
#ifndef TRIPI_BACKEND_BIND_H
#define TRIPI_BACKEND_BIND_H

#include "tripi_cix.h"
#include "tripi_vision.h"
#include "tripi_vpu.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Recall DSO prototypes (matching csrc/tripi_recall.c) */
typedef struct {
    int64_t  chunk_id;
    int64_t  pos_start;
    int64_t  pos_end;
    double   score;
    uint32_t text_len;
    uint32_t tok_len;
    const char     *text;
    const uint32_t *tokens;
} TriPiRecallRawHit;

typedef struct {
    size_t count;
    TriPiRecallRawHit *hits;
    double elapsed_ms;
    uint64_t candidates_scored;
    int32_t  status;
} TriPiRecallRawResult;

/* Matches tripi_term_result_t in csrc/tripi_recall.h */
typedef struct {
    size_t    count;
    uint64_t  total_terms;
    uint64_t  distinct_terms;
    char     *text_buf;
    uint64_t *text_offs;
    uint64_t *text_lens;
    uint64_t *freqs;
} TriPiRecallTermResult;

#define TRIPI_BACKEND_BIND_ABI_VERSION 0x00010000u

/* Optional cross-DSO fault notification callback signature (tripi_cix / tripi_vision -> device lease). */
typedef void (*TriPiDsoFaultCallback)(uint32_t dom_mask, int reason, const char *detail);

/* Typed ops table for optional libtripi_cix.so (compile-time checked against tripi_cix.h) */
typedef struct {
    void     *dl;
    uint32_t  abi_version;
    __typeof__(tripi_init_pool)                 *init_pool;
    __typeof__(tripi_shutdown)                  *shutdown;
    __typeof__(tripi_clean)                     *clean;
    __typeof__(tripi_inval)                     *inval;
    __typeof__(tripi_stage_q8_rows)             *stage_q8_rows;
    __typeof__(tripi_gather_aux_f32)            *gather_aux_f32;
    __typeof__(tripi_kv_rebase_rope_f16)        *kv_rebase_rope_f16;
    __typeof__(tripi_pack_i8mm4)                *pack_i8mm4;
    __typeof__(tripi_pack_q4_g128_gsq_from_q8)  *pack_q4_g128_gsq_from_q8;
    __typeof__(tripi_head_init)                 *head_init;
    __typeof__(tripi_head_init_fmt)             *head_init_fmt;
    __typeof__(tripi_head_init_q4_g32)          *head_init_q4_g32;
    __typeof__(tripi_head_init_q4_g128_3way)    *head_init_q4_g128_3way;
    __typeof__(tripi_head_init_prepacked)       *head_init_prepacked;
    __typeof__(tripi_head_launch)               *head_launch;
    __typeof__(tripi_head_wait)                 *head_wait;
    __typeof__(tripi_gpu_chain_init)            *gpu_chain_init;
    __typeof__(tripi_gpu_chain_add_slot)        *gpu_chain_add_slot;
    __typeof__(tripi_chain_arm)                 *chain_arm;
    __typeof__(tripi_chain_cancel)              *chain_cancel;
    __typeof__(tripi_chain_wait)                *chain_wait;
    __typeof__(tripi_dflash2_init_ex)           *dflash2_init_ex;
    __typeof__(tripi_dspark_init)               *dspark_init;
    __typeof__(tripi_dflash2_reset)             *dflash2_reset;
    __typeof__(tripi_dflash2_set_ctx_len)       *dflash2_set_ctx_len;
    __typeof__(tripi_dflash2_get_ctx_len)       *dflash2_get_ctx_len;
    __typeof__(tripi_dflash2_set_tier2)         *dflash2_set_tier2;
    __typeof__(tripi_dflash2_step)              *dflash2_step;
    __typeof__(tripi_dflash2_max_block_size)    *dflash2_max_block_size;
    __typeof__(tripi_zaya_draft_init)           *zaya_draft_init;
    __typeof__(tripi_zaya_draft_step)           *zaya_draft_step;
    __typeof__(tripi_zaya_draft_free)           *zaya_draft_free;
    __typeof__(tripi_cix_dflash2_ctx_create)    *dflash2_ctx_create;
    __typeof__(tripi_cix_dflash2_ctx_bind)      *dflash2_ctx_bind;
    __typeof__(tripi_cix_dflash2_ctx_destroy)   *dflash2_ctx_destroy;
    __typeof__(tripi_cix_zaya_ctx_create)       *zaya_ctx_create;
    __typeof__(tripi_cix_zaya_ctx_bind)         *zaya_ctx_bind;
    __typeof__(tripi_cix_zaya_ctx_destroy)      *zaya_ctx_destroy;
    __typeof__(tripi_q8_0_fp32_logits)          *q8_0_fp32_logits;
    __typeof__(tripi_q8_0_fp32_topk)            *q8_0_fp32_topk;
    __typeof__(tripi_q4_k_fp32_logits)          *q4_k_fp32_logits;
    __typeof__(tripi_q4_k_fp32_topk)            *q4_k_fp32_topk;
    __typeof__(tripi_q6_k_fp32_logits)          *q6_k_fp32_logits;
    __typeof__(tripi_q6_k_fp32_topk)            *q6_k_fp32_topk;
    __typeof__(tripi_gpu_anima_attn_init)       *gpu_anima_attn_init;
    __typeof__(tripi_gpu_anima_attn_run)        *gpu_anima_attn_run;
    __typeof__(tripi_gpu_anima_attn_submit)     *gpu_anima_attn_submit;
    __typeof__(tripi_gpu_anima_attn_wait)       *gpu_anima_attn_wait;
    __typeof__(tripi_gpu_anima_attn_free)       *gpu_anima_attn_free;
    /* S2: Typed shared-expert GPU bank & quarantine fault bridge */
    __typeof__(tripi_gpu_shared_bank_init)           *gpu_shared_bank_init;
    __typeof__(tripi_gpu_shared_bank_init_owned)     *gpu_shared_bank_init_owned;
    __typeof__(tripi_gpu_shared_bank_set_layer)      *gpu_shared_bank_set_layer;
    __typeof__(tripi_gpu_shared_bank_set_layer_f32s) *gpu_shared_bank_set_layer_f32s;
    __typeof__(tripi_gpu_shared_bank_submit)         *gpu_shared_bank_submit;
    __typeof__(tripi_gpu_shared_bank_wait_add)       *gpu_shared_bank_wait_add;
    __typeof__(tripi_gpu_shared_bank_owner)          *gpu_shared_bank_owner;
    __typeof__(tripi_gpu_shared_bank_claim_owner)    *gpu_shared_bank_claim_owner;
    __typeof__(tripi_gpu_shared_bank_free_owned)     *gpu_shared_bank_free_owned;
    __typeof__(tripi_gpu_shared_bank_free)           *gpu_shared_bank_free;
    void     (*set_fault_callback)(TriPiDsoFaultCallback cb);
    uint32_t (*fault_mask)(void);
} TriPiCixOps;

/* Typed ops table for optional libtripi_vision.so (compile-time checked against tripi_vision.h) */
typedef struct {
    void     *dl;
    uint32_t  abi_version;
    __typeof__(tripi_vision_encode)        *encode;
    __typeof__(tripi_vision_gpu_attach_ex) *gpu_attach_ex;
    __typeof__(tripi_vision_gpu_detach)    *gpu_detach;
    /* S2: Optional quarantine fault bridge */
    void (*set_fault_callback)(TriPiDsoFaultCallback cb);
    int  (*gpu_is_faulted)(const TriPiVisSpec *spec);
} TriPiVisionOps;

/* Typed ops table for optional libtripi_vpu.so (compile-time checked against tripi_vpu.h) */
typedef struct {
    void     *dl;
    uint32_t  abi_version;
    __typeof__(tripi_vpu_open)              *open;
    __typeof__(tripi_vpu_close)             *close;
    __typeof__(tripi_vpu_decode_ex)         *decode_ex;
    __typeof__(tripi_vpu_acquire_frame)     *acquire_frame;
    __typeof__(tripi_vpu_release_frame_gen) *release_frame_gen;
    __typeof__(tripi_vpu_frame_to_chw_f32)  *frame_to_chw_f32;
    __typeof__(tripi_rgb8_to_chw_f32)       *rgb8_to_chw_f32;
} TriPiVpuOps;

/* Typed ops table for optional libtripi_recall.so */
typedef struct {
    void     *dl;
    uint32_t  abi_version;
    void    *(*init)(const char *mongrel_lib_path);
    void     (*free_idx)(void *ctx);
    int32_t  (*bulk_load_flat)(
        void *, void *, int64_t, size_t,
        const int64_t *, const int64_t *,
        const uint8_t *, size_t, const uint64_t *, const uint64_t *,
        const uint32_t *, size_t, const uint64_t *, const uint64_t *,
        const float *, size_t, size_t, int);
    void    *(*query_flat_ex)(
        void *, void *, int, int,
        const uint8_t *, size_t, const uint8_t *, size_t,
        const float *, size_t, size_t, int64_t,
        double, double, uint32_t, int, int);
    void     (*result_free)(void *res);
    size_t   (*export_df)(void *ctx, uint64_t *out_docs, uint32_t *out_keys, uint32_t *out_vals, size_t cap);
    int32_t  (*import_df)(void *ctx, uint64_t docs, const uint32_t *keys, const uint32_t *vals, size_t count);
    /* Optional corpus lexical term-frequency counter ops (tripi_stats_* in libtripi_recall.so). */
    void    *(*stats_create)(void);
    void    *(*stats_create_scoped)(const char *scope_key);
    void     (*stats_reset)(void *st);
    void     (*stats_free)(void *st);
    int32_t  (*stats_ingest_utf8)(void *st, const uint8_t *text, size_t len, int end_of_doc);
    int32_t  (*stats_import_counts)(void *st, const uint8_t *text_buf, size_t text_buf_len,
                                    const uint64_t *offs, const uint64_t *lens,
                                    const uint64_t *freqs, size_t count);
    uint64_t (*stats_term_count)(const void *st, const uint8_t *term, size_t len);
    void     (*stats_summary)(const void *st, uint64_t *out_total, uint64_t *out_distinct);
    void     (*stats_result_free)(TriPiRecallTermResult *res);
    TriPiRecallTermResult *(*stats_top_terms)(const void *st, size_t k, int include_numeric,
                                              int exclude_stopwords, size_t min_len);
    /* Optional MongrelDB 0.71.0+ opt-in in-engine BM25 ops (MDB_INDEX_BM25 + search_v2). */
    int32_t  (*ctx_has_bm25)(const void *ctx);
    int32_t  (*bulk_load_flat_v2)(
        void *, void *, int64_t, size_t,
        const int64_t *, const int64_t *,
        const uint8_t *, size_t, const uint64_t *, const uint64_t *,
        const uint32_t *, size_t, const uint64_t *, const uint64_t *,
        const float *, size_t, size_t, int, int);
    void    *(*query_flat_v2)(
        void *, void *, int, int,
        const uint8_t *, size_t, const uint8_t *, size_t,
        const float *, size_t, size_t, int64_t,
        double, double, double, uint32_t, int, int);
} TriPiRecallOps;

/* Centralized bind helpers (return 0 on success, <0 if DSO absent, ABI mismatch, or required symbols missing). */
uint32_t tripi_backend_bind_abi_version(void);
int tripi_bind_cix_ops(const char *lib_dir_opt, TriPiCixOps *out, char *err, size_t err_cap);
int tripi_bind_vision_ops(const char *lib_dir_opt, TriPiVisionOps *out, char *err, size_t err_cap);
int tripi_bind_vpu_ops(const char *lib_dir_opt, TriPiVpuOps *out, char *err, size_t err_cap);
int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap);

/* ============================================================================
 * S2: Hardened TLS-Bound Context Management & Ownership Checks
 *
 * Tracks per-instance backend context handles (v2 dense/moe/q4/gptoss and
 * CIX dflash2/zaya) with monotonic IDs, liveness gating, thread-ownership
 * verification on scoped unbind, and UAF-safe restoration when another thread
 * destroys a previously bound context.
 * ============================================================================ */
typedef enum {
    TRIPI_CTX_V2_DENSE    = 0,
    TRIPI_CTX_V2_MOE      = 1,
    TRIPI_CTX_V2_QWEN4    = 2,
    TRIPI_CTX_V2_GPTOSS   = 3,
    TRIPI_CTX_CIX_DFLASH2 = 4,
    TRIPI_CTX_CIX_ZAYA    = 5,
    TRIPI_CTX_KIND_COUNT  = 6,
} TriPiCtxKind;

typedef enum {
    TRIPI_CTX_STATE_UNINIT     = 0,
    TRIPI_CTX_STATE_ALIVE      = 1,
    TRIPI_CTX_STATE_DESTROYING = 2,
    TRIPI_CTX_STATE_DESTROYED  = 3,
} TriPiCtxState;

typedef void *(*TriPiRawCtxBindFn)(void *raw_ctx);

typedef struct {
    TriPiCtxKind       kind;
    void              *raw_ctx;
    TriPiRawCtxBindFn  raw_bind;
    uint64_t           ctx_id;
    _Atomic int        state;        /* TriPiCtxState */
    _Atomic int        active_binds; /* live scoped binds via tripi_ctx_bind_enter */
} TriPiBoundCtx;

typedef struct {
    TriPiBoundCtx     *target;
    uint64_t           target_id;
    TriPiCtxKind       kind;
    uint64_t           prev_id;
    void              *prev_raw;
    pthread_t          owner_thread;
    bool               active;
} TriPiCtxBindGuard;

/* Weak linkage for new S2 tripi_ctx_* helpers when consumed by partial-linkage
 * host test harnesses that omit tripi_backend_bind.c. */
#if defined(__GNUC__) && !defined(TRIPI_BACKEND_BIND_IMPL)
#define TRIPI_CTX_BIND_DECL __attribute__((weak))
#else
#define TRIPI_CTX_BIND_DECL
#endif

int  tripi_ctx_handle_init(TriPiBoundCtx *h, TriPiCtxKind kind, void *raw_ctx,
                           TriPiRawCtxBindFn raw_bind) TRIPI_CTX_BIND_DECL;
int  tripi_ctx_handle_mark_destroying(TriPiBoundCtx *h) TRIPI_CTX_BIND_DECL;
int  tripi_ctx_handle_destroy(TriPiBoundCtx *h) TRIPI_CTX_BIND_DECL;

int  tripi_ctx_bind_enter(TriPiBoundCtx *h, TriPiCtxBindGuard *guard) TRIPI_CTX_BIND_DECL;
int  tripi_ctx_bind_leave(TriPiCtxBindGuard *guard) TRIPI_CTX_BIND_DECL;

int  tripi_ctx_bind_persistent(TriPiBoundCtx *h) TRIPI_CTX_BIND_DECL;
int  tripi_ctx_unbind_persistent(TriPiBoundCtx *h) TRIPI_CTX_BIND_DECL;

bool tripi_ctx_is_bound_on_current_thread(const TriPiBoundCtx *h) TRIPI_CTX_BIND_DECL;
bool tripi_ctx_is_alive(const TriPiBoundCtx *h) TRIPI_CTX_BIND_DECL;
int  tripi_ctx_active_binds(const TriPiBoundCtx *h) TRIPI_CTX_BIND_DECL;
TriPiBoundCtx *tripi_ctx_current(TriPiCtxKind kind) TRIPI_CTX_BIND_DECL;

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_BACKEND_BIND_H */
