#ifndef TRIPI_QWEN4_MHSP_H
#define TRIPI_QWEN4_MHSP_H

/*
 * tripi_qwen4_mhsp.h - Qwen4 `MHSP` v1 self-describing hybrid-state page codec.
 *
 * Pure C11, zero architecture-specific dependencies (no NEON, no intrinsics), so the
 * same translation unit builds on the host sanitizer targets and on the target board.
 *
 * The page is self-describing and is NOT the internal Qwen4 slot blob. Layout
 * (all integers little-endian, all reserved fields and bits zero):
 *
 *   [0..152)    common envelope (see tripi_hybrid_cache.h)
 *   [152..228)  76-byte family header: 18 x u32 geometry, then
 *               kv_type u8, has_mtp u8, enable_thinking u8 (must be 0), reserved u8 (must be 0)
 *   payload:
 *     1. (n_layers + has_mtp) x 16-byte per-layer rows
 *     2. per row with KV presence:        K bytes then V bytes
 *     3. per row with indexer presence:   64-entry raw ring, then n_pool pooled keys
 *     4. per row with conv / GDN presence: conv state, then GDN state
 *     5. PLE conv state
 *     6. tok_hist as n_pos LE i32 token ids
 *     7. last_h_nextn (always present, regardless of has_mtp)
 *
 * Every invariant is validated before any destination state is mutated.
 */

#include <stddef.h>
#include <stdint.h>

#include "tripi_hybrid_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_Q4_MHSP_FIXED_HEADER_BYTES    76u
#define TRIPI_Q4_MHSP_HEADER_BYTES          (TRIPI_HYBRID_ENVELOPE_BYTES + TRIPI_Q4_MHSP_FIXED_HEADER_BYTES) /* 228 */
#define TRIPI_Q4_MHSP_MM_EXT_BYTES          TRIPI_HYBRID_MHSP_MM_EXT_BYTES /* 44 */
#define TRIPI_Q4_MHSP_HEADER_BYTES_V3       (TRIPI_Q4_MHSP_HEADER_BYTES + TRIPI_Q4_MHSP_MM_EXT_BYTES) /* 272 */
#define TRIPI_Q4_MHSP_LAYER_ROW_BYTES       16u
#define TRIPI_Q4_MHSP_INDEXER_RING_ENTRIES  64u

#define TRIPI_Q4_MHSP_KV_TYPE_F16           0u
#define TRIPI_Q4_MHSP_KV_TYPE_Q8_0          1u

#define TRIPI_Q4_MHSP_PRESENCE_KV           0x01u
#define TRIPI_Q4_MHSP_PRESENCE_INDEXER      0x02u
#define TRIPI_Q4_MHSP_PRESENCE_GDN          0x04u
#define TRIPI_Q4_MHSP_PRESENCE_CONV         0x08u
#define TRIPI_Q4_MHSP_PRESENCE_ALL          0x0Fu

#define TRIPI_Q4_MHSP_LAYER_TYPE_GDN        1u
#define TRIPI_Q4_MHSP_LAYER_TYPE_QSA        2u
#define TRIPI_Q4_MHSP_LAYER_TYPE_MTP        3u

/* 18 x u32 geometry plus kv_type / has_mtp. */
typedef struct TriPiQ4MhspGeometry {
    uint32_t hidden;
    uint32_t n_layers;
    uint32_t n_qsa;
    uint32_t n_gdn;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t idx_hd;
    uint32_t idx_kpool;
    uint32_t ple_index;
    uint32_t hc;
    uint32_t gdn_nk;
    uint32_t gdn_nv;
    uint32_t gdn_dk;
    uint32_t gdn_dv;
    uint32_t gdn_dconv;
    uint32_t ple_conv_k;
    uint32_t ple_ngram;
    uint32_t vocab;
    uint8_t  kv_type;
    uint8_t  has_mtp;
} TriPiQ4MhspGeometry;

/* One slot layer as seen by the codec. Pointers are required exactly when the
 * matching presence bit is set; absent buffers are ignored on serialize and
 * zeroed on restore. */
typedef struct TriPiQ4MhspLayer {
    uint16_t  layer_id;
    uint8_t   layer_type;
    uint8_t   presence;
    uint32_t  pool_stride;
    uint8_t  *k_bytes;    /* n_pos * n_kv_heads * head_bytes */
    uint8_t  *v_bytes;    /* n_pos * n_kv_heads * head_bytes */
    float    *idx_ring;   /* 64 * idx_hd */
    float    *idx_pooled; /* n_pool * idx_hd */
    float    *conv_state; /* (gdn_dconv - 1) * gdn_c */
    float    *gdn_state;  /* gdn_nv * gdn_dk * gdn_dv */
} TriPiQ4MhspLayer;

/* A live-slot view: source for capture, destination for restore. */
typedef struct TriPiQ4MhspView {
    TriPiQ4MhspGeometry geom;
    uint32_t            n_pos;
    uint32_t            tmax;
    uint32_t            mtp_pos;
    uint32_t            kv_cap;   /* positions available in tok_hist / KV buffers */
    uint8_t             model_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t             tokenizer_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t             adapter_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t             prefix_token_sha256[TRIPI_SHA256_BYTES];
    uint32_t            n_rows;   /* must equal n_layers + has_mtp */
    TriPiQ4MhspLayer   *layers;
    float              *ple_conv;      /* (ple_conv_k - 1) * ple_ngram * hc * hidden */
    int32_t            *tok_hist;      /* kv_cap entries */
    float              *last_h_nextn;  /* hc * hidden */
    /* Additive MHSP v3 multimodal extension (zero-init => frozen v1/v2 228B). */
    TriPiHybridMmMeta   mm_ext;
} TriPiQ4MhspView;

/* Served-model expectations enforced on restore (fail closed on any mismatch). */
typedef struct TriPiQ4MhspExpect {
    TriPiQ4MhspGeometry geom;
    uint32_t            tmax;
    uint8_t             model_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t             tokenizer_fingerprint[TRIPI_SHA256_BYTES];
    uint8_t             adapter_fingerprint[TRIPI_SHA256_BYTES];
    int                 check_adapter;   /* non-zero: adapter fingerprint must match too */
    const uint8_t      *layer_types;     /* optional n_rows array of expected layer types */
    /* Additive expectations (zero-init safe): */
    const uint8_t      *expected_presence;   /* optional n_rows array of exact required presence masks */
    int                 check_mrope_sec;     /* non-zero: enforce mrope_sec when HAS_CANVAS_MROPE set */
    uint16_t            expected_mrope_sec[3];
} TriPiQ4MhspExpect;

/* Derived element / byte counts. Any field may be zero when the geometry has no
 * such component. */
typedef struct TriPiQ4MhspSizes {
    uint64_t head_bytes;    /* bytes per KV head row */
    uint64_t kv_bytes;      /* bytes of one K (or V) tensor */
    uint64_t ring_elems;    /* FP32 count of one indexer raw ring */
    uint64_t conv_elems;    /* FP32 count of one GDN conv state */
    uint64_t gdn_elems;     /* FP32 count of one GDN recurrent state */
    uint64_t ple_elems;     /* FP32 count of the PLE conv state */
    uint64_t nextn_elems;   /* FP32 count of last_h_nextn */
} TriPiQ4MhspSizes;

/* All entry points return 0 on success and a negative value on failure, and write a
 * short reason into err when err is non-NULL. */

/* Derive sizes with overflow-safe math; fails closed on an invalid geometry. */
int tripi_q4_mhsp_derive(const TriPiQ4MhspGeometry *geom,
                         uint32_t n_pos,
                         TriPiQ4MhspSizes *out,
                         char *err,
                         size_t err_cap);

#if defined(__GNUC__) || defined(__clang__)
#define TRIPI_Q4_MHSP_EXPORT __attribute__((visibility("default")))
#else
#define TRIPI_Q4_MHSP_EXPORT
#endif

/* Total page bytes for src (v1 FP32), or 0 when src violates an invariant.
 * Capacity query only: validates geometry, bounds, and finiteness, but does not
 * quantize recurrent values (see tripi_q4_mhsp_size_ex). */
size_t tripi_q4_mhsp_size(const TriPiQ4MhspView *src, char *err, size_t err_cap);

/* Capacity-only page byte count for src with explicit recurrent quantization
 * (v1 FP32, or v2 Int8Group32/Bf16). Computes exact output buffer capacity and
 * validates geometry/finiteness without running recurrent quantization; finite
 * FP32 states that exceed the v2 codec range (Int8Group32 scale overflow or
 * BF16 overflow) still return a non-zero capacity here and fail closed during
 * tripi_q4_mhsp_serialize_ex(). */
TRIPI_Q4_MHSP_EXPORT
size_t tripi_q4_mhsp_size_ex(const TriPiQ4MhspView *src,
                             TriPiHybridRecurrentQuant rq,
                             char *err,
                             size_t err_cap);

/* Capture (v1 FP32). Fails closed unless mtp_pos == n_pos and every invariant holds.
 * On failure, sets *out_bytes = 0 (when non-NULL), leaves src untouched, and
 * leaves buf contents unspecified (caller must not consume buf on error). */
int tripi_q4_mhsp_serialize(const TriPiQ4MhspView *src,
                            uint8_t *buf,
                            size_t buf_cap,
                            size_t *out_bytes,
                            char *err,
                            size_t err_cap);

/* Capture with explicit recurrent quantization (v1 FP32, or v2 Int8Group32/Bf16).
 * Fails closed on any invariant violation or v2 codec overflow (Int8Group32 scale
 * overflow for |x| >= 8,321,040.0f; BF16 overflow for |x| >= 3.3961775e38f).
 * On failure, sets *out_bytes = 0 (when non-NULL), populates err (when non-NULL),
 * leaves src untouched, and leaves buf contents unspecified. */
TRIPI_Q4_MHSP_EXPORT
int tripi_q4_mhsp_serialize_ex(const TriPiQ4MhspView *src,
                               TriPiHybridRecurrentQuant rq,
                               uint8_t *buf,
                               size_t buf_cap,
                               size_t *out_bytes,
                               char *err,
                               size_t err_cap);

/* Full page validation against the served-model expectations. Mutates nothing. */
int tripi_q4_mhsp_validate(const uint8_t *page,
                           size_t len,
                           const TriPiQ4MhspExpect *expect,
                           char *err,
                           size_t err_cap);

/* Full restore: validates the whole page, then copies into dst. dst is only
 * mutated after every invariant has passed. Sets dst->n_pos and dst->mtp_pos to the
 * page n_pos and fills tok_hist[n_pos..kv_cap) with -1. */
int tripi_q4_mhsp_restore(const uint8_t *page,
                          size_t len,
                          const TriPiQ4MhspExpect *expect,
                          TriPiQ4MhspView *dst,
                          char *err,
                          size_t err_cap);

/* Attention-only restore: validates the whole page, then restores QSA KV plus the
 * exact indexer raw ring and pooled keys. GDN state and conv state, PLE conv state
 * and last_h_nextn are zeroed, and every tok_hist entry (including unused ones) is
 * set to -1, because no trunk recurrent state is restored. */
int tripi_q4_mhsp_restore_qsa_only(const uint8_t *page,
                                   size_t len,
                                   const TriPiQ4MhspExpect *expect,
                                   TriPiQ4MhspView *dst,
                                   char *err,
                                   size_t err_cap);

/* Extract and cryptographically verify tok_hist[0..n_pos) from an MHSP v1/v2/v3 page
 * in O(n_pos) time without scanning KV/GDN payload bytes. Verifies every token is in
 * [0, vocab) and SHA256(le32(tok_hist)) == env.prefix_token_sha256. */
TRIPI_Q4_MHSP_EXPORT
int tripi_q4_mhsp_read_tok_hist(const uint8_t *page,
                                size_t len,
                                int32_t *out_ids,
                                uint32_t cap,
                                uint32_t *out_n_pos,
                                char *err,
                                size_t err_cap);

/* Opt-in v2/v3 recurrent quantization & multimodal capture helpers for Qwen4 v4 slots,
 * eligible TriPiV4Moe linear GDN+Full-Attn hybrids (e.g. qwen35 / MiniCPM-V-4.7-1B), and
 * engine handles (preserving all v1 non-_ex signatures and FP32 defaults unchanged). */
struct TriPiV4Q4;
struct TriPiV4Moe;
struct TriPiEngine;

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_supports_mhsp(const struct TriPiV4Moe *m);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_set_default_mrope_sec(struct TriPiV4Moe *m, const int32_t sec[3]);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_slot_load(struct TriPiV4Moe *m, int slot_id, int *out_n_pos);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_mhsp_record_tokens(struct TriPiV4Moe *m,
                                    const int32_t *ids,
                                    int n,
                                    int pos0);

TRIPI_Q4_MHSP_EXPORT
size_t tripi_v4_moe_mhsp_size_ex(const struct TriPiV4Moe *m,
                                 int n_pos,
                                 TriPiHybridRecurrentQuant rq);

TRIPI_Q4_MHSP_EXPORT
size_t tripi_v4_moe_mhsp_size_v3(const struct TriPiV4Moe *m,
                                 int n_pos,
                                 TriPiHybridRecurrentQuant rq,
                                 const TriPiHybridMmMeta *mm_ext);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_mhsp_serialize_ex(const struct TriPiV4Moe *m,
                                   int n_pos,
                                   TriPiHybridRecurrentQuant rq,
                                   const uint8_t *model_fp,
                                   const uint8_t *tokenizer_fp,
                                   const uint8_t *adapter_fp_opt,
                                   const uint8_t *prefix_sha_opt,
                                   void *buf,
                                   size_t buf_cap,
                                   size_t *out_bytes,
                                   char *err,
                                   size_t err_cap);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_mhsp_serialize_v3(const struct TriPiV4Moe *m,
                                   int n_pos,
                                   TriPiHybridRecurrentQuant rq,
                                   const TriPiHybridMmMeta *mm_ext,
                                   const uint8_t *model_fp,
                                   const uint8_t *tokenizer_fp,
                                   const uint8_t *adapter_fp_opt,
                                   const uint8_t *prefix_sha_opt,
                                   void *buf,
                                   size_t buf_cap,
                                   size_t *out_bytes,
                                   char *err,
                                   size_t err_cap);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_mhsp_validate(const struct TriPiV4Moe *m,
                               const void *page,
                               size_t len,
                               const uint8_t *model_fp,
                               const uint8_t *tokenizer_fp,
                               const uint8_t *adapter_fp_opt,
                               char *err,
                               size_t err_cap);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_mhsp_restore(struct TriPiV4Moe *m,
                              const void *page,
                              size_t len,
                              const uint8_t *model_fp,
                              const uint8_t *tokenizer_fp,
                              const uint8_t *adapter_fp_opt,
                              uint8_t *out_prefix_sha_opt,
                              int *out_n_pos,
                              char *err,
                              size_t err_cap);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_moe_mhsp_restore_qsa_only(struct TriPiV4Moe *m,
                                       const void *page,
                                       size_t len,
                                       const uint8_t *model_fp,
                                       const uint8_t *tokenizer_fp,
                                       const uint8_t *adapter_fp_opt,
                                       uint8_t *out_prefix_sha_opt,
                                       int *out_n_pos,
                                       char *err,
                                       size_t err_cap);

TRIPI_Q4_MHSP_EXPORT
size_t tripi_v4_q4_slot_mhsp_size_ex(const struct TriPiV4Q4 *q4,
                                     int slot_id,
                                     TriPiHybridRecurrentQuant rq);

TRIPI_Q4_MHSP_EXPORT
int tripi_v4_q4_slot_mhsp_serialize_ex(const struct TriPiV4Q4 *q4,
                                       int slot_id,
                                       TriPiHybridRecurrentQuant rq,
                                       const uint8_t *model_fp,
                                       const uint8_t *tokenizer_fp,
                                       const uint8_t *adapter_fp_opt,
                                       const uint8_t *prefix_sha_opt,
                                       void *buf,
                                       size_t buf_cap,
                                       size_t *out_bytes,
                                       char *err,
                                       size_t err_cap);

TRIPI_Q4_MHSP_EXPORT
size_t tripi_engine_q4_mhsp_size_ex(struct TriPiEngine *eng,
                                    int n_pos,
                                    TriPiHybridRecurrentQuant rq);

TRIPI_Q4_MHSP_EXPORT
int tripi_engine_q4_mhsp_serialize_ex(struct TriPiEngine *eng,
                                      int n_pos,
                                      TriPiHybridRecurrentQuant rq,
                                      const uint8_t model_fp[32],
                                      const uint8_t tok_fp[32],
                                      const uint8_t adapter_fp_opt[32],
                                      const uint8_t prefix_sha_opt[32],
                                      uint8_t *out_buf,
                                      size_t out_cap,
                                      size_t *out_len,
                                      char *err,
                                      size_t err_cap);

TRIPI_Q4_MHSP_EXPORT
size_t tripi_engine_q4_mhsp_size_v3(struct TriPiEngine *eng,
                                    int n_pos,
                                    TriPiHybridRecurrentQuant rq,
                                    const TriPiHybridMmMeta *mm_ext);

TRIPI_Q4_MHSP_EXPORT
int tripi_engine_q4_mhsp_serialize_v3(struct TriPiEngine *eng,
                                      int n_pos,
                                      TriPiHybridRecurrentQuant rq,
                                      const TriPiHybridMmMeta *mm_ext,
                                      const uint8_t model_fp[32],
                                      const uint8_t tok_fp[32],
                                      const uint8_t adapter_fp_opt[32],
                                      const uint8_t prefix_sha_opt[32],
                                      uint8_t *out_buf,
                                      size_t out_cap,
                                      size_t *out_len,
                                      char *err,
                                      size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_QWEN4_MHSP_H */