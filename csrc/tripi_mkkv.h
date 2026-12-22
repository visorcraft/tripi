/*
 * tripi_mkkv.h - Canonical MKKV v1/v2 Wire Codec, Strict Validator, Dequantizer,
 *                and Gemma4 Proportional RoPE Rebaser for MongrelKV Pages.
 *
 * Matches mindfall/src/memory_page.rs and mindfall/src/kv_economics.rs bit-for-bit.
 */
#ifndef TRIPI_MKKV_H
#define TRIPI_MKKV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_MKKV_MAGIC            "MKKV"
#define TRIPI_MKKV_VERSION_V1       1u
#define TRIPI_MKKV_VERSION_V2       2u
#define TRIPI_MKKV_QUANT_MIXED_V2   0xFFu
#define TRIPI_MKKV_HEADER_BYTES     20u
#define TRIPI_MKKV_V1_DESC_BYTES    22u
#define TRIPI_MKKV_V2_DESC_BYTES    24u
#define TRIPI_MKKV_MAX_BLOB_BYTES   (256u * 1024u * 1024u)
#define TRIPI_MKKV_MAX_LAYERS       24u
#define TRIPI_MKKV_MAX_HEAD_DIM     512u

/* Canonical normalized quant kinds matching mindfall::memory_page::KvQuantKind. */
typedef enum {
    TRIPI_MKKV_QUANT_BF16     = 0,
    TRIPI_MKKV_QUANT_INT8_G32 = 1,
    TRIPI_MKKV_QUANT_INT4_G32 = 2
} TriPiMkkvQuant;

typedef enum {
    TRIPI_MKKV_SCOPE_FULL_0_23       = 0,
    TRIPI_MKKV_SCOPE_TOP_17_23       = 1,
    TRIPI_MKKV_SCOPE_DONOR_22_23     = 2,
    TRIPI_MKKV_SCOPE_DONOR_23_ONLY   = 3,
    TRIPI_MKKV_SCOPE_FA_5_11_17_23   = 4,
    TRIPI_MKKV_SCOPE_FA_PLUS_22      = 5,
    TRIPI_MKKV_SCOPE_FA_PLUS_TOP17   = 6,
    TRIPI_MKKV_SCOPE_TOP_11_23       = 7
} TriPiMkkvScope;

/* Zero-copy view into one validated layer inside an MKKV v1 or v2 blob. */
typedef struct {
    uint16_t       layer_id;
    uint16_t       head_dim;
    bool           is_global;
    TriPiMkkvQuant quant;
    uint8_t        group_size;
    const uint8_t *k_data;
    size_t         k_len;
    const uint8_t *v_data;
    size_t         v_len;
    const uint8_t *k_scales_f16;
    size_t         k_scales_len;
    const uint8_t *v_scales_f16;
    size_t         v_scales_len;
} TriPiMkkvLayerView;

typedef struct {
    uint16_t           version;
    bool               is_mixed_v2;
    uint8_t            scope_id;
    TriPiMkkvQuant     page_quant;
    uint16_t           group_size;
    uint16_t           n_kv_heads;
    uint32_t           n_tokens;
    uint16_t           n_layers;
    TriPiMkkvLayerView layers[TRIPI_MKKV_MAX_LAYERS];
} TriPiMkkvParsed;

/* Returns true if scope_id contains any local sliding-window layer. */
bool tripi_mkkv_scope_has_local(uint8_t scope_id);

/* Returns true if layer_id is a global full-attention layer on Bolt E4B (42L). */
bool tripi_mkkv_is_global_layer(uint16_t layer_id);

/* Strictly parse and validate an MKKV v1 or v2 blob without heap allocation.
 * Returns 0 on success, -1 on any format/bounds/reserved/length violation. */
int tripi_mkkv_parse(const uint8_t *buf, size_t len, TriPiMkkvParsed *out,
                     char *err, size_t err_cap);

/* Validate all BF16 values / F16 scales for non-finite values and FP16 narrowing overflow
 * before scheduling injection (enables HTTP 400 before streaming begins). */
int tripi_mkkv_validate_numeric(const TriPiMkkvParsed *p, char *err, size_t err_cap);

/* Same as tripi_mkkv_validate_numeric, plus checks global rotary K pairs after applying
 * proportional RoPE rotation at `pos_offset` so position-dependent FP16 overflows fail
 * closed during HTTP preflight. */
int tripi_mkkv_validate_numeric_at_offset(const TriPiMkkvParsed *p, int32_t pos_offset,
                                          int rope_dim, double rope_base,
                                          char *err, size_t err_cap);

/* In-place Gemma4 proportional split-half RoPE rebase on [n_vecs, head_dim] FP32 keys.
 * Pairs (j, j + head_dim/2) for j in 0..(rope_dim/2) with denominator head_dim.
 * Returns 0 on success, -1 on invalid arguments. */
int tripi_mkkv_rebase_proportional_rope_f32(float *keys, size_t n_vecs, int head_dim,
                                            int rope_dim, double rope_base, int64_t delta_pos);

/* Dequantize one validated layer's K and V tensors into caller-owned IEEE-754 FP16
 * ring buffers `[ring_cap, n_kv_heads, head_dim]` at slots `[pos_offset .. pos_offset + n_tokens)`.
 * Rejects non-finite BF16 values / F16 scales / outputs and nonzero delta_pos on local layers.
 * Returns 0 on success, -1 on error. */
int tripi_mkkv_dequant_layer_to_f16(const TriPiMkkvLayerView *layer,
                                    uint32_t n_tokens,
                                    uint16_t n_kv_heads,
                                    uint16_t *dst_k_f16,
                                    uint16_t *dst_v_f16,
                                    int32_t ring_cap,
                                    int32_t pos_offset,
                                    int64_t delta_pos,
                                    int rope_dim,
                                    double rope_base,
                                    char *err,
                                    size_t err_cap);

/* Portable IEEE-754 conversion helpers (exposed for unit tests). */
float    tripi_mkkv_bf16_to_f32(uint16_t bits);
float    tripi_mkkv_f16_to_f32(uint16_t bits);
uint16_t tripi_mkkv_f32_to_f16_bits(float val);

/* Return layer IDs for scope_id (0 on success, -1 on unknown scope_id). */
int tripi_mkkv_scope_layers(uint8_t scope_id, const uint16_t **out_ids, size_t *out_n);

/* Canonical MKKV v2 quantizers from IEEE-754 FP16 source elements (fail closed on non-finite). */
int tripi_mkkv_quantize_f16_to_bf16(const uint16_t *src_f16, size_t n_elems, uint8_t *dst_bf16);
int tripi_mkkv_quantize_f16_to_int8_g32(const uint16_t *src_f16, size_t n_elems,
                                        uint8_t *dst_i8, uint8_t *dst_scales_f16);
int tripi_mkkv_quantize_f16_to_int4_g32(const uint16_t *src_f16, size_t n_elems,
                                        uint8_t *dst_packed, uint8_t *dst_scales_f16);

/* Encode canonical MKKV v2 blob from per-layer IEEE-754 FP16 K/V ring pointers.
 * layer_quants_v2[i] uses MKKV v2 wire quant ids: 1=bf16, 2=int8_g32, 3=int4_g32.
 * Self-validates encoded blob with tripi_mkkv_parse before returning. Caller frees *out_blob. */
int tripi_mkkv_encode_v2_from_f16_layers(uint8_t scope_id,
                                         const uint8_t *layer_quants_v2,
                                         uint16_t n_kv_heads,
                                         uint32_t n_tokens,
                                         const uint16_t *const *src_k_f16,
                                         const uint16_t *const *src_v_f16,
                                         uint8_t **out_blob,
                                         size_t *out_len,
                                         char *err,
                                         size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_MKKV_H */
