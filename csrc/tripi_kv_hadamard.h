// TriPi Hadamard-Rotated Quantized KV Cache (HAD3, HAD4, K8V4_HAD) & Exact BF16 Recent-Token Ring
#ifndef TRIPI_KV_HADAMARD_H
#define TRIPI_KV_HADAMARD_H

#include "tripi_kv.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_KV_HYBRID_DEFAULT_RECENT_CAP 2048u
#define TRIPI_KV_HYBRID_DEFAULT_SINK_CAP   16u

// Normalized orthogonal Fast Walsh-Hadamard Transform (1/sqrt(D) scaling).
// Self-inverse: FWHT(FWHT(x)) == x, inner-product preserving: dot(Hx, Hy) == dot(x, y).
// D must be a power of two >= 1. Returns 0 on success, -1 on invalid arguments.
int tripi_fwht_inplace(float *x, int D);

// Deterministic pseudo-random +/-1 diagonal sign flip (NEON veorq_u32 / portable XOR).
// Self-inverse and orthogonal: S(S(x)) == x, dot(Sx, Sy) == dot(x, y).
// D must be >= 1. Returns 0 on success, -1 on invalid arguments.
int tripi_kv_had_sign_flip_inplace(float *x, int D);

// Randomized Hadamard forward rotation used by HAD3/HAD4: R(x) = FWHT(S * x).
// Breaks Walsh/Hadamard-aligned outliers (e.g. constant vectors) while preserving dot products:
// dot(R(q), R(k)) == dot(q, k). D must be a power of two >= 1.
int tripi_kv_had_rot_fwd(float *x, int D);

// Randomized Hadamard inverse rotation used by HAD3/HAD4: R^{-1}(y) = S * FWHT(y).
// Exact inverse: R^{-1}(R(x)) == x. D must be a power of two >= 1.
int tripi_kv_had_rot_inv(float *x, int D);

// Bytes required to store one head of dimension head_dim in format fmt.
// Returns 0 for unsupported/invalid combinations (e.g. composite TRIPI_KV_K8V4_HAD).
size_t tripi_kv_had_head_bytes(uint32_t head_dim, TriPiKvFormat fmt);

// Resolves a single KV mode into independent (k_fmt, v_fmt).
// TRIPI_KV_K8V4_HAD resolves to (TRIPI_KV_Q8_0, TRIPI_KV_HAD4).
// Returns 0 on success, -1 on invalid arguments.
int tripi_kv_had_resolve_formats(
    TriPiKvFormat mode, TriPiKvFormat *k_fmt_out, TriPiKvFormat *v_fmt_out
);

// Quantize a single FP32 head vector of length D into dst using fmt.
// For HAD3/HAD4, applies FWHT internally without mutating src.
// Returns 0 on success, negative error code on invalid args (-1) or OOM (-2).
int tripi_kv_had_quant_head(const float *src, int D, TriPiKvFormat fmt, void *dst);

// Dequantize a single compressed head vector of length D back to FP32 in original domain.
// For HAD3/HAD4, applies inverse FWHT internally.
// Returns 0 on success, negative error code on invalid args (-1) or OOM (-2).
int tripi_kv_had_dequant_head(const void *src, int D, TriPiKvFormat fmt, float *dst);

// Direct rotated-domain dot product: dot(q_rot, dequant_rotated(k_comp)).
// For HAD3/HAD4, q_rot must already be rotated with tripi_kv_had_rot_fwd().
// For F16/Q8_0/Q4_0, q_rot is the unrotated query vector.
// Returns 0.0f on invalid arguments.
float tripi_kv_had_dot_q_k(
    const float *q_rot, const void *k_comp, int D, TriPiKvFormat fmt
);

// Direct rotated-domain weighted accumulation: o_rot[i] += weight * dequant_rotated(v_comp)[i].
// For HAD3/HAD4, caller inverse-rotates o_rot once with tripi_kv_had_rot_inv()
// after accumulating all cold tokens. No-op on invalid arguments.
void tripi_kv_had_axpy_v(
    float *o_rot, float weight, const void *v_comp, int D, TriPiKvFormat fmt
);

// Hybrid KV Cache: exact BF16 recent-token ring + compressed cold archive.
// Layout is frozen to the TriPi v2.0 ABI (152 bytes on LP64); optional pinned
// attention-sink and lazy anon-mmap metadata are kept in internal side-state
// keyed by the TriPiKvHybridCache* address.
//
// ADDRESS STABILITY CONTRACT: An initialized TriPiKvHybridCache MUST NOT be
// bitwise-moved, copied (memcpy), or reallocated (realloc) while initialized;
// always call tripi_kv_hybrid_free() before relocating or destroying its storage.
typedef struct {
    uint32_t      kv_heads;
    uint32_t      head_dim;
    uint32_t      capacity_tokens;
    uint32_t      recent_cap;
    uint32_t      cold_cap;

    TriPiKvFormat k_cold_fmt;
    TriPiKvFormat v_cold_fmt;

    // Cold compressed archive: logical [sink_cap .. sink_cap + cold_len - 1]
    // stored at cold indices [0 .. cold_len - 1]
    uint8_t      *k_cold_data;
    uint8_t      *v_cold_data;
    size_t        k_cold_head_stride;
    size_t        k_cold_token_stride;
    size_t        k_cold_bytes;
    size_t        v_cold_head_stride;
    size_t        v_cold_token_stride;
    size_t        v_cold_bytes;

    // Hot exact BF16 recent-token ring: logical [sink_cap + cold_len .. len - 1]
    // mapped to slot ((pos - sink_cap) % recent_cap)
    uint16_t     *k_hot_data;
    uint16_t     *v_hot_data;
    size_t        hot_head_stride;   // head_dim (uint16_t elements)
    size_t        hot_token_stride;  // kv_heads * head_dim (uint16_t elements)
    size_t        k_hot_bytes;
    size_t        v_hot_bytes;

    uint32_t      len;
    uint32_t      cold_len;
} TriPiKvHybridCache;

#if defined(__LP64__) || defined(_LP64)
#if defined(__cplusplus)
static_assert(sizeof(TriPiKvHybridCache) == 152u,
              "TriPiKvHybridCache must preserve v2.0 152-byte ABI layout on LP64");
#else
_Static_assert(sizeof(TriPiKvHybridCache) == 152u,
               "TriPiKvHybridCache must preserve v2.0 152-byte ABI layout on LP64");
#endif
#endif

// Initialize hybrid KV cache with explicit pinned BF16 attention-sink capacity sink_cap.
// Logical positions partition as:
//   [0 .. min(len, sink_cap))            -> pinned exact BF16 attention sinks (never quantized)
//   [sink_cap .. sink_cap + cold_len)    -> compressed cold archive
//   [sink_cap + cold_len .. len)         -> exact BF16 recent-token ring
// Passing k_cold_fmt == TRIPI_KV_K8V4_HAD && v_cold_fmt == TRIPI_KV_K8V4_HAD
// automatically selects K=TRIPI_KV_Q8_0, V=TRIPI_KV_HAD4.
// Re-initializing an already-initialized cache at the same address is transactional:
// on any error (-1 invalid args or -2 OOM), the existing *cache and its side-state
// remain intact and untouched; on success, all previous backing mappings are released.
// Returns 0 on success, -1 on invalid args, -2 on OOM.
int tripi_kv_hybrid_init_ex(
    TriPiKvHybridCache *cache,
    uint32_t            kv_heads,
    uint32_t            head_dim,
    uint32_t            capacity_tokens,
    uint32_t            sink_cap,
    uint32_t            recent_cap,
    TriPiKvFormat       k_cold_fmt,
    TriPiKvFormat       v_cold_fmt
);

// Initialize hybrid KV cache preserving v2.0.0 default behavior (sink_cap = 0):
//   - recent_cap == 0 stores all tokens directly in the cold archive
//   - recent_cap > 0 keeps exact BF16 recent_cap ring + (capacity_tokens - recent_cap) cold archive
// Use tripi_kv_hybrid_init_ex() to opt in to pinned BF16 attention sinks (e.g. TRIPI_KV_HYBRID_DEFAULT_SINK_CAP).
// Returns 0 on success, -1 on invalid args, -2 on OOM.
int tripi_kv_hybrid_init(
    TriPiKvHybridCache *cache,
    uint32_t            kv_heads,
    uint32_t            head_dim,
    uint32_t            capacity_tokens,
    uint32_t            recent_cap,
    TriPiKvFormat       k_cold_fmt,
    TriPiKvFormat       v_cold_fmt
);

void tripi_kv_hybrid_free(TriPiKvHybridCache *cache);
void tripi_kv_hybrid_reset(TriPiKvHybridCache *cache);

// Write token row at logical position pos (must be <= cache->len and < capacity_tokens).
// On sequential append beyond recent_cap, evicts oldest hot BF16 token into cold archive.
// Returns 0 on success, -1 on invalid args, -2 on OOM.
int tripi_kv_hybrid_write_row(
    TriPiKvHybridCache *cache,
    uint32_t            pos,
    const float        *k_f32,
    const float        *v_f32
);

// Read token row at logical position pos (< cache->len) into FP32 buffers (either may be NULL).
// Returns 0 on success, -1 on invalid args, -2 on OOM.
int tripi_kv_hybrid_read_row(
    const TriPiKvHybridCache *cache,
    uint32_t                  pos,
    float                    *k_out,
    float                    *v_out
);

// Compute exact softmax attention for one KV head over all stored tokens [0 .. cache->len - 1].
// Rotates Q once and inverse-rotates cold V accumulator once when cold K/V use HAD3/HAD4.
// If cache->len == 0, zeroes out_f32 and returns 0.
// Returns 0 on success, -1 on invalid args, -2 on OOM.
int tripi_kv_hybrid_attn_head(
    const TriPiKvHybridCache *cache,
    uint32_t                  kv_head,
    const float              *q_f32,
    float                     scale,
    float                    *out_f32
);

// Speculative rollback to new_len (must be <= cache->len). O(1) without data movement.
// Returns 0 on success, -1 on invalid args.
int tripi_kv_hybrid_rollback(TriPiKvHybridCache *cache, uint32_t new_len);

// Tree-verify compaction: keeps rows at base_pos + src_offsets[0..n_keep-1] into
// contiguous positions [base_pos .. base_pos + n_keep - 1] and updates cache->len.
// Returns 0 on success, -1 on invalid args, -2 on OOM, -4 on capacity overflow.
int tripi_kv_hybrid_compact_rows(
    TriPiKvHybridCache *cache,
    uint32_t            base_pos,
    const int32_t      *src_offsets,
    uint32_t            n_keep
);

// Total allocated KV storage bytes (cold archive + hot BF16 ring).
size_t tripi_kv_hybrid_memory_bytes(const TriPiKvHybridCache *cache);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif // TRIPI_KV_HADAMARD_H
