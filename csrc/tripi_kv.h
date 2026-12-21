// TriPi v4 Quantized KV Cache Abstraction (FP16, Q8_0, Q4_0 + mixed K/V)
#ifndef TRIPI_KV_H
#define TRIPI_KV_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

typedef enum {
    TRIPI_KV_F16      = 0,
    TRIPI_KV_Q8_0     = 1,
    TRIPI_KV_Q4_0     = 2,
    TRIPI_KV_HAD4     = 3,
    TRIPI_KV_HAD3     = 4,
    TRIPI_KV_K8V4_HAD = 5
} TriPiKvFormat;

typedef struct {
    void         *data;
    size_t        capacity_bytes;
    size_t        token_stride;
    size_t        head_stride;

    uint32_t      kv_heads;
    uint32_t      head_dim;
    uint32_t      capacity_tokens;

    TriPiKvFormat format;
} TriPiKvTensor;

typedef struct {
    TriPiKvTensor k;
    TriPiKvTensor v;

    uint32_t      position;
    uint32_t      window;
    uint32_t      sinks;
    uint32_t      ring_start;
} TriPiKvCache;

size_t tripi_kv_head_bytes(uint32_t head_dim, TriPiKvFormat fmt);
int    tripi_kv_cache_init(
    TriPiKvCache *kv, uint32_t kv_heads, uint32_t head_dim,
    uint32_t capacity_tokens, TriPiKvFormat k_fmt, TriPiKvFormat v_fmt
);
void   tripi_kv_cache_free(TriPiKvCache *kv);
void   tripi_kv_cache_reset(TriPiKvCache *kv);
int    tripi_kv_cache_copy_prefix(TriPiKvCache *dst, const TriPiKvCache *src, uint32_t n_tokens);
int    tripi_kv_cache_write_row(
    TriPiKvCache *kv, uint32_t pos, const float *k_f32, const float *v_f32
);
int    tripi_kv_cache_read_row(
    const TriPiKvCache *kv, uint32_t pos, float *k_out, float *v_out
);
int    tripi_kv_cache_compact_rows(
    TriPiKvCache *kv, uint32_t base_pos, const int32_t *src_offsets, uint32_t n_keep
);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

static inline int tripi_kv_validate_copy_prefix(
    const TriPiKvCache *dst, const TriPiKvCache *src, uint32_t n_tokens
) {
    if (!dst || !src) return -1;
    if (dst->k.format != src->k.format || dst->v.format != src->v.format) return -1;
    if (dst->k.kv_heads != src->k.kv_heads || dst->k.head_dim != src->k.head_dim) return -1;
    if (n_tokens > dst->k.capacity_tokens || n_tokens > src->k.capacity_tokens ||
        n_tokens > dst->v.capacity_tokens || n_tokens > src->v.capacity_tokens ||
        n_tokens > src->position) {
        return -4;
    }
    if (n_tokens > 0 &&
        (!dst->k.data || !src->k.data || !dst->v.data || !src->v.data ||
         dst->k.token_stride != src->k.token_stride ||
         dst->v.token_stride != src->v.token_stride)) {
        return -1;
    }
    return 0;
}

static inline int tripi_kv_copy_prefix_rows(
    TriPiKvCache *dst, const TriPiKvCache *src, uint32_t n_tokens
) {
    int rc = tripi_kv_validate_copy_prefix(dst, src, n_tokens);
    if (rc != 0) return rc;
    if (n_tokens > 0 && dst != src) {
        memmove(dst->k.data, src->k.data, (size_t)n_tokens * src->k.token_stride);
        memmove(dst->v.data, src->v.data, (size_t)n_tokens * src->v.token_stride);
    }
    dst->position = n_tokens;
    dst->window = src->window;
    dst->sinks = src->sinks;
    dst->ring_start = src->ring_start;
    return 0;
}

static inline int tripi_kv_validate_compact_rows(
    uint32_t capacity_tokens, uint32_t base_pos, const int32_t *src_offsets, uint32_t n_keep
) {
    if (!src_offsets && n_keep > 0) return -1;
    if (base_pos > capacity_tokens || n_keep > capacity_tokens - base_pos) return -4;
    const uint32_t avail = capacity_tokens - base_pos;
    for (uint32_t i = 0; i < n_keep; i++) {
        int32_t off = src_offsets[i];
        if (off < 0) return -1;
        if ((uint32_t)off < i) return -1;
        if (i > 0 && off <= src_offsets[i - 1]) return -1;
        if ((uint32_t)off >= avail) return -1;
    }
    return 0;
}

static inline int tripi_kv_compact_rows_inplace(
    TriPiKvCache *kv, uint32_t base_pos, const int32_t *src_offsets, uint32_t n_keep
) {
    if (!kv) return -1;
    uint32_t cap = kv->k.capacity_tokens;
    if (kv->v.capacity_tokens < cap) cap = kv->v.capacity_tokens;
    int rc = tripi_kv_validate_compact_rows(cap, base_pos, src_offsets, n_keep);
    if (rc != 0) return rc;
    if (n_keep > 0 && (!kv->k.data || !kv->v.data)) return -1;
    for (uint32_t i = 0; i < n_keep; i++) {
        uint32_t src_pos = base_pos + (uint32_t)src_offsets[i];
        uint32_t dst_pos = base_pos + i;
        if (src_pos != dst_pos) {
            memmove((uint8_t *)kv->k.data + (size_t)dst_pos * kv->k.token_stride,
                    (const uint8_t *)kv->k.data + (size_t)src_pos * kv->k.token_stride,
                    kv->k.token_stride);
            memmove((uint8_t *)kv->v.data + (size_t)dst_pos * kv->v.token_stride,
                    (const uint8_t *)kv->v.data + (size_t)src_pos * kv->v.token_stride,
                    kv->v.token_stride);
        }
    }
    kv->position = base_pos + n_keep;
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif // TRIPI_KV_H
