// TriPi v4 Quantized KV Cache Abstraction (FP16, Q8_0, Q4_0 + mixed K/V)
#ifndef TRIPI_KV_H
#define TRIPI_KV_H

#include <stddef.h>
#include <stdint.h>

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

#ifdef __cplusplus
}
#endif

#endif // TRIPI_KV_H
