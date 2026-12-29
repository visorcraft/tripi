/*
 * tripi_gguf.h - Zero-copy mmap GGUF v2/v3 reader (single and split shards) for Pure-C TriPi.
 *
 * Provides instant hash-indexed KV metadata and tensor lookups, direct mmap byte pointers
 * for NEON/Vulkan/NPU kernels, file-descriptor offsets for zero-RAM streaming pread/io_uring,
 * and exact FP32 dequantization for small norm/router/conv/bias tensors.
 */
#ifndef TRIPI_GGUF_H
#define TRIPI_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TRIPI_GGUF_MAX_SHARDS     64
#define TRIPI_GGUF_MAX_META_BYTES (256ULL * 1024ULL * 1024ULL)

typedef enum {
    TRIPI_GGUF_TYPE_UINT8   = 0,
    TRIPI_GGUF_TYPE_INT8    = 1,
    TRIPI_GGUF_TYPE_UINT16  = 2,
    TRIPI_GGUF_TYPE_INT16   = 3,
    TRIPI_GGUF_TYPE_UINT32  = 4,
    TRIPI_GGUF_TYPE_INT32   = 5,
    TRIPI_GGUF_TYPE_FLOAT32 = 6,
    TRIPI_GGUF_TYPE_BOOL    = 7,
    TRIPI_GGUF_TYPE_STRING  = 8,
    TRIPI_GGUF_TYPE_ARRAY   = 9,
    TRIPI_GGUF_TYPE_UINT64  = 10,
    TRIPI_GGUF_TYPE_INT64   = 11,
    TRIPI_GGUF_TYPE_FLOAT64 = 12,
} TriPiGgufValType;

typedef struct {
    char    *data;
    uint32_t len;
} TriPiGgufStr;

typedef struct {
    uint32_t elem_type;
    uint64_t count;
    union {
        uint8_t      *u8;
        int8_t       *i8;
        uint16_t     *u16;
        int16_t      *i16;
        uint32_t     *u32;
        int32_t      *i32;
        uint64_t     *u64;
        int64_t      *i64;
        float        *f32;
        double       *f64;
        TriPiGgufStr *strs;
        void         *raw;
    } data;
} TriPiGgufArray;

typedef struct {
    char    *key;
    uint32_t key_len;
    uint32_t vtype;
    union {
        uint64_t       u64;
        int64_t        i64;
        double         f64;
        bool           b;
        TriPiGgufStr   str;
        TriPiGgufArray arr;
    } v;
} TriPiGgufKv;

typedef struct {
    char          *name;
    uint32_t       name_len;
    uint32_t       ndims;     /* Canonical rank in [1..4]; trailing 1-dims stripped on open */
    uint64_t       dims[4];   /* dims[0..ndims-1] > 0; unused trailing slots are 0 */
    int32_t        ggml_type;
    int32_t        shard_idx;
    int32_t        fd;
    uint64_t       file_off;
    uint64_t       nbytes;
    uint64_t       row_bytes;
    const uint8_t *ptr;
} TriPiGgufTensor;

/* Effective rank after stripping trailing singleton (=1) dimensions, >= 1 (0 if invalid). */
static inline uint32_t tripi_gguf_tensor_eff_ndims(const TriPiGgufTensor *t) {
    if (!t || t->ndims == 0u || t->ndims > 4u) return 0u;
    uint32_t n = t->ndims;
    while (n > 1u && t->dims[n - 1u] == 1ULL) n--;
    return n;
}

/* Dimension d of tensor t, treating unused trailing dims (d >= ndims) as 1 (GGML semantics). */
static inline uint64_t tripi_gguf_tensor_dim(const TriPiGgufTensor *t, uint32_t d) {
    if (!t || d >= 4u || t->ndims == 0u || t->ndims > 4u) return 0ULL;
    return (d < t->ndims) ? t->dims[d] : 1ULL;
}

/* Exact shape checks tolerating trailing 1-dims while rejecting non-1 extra dims fail-closed. */
static inline bool tripi_gguf_tensor_match_1d(const TriPiGgufTensor *t, uint64_t d0) {
    return tripi_gguf_tensor_eff_ndims(t) == 1u && t->dims[0] == d0;
}

static inline bool tripi_gguf_tensor_match_2d(const TriPiGgufTensor *t, uint64_t d0, uint64_t d1) {
    uint32_t eff = tripi_gguf_tensor_eff_ndims(t);
    if (eff == 0u || eff > 2u) return false;
    return t->dims[0] == d0 && tripi_gguf_tensor_dim(t, 1u) == d1;
}

static inline bool tripi_gguf_tensor_match_3d(const TriPiGgufTensor *t, uint64_t d0, uint64_t d1, uint64_t d2) {
    uint32_t eff = tripi_gguf_tensor_eff_ndims(t);
    if (eff == 0u || eff > 3u) return false;
    return t->dims[0] == d0 && tripi_gguf_tensor_dim(t, 1u) == d1 && tripi_gguf_tensor_dim(t, 2u) == d2;
}

typedef struct TriPiGguf TriPiGguf;

/* Open single-file or split `-00001-of-0000N.gguf` GGUF v2/v3 file(s). Returns NULL on error. */
TriPiGguf *tripi_gguf_open(const char *path);
void       tripi_gguf_close(TriPiGguf *g);

/* Shard info & advisory memory hints */
int         tripi_gguf_num_shards(const TriPiGguf *g);
int         tripi_gguf_shard_fd(const TriPiGguf *g, int shard_idx);
uint64_t    tripi_gguf_shard_size(const TriPiGguf *g, int shard_idx);
const char *tripi_gguf_path(const TriPiGguf *g);
void        tripi_gguf_fadvise_dontneed_all(const TriPiGguf *g);
void        tripi_gguf_fadvise_tensor(const TriPiGguf *g, const TriPiGgufTensor *t, int advice);

/* Metadata KV lookups */
const TriPiGgufKv *tripi_gguf_find_kv(const TriPiGguf *g, const char *key);
const char        *tripi_gguf_arch(const TriPiGguf *g);
const char        *tripi_gguf_get_str(const TriPiGguf *g, const char *key, const char *def);
int64_t            tripi_gguf_get_i64(const TriPiGguf *g, const char *key, int64_t def);
uint64_t           tripi_gguf_get_u64(const TriPiGguf *g, const char *key, uint64_t def);
double             tripi_gguf_get_f64(const TriPiGguf *g, const char *key, double def);
bool               tripi_gguf_get_bool(const TriPiGguf *g, const char *key, bool def);
bool               tripi_gguf_has_kv(const TriPiGguf *g, const char *key);

/* Convenience getters that format "<arch>.<suffix>" automatically */
int64_t  tripi_gguf_arch_i64(const TriPiGguf *g, const char *suffix, int64_t def);
double   tripi_gguf_arch_f64(const TriPiGguf *g, const char *suffix, double def);
bool     tripi_gguf_arch_bool(const TriPiGguf *g, const char *suffix, bool def);
const TriPiGgufKv *tripi_gguf_arch_kv(const TriPiGguf *g, const char *suffix);

/* Read numeric array element i as int64 / double (works across U8..F64/BOOL) */
int64_t tripi_gguf_arr_i64(const TriPiGgufArray *arr, uint64_t idx);
double  tripi_gguf_arr_f64(const TriPiGgufArray *arr, uint64_t idx);

/* Tensor lookups */
uint64_t               tripi_gguf_num_tensors(const TriPiGguf *g);
const TriPiGgufTensor *tripi_gguf_tensor_at(const TriPiGguf *g, uint64_t idx);
const TriPiGgufTensor *tripi_gguf_find_tensor(const TriPiGguf *g, const char *name);
const TriPiGgufTensor *tripi_gguf_find_tensor_fmt(const TriPiGguf *g, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

/* Shared base transformer block count excluding trailing MTP/NextN layers */
int         tripi_gguf_base_block_count(const TriPiGguf *g, int *out_n_mtp);

/* GGML type geometry and FP32 dequantization */
int         tripi_ggml_type_info(int32_t ggml_type, const char **out_name, uint32_t *out_blk_e, uint32_t *out_blk_b);
int         tripi_gguf_dequant_f32(const TriPiGgufTensor *t, float *out);
float      *tripi_gguf_alloc_f32(const TriPiGguf *g, const char *name, size_t *out_ne);
float      *tripi_gguf_alloc_f32_fmt(const TriPiGguf *g, size_t *out_ne, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));
/* Allocate a transposed [rows, cols] -> [cols, rows] FP32 copy (e.g. conv1d weights [C, K] -> [K, C]) */
float      *tripi_gguf_alloc_f32_transpose(const TriPiGguf *g, const char *name, size_t *out_rows, size_t *out_cols);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_GGUF_H */
