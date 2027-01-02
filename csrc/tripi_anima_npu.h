/*
 * tripi_anima_npu.h - Direct-C11 /dev/aipu Zhouyi V3 NPU Replay Runtime for Anima-Gem-2.9B (TNPU0005).
 *
 * Weight-free binary replay graph bundle (tripi_anima.tnpu) + per-layer packed weights
 * (L{l}_npu.bin) mapped into zero-CMA WBUF + 2 ping-pong SMMU slots.
 * Supports 4 fixed GEMM shapes (6 matrices/layer) with large M tiles (48/96/192 rows)
 * and 3-Way N-split overlapped with 7x Cortex-A720 CPU (0 weight duplication, 0 fallbacks).
 */
#ifndef TRIPI_ANIMA_NPU_H
#define TRIPI_ANIMA_NPU_H

#include <stddef.h>
#include <stdint.h>

#include "tripi_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_NPU_ANIMA_MAGIC      "TNPU0005"
#define TRIPI_NPU_ANIMA_MAX_TILES  8

enum {
    TRIPI_NPU_ANIMA_FMT_Q8  = 0,
    TRIPI_NPU_ANIMA_FMT_Q4T = 1,
};

enum {
    TRIPI_ANIMA_MAT_QKV  = 0, /* [N_npu[0], 2048] (full N=6144) */
    TRIPI_ANIMA_MAT_SAO  = 1, /* [N_npu[1], 2048] (full N=2048) */
    TRIPI_ANIMA_MAT_CAQ  = 2, /* [N_npu[1], 2048] (full N=2048) */
    TRIPI_ANIMA_MAT_CAO  = 3, /* [N_npu[1], 2048] (full N=2048) */
    TRIPI_ANIMA_MAT_MLP1 = 4, /* [N_npu[2], 2048] (full N=8192) */
    TRIPI_ANIMA_MAT_MLP2 = 5, /* [N_npu[3], 8192] (full N=2048) */
    TRIPI_ANIMA_MAT_COUNT = 6,
};

typedef struct __attribute__((packed)) {
    char     magic[8];          /* "TNPU0005" */
    uint32_t version;           /* 1 */
    uint32_t header_bytes;      /* sizeof(TriPiAnimaBundleHeader) */

    int32_t  nl;                /* 40 */
    int32_t  fmt;               /* TRIPI_NPU_ANIMA_FMT_Q8 or _Q4T */
    int32_t  n_npu[4];          /* Output cols on NPU for shapes {QKV, PROJ, MLP1, MLP2} (multiple of 48) */
    int32_t  n_cpu[4];          /* Output cols on CPU for shapes {QKV, PROJ, MLP1, MLP2} */
    int32_t  k_dim[4];          /* Input K dims: {2048, 2048, 2048, 8192} */

    uint64_t pack_bytes;        /* Per-layer L{l}_npu.bin size (4096-aligned) */
    uint64_t mat_off[6];        /* Byte offsets inside L{l}_npu.bin for TRIPI_ANIMA_MAT_* */
    uint64_t mat_sz[6];         /* Byte sizes inside L{l}_npu.bin for TRIPI_ANIMA_MAT_* */

    uint32_t n_bufs;
    uint32_t n_relocs;
    uint32_t n_tiles;
    int32_t  tiles[TRIPI_NPU_ANIMA_MAX_TILES]; /* e.g. {48, 96, 192} */
    uint32_t n_graphs;
    uint32_t n_jobs;

    int32_t  bid_gm;            /* -1 if no GM window */
    int32_t  bid_x_in;          /* Shared FP32 input [max_tile * 8192] */
    int32_t  bid_y_out;         /* Shared FP32 output [max_tile * max_N_npu] */
    uint32_t gm_text_pages;
    int32_t  preload_tcb_bid;
    uint32_t preload_tcb_off;
    uint32_t preload_ntasks;
    uint32_t reserved0;

    uint64_t off_bufs;
    uint64_t off_relocs;
    uint64_t off_graphs;
    uint64_t off_jobs;
    uint64_t off_payload;
    uint8_t  pack_sha256[32];
    uint64_t reserved[4];
} TriPiAnimaBundleHeader;

_Static_assert(sizeof(TriPiAnimaBundleHeader) == 364, "TriPiAnimaBundleHeader ABI size mismatch");

typedef struct __attribute__((packed)) {
    int32_t  par;               /* Ping-pong SMMU slot parity: 0 or 1 */
    int32_t  mat_idx;           /* TRIPI_ANIMA_MAT_QKV .. TRIPI_ANIMA_MAT_MLP2 */
    int32_t  tile_m;            /* Tile rows: 48, 96, 192, ... */
    uint32_t job_first;
    uint32_t n_jobs;
    uint32_t reserved;
} TriPiAnimaGraphDesc;

_Static_assert(sizeof(TriPiAnimaGraphDesc) == 24, "TriPiAnimaGraphDesc ABI size mismatch");

typedef struct TriPiNpuAnima TriPiNpuAnima;

typedef struct {
    int32_t  nl, fmt;
    int32_t  n_npu[4];
    int32_t  n_cpu[4];
    int32_t  k_dim[4];
    int32_t  n_tiles;
    int32_t  tiles[TRIPI_NPU_ANIMA_MAX_TILES];
    int32_t  max_tile;
    void    *va_x_in;           /* Host-mapped FP32 input buffer [max_tile * 8192] */
    void    *va_y_out;          /* Host-mapped FP32 output buffer [max_tile * max_N_npu] */
    double   load_s;
    double   gm_preload_s;
    double   wbuf_gb;
    uint64_t wbuf_bytes;
} TriPiNpuAnimaInfo;

int  tripi_npu_anima_validate_buffer(const uint8_t *data, size_t file_size,
                                     TriPiAnimaBundleHeader *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_anima_validate_dir(const char *npu_cache_dir,
                                  TriPiAnimaBundleHeader *out_hdr, char *err_buf, size_t err_cap);

TriPiNpuAnima *tripi_npu_anima_open(const char *npu_cache_dir, char *err_buf, size_t err_cap);
void           tripi_npu_anima_close(TriPiNpuAnima *npu);
void           tripi_npu_anima_info(const TriPiNpuAnima *npu, TriPiNpuAnimaInfo *out);
void           tripi_npu_anima_stats(const TriPiNpuAnima *npu, TriPiNpuMoeStats *out);
void           tripi_npu_anima_reset_stats(TriPiNpuAnima *npu);
int            tripi_npu_anima_is_quarantined(const TriPiNpuAnima *npu);
int            tripi_npu_anima_last_error(const TriPiNpuAnima *npu);

#define TRIPI_ANIMA_NPU_FLAG_X_CLEANED (1 << 0)

int    tripi_npu_anima_prefetch_async(TriPiNpuAnima *npu, int layer);
int    tripi_npu_anima_submit_async(TriPiNpuAnima *npu, int layer, int mat_idx, int tile_m);
int    tripi_npu_anima_submit_async_ex(TriPiNpuAnima *npu, int layer, int mat_idx,
                                       int tile_m, int valid_m, int flags);
double tripi_npu_anima_wait(TriPiNpuAnima *npu);
double tripi_npu_anima_wait_ex(TriPiNpuAnima *npu, int skip_inval);

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_ANIMA_NPU_H */
