/*
 * tripi_npu.h - Direct-C11 /dev/aipu Zhouyi V3 NPU Replay Runtime.
 *
 * Loads pre-compiled .tnpu binary graph bundles (TRIPI_NPU_BUNDLE_V1) and packed
 * L{l}_{gate,up,down}.bin weights directly into /dev/aipu DMA buffers + 2 ping-pong
 * SMMU slots, runs SYNC_TO_GM text preload once, and dispatches fused 128-byte TCB
 * chains from a cpu0-pinned pthread using single-ioctl AIPU_IOCTL_WAIT_STATUS.
 */
#ifndef TRIPI_NPU_H
#define TRIPI_NPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(default)
#endif

#define TRIPI_NPU_MAGIC           "TNPU0001"
#define TRIPI_NPU_DENSE_MAGIC     "TNPU0002"
#define TRIPI_NPU_G4_MAGIC        "TNPU0003"
#define TRIPI_NPU_G4_V4_MAGIC     "TNPU0004"
#define TRIPI_NPU_G4_MAX_KV_LAYERS 32
#define TRIPI_NPU_G4_POSB_MIN_POS_OFF    16
#define TRIPI_NPU_G4_POSB_ROPE_SHIFT_OFF 48
#define TRIPI_NPU_G4_POSB_BIAS_LEN_OFF   49
#define TRIPI_NPU_G4_POSB_WORDS          64 /* [0]=pos, [1]=tree, [2..15]=tree mask, [16..47]=kv_min_pos[32], [48]=rope_shift, [49]=doc_bias_len */
#define TRIPI_NPU_G4_POSB_BIAS_DATA_OFF  64 /* [64..64+global_kv_ring-1]=float doc_bias[] on p10b-capable bundles */
#define TRIPI_NPU_MAX_SLOTS       2
#define TRIPI_NPU_MAX_LADDER      16
#define TRIPI_NPU_MAX_GEOMS       16

/* Buffer flags */
#define TRIPI_NPU_BFLAG_GM_WINDOW   (1u << 0) /* 4 MiB aligned GM window (allocate 8 MiB, align to 4 MiB) */
#define TRIPI_NPU_BFLAG_HAS_INIT    (1u << 1) /* Copy init_len bytes from .tnpu payload at load time */
#define TRIPI_NPU_BFLAG_EXT_FILE    (1u << 2) /* Payload[init_off..init_len) is relative filename in cache dir (WBUF+SLOT, 0 CMA) */
#define TRIPI_NPU_BFLAG_WBUF_PINNED (1u << 3) /* Allocate in zero-CMA pinned WBUF+SLOT (e.g. RoPE tables) */

/* Relocation kinds */
enum {
    TRIPI_NPU_RELOC_BUF_ASID0_U32  = 0, /* *(u32*)(dst) = (u32)(buf[src_id].dev_addr + addend) */
    TRIPI_NPU_RELOC_SLOT_ASID0_U32 = 1, /* *(u32*)(dst) = (u32)(slot[src_id].dev_addr + addend) */
    TRIPI_NPU_RELOC_GRID_ASID01_64 = 2, /* *(u64*)(dst) = asid0|RW; *(u64*)(dst+8) = asid0|RW */
    TRIPI_NPU_RELOC_GRID_GM_PA_64  = 3, /* *(u64*)(dst) = buf[src_id].pa + addend (gm_win_pa) */
    TRIPI_NPU_RELOC_GRID_ID_HI16   = 4, /* *(u32*)(dst) = (grid_id << 16) */
    TRIPI_NPU_RELOC_TASK_GRID_ID16 = 5, /* *(u16*)(dst) = (u16)(grid_id) */
};

typedef struct __attribute__((packed)) {
    char     magic[8];          /* "TNPU0001" */
    uint32_t version;           /* 1 */
    uint32_t header_bytes;      /* sizeof(TriPiNpuBundleHeader) */

    int32_t  nl;
    int32_t  H;
    int32_t  FF;
    int32_t  NE;
    int32_t  TOPK;
    int32_t  split_e;
    int32_t  q8;
    int32_t  npad_gu;
    int32_t  npad_dn;
    int32_t  S_gu;
    int32_t  S_dn;
    int32_t  chunk_m;
    int32_t  rb;
    int32_t  er;
    int32_t  smax;
    int32_t  zero_row;

    uint64_t pack_bytes;
    uint64_t off_gate;
    uint64_t sz_gate;
    uint64_t off_up;
    uint64_t sz_up;
    uint64_t off_down;
    uint64_t sz_down;

    uint32_t n_bufs;
    uint32_t n_relocs;
    uint32_t n_graphs;
    uint32_t n_jobs;
    uint32_t n_ladder;
    int32_t  s_ladder[TRIPI_NPU_MAX_LADDER];

    /* Named buffer indices into bufs[] for zero-copy libtripi_v4 DMA bridge */
    int32_t  bid_gm;            /* -1 if no GM window */
    int32_t  bid_h_in;
    int32_t  bid_delta_out;
    int32_t  bid_tok;
    int32_t  bid_sel_gu;
    int32_t  bid_sel_dn;
    int32_t  bid_ent;
    int32_t  bid_wrow;

    /* Optional SYNC_TO_GM preload job run once at startup */
    uint32_t gm_text_pages;     /* 0 if no GM preload needed */
    int32_t  preload_tcb_bid;   /* -1 if none */
    uint32_t preload_tcb_off;
    uint32_t preload_ntasks;

    /* Section file offsets inside .tnpu */
    uint64_t off_bufs;
    uint64_t off_relocs;
    uint64_t off_graphs;
    uint64_t off_jobs;
    uint64_t off_payload;
    uint64_t reserved[4];
} TriPiNpuBundleHeader;

_Static_assert(sizeof(TriPiNpuBundleHeader) == 340, "TriPiNpuBundleHeader ABI size mismatch");

typedef struct __attribute__((packed)) {
    uint64_t nbytes;            /* Logical buffer size (for GM window: 4 MiB) */
    uint32_t data_type;         /* enum aipu_mm_data_type */
    uint32_t flags;             /* TRIPI_NPU_BFLAG_* */
    uint64_t init_len;          /* Bytes to copy from payload at load time */
    uint64_t init_off;          /* Offset relative to header.off_payload */
} TriPiNpuBufDesc;

_Static_assert(sizeof(TriPiNpuBufDesc) == 32, "TriPiNpuBufDesc ABI size mismatch");

typedef struct __attribute__((packed)) {
    uint32_t dst_bid;           /* Destination buffer index */
    uint32_t dst_off;           /* Byte offset within destination buffer */
    uint32_t src_kind;          /* TRIPI_NPU_RELOC_* */
    uint32_t src_id;            /* Source buffer index or slot index (0..1) */
    int64_t  addend;            /* Signed byte offset into target buffer/slot */
} TriPiNpuReloc;

_Static_assert(sizeof(TriPiNpuReloc) == 24, "TriPiNpuReloc ABI size mismatch");

typedef struct __attribute__((packed)) {
    int32_t  par;               /* Parity 0 or 1 */
    int32_t  s_bucket;          /* Active slot ladder bucket (e.g. 128, 160, 192, 224) */
    uint32_t job_first;         /* First index into jobs[] */
    uint32_t n_jobs;            /* Number of SCHEDULE_JOB submissions */
} TriPiNpuGraphDesc;

_Static_assert(sizeof(TriPiNpuGraphDesc) == 16, "TriPiNpuGraphDesc ABI size mismatch");

typedef struct __attribute__((packed)) {
    uint32_t tcb_bid;           /* Buffer index holding this job's TCB chain */
    uint32_t tcb_off;           /* Byte offset to Grid/INIT TCB [0] */
    uint32_t ntasks;            /* Number of TASK TCBs [3 .. 3 + ntasks - 1] */
    uint32_t flags;             /* Reserved (0) */
} TriPiNpuJobDesc;

_Static_assert(sizeof(TriPiNpuJobDesc) == 16, "TriPiNpuJobDesc ABI size mismatch");

typedef struct TriPiNpuMoe TriPiNpuMoe;

typedef struct {
    int32_t  nl, H, FF, NE, TOPK, split_e, S_gu, S_dn;
    int32_t  chunk_m, rb, er, smax, zero_row;
    int32_t  n_ladder;
    int32_t  s_ladder[TRIPI_NPU_MAX_LADDER];
    double   load_s;
    double   gm_preload_s;
    double   wbuf_gb;

    /* Direct host virtual addresses mapped onto /dev/aipu DMA memory */
    void    *va_hin;
    void    *va_dout;
    void    *va_tok;
    void    *va_sg;
    void    *va_sd;
    void    *va_ent;
    void    *va_wrow;
} TriPiNpuMoeInfo;

typedef struct {
    uint64_t jobs_submitted;
    uint64_t jobs_completed;
    uint64_t slot_maps;
    double   total_exec_s;
    double   total_map_s;
    uint64_t wbuf_physical_bytes;
    uint64_t dma_physical_bytes;
    uint64_t gm_window_bytes;
} TriPiNpuMoeStats;

/* W3b extended telemetry (separate exposed wait, map time, jobs, cold-to-ready, pipelining) */
typedef struct {
    double   exposed_wait_s;
    double   map_time_s;
    double   cold_to_ready_s;
    uint64_t jobs_submitted;
    uint64_t jobs_completed;
    uint64_t pipelined_waves;
    uint32_t max_inflight_observed;
    bool     pipeline_enabled;
} TriPiNpuTelemetry;

/* Preflight container validators (zero /dev/aipu access, safe on malformed/untrusted buffers) */
int  tripi_npu_validate_buffer(const uint8_t *data, size_t file_size,
                               TriPiNpuBundleHeader *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_validate_dir(const char *npu_cache_dir,
                            TriPiNpuBundleHeader *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_graph_abi_fingerprint(const uint8_t *data, size_t file_size, char out_hex[65]);

/* Open Direct-C Zhouyi V3 NPU runner from <npu_cache_dir>/tripi_moe.tnpu + L{l}_{gate,up,down}.bin.
 * split_e_override <= 0 uses bundle default. Returns NULL if bundle invalid/missing or /dev/aipu unavailable. */
TriPiNpuMoe *tripi_npu_moe_open(const char *npu_cache_dir, int split_e_override);
void         tripi_npu_moe_close(TriPiNpuMoe *npu);

void tripi_npu_moe_info(const TriPiNpuMoe *npu, TriPiNpuMoeInfo *out);
void tripi_npu_moe_stats(const TriPiNpuMoe *npu, TriPiNpuMoeStats *out);
void tripi_npu_moe_telemetry(const TriPiNpuMoe *npu, TriPiNpuTelemetry *out);
void tripi_npu_moe_reset_stats(TriPiNpuMoe *npu);
int  tripi_npu_moe_pick_bucket(const TriPiNpuMoe *npu, int s_need);
int  tripi_npu_moe_is_quarantined(const TriPiNpuMoe *npu);
int  tripi_npu_moe_last_error(const TriPiNpuMoe *npu);

/* Async worker execution (zero-copy overlap with Cortex-A720).
 * submit_async returns: 0 on queued, -1 on pre-exec invalid args, -2 on quarantined / prior async error. */
int    tripi_npu_moe_prefetch_async(TriPiNpuMoe *npu, int layer);
int    tripi_npu_moe_submit_async(TriPiNpuMoe *npu, int layer, int s_bucket);
double tripi_npu_moe_wait(TriPiNpuMoe *npu);

/* ============================================================================
 * TNPU0002: Dense-27B 3-Phase Cooperative Runtime (Bonsai-27B & Qwen3.8-27B)
 * ============================================================================ */
enum {
    TRIPI_NPU_DENSE_FMT_Q4T  = 0,
    TRIPI_NPU_DENSE_FMT_TERN = 1,
    TRIPI_NPU_DENSE_FMT_Q8   = 2,
};

enum {
    TRIPI_NPU_DENSE_PHASE_FFN  = 0,
    TRIPI_NPU_DENSE_PHASE_ATTN = 1,
    TRIPI_NPU_DENSE_PHASE_WO   = 2,
};

#define TRIPI_NPU_DENSE_FLAG_SWIGLU_UPJ_V2 1u

typedef struct __attribute__((packed)) {
    char     magic[8];          /* "TNPU0002" */
    uint32_t version;           /* 1 */
    uint32_t header_bytes;      /* sizeof(TriPiDenseBundleHeader) */

    int32_t  nl;
    int32_t  H;
    int32_t  FF;
    int32_t  ff_npu;
    int32_t  attn_npu;
    int32_t  wo_npu;
    int32_t  wo_k;
    int32_t  fmt;               /* TRIPI_NPU_DENSE_FMT_* */
    int32_t  down_hadamard;
    int32_t  hadamard_bs;
    int32_t  wo_min_m;
    uint32_t flags;             /* bit 0: TRIPI_NPU_DENSE_FLAG_SWIGLU_UPJ_V2 */

    uint64_t S_gu;
    uint64_t S_dn;
    uint64_t S_ap;
    uint64_t S_wo;
    uint64_t pack_bytes;
    uint64_t off_gu;
    uint64_t off_dn;
    uint64_t off_ap;
    uint64_t off_wo;

    uint32_t n_bufs;
    uint32_t n_relocs;
    uint32_t n_geoms;
    uint32_t n_graphs;
    uint32_t n_jobs;
    int32_t  bid_gm;            /* -1 if no GM window */
    int32_t  bid_h_in;          /* Shared input [max(24, max_m) * max(H, wo_k)] f32 */
    uint32_t gm_text_pages;
    int32_t  preload_tcb_bid;
    uint32_t preload_tcb_off;
    uint32_t preload_ntasks;
    uint32_t reserved1;

    uint64_t off_bufs;
    uint64_t off_relocs;
    uint64_t off_geoms;
    uint64_t off_graphs;
    uint64_t off_jobs;
    uint64_t off_payload;
    uint8_t  pack_sha256[32];
    uint64_t reserved[4];
} TriPiDenseBundleHeader;

_Static_assert(sizeof(TriPiDenseBundleHeader) == 296, "TriPiDenseBundleHeader ABI size mismatch");

typedef struct __attribute__((packed)) {
    int32_t real_m;
    int32_t phys_m;
    int32_t nrb;
    int32_t attn_npu_m;
    int32_t wo_enabled;
    int32_t bid_y_out;
    int32_t bid_a_out;          /* -1 if attn_npu == 0 */
    int32_t bid_wo_out;         /* -1 if !wo_enabled */
} TriPiDenseGeomDesc;

_Static_assert(sizeof(TriPiDenseGeomDesc) == 32, "TriPiDenseGeomDesc ABI size mismatch");

typedef struct __attribute__((packed)) {
    int32_t  phase;             /* TRIPI_NPU_DENSE_PHASE_* */
    int32_t  par;               /* 0 or 1 */
    int32_t  real_m;
    uint32_t job_first;
    uint32_t n_jobs;
    uint32_t reserved;
} TriPiDenseGraphDesc;

_Static_assert(sizeof(TriPiDenseGraphDesc) == 24, "TriPiDenseGraphDesc ABI size mismatch");

typedef struct TriPiNpuDense27B TriPiNpuDense27B;

typedef struct {
    int32_t  nl, H, FF, ff_npu, attn_npu, wo_npu, wo_k;
    int32_t  fmt, down_hadamard, hadamard_bs, wo_min_m;
    int32_t  n_geoms;
    int32_t  geoms[TRIPI_NPU_MAX_GEOMS];
    int32_t  attn_npu_m[TRIPI_NPU_MAX_GEOMS];
    int32_t  wo_enabled[TRIPI_NPU_MAX_GEOMS];
    void    *va_hin;
    void    *va_dout[TRIPI_NPU_MAX_GEOMS];
    void    *va_aout[TRIPI_NPU_MAX_GEOMS];
    void    *va_woout[TRIPI_NPU_MAX_GEOMS];
    double   load_s;
    double   gm_preload_s;
    double   wbuf_gb;
} TriPiNpuDenseInfo;

int  tripi_npu_dense_validate_buffer(const uint8_t *data, size_t file_size,
                                     TriPiDenseBundleHeader *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_dense_validate_dir(const char *npu_cache_dir,
                                  TriPiDenseBundleHeader *out_hdr, char *err_buf, size_t err_cap);

TriPiNpuDense27B *tripi_npu_dense_open(const char *npu_cache_dir, char *err_buf, size_t err_cap);
void              tripi_npu_dense_close(TriPiNpuDense27B *npu);
void              tripi_npu_dense_info(const TriPiNpuDense27B *npu, TriPiNpuDenseInfo *out);
void              tripi_npu_dense_stats(const TriPiNpuDense27B *npu, TriPiNpuMoeStats *out);
void              tripi_npu_dense_telemetry(const TriPiNpuDense27B *npu, TriPiNpuTelemetry *out);
void              tripi_npu_dense_reset_stats(TriPiNpuDense27B *npu);
int               tripi_npu_dense_geom_index(const TriPiNpuDense27B *npu, int real_m);
int               tripi_npu_dense_is_quarantined(const TriPiNpuDense27B *npu);
int               tripi_npu_dense_last_error(const TriPiNpuDense27B *npu);

int    tripi_npu_dense_prefetch_async(TriPiNpuDense27B *npu, int layer);
int    tripi_npu_dense_submit_async(TriPiNpuDense27B *npu, int phase, int layer, int real_m);
double tripi_npu_dense_wait(TriPiNpuDense27B *npu);

/* ============================================================================
 * TNPU0003 / TNPU0004: Gemma-4 4-Complex Runtime (FULL / KV_ONLY / CONT)
 * ============================================================================ */
enum {
    TRIPI_G4_GRAPH_FULL_35L    = 0,
    TRIPI_G4_GRAPH_KV_ONLY_15L = 1,
    TRIPI_G4_GRAPH_CONT_L14_34 = 2,
    TRIPI_G4_GRAPH_HEAD        = 3,
    TRIPI_G4_GRAPH_PLE         = 4,
    TRIPI_G4_GRAPH_PLE_KV      = 5,
    TRIPI_G4_GRAPH_FULL        = TRIPI_G4_GRAPH_FULL_35L,
    TRIPI_G4_GRAPH_KV_ONLY     = TRIPI_G4_GRAPH_KV_ONLY_15L,
    TRIPI_G4_GRAPH_CONT        = TRIPI_G4_GRAPH_CONT_L14_34,
};

enum {
    TRIPI_G4_PATCH_POS_U32       = 0,
    TRIPI_G4_PATCH_SEQ_LEN_U32   = 1,
    TRIPI_G4_PATCH_KV_RING_U32   = 2,
    TRIPI_G4_PATCH_BLOCK_MASK_U8 = 3,
};

typedef struct __attribute__((packed)) {
    char     magic[8];          /* "TNPU0003" */
    uint32_t version;           /* 1 */
    uint32_t header_bytes;      /* sizeof(TriPiG4BundleHeader) */

    int32_t  nl;
    int32_t  H;
    int32_t  PLE;
    int32_t  vocab;
    int32_t  kv_is_f16;
    int32_t  global_kv_window;
    int32_t  global_kv_sinks;
    int32_t  local_kv_ring;
    int32_t  global_kv_ring;
    int32_t  n_kv_layers;
    int32_t  n_aux_layers;
    int32_t  reserved0;

    uint32_t n_bufs;
    uint32_t n_relocs;
    uint32_t n_graphs;
    uint32_t n_jobs;
    uint32_t n_patches;
    uint32_t n_chain_steps;

    int32_t  bid_gm;
    int32_t  bid_x_in;
    int32_t  bid_ple_in;
    int32_t  bid_h_out;
    int32_t  bid_x_l14;         /* Preserved ping-pong L14 boundary for L14 -> L34 continuation */
    int32_t  bid_req_lines;
    int32_t  bid_ack_word;
    int32_t  bid_head_out;

    int32_t  bid_kv_k[16];      /* 12 local + 3 global KV K-cache buffers (-1 unused) */
    int32_t  bid_kv_v[16];      /* 12 local + 3 global KV V-cache buffers (-1 unused) */
    int32_t  bid_aux[8];        /* Aux hidden capture DMA buffers (-1 unused) */
    int32_t  aux_layers[8];

    uint32_t gm_text_pages;
    int32_t  preload_tcb_bid;
    uint32_t preload_tcb_off;
    uint32_t preload_ntasks;

    uint64_t off_bufs;
    uint64_t off_relocs;
    uint64_t off_graphs;
    uint64_t off_jobs;
    uint64_t off_patches;
    uint64_t off_chain_steps;
    uint64_t off_payload;
    uint8_t  pack_sha256[32];
    int32_t  bid_posb;          /* Persistent [16] int32 pos / tree / block-mask buffer (-1 unused) */
    int32_t  bid_ple_tok;       /* Persistent [PLE_ROWS * NL * PLE] f32 token PLE input (-1 unused) */
    int32_t  bid_cs_local;      /* Runtime-generated local RoPE [tmax_rope][256] f32 (-1 unused) */
    int32_t  bid_cs_global;     /* Runtime-generated global RoPE [tmax_rope][512] f32 (-1 unused) */
    int32_t  tmax_rope;         /* RoPE table capacity in positions (e.g. 40960) */
    int32_t  head_n_npu;        /* Vocab rows computed by NPU HEAD graph (default vocab) */
    float    rope_theta_local;  /* Default 10000.0f */
    float    rope_theta_global; /* Default 1000000.0f */
} TriPiG4BundleHeader;

_Static_assert(sizeof(TriPiG4BundleHeader) == 448, "TriPiG4BundleHeader ABI size mismatch");

typedef struct __attribute__((packed)) {
    char     magic[8];          /* "TNPU0004" */
    uint32_t version;           /* 1 */
    uint32_t header_bytes;      /* sizeof(TriPiG4BundleHeaderV4) */

    int32_t  nl;
    int32_t  H;
    int32_t  PLE;
    int32_t  vocab;
    int32_t  kv_is_f16;
    int32_t  global_kv_window;
    int32_t  global_kv_sinks;
    int32_t  local_kv_ring;
    int32_t  global_kv_ring;
    int32_t  n_kv_layers;
    int32_t  n_aux_layers;
    int32_t  NH;
    int32_t  NKV;
    int32_t  FF;
    int32_t  ff_double_wide;    /* 1 if shared-KV layers double FF (E2B), 0 if uniform (E4B) */
    int32_t  own_lim;           /* Number of KV-owning layers (= n_kv_layers) */
    int32_t  swa_stride;        /* SWA period (5 for E2B, 6 for E4B) */
    int32_t  kv_src_swa;        /* Shared-KV source layer for SWA (13 for E2B, 22 for E4B) */
    int32_t  kv_src_glob;       /* Shared-KV source layer for Global (14 for E2B, 23 for E4B) */
    int32_t  vsame_glob;        /* 1 if global KV-owning layers alias V=K (E2B), 0 if explicit V (E4B) */
    int32_t  w_swa;             /* Sliding window size (e.g. 512) */
    int32_t  hd_swa;            /* Local SWA head dim (256) */
    int32_t  hd_glob;           /* Global head dim (512) */
    int32_t  max_ctx;           /* Model context length (e.g. 131072) */
    float    final_logit_softcap; /* Final logit softcap (30.0f for Gemma 4, 0.0f disables) */
    uint32_t reserved0;
    uint64_t swa_mask;          /* Bit l == 1 iff layer l uses SWA (0 => derive from swa_stride) */

    uint32_t n_bufs;
    uint32_t n_relocs;
    uint32_t n_graphs;
    uint32_t n_jobs;
    uint32_t n_patches;
    uint32_t n_chain_steps;

    int32_t  bid_gm;
    int32_t  bid_x_in;
    int32_t  bid_ple_in;
    int32_t  bid_h_out;
    int32_t  bid_x_l14;         /* Preserved boundary activation entering layer (own_lim - 1) */
    int32_t  bid_req_lines;
    int32_t  bid_ack_word;
    int32_t  bid_head_out;

    int32_t  bid_kv_k[TRIPI_NPU_G4_MAX_KV_LAYERS]; /* Up to 32 KV-owning K-cache buffers (-1 unused) */
    int32_t  bid_kv_v[TRIPI_NPU_G4_MAX_KV_LAYERS]; /* Up to 32 KV-owning V-cache buffers (-1 unused) */
    int32_t  bid_aux[8];        /* Aux hidden capture DMA buffers (-1 unused) */
    int32_t  aux_layers[8];

    uint32_t gm_text_pages;
    int32_t  preload_tcb_bid;
    uint32_t preload_tcb_off;
    uint32_t preload_ntasks;

    uint64_t off_bufs;
    uint64_t off_relocs;
    uint64_t off_graphs;
    uint64_t off_jobs;
    uint64_t off_patches;
    uint64_t off_chain_steps;
    uint64_t off_payload;
    uint8_t  pack_sha256[32];
    int32_t  bid_posb;          /* Persistent [16] int32 pos / tree / block-mask buffer (-1 unused) */
    int32_t  bid_ple_tok;       /* Persistent [PLE_ROWS * NL * PLE] f32 token PLE input (-1 unused) */
    int32_t  bid_cs_local;      /* Runtime-generated local RoPE [tmax_rope][256] f32 (-1 unused) */
    int32_t  bid_cs_global;     /* Runtime-generated global RoPE [tmax_rope][512] f32 (-1 unused) */
    int32_t  tmax_rope;         /* RoPE table capacity in positions (e.g. 40960) */
    int32_t  head_n_npu;        /* Vocab rows computed by NPU HEAD graph (default vocab) */
    float    rope_theta_local;  /* Default 10000.0f */
    float    rope_theta_global; /* Default 1000000.0f */
    uint64_t reserved[4];
} TriPiG4BundleHeaderV4;

_Static_assert(sizeof(TriPiG4BundleHeaderV4) == 672, "TriPiG4BundleHeaderV4 ABI size mismatch");

typedef struct __attribute__((packed)) {
    int32_t  kind;              /* TRIPI_G4_GRAPH_* */
    int32_t  real_m;
    int32_t  phys_m;
    int32_t  nrb;
    uint32_t job_first;
    uint32_t n_jobs;
    uint32_t patch_first;
    uint32_t n_patches;
    uint32_t step_first;
    uint32_t n_steps;
} TriPiG4GraphDesc;

_Static_assert(sizeof(TriPiG4GraphDesc) == 40, "TriPiG4GraphDesc ABI size mismatch");

typedef struct __attribute__((packed)) {
    uint32_t dst_bid;
    uint32_t dst_off;
    uint32_t patch_kind;        /* TRIPI_G4_PATCH_* */
    uint32_t layer_or_idx;
    int32_t  addend;
    int32_t  extra;
} TriPiNpuRuntimePatch;

_Static_assert(sizeof(TriPiNpuRuntimePatch) == 24, "TriPiNpuRuntimePatch ABI size mismatch");

typedef struct __attribute__((packed)) {
    int32_t  layer;
    int32_t  kind;              /* 0=qkv/q, 1=o, 2=gu, 3=dn, 4=pg, 5=pp, 6=ple */
    int32_t  fmt;               /* 0=Q8_i8mm4, 1=Q4_g128, 2=Q4_g32 */
    int32_t  K;
    int32_t  n0;
    int32_t  N_cpu;
    int32_t  gstride;
    int32_t  M;
    int32_t  rt;
    int32_t  gpu_n0;
    int32_t  gpu_N;
    int32_t  gpu_sk;
    int32_t  bid_a_mir;
    int32_t  bid_ct;
    int32_t  weight_idx;        /* Index into external chain pack manifest */
    int32_t  reserved;
} TriPiG4ChainStepDesc;

_Static_assert(sizeof(TriPiG4ChainStepDesc) == 64, "TriPiG4ChainStepDesc ABI size mismatch");

typedef struct TriPiNpuGemma4 TriPiNpuGemma4;

typedef struct {
    int32_t  nl, H, PLE, vocab, kv_is_f16;
    int32_t  NH, NKV, FF, ff_double_wide, own_lim;
    int32_t  swa_stride, kv_src_swa, kv_src_glob, vsame_glob;
    int32_t  w_swa, hd_swa, hd_glob, max_ctx;
    float    final_logit_softcap;
    uint64_t swa_mask;
    int32_t  global_kv_window, global_kv_sinks, local_kv_ring, global_kv_ring;
    int32_t  n_kv_layers, n_aux_layers;
    void    *va_x_in;
    void    *va_ple_in;
    void    *va_ple_tok;
    void    *va_posb;
    void    *va_h_out;
    void    *va_x_l14;
    void    *va_req_lines;
    void    *va_ack_word;
    void    *va_head_out;
    int32_t  tmax_rope;
    int32_t  head_n_npu;
    int32_t  max_m;
    int32_t  ple_rows;
    int32_t  is_split;
    float    rope_theta_local;
    float    rope_theta_global;
    void    *va_kv_k[TRIPI_NPU_G4_MAX_KV_LAYERS];
    void    *va_kv_v[TRIPI_NPU_G4_MAX_KV_LAYERS];
    void    *va_aux[8];
    int32_t  aux_layers[8];
    double   load_s;
    double   gm_preload_s;
    uint64_t wbuf_bytes;
} TriPiNpuG4Info;

int  tripi_npu_g4_validate_buffer(const uint8_t *data, size_t file_size,
                                  TriPiG4BundleHeader *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_g4_validate_buffer_v4(const uint8_t *data, size_t file_size,
                                     TriPiG4BundleHeaderV4 *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_g4_validate_file(const char *npu_cache_dir, const char *bundle_name,
                                TriPiG4BundleHeader *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_g4_validate_file_v4(const char *npu_cache_dir, const char *bundle_name,
                                   TriPiG4BundleHeaderV4 *out_hdr, char *err_buf, size_t err_cap);
int  tripi_npu_g4_validate_dir(const char *npu_cache_dir,
                               TriPiG4BundleHeader *out_hdr, char *err_buf, size_t err_cap);

TriPiNpuGemma4 *tripi_npu_g4_open_file(const char *npu_cache_dir, const char *bundle_name,
                                       char *err_buf, size_t err_cap);
TriPiNpuGemma4 *tripi_npu_g4_open(const char *npu_cache_dir, char *err_buf, size_t err_cap);
void            tripi_npu_g4_close(TriPiNpuGemma4 *npu);
void            tripi_npu_g4_info(const TriPiNpuGemma4 *npu, TriPiNpuG4Info *out);
void            tripi_npu_g4_stats(const TriPiNpuGemma4 *npu, TriPiNpuMoeStats *out);
void            tripi_npu_g4_telemetry(const TriPiNpuGemma4 *npu, TriPiNpuTelemetry *out);
void            tripi_npu_g4_reset_stats(TriPiNpuGemma4 *npu);
int             tripi_npu_g4_has_graph(const TriPiNpuGemma4 *npu, int kind, int real_m);
int             tripi_npu_g4_get_chain_steps(const TriPiNpuGemma4 *npu, int kind, int real_m,
                                             const TriPiG4ChainStepDesc **out_steps);
void           *tripi_npu_g4_buf_va(const TriPiNpuGemma4 *npu, int32_t bid, uint64_t *out_bytes);
int             tripi_npu_g4_is_quarantined(const TriPiNpuGemma4 *npu);
int             tripi_npu_g4_last_error(const TriPiNpuGemma4 *npu);

/* Patch dynamic runtime parameters and execute a TNPU0003 graph synchronously (10s NPU timeout). */
int tripi_npu_g4_run_graph(TriPiNpuGemma4 *npu, int kind, int real_m,
                           uint32_t pos, uint32_t seq_len, uint32_t kv_ring_pos,
                           const uint8_t *block_mask_opt, size_t block_mask_bytes,
                           double *out_exec_s);
int  tripi_npu_g4_has_kv_min_pos(const TriPiNpuGemma4 *npu);
void tripi_npu_g4_set_kv_min_pos(TriPiNpuGemma4 *npu, const int32_t *kv_min_pos, int n_layers);
int  tripi_npu_g4_has_attn_sculpt(const TriPiNpuGemma4 *npu);
int  tripi_npu_g4_set_attn_sculpt(TriPiNpuGemma4 *npu, int32_t rope_shift,
                                  const float *doc_bias, int32_t doc_bias_len);
void tripi_npu_g4_clear_attn_sculpt(TriPiNpuGemma4 *npu);

/* Exact rebase update for a KV owner's lower visibility bound: global permanent sinks [0..s_glo)
 * do not shift during rebase, so invalid sink rows must never be shifted down to become attendable. */
static inline int32_t tripi_g4_rebase_kv_min_pos(int32_t m, int32_t shift, int32_t s_glo, bool is_swa) {
    if (m <= 0) return 0;
    if (shift <= 0) return m;
    int32_t sub = (m > shift) ? (m - shift) : 0;
    if (!is_swa && s_glo > 0) {
        int32_t floor_v = (m < s_glo) ? m : s_glo;
        return (sub > floor_v) ? sub : floor_v;
    }
    return sub;
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_NPU_H */
