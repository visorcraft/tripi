/*
 * tripi_npu_core.h - Unified Low-Level Zhouyi V3 /dev/aipu Device Core (R5)
 *                    and Dependency-DAG Job Pipelining Engine (W3b).
 *
 * Single implementation of UAPI structs, ASID0 bounds checks, DMA buffer
 * allocation/mapping, pinned WBUF+SLOT chunks, relocation application,
 * ping-pong slot mapping, job submission/wait, timeout/quarantine handling,
 * and W3b dependency-aware concurrent job pipelining.
 */
#ifndef TRIPI_NPU_CORE_H
#define TRIPI_NPU_CORE_H

#include <linux/ioctl.h>
#include <linux/types.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "tripi_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Arm China Zhouyi V3 /dev/aipu Linux Kernel UAPI (armchina_aipu.h)
 * ============================================================================ */
#define AIPU_ISA_VERSION_ZHOUYI_V3     5u
#define AIPU_JOB_EXEC_FLAG_QOS_SLOW    (1u << 1)
#define AIPU_JOB_EXEC_FLAG_MULTI_GROUP (1u << 4)
#define AIPU_JOB_STATE_DONE            0x1u
#define AIPU_WBUF_MMAP_CACHED          (1ULL << 35)
#define AIPU_ASID_WR                   (1ULL << 5)
#define AIPU_ASID_RD                   (1ULL << 6)

#define TRIPI_TCB_LEN        128u
#define TRIPI_GM_WINDOW      (4u << 20)
#define TRIPI_LOAD_OVERHANG  16u
#define TRIPI_PAGE_BYTES     4096u
#define TRIPI_NPU_MAX_INFLIGHT 16u

/* W3b Graph Dependency Metadata encoded in TriPiNpuJobDesc.flags (ABI-compatible; 0 = serial) */
#define TRIPI_NPU_JOB_FLAG_INDEPENDENT   (1u << 0) /* No dependency on preceding job */
#define TRIPI_NPU_JOB_FLAG_HAS_DEP_MASK  (1u << 1) /* Bits [8..23] hold 16-bit prerequisite mask */
#define TRIPI_NPU_JOB_DEP_MASK_SHIFT     8u
#define TRIPI_NPU_JOB_DEP_MASK(mask16)   (TRIPI_NPU_JOB_FLAG_HAS_DEP_MASK | (((uint32_t)(mask16) & 0xFFFFu) << TRIPI_NPU_JOB_DEP_MASK_SHIFT))

struct aipu_cluster_cap {
    __u32 core_cnt;
    __u32 en_core_cnt;
    __u32 tec_cnt;
};

struct aipu_partition_cap {
    __u32 id;
    __u32 arch;
    __u32 version;
    __u32 config;
    struct {
        __u64 reg_base;
    } info;
    __u32 cluster_cnt;
    struct aipu_cluster_cap clusters[8];
};

struct aipu_cap {
    __u32 partition_cnt;
    __u32 asid_cnt;
    __u64 asid_base[4];
    __u32 is_homogeneous;
    __u64 dtcm_base;
    __u32 dtcm_size;
    __u32 gm0_size;
    __u32 gm1_size;
    struct aipu_partition_cap partition_cap;
};

struct aipu_buf_desc {
    __u64 pa;
    __u64 dev_offset;
    __u64 bytes;
    __u64 exec_id;
    __u8  region;
    __u8  asid;
};

struct aipu_buf_request {
    __u64 bytes;
    __u64 exec_id;
    __u64 reserve_iova_size;
    __u32 align_in_page;
    __u32 data_type;
    __u8  region;
    __u8  asid;
    __u8  alloc_mode;
    struct aipu_buf_desc desc;
};

struct aipu_job_desc {
    __u32 is_defer_run;
    __u32 version_compatible;
    __u32 core_id;
    __u32 partition_id;
    __u32 do_trigger;
    __u32 aipu_arch;
    __u32 aipu_version;
    __u32 aipu_config;
    __u32 start_pc_addr;
    __u32 intr_handler_addr;
    __u32 data_0_addr;
    __u32 data_1_addr;
    __u64 job_id;
    __u32 enable_prof;
    __s64 profile_fd;
    __u64 profile_pa;
    __u32 profile_sz;
    __u32 enable_poll_opt;
    __u32 exec_flag;
    __u32 dtcm_size_kb;
    __u64 head_tcb_pa;
    __u64 first_task_tcb_pa;
    __u64 last_task_tcb_pa;
    __u64 tail_tcb_pa;
    __u32 is_coredump_en;
    __u64 asid0_base;
};

struct aipu_job_status_desc {
    __u64 job_id;
    __u32 thread_id;
    __u32 state;
    struct {
        __u64 tick_counter;
        __s64 execution_time_ns;
        __u32 rdata_tot_msb;
        __u32 rdata_tot_lsb;
        __u32 wdata_tot_msb;
        __u32 wdata_tot_lsb;
        __u32 tot_cycle_msb;
        __u32 tot_cycle_lsb;
    } pdata;
};

struct aipu_job_status_query {
    __u32 max_cnt;
    __u32 of_this_thread;
    struct aipu_job_status_desc *status;
    __u32 poll_cnt;
};

struct aipu_wbuf_req {
    __u64 bytes;
    __u64 id;
    __u64 mmap_offset;
};

struct aipu_slot_req {
    __u64 bytes;
    __u64 id;
    __u64 pa;
};

struct aipu_slot_map {
    __u64 slot_id;
    __u64 wbuf_id;
    __u64 offset;
    __u64 bytes;
};

#define AIPU_IOCTL_WAIT_STATUS      0xC0284123UL
#define AIPU_WAIT_FLAG_OF_THIS_THR  (1u << 0)
#define AIPU_WAIT_FLAG_BUSY_POLL    (1u << 1)

struct aipu_wait_status {
    __u64 job_id;
    __u64 timeout_ns;
    __u64 statuses;
    __u32 max_count;
    __u32 completed_count;
    __u32 flags;
    __u32 reserved;
};

#define AIPU_IOCTL_MAGIC 'A'
#define AIPU_IOCTL_QUERY_CAP         _IOR(AIPU_IOCTL_MAGIC,  0, struct aipu_cap)
#define AIPU_IOCTL_REQ_BUF           _IOWR(AIPU_IOCTL_MAGIC, 2, struct aipu_buf_request)
#define AIPU_IOCTL_FREE_BUF          _IOW(AIPU_IOCTL_MAGIC,  3, struct aipu_buf_desc)
#define AIPU_IOCTL_SCHEDULE_JOB      _IOW(AIPU_IOCTL_MAGIC,  6, struct aipu_job_desc)
#define AIPU_IOCTL_QUERY_STATUS      _IOWR(AIPU_IOCTL_MAGIC, 7, struct aipu_job_status_query)
#define AIPU_IOCTL_ALLOC_GRID_ID     _IOR(AIPU_IOCTL_MAGIC, 21, int)
#define AIPU_IOCTL_BUF_CACHE_INVALID _IOW(AIPU_IOCTL_MAGIC, 24, struct aipu_buf_desc)
#define AIPU_IOCTL_WBUF_ALLOC        _IOWR(AIPU_IOCTL_MAGIC, 30, struct aipu_wbuf_req)
#define AIPU_IOCTL_WBUF_FREE         _IOW(AIPU_IOCTL_MAGIC,  31, __u64)
#define AIPU_IOCTL_SLOT_ALLOC        _IOWR(AIPU_IOCTL_MAGIC, 32, struct aipu_slot_req)
#define AIPU_IOCTL_SLOT_FREE         _IOW(AIPU_IOCTL_MAGIC,  33, __u64)
#define AIPU_IOCTL_SLOT_MAP          _IOW(AIPU_IOCTL_MAGIC,  34, struct aipu_slot_map)

/* ============================================================================
 * Device Core Types, Mockable I/O Ops, and W3b Telemetry
 * ============================================================================ */

typedef struct {
    int    (*open_fn)(const char *path, int flags, void *ctx);
    int    (*close_fn)(int fd, void *ctx);
    int    (*ioctl_fn)(int fd, unsigned long req, void *arg, void *ctx);
    void  *(*mmap_fn)(void *addr, size_t len, int prot, int flags, int fd, off_t off, void *ctx);
    int    (*munmap_fn)(void *addr, size_t len, void *ctx);
    int    (*poll_fn)(struct pollfd *fds, nfds_t nfds, int timeout_ms, void *ctx);
    double (*mono_sec_fn)(void *ctx);
    void  *ctx;
} TriPiNpuIoOps;

typedef struct {
    struct aipu_buf_desc desc;
    void                *raw_va;
    uint8_t             *va;       /* Logical base VA (aligned to 4 MiB for GM window) */
    uint64_t             pa;       /* Logical base PA */
    uint32_t             dev_addr; /* (uint32_t)(pa - asid0) */
    uint64_t             nbytes;
} NpuBuf;

typedef struct {
    uint64_t id;
    uint64_t pa;
    uint32_t dev_addr;
} NpuSlot;

typedef struct {
    uint64_t id;
    void    *va;
    uint64_t bytes;
} NpuWbuf;

typedef struct {
    uint64_t wid;
    uint64_t sid;
    uint64_t pa;
    uint64_t bytes;
    void    *va;
    bool     mapped;
} NpuPinnedChunk;

/* Separate W3b telemetry counters (exposed wait, map time, jobs, cold-to-ready, pipelining) */
typedef struct {
    double   exposed_wait_s;
    double   map_time_s;
    double   cold_to_ready_s;
    uint64_t jobs_submitted;
    uint64_t jobs_completed;
    uint64_t pipelined_waves;
    uint32_t max_inflight_observed;
    bool     pipeline_enabled;
} TriPiNpuCoreTelemetry;

typedef struct {
    int                   fd;
    int                   dma_lat_fd;
    uint32_t              asid_cnt;
    uint64_t              asid_base[4];
    uint64_t              asid0;
    uint32_t              isa_version;
    uint32_t              grid_id;
    uint64_t              next_job_id;
    double                job_timeout_s;    /* default 10.0s */
    bool                  use_wait_status;
    bool                  pipeline_enabled; /* W3b: TRIPI_NPU_PIPELINE (default true) */
    bool                  dma_uncertain;
    bool                  quarantined;
    int                   sticky_err;

    NpuBuf               *bufs;
    uint32_t              n_bufs;
    NpuSlot               slots[TRIPI_NPU_MAX_SLOTS];
    int                   slot_layer[TRIPI_NPU_MAX_SLOTS];
    uint64_t              slot_bytes;
    NpuWbuf              *wbufs;
    int                   n_wbufs;
    NpuPinnedChunk       *pinned;
    uint32_t              n_pinned;

    TriPiNpuMoeStats      stats;
    TriPiNpuCoreTelemetry telemetry;
    pthread_mutex_t       stats_mu;
    bool                  stats_mu_init;
    TriPiNpuIoOps         io;
} NpuDev;

static inline bool tripi_npu_dev_is_quarantined(const NpuDev *d) {
    return !d || __atomic_load_n(&d->quarantined, __ATOMIC_ACQUIRE);
}

static inline int tripi_npu_dev_sticky_err(const NpuDev *d) {
    return d ? __atomic_load_n(&d->sticky_err, __ATOMIC_ACQUIRE) : -1;
}

static inline void tripi_npu_dev_quarantine(NpuDev *d, int err) {
    if (!d) return;
    if (err != 0) {
        int expected = 0;
        __atomic_compare_exchange_n(&d->sticky_err, &expected, err, false,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&d->quarantined, true, __ATOMIC_RELEASE);
}

/* Initialize NpuDev with default POSIX I/O ops (or optional custom ops for testing). */
void   tripi_npu_dev_init(NpuDev *d, const TriPiNpuIoOps *io_opt);
double tripi_npu_dev_mono_sec(const NpuDev *d);
bool   tripi_npu_dev_pipeline_env_default(void);

int    tripi_npu_dev_open(NpuDev *d, char *err_buf, size_t err_cap);
void   tripi_npu_dev_close(NpuDev *d);
bool   tripi_npu_dev_pa_in_asid0(const NpuDev *d, uint64_t pa, uint64_t bytes);
void   tripi_npu_dev_cache_invalidate(NpuDev *d, uint32_t bid);

int    tripi_npu_dev_req_buf(NpuDev *d, uint64_t nbytes, uint32_t data_type, bool is_gm, NpuBuf *out);
int    tripi_npu_dev_alloc_slots_and_wbufs(NpuDev *d, int n_layers, uint64_t pack_bytes,
                                           char *err_buf, size_t err_cap);
void   tripi_npu_dev_unmap_wbuf_vas(NpuDev *d);
int    tripi_npu_dev_map_all_pinned(NpuDev *d, bool unmap_va);

int    tripi_npu_dev_alloc_and_reloc_dir(NpuDev *d, const TriPiNpuBufDesc *bdescs, uint32_t n_bufs,
                                         const TriPiNpuReloc *relocs, uint32_t n_relocs,
                                         const uint8_t *pay, const char *cache_dir);

int    tripi_npu_dev_slot_map(NpuDev *d, int layer);

/* Low-level submit + wait primitives (single implementation for all NPU families) */
int    tripi_npu_dev_submit_job(NpuDev *d, uint32_t tcb_bid, uint32_t tcb_off, uint32_t ntasks,
                                uint64_t *out_job_id);
int    tripi_npu_dev_wait_any(NpuDev *d, uint64_t *inflight_ids, uint32_t *io_n_inflight,
                              double deadline_s, uint64_t *out_done_ids, uint32_t *out_n_done);
int    tripi_npu_dev_submit_and_wait(NpuDev *d, uint32_t tcb_bid, uint32_t tcb_off, uint32_t ntasks);

/* W3b dependency-DAG graph runner: submits independent jobs concurrently when pipeline_enabled.
 * dep_masks_opt: optional array[n_jobs] of 64-bit prerequisite bitmasks (bit k = job k must finish).
 * If NULL, derives dependencies from TriPiNpuJobDesc.flags (0 = serial on job i-1). */
int    tripi_npu_dev_run_jobs_dag(NpuDev *d, const TriPiNpuJobDesc *jobs, uint32_t n_jobs,
                                  const uint64_t *dep_masks_opt);

void   tripi_npu_dev_get_stats(const NpuDev *d, TriPiNpuMoeStats *out);
void   tripi_npu_dev_add_exec_s(NpuDev *d, double dt);
void   tripi_npu_dev_set_cold_to_ready_s(NpuDev *d, double dt);
void   tripi_npu_dev_get_telemetry(const NpuDev *d, TriPiNpuCoreTelemetry *out);
void   tripi_npu_dev_reset_stats(NpuDev *d);

/* Shared helper for parallel file pread */
int    tripi_npu_pread_exact(const char *path, uint8_t *dst, uint64_t nbytes);

#ifdef __cplusplus
}
#endif

#endif /* TRIPI_NPU_CORE_H */
