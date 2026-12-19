/*
 * tripi_npu.c - Direct-C /dev/aipu Zhouyi V3 NPU Replay Runtime (Zero Python, Zero TinyGrad!).
 */
#define _GNU_SOURCE

#include "tripi_npu.h"
#include "tripi_hash.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/ioctl.h>
#include <linux/types.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "tripi_cpu_topo.h"

/* ============================================================================
 * Arm China Zhouyi V3 /dev/aipu Linux Kernel UAPI (armchina_aipu.h)
 * ============================================================================ */
#define AIPU_ISA_VERSION_ZHOUYI_V3 5u
/* Sky1 aipu.ko selects the software queue from QOS_SLOW and hardware TSM
 * priority from QOS_FAST. Set exactly one QoS bit (0 splits software/HW queues).
 * SLOW selects normal queue priority without requesting a clock change. */
#define AIPU_JOB_EXEC_FLAG_QOS_SLOW    (1u << 1)
#define AIPU_JOB_EXEC_FLAG_MULTI_GROUP (1u << 4)
#define AIPU_JOB_STATE_DONE            0x1u
#define AIPU_WBUF_MMAP_CACHED          (1ULL << 35)
#define AIPU_ASID_WR                   (1ULL << 5)
#define AIPU_ASID_RD                   (1ULL << 6)

#define TRIPI_TCB_LEN      128u
#define TRIPI_GM_WINDOW    (4u << 20)
#define TRIPI_LOAD_OVERHANG 16u
#define TRIPI_PAGE_BYTES   4096u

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

/* Custom single-ioctl wait extension present in our Sky1 Zhouyi V3 KMD */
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

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t mapped_extent(uint64_t nbytes) {
    uint64_t need = (nbytes ? nbytes : 1u) + TRIPI_LOAD_OVERHANG;
    return (need + TRIPI_PAGE_BYTES - 1u) & ~(uint64_t)(TRIPI_PAGE_BYTES - 1u);
}

static int xioctl(int fd, unsigned long req, void *arg) {
    int rc;
    do {
        rc = ioctl(fd, req, arg);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

/* ============================================================================
 * Runtime Structs
 * ============================================================================ */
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

typedef enum {
    WTASK_NONE = 0,
    WTASK_MAP  = 1,
    WTASK_RUN  = 2,
    WTASK_STOP = 3,
} WorkerTaskKind;

struct TriPiNpuMoe {
    int        fd;
    int        dma_lat_fd;
    uint32_t   asid_cnt;
    uint64_t   asid_base[4];
    uint64_t   asid0;
    uint32_t   isa_version;
    uint32_t   grid_id;
    uint64_t   next_job_id;
    bool       use_wait_status;

    TriPiNpuBundleHeader hdr;
    TriPiNpuMoeInfo      info;
    TriPiNpuMoeStats     stats;

    NpuBuf            *bufs;
    uint32_t           n_bufs;
    TriPiNpuGraphDesc *graphs;
    uint32_t           n_graphs;
    TriPiNpuJobDesc   *jobs;
    uint32_t           n_jobs;

    NpuSlot    slots[TRIPI_NPU_MAX_SLOTS];
    int        slot_layer[TRIPI_NPU_MAX_SLOTS];
    NpuWbuf   *wbufs;
    int        n_wbufs;

    /* Persistent cpu0-pinned submission worker */
    pthread_t       worker;
    bool            worker_started;
    pthread_mutex_t mu;
    pthread_cond_t  cv_go;
    pthread_cond_t  cv_done;
    WorkerTaskKind  task_kind;
    int             task_layer;
    int             task_bucket;
    bool            busy;
    bool            quarantined;
    bool            dma_uncertain;
    int             last_err;
    int             sticky_err;
    double          last_dt;
};

/* ============================================================================
 * Low-Level /dev/aipu Operations
 * ============================================================================ */
static bool npu_pa_in_asid0(const TriPiNpuMoe *npu, uint64_t pa, uint64_t bytes) {
    if (pa < npu->asid0 || bytes == 0) return false;
    uint64_t off = pa - npu->asid0;
    if (off >= 0x100000000ULL) return false;
    if (bytes > 0x100000000ULL - off) return false;
    return true;
}

static int npu_req_buf(TriPiNpuMoe *npu, uint64_t nbytes, uint32_t data_type, bool is_gm, NpuBuf *out) {
    memset(out, 0, sizeof(*out));
    uint64_t req_bytes = is_gm ? mapped_extent(2u * TRIPI_GM_WINDOW) : mapped_extent(nbytes);
    struct aipu_buf_request rq;
    memset(&rq, 0, sizeof(rq));
    rq.bytes         = req_bytes;
    rq.align_in_page = 1;
    rq.data_type     = data_type;
    rq.region        = 0;
    rq.asid          = 0;
    if (xioctl(npu->fd, AIPU_IOCTL_REQ_BUF, &rq) < 0) {
        fprintf(stderr, "[tripi_npu] REQ_BUF(%llu B, dt=%u) failed: %s\n",
                (unsigned long long)req_bytes, data_type, strerror(errno));
        return -1;
    }
    if (rq.desc.bytes == 0 || rq.desc.pa == 0 || !npu_pa_in_asid0(npu, rq.desc.pa, rq.desc.bytes)) {
        fprintf(stderr, "[tripi_npu] REQ_BUF PA=0x%llx bytes=%llu outside ASID0 aperture (base=0x%llx)\n",
                (unsigned long long)rq.desc.pa, (unsigned long long)rq.desc.bytes,
                (unsigned long long)npu->asid0);
        if (rq.desc.bytes > 0) xioctl(npu->fd, AIPU_IOCTL_FREE_BUF, &rq.desc);
        return -1;
    }
    void *va = mmap(NULL, (size_t)rq.desc.bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                    npu->fd, (off_t)rq.desc.dev_offset);
    if (va == MAP_FAILED) {
        fprintf(stderr, "[tripi_npu] mmap(REQ_BUF %llu B) failed: %s\n",
                (unsigned long long)rq.desc.bytes, strerror(errno));
        xioctl(npu->fd, AIPU_IOCTL_FREE_BUF, &rq.desc);
        return -1;
    }
    out->desc   = rq.desc;
    out->raw_va = va;
    out->nbytes = nbytes;
    if (is_gm) {
        uint64_t aligned_pa = (rq.desc.pa + TRIPI_GM_WINDOW - 1u) & ~(uint64_t)(TRIPI_GM_WINDOW - 1u);
        uint64_t off = aligned_pa - rq.desc.pa;
        if (off + TRIPI_GM_WINDOW > rq.desc.bytes || !npu_pa_in_asid0(npu, aligned_pa, TRIPI_GM_WINDOW)) {
            munmap(va, (size_t)rq.desc.bytes);
            xioctl(npu->fd, AIPU_IOCTL_FREE_BUF, &rq.desc);
            return -1;
        }
        out->pa       = aligned_pa;
        out->va       = (uint8_t *)va + off;
        out->dev_addr = (uint32_t)(aligned_pa - npu->asid0);
        npu->stats.gm_window_bytes += rq.desc.bytes;
    } else {
        out->pa       = rq.desc.pa;
        out->va       = (uint8_t *)va;
        out->dev_addr = (uint32_t)(rq.desc.pa - npu->asid0);
    }
    npu->stats.dma_physical_bytes += rq.desc.bytes;
    return 0;
}

static void npu_free_buf(TriPiNpuMoe *npu, NpuBuf *b) {
    if (!b || !b->raw_va) return;
    munmap(b->raw_va, (size_t)b->desc.bytes);
    xioctl(npu->fd, AIPU_IOCTL_FREE_BUF, &b->desc);
    memset(b, 0, sizeof(*b));
}

static int npu_slot_map(TriPiNpuMoe *npu, int layer) {
    int par = layer % TRIPI_NPU_MAX_SLOTS;
    if (npu->slot_layer[par] == layer) return 0;
    double t0 = mono_sec();
    struct aipu_slot_map sm;
    memset(&sm, 0, sizeof(sm));
    sm.slot_id = npu->slots[par].id;
    sm.wbuf_id = npu->wbufs[layer].id;
    sm.offset  = 0;
    sm.bytes   = npu->hdr.pack_bytes;
    if (xioctl(npu->fd, AIPU_IOCTL_SLOT_MAP, &sm) < 0) {
        fprintf(stderr, "[tripi_npu] SLOT_MAP(par=%d, layer=%d) failed: %s\n", par, layer, strerror(errno));
        return -1;
    }
    npu->slot_layer[par] = layer;
    npu->stats.slot_maps++;
    npu->stats.total_map_s += (mono_sec() - t0);
    return 0;
}

static int npu_submit_and_wait_job(TriPiNpuMoe *npu, uint32_t tcb_bid, uint32_t tcb_off, uint32_t ntasks) {
    if (tcb_bid >= npu->n_bufs || ntasks == 0) return -1;
    uint64_t head_pa  = npu->bufs[tcb_bid].pa + (uint64_t)tcb_off;
    uint64_t first_pa = head_pa + 3ULL * TRIPI_TCB_LEN;
    uint64_t last_pa  = head_pa + (3ULL + (uint64_t)(ntasks - 1u)) * TRIPI_TCB_LEN;

    struct aipu_job_desc jd;
    memset(&jd, 0, sizeof(jd));
    jd.job_id            = ++npu->next_job_id;
    jd.aipu_arch         = 0;
    jd.aipu_version      = npu->isa_version;
    jd.exec_flag         = AIPU_JOB_EXEC_FLAG_QOS_SLOW | AIPU_JOB_EXEC_FLAG_MULTI_GROUP;
    jd.enable_poll_opt   = 1;
    jd.profile_fd        = -1;
    jd.asid0_base        = npu->asid0;
    jd.head_tcb_pa       = head_pa;
    jd.first_task_tcb_pa = first_pa;
    jd.last_task_tcb_pa  = last_pa;
    jd.tail_tcb_pa       = last_pa;

    if (xioctl(npu->fd, AIPU_IOCTL_SCHEDULE_JOB, &jd) < 0) {
        fprintf(stderr, "[tripi_npu] SCHEDULE_JOB failed: %s\n", strerror(errno));
        return -1;
    }
    npu->stats.jobs_submitted++;

    struct aipu_job_status_desc st[16];
    double t_deadline = mono_sec() + 10.0;

    while (1) {
        double rem = t_deadline - mono_sec();
        if (rem <= 0.0) {
            fprintf(stderr, "[tripi_npu] job 0x%llx timed out after 10s (quarantining runner)\n",
                    (unsigned long long)jd.job_id);
            npu->dma_uncertain = true;
            return -2;
        }
        if (npu->use_wait_status) {
            struct aipu_wait_status ws;
            memset(&ws, 0, sizeof(ws));
            ws.job_id     = jd.job_id;
            ws.timeout_ns = (uint64_t)(rem * 1e9);
            ws.statuses   = (uint64_t)(uintptr_t)st;
            ws.max_count  = 16;
            ws.flags      = AIPU_WAIT_FLAG_OF_THIS_THR | AIPU_WAIT_FLAG_BUSY_POLL;
            if (xioctl(npu->fd, AIPU_IOCTL_WAIT_STATUS, &ws) == 0) {
                for (uint32_t k = 0; k < ws.completed_count; k++) {
                    if (st[k].state != AIPU_JOB_STATE_DONE) {
                        fprintf(stderr, "[tripi_npu] job 0x%llx EXCEPTION state=%u\n",
                                (unsigned long long)st[k].job_id, st[k].state);
                        return -1;
                    }
                    if (st[k].job_id == jd.job_id) { npu->stats.jobs_completed++; return 0; }
                }
                continue;
            }
            if (errno == ENOTTY || errno == EINVAL) {
                npu->use_wait_status = false;
            } else if (errno == ETIMEDOUT || errno == EAGAIN) {
                continue;
            } else {
                fprintf(stderr, "[tripi_npu] WAIT_STATUS failed: %s\n", strerror(errno));
                return -1;
            }
        }

        /* Fallback: poll(/dev/aipu) + QUERY_STATUS */
        struct pollfd pfd;
        pfd.fd     = npu->fd;
        pfd.events = POLLIN | POLLERR;
        int pr = poll(&pfd, 1, (int)(rem * 1e3) + 1);
        if (pr < 0 && errno == EINTR) continue;
        struct aipu_job_status_query q;
        memset(&q, 0, sizeof(q));
        q.max_cnt        = 16;
        q.of_this_thread = 1;
        q.status         = st;
        if (xioctl(npu->fd, AIPU_IOCTL_QUERY_STATUS, &q) < 0) {
            fprintf(stderr, "[tripi_npu] QUERY_STATUS failed: %s\n", strerror(errno));
            return -1;
        }
        for (uint32_t k = 0; k < q.poll_cnt; k++) {
            if (st[k].state != AIPU_JOB_STATE_DONE) {
                fprintf(stderr, "[tripi_npu] job 0x%llx EXCEPTION state=%u\n",
                        (unsigned long long)st[k].job_id, st[k].state);
                return -1;
            }
            if (st[k].job_id == jd.job_id) { npu->stats.jobs_completed++; return 0; }
        }
    }
}

static int npu_run_graph(TriPiNpuMoe *npu, int layer, int s_bucket) {
    if (npu_slot_map(npu, layer) != 0) return -1;
    int par = layer % TRIPI_NPU_MAX_SLOTS;
    const TriPiNpuGraphDesc *gd = NULL;
    for (uint32_t i = 0; i < npu->n_graphs; i++) {
        if (npu->graphs[i].par == par && npu->graphs[i].s_bucket == s_bucket) {
            gd = &npu->graphs[i];
            break;
        }
    }
    if (!gd) {
        fprintf(stderr, "[tripi_npu] missing graph for par=%d s_bucket=%d\n", par, s_bucket);
        return -1;
    }
    for (uint32_t j = 0; j < gd->n_jobs; j++) {
        const TriPiNpuJobDesc *job = &npu->jobs[gd->job_first + j];
        if (npu_submit_and_wait_job(npu, job->tcb_bid, job->tcb_off, job->ntasks) != 0) return -1;
    }
    return 0;
}

/* ============================================================================
 * Parallel Weight Loader (L{l}_{gate,up,down}.bin -> WBUF_ALLOC)
 * ============================================================================ */
typedef struct {
    TriPiNpuMoe *npu;
    const char  *dir;
    int          next_layer;
    pthread_mutex_t mu;
    int          err;
} WbufLoadCtx;

static int pread_exact(const char *path, uint8_t *dst, uint64_t nbytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[tripi_npu] open(%s) failed: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size != nbytes) {
        fprintf(stderr, "[tripi_npu] size mismatch on %s (got %lld, want %llu)\n",
                path, (long long)(st.st_size), (unsigned long long)nbytes);
        close(fd);
        return -1;
    }
    uint64_t done = 0;
    while (done < nbytes) {
        size_t chunk = (nbytes - done > (64u << 20)) ? (64u << 20) : (size_t)(nbytes - done);
        ssize_t got = pread(fd, dst + done, chunk, (off_t)done);
        if (got < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (got == 0) { close(fd); return -1; }
        done += (uint64_t)got;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    return 0;
}

static void *wbuf_loader_thread(void *arg) {
    WbufLoadCtx *ctx = (WbufLoadCtx *)arg;
    TriPiNpuMoe *npu = ctx->npu;
    char path[1024];
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        if (ctx->err != 0 || ctx->next_layer >= npu->hdr.nl) {
            pthread_mutex_unlock(&ctx->mu);
            return NULL;
        }
        int l = ctx->next_layer++;
        pthread_mutex_unlock(&ctx->mu);

        uint8_t *base = (uint8_t *)npu->wbufs[l].va;
        snprintf(path, sizeof(path), "%s/L%d_gate.bin", ctx->dir, l);
        if (pread_exact(path, base + npu->hdr.off_gate, npu->hdr.sz_gate) != 0) goto fail;
        snprintf(path, sizeof(path), "%s/L%d_up.bin", ctx->dir, l);
        if (pread_exact(path, base + npu->hdr.off_up, npu->hdr.sz_up) != 0) goto fail;
        snprintf(path, sizeof(path), "%s/L%d_down.bin", ctx->dir, l);
        if (pread_exact(path, base + npu->hdr.off_down, npu->hdr.sz_down) != 0) goto fail;
        continue;
    fail:
        pthread_mutex_lock(&ctx->mu);
        ctx->err = -1;
        pthread_mutex_unlock(&ctx->mu);
        return NULL;
    }
}

/* ============================================================================
 * Persistent Dedicated NPU Worker Thread (pin core configurable via TRIPI_NPU_CPU)
 * ============================================================================ */
static int npu_parse_pin_cpu(int default_cpu) {
    const char *e = getenv("TRIPI_NPU_CPU");
    if (!e || !e[0]) return default_cpu;
    if (strcmp(e, "none") == 0 || strcmp(e, "-1") == 0) return -1;
    char *endp = NULL;
    long v = strtol(e, &endp, 10);
    if (endp == e || v < 0 || v >= CPU_SETSIZE) return default_cpu;
    return (int)v;
}

static void *npu_worker_loop(void *arg) {
    TriPiNpuMoe *npu = (TriPiNpuMoe *)arg;
    int pin_cpu = npu_parse_pin_cpu(tripi_cpu_topo()->valid ? tripi_cpu_topo()->npu_helper : 2);
    if (pin_cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(pin_cpu, &cs);
        if (sched_setaffinity(0, sizeof(cs), &cs) != 0) {
            fprintf(stderr, "[tripi_npu] warning: sched_setaffinity(cpu%d) failed\n", pin_cpu);
        }
    }

    pthread_mutex_lock(&npu->mu);
    for (;;) {
        while (npu->task_kind == WTASK_NONE) {
            pthread_cond_wait(&npu->cv_go, &npu->mu);
        }
        WorkerTaskKind kind = npu->task_kind;
        int layer  = npu->task_layer;
        int bucket = npu->task_bucket;
        npu->task_kind = WTASK_NONE;
        if (kind == WTASK_STOP) {
            npu->busy = false;
            pthread_cond_broadcast(&npu->cv_done);
            pthread_mutex_unlock(&npu->mu);
            return NULL;
        }
        pthread_mutex_unlock(&npu->mu);

        double t0 = mono_sec();
        int rc = 0;
        if (kind == WTASK_MAP) {
            rc = npu_slot_map(npu, layer);
        } else if (kind == WTASK_RUN) {
            rc = npu_run_graph(npu, layer, bucket);
            if (rc == 0 && npu->hdr.bid_delta_out >= 0 && (uint32_t)npu->hdr.bid_delta_out < npu->n_bufs) {
                struct aipu_buf_desc cdesc = npu->bufs[npu->hdr.bid_delta_out].desc;
                (void)xioctl(npu->fd, AIPU_IOCTL_BUF_CACHE_INVALID, &cdesc);
            }
        }
        double dt = mono_sec() - t0;
        if (kind == WTASK_RUN && rc == 0) npu->stats.total_exec_s += dt;

        pthread_mutex_lock(&npu->mu);
        npu->last_err = rc;
        if (rc != 0) {
            npu->quarantined = true;
            if (npu->sticky_err == 0) npu->sticky_err = rc;
        }
        npu->last_dt  = (kind == WTASK_RUN) ? dt : 0.0;
        npu->busy     = false;
        pthread_cond_broadcast(&npu->cv_done);
    }
}

static int npu_join_worker(TriPiNpuMoe *npu, double *out_dt) {
    pthread_mutex_lock(&npu->mu);
    while (npu->busy) {
        pthread_cond_wait(&npu->cv_done, &npu->mu);
    }
    int err = npu->last_err;
    if (out_dt) *out_dt = npu->last_dt;
    npu->last_err = 0;
    pthread_mutex_unlock(&npu->mu);
    return err;
}

static void set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

static bool u64_add_ok(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    if (out) *out = a + b;
    return true;
}

static bool u64_mul_ok(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    if (out) *out = a * b;
    return true;
}

int tripi_npu_validate_buffer(const uint8_t *data, size_t file_size,
                              TriPiNpuBundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    if (!data || file_size < sizeof(TriPiNpuBundleHeader)) {
        set_err(err_buf, err_cap, "bundle truncated (%zu < %zu bytes)", file_size, sizeof(TriPiNpuBundleHeader));
        return -1;
    }
    TriPiNpuBundleHeader hdr;
    memcpy(&hdr, data, sizeof(hdr));
    if (memcmp(hdr.magic, TRIPI_NPU_MAGIC, 8) != 0) {
        set_err(err_buf, err_cap, "bad .tnpu magic");
        return -2;
    }
    if (hdr.version != 1u || hdr.header_bytes != sizeof(TriPiNpuBundleHeader)) {
        set_err(err_buf, err_cap, "unsupported .tnpu version=%u header_bytes=%u", hdr.version, hdr.header_bytes);
        return -3;
    }
    if (hdr.nl <= 0 || hdr.nl > 256 ||
        hdr.H <= 0 || hdr.H > 8192 || (hdr.H % 128) != 0 ||
        hdr.FF <= 0 || hdr.FF > 8192 || (hdr.FF % 128) != 0 ||
        hdr.NE <= 0 || hdr.NE > 512 ||
        hdr.TOPK <= 0 || hdr.TOPK > hdr.NE || hdr.TOPK > 64 ||
        hdr.split_e <= 0 || hdr.split_e > hdr.NE ||
        hdr.chunk_m <= 0 || hdr.chunk_m > 512 ||
        hdr.er <= 0 || hdr.rb <= 0 || hdr.smax < 16 ||
        hdr.S_gu <= 0 || hdr.S_dn <= 0) {
        set_err(err_buf, err_cap, "invalid MoE geometry (nl=%d H=%d FF=%d NE=%d TOPK=%d split_e=%d chunk_m=%d er=%d smax=%d)",
                hdr.nl, hdr.H, hdr.FF, hdr.NE, hdr.TOPK, hdr.split_e, hdr.chunk_m, hdr.er, hdr.smax);
        return -4;
    }
    uint64_t max_rows = 0;
    if (!u64_mul_ok((uint64_t)hdr.smax, (uint64_t)hdr.er, &max_rows) ||
        hdr.zero_row < 0 || (uint64_t)hdr.zero_row >= max_rows) {
        set_err(err_buf, err_cap, "zero_row=%d outside [0, smax*er=%llu)", hdr.zero_row, (unsigned long long)max_rows);
        return -5;
    }
    /* Reject malformed ladders without clamping */
    if (hdr.n_ladder == 0 || hdr.n_ladder > TRIPI_NPU_MAX_LADDER) {
        set_err(err_buf, err_cap, "invalid n_ladder=%u (must be 1..%d)", hdr.n_ladder, TRIPI_NPU_MAX_LADDER);
        return -6;
    }
    for (uint32_t i = 0; i < hdr.n_ladder; i++) {
        if (hdr.s_ladder[i] <= 0 || hdr.s_ladder[i] > hdr.smax - 1) {
            set_err(err_buf, err_cap, "s_ladder[%u]=%d outside [1, smax-1=%d]", i, hdr.s_ladder[i], hdr.smax - 1);
            return -7;
        }
        if (i > 0 && hdr.s_ladder[i] <= hdr.s_ladder[i - 1]) {
            set_err(err_buf, err_cap, "s_ladder not strictly increasing at %u (%d <= %d)",
                    i, hdr.s_ladder[i], hdr.s_ladder[i - 1]);
            return -8;
        }
    }
    /* Checked weight pack sizes & ranges */
    uint64_t exp_gu = 0, exp_dn = 0, end_g = 0, end_u = 0, end_d = 0;
    if (!u64_mul_ok((uint64_t)hdr.split_e, (uint64_t)hdr.S_gu, &exp_gu) ||
        !u64_mul_ok((uint64_t)hdr.split_e, (uint64_t)hdr.S_dn, &exp_dn) ||
        hdr.sz_gate != exp_gu || hdr.sz_up != exp_gu || hdr.sz_down != exp_dn ||
        !u64_add_ok(hdr.off_gate, hdr.sz_gate, &end_g) || end_g > hdr.pack_bytes ||
        !u64_add_ok(hdr.off_up,   hdr.sz_up,   &end_u) || end_u > hdr.pack_bytes ||
        !u64_add_ok(hdr.off_down, hdr.sz_down, &end_d) || end_d > hdr.pack_bytes ||
        hdr.pack_bytes == 0 || hdr.pack_bytes > 0x80000000ULL) {
        set_err(err_buf, err_cap, "invalid weight pack extents (pack_bytes=%llu)", (unsigned long long)hdr.pack_bytes);
        return -9;
    }
    /* Overflow-checked section bounds */
    if (hdr.n_bufs == 0 || hdr.n_bufs > 4096 || hdr.n_graphs == 0 || hdr.n_graphs > 256 ||
        hdr.n_jobs == 0 || hdr.n_jobs > 65536 || hdr.n_relocs > 1000000u) {
        set_err(err_buf, err_cap, "invalid table counts (bufs=%u relocs=%u graphs=%u jobs=%u)",
                hdr.n_bufs, hdr.n_relocs, hdr.n_graphs, hdr.n_jobs);
        return -10;
    }
    uint64_t sz_bufs = 0, sz_relocs = 0, sz_graphs = 0, sz_jobs = 0;
    uint64_t end_b = 0, end_r = 0, end_gr = 0, end_jb = 0;
    if (!u64_mul_ok(hdr.n_bufs,   sizeof(TriPiNpuBufDesc),   &sz_bufs)   ||
        !u64_mul_ok(hdr.n_relocs, sizeof(TriPiNpuReloc),     &sz_relocs) ||
        !u64_mul_ok(hdr.n_graphs, sizeof(TriPiNpuGraphDesc), &sz_graphs) ||
        !u64_mul_ok(hdr.n_jobs,   sizeof(TriPiNpuJobDesc),   &sz_jobs)   ||
        hdr.off_bufs   < sizeof(TriPiNpuBundleHeader) || !u64_add_ok(hdr.off_bufs,   sz_bufs,   &end_b)  || end_b  > file_size ||
        hdr.off_relocs < sizeof(TriPiNpuBundleHeader) || !u64_add_ok(hdr.off_relocs, sz_relocs, &end_r)  || end_r  > file_size ||
        hdr.off_graphs < sizeof(TriPiNpuBundleHeader) || !u64_add_ok(hdr.off_graphs, sz_graphs, &end_gr) || end_gr > file_size ||
        hdr.off_jobs   < sizeof(TriPiNpuBundleHeader) || !u64_add_ok(hdr.off_jobs,   sz_jobs,   &end_jb) || end_jb > file_size ||
        hdr.off_payload < sizeof(TriPiNpuBundleHeader) || hdr.off_payload > file_size) {
        set_err(err_buf, err_cap, "section table exceeds bundle file size %zu", file_size);
        return -11;
    }

    const TriPiNpuBufDesc   *bdescs = (const TriPiNpuBufDesc   *)(data + hdr.off_bufs);
    const TriPiNpuReloc     *relocs = (const TriPiNpuReloc     *)(data + hdr.off_relocs);
    const TriPiNpuGraphDesc *graphs = (const TriPiNpuGraphDesc *)(data + hdr.off_graphs);
    const TriPiNpuJobDesc   *jobs   = (const TriPiNpuJobDesc   *)(data + hdr.off_jobs);

    for (uint32_t i = 0; i < hdr.n_bufs; i++) {
        if (bdescs[i].nbytes == 0 || bdescs[i].nbytes > 0x40000000ULL) {
            set_err(err_buf, err_cap, "buf[%u] invalid nbytes=%llu", i, (unsigned long long)bdescs[i].nbytes);
            return -12;
        }
        if (bdescs[i].flags & TRIPI_NPU_BFLAG_HAS_INIT) {
            uint64_t pay_off = 0, pay_end = 0;
            if (bdescs[i].init_len > bdescs[i].nbytes ||
                !u64_add_ok(hdr.off_payload, bdescs[i].init_off, &pay_off) ||
                !u64_add_ok(pay_off, bdescs[i].init_len, &pay_end) ||
                pay_end > file_size) {
                set_err(err_buf, err_cap, "buf[%u] init payload out of bounds", i);
                return -13;
            }
        }
    }

    /* Validate all named DMA bridge buffers AND minimum byte capacities */
    int32_t named_bids[7] = {
        hdr.bid_h_in, hdr.bid_delta_out, hdr.bid_tok,
        hdr.bid_sel_gu, hdr.bid_sel_dn, hdr.bid_ent, hdr.bid_wrow
    };
    uint64_t min_caps[7] = {
        (uint64_t)hdr.chunk_m * (uint64_t)hdr.H * sizeof(float),
        (uint64_t)hdr.chunk_m * (uint64_t)hdr.H * sizeof(float),
        max_rows * sizeof(int32_t),
        (uint64_t)hdr.smax * sizeof(int32_t),
        (uint64_t)hdr.smax * sizeof(int32_t),
        (uint64_t)hdr.chunk_m * (uint64_t)hdr.TOPK * sizeof(int32_t),
        max_rows * sizeof(float)
    };
    for (int k = 0; k < 7; k++) {
        if (named_bids[k] < 0 || (uint32_t)named_bids[k] >= hdr.n_bufs) {
            set_err(err_buf, err_cap, "named buffer index %d invalid (%d >= %u)", k, named_bids[k], hdr.n_bufs);
            return -14;
        }
        if (bdescs[named_bids[k]].nbytes < min_caps[k]) {
            set_err(err_buf, err_cap, "named buffer %d too small (%llu < %llu)",
                    k, (unsigned long long)bdescs[named_bids[k]].nbytes, (unsigned long long)min_caps[k]);
            return -15;
        }
    }
    if (hdr.bid_gm >= 0 && (uint32_t)hdr.bid_gm >= hdr.n_bufs) {
        set_err(err_buf, err_cap, "bid_gm=%d out of range", hdr.bid_gm);
        return -14;
    }

    /* Validate every relocation's write width, destination bounds, kind, and source bounds */
    for (uint32_t r = 0; r < hdr.n_relocs; r++) {
        const TriPiNpuReloc *rl = &relocs[r];
        if (rl->dst_bid >= hdr.n_bufs) {
            set_err(err_buf, err_cap, "reloc[%u] dst_bid=%u out of range", r, rl->dst_bid);
            return -16;
        }
        uint64_t width = 0;
        switch (rl->src_kind) {
            case TRIPI_NPU_RELOC_BUF_ASID0_U32:
                if (rl->src_id >= hdr.n_bufs) { set_err(err_buf, err_cap, "reloc[%u] bad src_bid", r); return -17; }
                if (rl->addend < 0 || (uint64_t)rl->addend > bdescs[rl->src_id].nbytes) {
                    set_err(err_buf, err_cap, "reloc[%u] addend OOB", r); return -17;
                }
                width = 4; break;
            case TRIPI_NPU_RELOC_SLOT_ASID0_U32:
                if (rl->src_id >= TRIPI_NPU_MAX_SLOTS) { set_err(err_buf, err_cap, "reloc[%u] bad slot", r); return -17; }
                if (rl->addend < 0 || (uint64_t)rl->addend > hdr.pack_bytes) {
                    set_err(err_buf, err_cap, "reloc[%u] slot addend OOB", r); return -17;
                }
                width = 4; break;
            case TRIPI_NPU_RELOC_GRID_ASID01_64:
                if (rl->addend < 0) { set_err(err_buf, err_cap, "reloc[%u] neg asid1 addend", r); return -17; }
                width = 16; break;
            case TRIPI_NPU_RELOC_GRID_GM_PA_64:
                if (rl->src_id >= hdr.n_bufs) { set_err(err_buf, err_cap, "reloc[%u] bad gm src_bid", r); return -17; }
                if (rl->addend < 0 || (uint64_t)rl->addend > bdescs[rl->src_id].nbytes) {
                    set_err(err_buf, err_cap, "reloc[%u] gm addend OOB", r); return -17;
                }
                width = 8; break;
            case TRIPI_NPU_RELOC_GRID_ID_HI16:
                width = 4; break;
            case TRIPI_NPU_RELOC_TASK_GRID_ID16:
                width = 2; break;
            default:
                set_err(err_buf, err_cap, "reloc[%u] unknown src_kind=%u", r, rl->src_kind);
                return -18;
        }
        uint64_t end_w = 0;
        if (!u64_add_ok((uint64_t)rl->dst_off, width, &end_w) || end_w > bdescs[rl->dst_bid].nbytes) {
            set_err(err_buf, err_cap, "reloc[%u] write [%u..+%llu) exceeds buf[%u] (%llu)",
                    r, rl->dst_off, (unsigned long long)width, rl->dst_bid,
                    (unsigned long long)bdescs[rl->dst_bid].nbytes);
            return -19;
        }
    }

    /* Validate every job TCB chain */
    for (uint32_t j = 0; j < hdr.n_jobs; j++) {
        const TriPiNpuJobDesc *jb = &jobs[j];
        if (jb->tcb_bid >= hdr.n_bufs || jb->ntasks == 0 || jb->ntasks > 65536u) {
            set_err(err_buf, err_cap, "job[%u] invalid tcb_bid=%u ntasks=%u", j, jb->tcb_bid, jb->ntasks);
            return -20;
        }
        uint64_t tcb_bytes = ((uint64_t)jb->ntasks + 3ULL) * TRIPI_TCB_LEN;
        uint64_t end_tcb = 0;
        if (!u64_add_ok((uint64_t)jb->tcb_off, tcb_bytes, &end_tcb) || end_tcb > bdescs[jb->tcb_bid].nbytes) {
            set_err(err_buf, err_cap, "job[%u] TCB chain exceeds buf[%u]", j, jb->tcb_bid);
            return -21;
        }
    }
    if (hdr.gm_text_pages > 0 && hdr.preload_tcb_bid >= 0 && hdr.preload_ntasks > 0) {
        if ((uint32_t)hdr.preload_tcb_bid >= hdr.n_bufs || hdr.preload_ntasks > 65536u) {
            set_err(err_buf, err_cap, "preload TCB invalid");
            return -22;
        }
        uint64_t tcb_bytes = ((uint64_t)hdr.preload_ntasks + 3ULL) * TRIPI_TCB_LEN;
        uint64_t end_tcb = 0;
        if (!u64_add_ok((uint64_t)hdr.preload_tcb_off, tcb_bytes, &end_tcb) ||
            end_tcb > bdescs[hdr.preload_tcb_bid].nbytes) {
            set_err(err_buf, err_cap, "preload TCB chain exceeds buffer");
            return -22;
        }
    }

    /* Validate graphs: par in {0,1}, no duplicate keys, job range in-bounds, full ladder coverage */
    bool seen[TRIPI_NPU_MAX_SLOTS][TRIPI_NPU_MAX_LADDER];
    memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0; i < hdr.n_graphs; i++) {
        const TriPiNpuGraphDesc *gd = &graphs[i];
        if (gd->par < 0 || gd->par >= TRIPI_NPU_MAX_SLOTS || gd->n_jobs == 0 ||
            (uint64_t)gd->job_first + (uint64_t)gd->n_jobs > (uint64_t)hdr.n_jobs) {
            set_err(err_buf, err_cap, "graph[%u] invalid par=%d job range", i, gd->par);
            return -23;
        }
        int li = -1;
        for (uint32_t k = 0; k < hdr.n_ladder; k++) {
            if (hdr.s_ladder[k] == gd->s_bucket) { li = (int)k; break; }
        }
        if (li >= 0) {
            if (seen[gd->par][li]) {
                set_err(err_buf, err_cap, "duplicate graph for par=%d s_bucket=%d", gd->par, gd->s_bucket);
                return -24;
            }
            seen[gd->par][li] = true;
        }
    }
    for (int p = 0; p < TRIPI_NPU_MAX_SLOTS; p++) {
        for (uint32_t k = 0; k < hdr.n_ladder; k++) {
            if (!seen[p][k]) {
                set_err(err_buf, err_cap, "missing graph coverage for par=%d s_bucket=%d", p, hdr.s_ladder[k]);
                return -25;
            }
        }
    }

    if (out_hdr) *out_hdr = hdr;
    return 0;
}

static int npu_moe_stat_weights(const char *npu_cache_dir, const TriPiNpuBundleHeader *hdr,
                                char *err_buf, size_t err_cap) {
    for (int l = 0; l < hdr->nl; l++) {
        const char *kinds[3] = { "gate", "up", "down" };
        uint64_t    wants[3] = { hdr->sz_gate, hdr->sz_up, hdr->sz_down };
        for (int k = 0; k < 3; k++) {
            char wp[1024];
            snprintf(wp, sizeof(wp), "%s/L%d_%s.bin", npu_cache_dir, l, kinds[k]);
            struct stat wst;
            if (stat(wp, &wst) != 0 || wst.st_size < 0 || (uint64_t)wst.st_size != wants[k]) {
                set_err(err_buf, err_cap, "weight file %s missing or size mismatch (want %llu)",
                        wp, (unsigned long long)wants[k]);
                return -26;
            }
        }
    }
    return 0;
}

int tripi_npu_validate_dir(const char *npu_cache_dir,
                           TriPiNpuBundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    if (!npu_cache_dir || !npu_cache_dir[0]) {
        set_err(err_buf, err_cap, "empty npu_cache_dir");
        return -1;
    }
    char bundle_path[1024];
    snprintf(bundle_path, sizeof(bundle_path), "%s/tripi_moe.tnpu", npu_cache_dir);
    int bfd = open(bundle_path, O_RDONLY);
    if (bfd < 0) {
        set_err(err_buf, err_cap, "bundle not found: %s", bundle_path);
        return -1;
    }
    struct stat st;
    if (fstat(bfd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiNpuBundleHeader)) {
        close(bfd);
        set_err(err_buf, err_cap, "invalid bundle file size: %s", bundle_path);
        return -2;
    }
    uint8_t *bdata = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, bfd, 0);
    close(bfd);
    if (bdata == MAP_FAILED) {
        set_err(err_buf, err_cap, "mmap failed: %s", bundle_path);
        return -3;
    }
    TriPiNpuBundleHeader hdr;
    int rc = tripi_npu_validate_buffer(bdata, (size_t)st.st_size, &hdr, err_buf, err_cap);
    munmap(bdata, (size_t)st.st_size);
    if (rc != 0) return rc;

    rc = npu_moe_stat_weights(npu_cache_dir, &hdr, err_buf, err_cap);
    if (rc != 0) return rc;
    if (out_hdr) *out_hdr = hdr;
    return 0;
}

int tripi_npu_graph_abi_fingerprint(const uint8_t *data, size_t file_size, char out_hex[65]) {
    TriPiNpuBundleHeader hdr;
    if (tripi_npu_validate_buffer(data, file_size, &hdr, NULL, 0) != 0 || !out_hex) return -1;
    /* Canonical Graph ABI digest: independent of hdr.nl so variable-layer reuse validates cleanly */
    TriPiNpuBundleHeader canon = hdr;
    canon.nl = 0;
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    tripi_sha256_update(&ctx, "TRIPI_TNPU0001_ABI_V1", 21);
    tripi_sha256_update(&ctx, &canon, sizeof(canon));
    tripi_sha256_update(&ctx, data + sizeof(TriPiNpuBundleHeader), file_size - sizeof(TriPiNpuBundleHeader));
    uint8_t dig[TRIPI_SHA256_BYTES];
    tripi_sha256_final(&ctx, dig);
    tripi_sha256_hex(dig, out_hex);
    return 0;
}

/* ============================================================================
 * Public Lifecycle & Execution API
 * ============================================================================ */
TriPiNpuMoe *tripi_npu_moe_open(const char *npu_cache_dir, int split_e_override) {
    if (!npu_cache_dir || !npu_cache_dir[0]) return NULL;
    double t0 = mono_sec();

    /* Single mmap + single validation pass (eliminates redundant triple mmap/validate in F19) */
    TriPiNpuBundleHeader hdr;
    char verr[256];
    verr[0] = '\0';
    char bundle_path[1024];
    snprintf(bundle_path, sizeof(bundle_path), "%s/tripi_moe.tnpu", npu_cache_dir);
    int bfd = open(bundle_path, O_RDONLY);
    if (bfd < 0) {
        fprintf(stderr, "[tripi_npu] preflight validation failed (%s): bundle not found\n", npu_cache_dir);
        return NULL;
    }
    struct stat st;
    if (fstat(bfd, &st) != 0 || (size_t)st.st_size < sizeof(TriPiNpuBundleHeader)) {
        close(bfd);
        return NULL;
    }
    uint8_t *bdata = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, bfd, 0);
    close(bfd);
    if (bdata == MAP_FAILED) return NULL;

    if (tripi_npu_validate_buffer(bdata, (size_t)st.st_size, &hdr, verr, sizeof(verr)) != 0) {
        fprintf(stderr, "[tripi_npu] mapped bundle validation failed (%s): %s\n", npu_cache_dir, verr);
        munmap(bdata, (size_t)st.st_size);
        return NULL;
    }
    if (npu_moe_stat_weights(npu_cache_dir, &hdr, verr, sizeof(verr)) != 0) {
        fprintf(stderr, "[tripi_npu] preflight validation failed (%s): %s\n", npu_cache_dir, verr);
        munmap(bdata, (size_t)st.st_size);
        return NULL;
    }
    if (split_e_override > 0 && split_e_override != hdr.split_e) {
        fprintf(stderr, "[tripi_npu] note: bundle compiled for split_e=%d (requested %d)\n",
                hdr.split_e, split_e_override);
    }

    TriPiNpuMoe *npu = (TriPiNpuMoe *)calloc(1, sizeof(TriPiNpuMoe));
    if (!npu) { munmap(bdata, (size_t)st.st_size); return NULL; }
    npu->fd              = -1;
    npu->dma_lat_fd      = -1;
    npu->hdr             = hdr;
    npu->next_job_id     = 0x4660000ULL;
    npu->use_wait_status = true;
    npu->slot_layer[0]   = -1;
    npu->slot_layer[1]   = -1;
    pthread_mutex_init(&npu->mu, NULL);
    pthread_cond_init(&npu->cv_go, NULL);
    pthread_cond_init(&npu->cv_done, NULL);

    /* Hold /dev/cpu_dma_latency=0 if accessible */
    int lfd = open("/dev/cpu_dma_latency", O_WRONLY);
    if (lfd >= 0) {
        int32_t zero = 0;
        if (write(lfd, &zero, sizeof(zero)) == (ssize_t)sizeof(zero)) {
            npu->dma_lat_fd = lfd;
        } else {
            close(lfd);
        }
    }

    npu->fd = open("/dev/aipu", O_RDWR);
    if (npu->fd < 0) {
        fprintf(stderr, "[tripi_npu] open(/dev/aipu) failed: %s\n", strerror(errno));
        goto fail;
    }

    struct aipu_cap cap;
    memset(&cap, 0, sizeof(cap));
    if (xioctl(npu->fd, AIPU_IOCTL_QUERY_CAP, &cap) < 0) {
        fprintf(stderr, "[tripi_npu] QUERY_CAP failed: %s\n", strerror(errno));
        goto fail;
    }
    if (cap.partition_cap.version != AIPU_ISA_VERSION_ZHOUYI_V3) {
        fprintf(stderr, "[tripi_npu] unsupported AIPU ISA version %u\n", cap.partition_cap.version);
        goto fail;
    }
    npu->asid_cnt = cap.asid_cnt;
    for (int i = 0; i < 4; i++) npu->asid_base[i] = cap.asid_base[i];
    npu->asid0       = cap.asid_base[0];
    npu->isa_version = cap.partition_cap.version;

    int gid = 0;
    if (xioctl(npu->fd, AIPU_IOCTL_ALLOC_GRID_ID, &gid) < 0) {
        fprintf(stderr, "[tripi_npu] ALLOC_GRID_ID failed: %s\n", strerror(errno));
        goto fail;
    }
    npu->grid_id = (uint32_t)gid;

    /* 1. Allocate 2 ping-pong SMMU slots and validate ASID0 aperture */
    for (int s = 0; s < TRIPI_NPU_MAX_SLOTS; s++) {
        struct aipu_slot_req sr;
        memset(&sr, 0, sizeof(sr));
        sr.bytes = hdr.pack_bytes;
        if (xioctl(npu->fd, AIPU_IOCTL_SLOT_ALLOC, &sr) < 0) {
            fprintf(stderr, "[tripi_npu] SLOT_ALLOC(%llu) failed: %s\n",
                    (unsigned long long)hdr.pack_bytes, strerror(errno));
            goto fail;
        }
        if (!npu_pa_in_asid0(npu, sr.pa, hdr.pack_bytes)) {
            fprintf(stderr, "[tripi_npu] SLOT[%d] PA=0x%llx + %llu outside ASID0 aperture\n",
                    s, (unsigned long long)sr.pa, (unsigned long long)hdr.pack_bytes);
            __u64 sid = sr.id;
            xioctl(npu->fd, AIPU_IOCTL_SLOT_FREE, &sid);
            goto fail;
        }
        npu->slots[s].id       = sr.id;
        npu->slots[s].pa       = sr.pa;
        npu->slots[s].dev_addr = (uint32_t)(sr.pa - npu->asid0);
    }

    /* 2. Allocate nl weight buffers & load L{l}_{gate,up,down}.bin in parallel (4 threads) */
    npu->wbufs   = (NpuWbuf *)calloc((size_t)hdr.nl, sizeof(NpuWbuf));
    npu->n_wbufs = hdr.nl;
    if (!npu->wbufs) goto fail;
    for (int l = 0; l < hdr.nl; l++) {
        struct aipu_wbuf_req wr;
        memset(&wr, 0, sizeof(wr));
        wr.bytes = hdr.pack_bytes;
        if (xioctl(npu->fd, AIPU_IOCTL_WBUF_ALLOC, &wr) < 0) {
            fprintf(stderr, "[tripi_npu] WBUF_ALLOC(L%d) failed: %s\n", l, strerror(errno));
            goto fail;
        }
        void *va = mmap(NULL, (size_t)hdr.pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                        npu->fd, (off_t)(wr.mmap_offset | AIPU_WBUF_MMAP_CACHED));
        if (va == MAP_FAILED) {
            va = mmap(NULL, (size_t)hdr.pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                      npu->fd, (off_t)wr.mmap_offset);
        }
        if (va == MAP_FAILED) {
            fprintf(stderr, "[tripi_npu] mmap(WBUF L%d) failed: %s\n", l, strerror(errno));
            __u64 wid = wr.id;
            xioctl(npu->fd, AIPU_IOCTL_WBUF_FREE, &wid);
            goto fail;
        }
        npu->wbufs[l].id    = wr.id;
        npu->wbufs[l].va    = va;
        npu->wbufs[l].bytes = hdr.pack_bytes;
        npu->stats.wbuf_physical_bytes += hdr.pack_bytes;
    }

    {
        WbufLoadCtx lctx;
        memset(&lctx, 0, sizeof(lctx));
        lctx.npu = npu;
        lctx.dir = npu_cache_dir;
        pthread_mutex_init(&lctx.mu, NULL);
        pthread_t th[4];
        for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, wbuf_loader_thread, &lctx);
        for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
        pthread_mutex_destroy(&lctx.mu);
        if (lctx.err != 0) goto fail;
        /* Unmap cached wbuf VAs right after loading so WBUF_FREE succeeds cleanly on close
         * AND clean cache lines flush to DDR for SMMU reads! */
        for (int l = 0; l < hdr.nl; l++) {
            munmap(npu->wbufs[l].va, (size_t)npu->wbufs[l].bytes);
            npu->wbufs[l].va = NULL;
        }
    }

    /* 3. Allocate all DMA buffers from .tnpu table and populate init data */
    const TriPiNpuBufDesc   *bdescs = (const TriPiNpuBufDesc   *)(bdata + hdr.off_bufs);
    const TriPiNpuReloc     *relocs = (const TriPiNpuReloc     *)(bdata + hdr.off_relocs);
    const TriPiNpuGraphDesc *graphs = (const TriPiNpuGraphDesc *)(bdata + hdr.off_graphs);
    const TriPiNpuJobDesc   *jobs   = (const TriPiNpuJobDesc   *)(bdata + hdr.off_jobs);
    const uint8_t           *pay    = bdata + hdr.off_payload;

    npu->n_bufs   = hdr.n_bufs;
    npu->bufs     = (NpuBuf *)calloc(hdr.n_bufs, sizeof(NpuBuf));
    npu->n_graphs = hdr.n_graphs;
    npu->graphs   = (TriPiNpuGraphDesc *)malloc(hdr.n_graphs * sizeof(TriPiNpuGraphDesc));
    npu->n_jobs   = hdr.n_jobs;
    npu->jobs     = (TriPiNpuJobDesc *)malloc(hdr.n_jobs * sizeof(TriPiNpuJobDesc));
    if (!npu->bufs || !npu->graphs || !npu->jobs) goto fail;
    memcpy(npu->graphs, graphs, hdr.n_graphs * sizeof(TriPiNpuGraphDesc));
    memcpy(npu->jobs,   jobs,   hdr.n_jobs   * sizeof(TriPiNpuJobDesc));

    for (uint32_t i = 0; i < hdr.n_bufs; i++) {
        bool is_gm = (bdescs[i].flags & TRIPI_NPU_BFLAG_GM_WINDOW) != 0;
        if (npu_req_buf(npu, bdescs[i].nbytes, bdescs[i].data_type, is_gm, &npu->bufs[i]) != 0) {
            goto fail;
        }
        if ((bdescs[i].flags & TRIPI_NPU_BFLAG_HAS_INIT) && bdescs[i].init_len > 0) {
            memcpy(npu->bufs[i].va, pay + bdescs[i].init_off, (size_t)bdescs[i].init_len);
            if (bdescs[i].init_len < bdescs[i].nbytes) {
                memset(npu->bufs[i].va + bdescs[i].init_len, 0,
                       (size_t)(bdescs[i].nbytes - bdescs[i].init_len));
            }
        } else {
            memset(npu->bufs[i].va, 0, (size_t)bdescs[i].nbytes);
        }
        {
            struct aipu_buf_desc cdesc = npu->bufs[i].desc;
            (void)xioctl(npu->fd, AIPU_IOCTL_BUF_CACHE_INVALID, &cdesc);
        }
    }

    /* 4. Apply every exact relocation */
    for (uint32_t r = 0; r < hdr.n_relocs; r++) {
        const TriPiNpuReloc *rl = &relocs[r];
        if (rl->dst_bid >= npu->n_bufs) goto fail;
        uint8_t *dst = npu->bufs[rl->dst_bid].va + rl->dst_off;
        switch (rl->src_kind) {
            case TRIPI_NPU_RELOC_BUF_ASID0_U32: {
                if (rl->src_id >= npu->n_bufs) goto fail;
                uint32_t v = (uint32_t)((int64_t)npu->bufs[rl->src_id].dev_addr + rl->addend);
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_NPU_RELOC_SLOT_ASID0_U32: {
                if (rl->src_id >= TRIPI_NPU_MAX_SLOTS) goto fail;
                uint32_t v = (uint32_t)((int64_t)npu->slots[rl->src_id].dev_addr + rl->addend);
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_NPU_RELOC_GRID_ASID01_64: {
                uint64_t a0 = npu->asid0 | AIPU_ASID_RD | AIPU_ASID_WR;
                uint64_t a1 = (npu->asid0 + (uint64_t)rl->addend) | AIPU_ASID_RD | AIPU_ASID_WR;
                memcpy(dst,     &a0, 8);
                memcpy(dst + 8, &a1, 8);
                break;
            }
            case TRIPI_NPU_RELOC_GRID_GM_PA_64: {
                if (rl->src_id >= npu->n_bufs) goto fail;
                uint64_t pa = (uint64_t)((int64_t)npu->bufs[rl->src_id].pa + rl->addend);
                memcpy(dst, &pa, 8);
                break;
            }
            case TRIPI_NPU_RELOC_GRID_ID_HI16: {
                uint32_t v = npu->grid_id << 16;
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_NPU_RELOC_TASK_GRID_ID16: {
                uint16_t v = (uint16_t)npu->grid_id;
                memcpy(dst, &v, 2);
                break;
            }
            default:
                fprintf(stderr, "[tripi_npu] unknown reloc kind %u\n", rl->src_kind);
                goto fail;
        }
    }

    munmap(bdata, (size_t)st.st_size);
    bdata = NULL;

    /* 5. Run one-time SYNC_TO_GM preload job so on-chip GM holds the text arena! */
    double gm_preload_s = 0.0;
    if (hdr.gm_text_pages > 0 && hdr.preload_tcb_bid >= 0 && hdr.preload_ntasks > 0) {
        double t_gm0 = mono_sec();
        if (npu_submit_and_wait_job(npu, (uint32_t)hdr.preload_tcb_bid,
                                    hdr.preload_tcb_off, hdr.preload_ntasks) != 0) {
            fprintf(stderr, "[tripi_npu] SYNC_TO_GM preload job failed\n");
            goto fail;
        }
        gm_preload_s = mono_sec() - t_gm0;
    }

    /* 6. Launch persistent cpu0-pinned worker */
    if (pthread_create(&npu->worker, NULL, npu_worker_loop, npu) != 0) goto fail;
    npu->worker_started = true;

    /* 7. Populate info & host VA bridge */
    TriPiNpuMoeInfo *in = &npu->info;
    memset(in, 0, sizeof(*in));
    in->nl       = hdr.nl;
    in->H        = hdr.H;
    in->FF       = hdr.FF;
    in->NE       = hdr.NE;
    in->TOPK     = hdr.TOPK;
    in->split_e  = hdr.split_e;
    in->S_gu     = hdr.S_gu;
    in->S_dn     = hdr.S_dn;
    in->chunk_m  = hdr.chunk_m;
    in->rb       = hdr.rb;
    in->er       = hdr.er;
    in->smax     = hdr.smax;
    in->zero_row = hdr.zero_row;
    in->n_ladder = (int32_t)hdr.n_ladder;
    for (uint32_t i = 0; i < hdr.n_ladder && i < TRIPI_NPU_MAX_LADDER; i++) {
        in->s_ladder[i] = hdr.s_ladder[i];
    }
    in->va_hin  = npu->bufs[hdr.bid_h_in].va;
    in->gm_preload_s = gm_preload_s;
    in->va_dout = npu->bufs[hdr.bid_delta_out].va;
    in->va_tok  = npu->bufs[hdr.bid_tok].va;
    in->va_sg   = npu->bufs[hdr.bid_sel_gu].va;
    in->va_sd   = npu->bufs[hdr.bid_sel_dn].va;
    in->va_ent  = npu->bufs[hdr.bid_ent].va;
    in->va_wrow = npu->bufs[hdr.bid_wrow].va;
    in->wbuf_gb = ((double)hdr.nl * (double)hdr.pack_bytes) / 1e9;
    in->load_s  = mono_sec() - t0;

    fprintf(stderr,
            "[tripi_npu] Pure-C /dev/aipu Zhouyi V3 ready (split_e=%d/%d, FF=%d, bufs=%u, "
            "graphs=%u, gm_pages=%u, %.2f GB pinned) in %.2fs\n",
            in->split_e, in->NE, in->FF, npu->n_bufs, npu->n_graphs,
            hdr.gm_text_pages, in->wbuf_gb, in->load_s);
    return npu;

fail:
    if (bdata && bdata != MAP_FAILED) munmap(bdata, (size_t)st.st_size);
    tripi_npu_moe_close(npu);
    return NULL;
}

void tripi_npu_moe_close(TriPiNpuMoe *npu) {
    if (!npu) return;
    if (npu->worker_started) {
        pthread_mutex_lock(&npu->mu);
        while (npu->busy) pthread_cond_wait(&npu->cv_done, &npu->mu);
        npu->task_kind = WTASK_STOP;
        npu->busy      = true;
        pthread_cond_signal(&npu->cv_go);
        pthread_mutex_unlock(&npu->mu);
        pthread_join(npu->worker, NULL);
        npu->worker_started = false;
    }
    if (npu->fd >= 0) {
        if (npu->dma_uncertain) {
            fprintf(stderr, "[tripi_npu] warning: skipping DMA buffer free on uncertain/timed-out runner\n");
        } else {
            for (uint32_t i = 0; i < npu->n_bufs; i++) npu_free_buf(npu, &npu->bufs[i]);
            for (int s = 0; s < TRIPI_NPU_MAX_SLOTS; s++) {
                if (npu->slots[s].id) {
                    __u64 sid = npu->slots[s].id;
                    xioctl(npu->fd, AIPU_IOCTL_SLOT_FREE, &sid);
                }
            }
            if (npu->wbufs) {
                for (int l = 0; l < npu->n_wbufs; l++) {
                    if (npu->wbufs[l].va) munmap(npu->wbufs[l].va, (size_t)npu->wbufs[l].bytes);
                    if (npu->wbufs[l].id) {
                        __u64 wid = npu->wbufs[l].id;
                        xioctl(npu->fd, AIPU_IOCTL_WBUF_FREE, &wid);
                    }
                }
            }
        }
        close(npu->fd);
    }
    if (npu->dma_lat_fd >= 0) close(npu->dma_lat_fd);
    free(npu->bufs);
    free(npu->graphs);
    free(npu->jobs);
    free(npu->wbufs);
    pthread_mutex_destroy(&npu->mu);
    pthread_cond_destroy(&npu->cv_go);
    pthread_cond_destroy(&npu->cv_done);
    free(npu);
}

void tripi_npu_moe_info(const TriPiNpuMoe *npu, TriPiNpuMoeInfo *out) {
    if (!npu || !out) return;
    *out = npu->info;
}

void tripi_npu_moe_stats(const TriPiNpuMoe *npu, TriPiNpuMoeStats *out) {
    if (!npu || !out) return;
    *out = npu->stats;
}

void tripi_npu_moe_reset_stats(TriPiNpuMoe *npu) {
    if (!npu) return;
    npu->stats.jobs_submitted = 0;
    npu->stats.jobs_completed = 0;
    npu->stats.slot_maps      = 0;
    npu->stats.total_exec_s   = 0.0;
    npu->stats.total_map_s    = 0.0;
}

int tripi_npu_moe_pick_bucket(const TriPiNpuMoe *npu, int s_need) {
    if (!npu || s_need < 0) return -1;
    for (int i = 0; i < npu->info.n_ladder; i++) {
        if (s_need <= npu->info.s_ladder[i]) return npu->info.s_ladder[i];
    }
    return -1;
}

int tripi_npu_moe_is_quarantined(const TriPiNpuMoe *npu) {
    if (!npu) return 1;
    return npu->quarantined ? 1 : 0;
}

int tripi_npu_moe_last_error(const TriPiNpuMoe *npu) {
    if (!npu) return -1;
    return npu->sticky_err;
}

int tripi_npu_moe_prefetch_async(TriPiNpuMoe *npu, int layer) {
    if (!npu || layer < 0 || layer >= npu->hdr.nl) return 0;
    if (npu->quarantined) return -2;
    if (npu_join_worker(npu, NULL) != 0) return -2;
    if (npu->quarantined) return -2;
    if (npu->slot_layer[layer % TRIPI_NPU_MAX_SLOTS] == layer) return 0;
    pthread_mutex_lock(&npu->mu);
    npu->task_kind   = WTASK_MAP;
    npu->task_layer  = layer;
    npu->task_bucket = 0;
    npu->busy        = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

int tripi_npu_moe_submit_async(TriPiNpuMoe *npu, int layer, int s_bucket) {
    if (!npu || layer < 0 || layer >= npu->hdr.nl || s_bucket <= 0) return -1;
    if (npu->quarantined) return -2;
    if (npu_join_worker(npu, NULL) != 0) return -2;
    if (npu->quarantined) return -2;
    pthread_mutex_lock(&npu->mu);
    npu->task_kind   = WTASK_RUN;
    npu->task_layer  = layer;
    npu->task_bucket = s_bucket;
    npu->busy        = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

double tripi_npu_moe_wait(TriPiNpuMoe *npu) {
    if (!npu) return -1.0;
    double dt = 0.0;
    if (npu_join_worker(npu, &dt) != 0) return -1.0;
    if (npu->quarantined) return -1.0;
    return dt;
}

/* ============================================================================
 * Shared Low-Level /dev/aipu Helpers for TNPU0002 (Dense-27B) & TNPU0003 (Gemma-4)
 * ============================================================================ */
typedef struct {
    uint64_t wid;
    uint64_t sid;
    uint64_t pa;
    uint64_t bytes;
    void    *va;
    bool     mapped;
} NpuPinnedChunk;

typedef struct {
    int             fd;
    int             dma_lat_fd;
    uint64_t        asid0;
    uint32_t        isa_version;
    uint32_t        grid_id;
    uint64_t        next_job_id;
    bool            use_wait_status;
    bool            dma_uncertain;
    bool            quarantined;
    int             sticky_err;
    NpuBuf         *bufs;
    uint32_t        n_bufs;
    NpuSlot         slots[TRIPI_NPU_MAX_SLOTS];
    int             slot_layer[TRIPI_NPU_MAX_SLOTS];
    uint64_t        slot_bytes;
    NpuWbuf        *wbufs;
    int             n_wbufs;
    NpuPinnedChunk *pinned;
    uint32_t        n_pinned;
    TriPiNpuMoeStats stats;
} NpuDev;

static bool dev_pa_in_asid0(const NpuDev *d, uint64_t pa, uint64_t bytes) {
    if (pa < d->asid0 || bytes == 0) return false;
    uint64_t off = pa - d->asid0;
    return (off < 0x100000000ULL) && (bytes <= 0x100000000ULL - off);
}

static int dev_open_aipu(NpuDev *d, char *err_buf, size_t err_cap) {
    d->fd = -1;
    d->dma_lat_fd = -1;
    d->next_job_id = 0x5660000ULL;
    d->use_wait_status = true;
    d->slot_layer[0] = -1;
    d->slot_layer[1] = -1;

    int lfd = open("/dev/cpu_dma_latency", O_WRONLY);
    if (lfd >= 0) {
        int32_t zero = 0;
        if (write(lfd, &zero, sizeof(zero)) == (ssize_t)sizeof(zero)) d->dma_lat_fd = lfd;
        else close(lfd);
    }

    d->fd = open("/dev/aipu", O_RDWR);
    if (d->fd < 0) { set_err(err_buf, err_cap, "open(/dev/aipu) failed: %s", strerror(errno)); return -1; }
    struct aipu_cap cap;
    memset(&cap, 0, sizeof(cap));
    if (xioctl(d->fd, AIPU_IOCTL_QUERY_CAP, &cap) < 0) {
        set_err(err_buf, err_cap, "QUERY_CAP failed: %s", strerror(errno));
        return -1;
    }
    if (cap.partition_cap.version != AIPU_ISA_VERSION_ZHOUYI_V3) {
        set_err(err_buf, err_cap, "unsupported AIPU ISA version %u", cap.partition_cap.version);
        return -1;
    }
    d->asid0 = cap.asid_base[0];
    d->isa_version = cap.partition_cap.version;
    int gid = 0;
    if (xioctl(d->fd, AIPU_IOCTL_ALLOC_GRID_ID, &gid) < 0) {
        set_err(err_buf, err_cap, "ALLOC_GRID_ID failed: %s", strerror(errno));
        return -1;
    }
    d->grid_id = (uint32_t)gid;
    return 0;
}

static void dev_cache_invalidate(NpuDev *d, uint32_t bid) {
    if (!d || d->fd < 0 || bid >= d->n_bufs || !d->bufs[bid].raw_va) return;
    struct aipu_buf_desc desc = d->bufs[bid].desc;
    (void)xioctl(d->fd, AIPU_IOCTL_BUF_CACHE_INVALID, &desc);
}

static int dev_req_buf(NpuDev *d, uint64_t nbytes, uint32_t data_type, bool is_gm, NpuBuf *out) {
    memset(out, 0, sizeof(*out));
    uint64_t req_bytes = is_gm ? mapped_extent(2u * TRIPI_GM_WINDOW) : mapped_extent(nbytes + 16ULL);
    struct aipu_buf_request rq;
    memset(&rq, 0, sizeof(rq));
    rq.bytes = req_bytes;
    rq.align_in_page = 1;
    rq.data_type = data_type;
    if (xioctl(d->fd, AIPU_IOCTL_REQ_BUF, &rq) < 0) return -1;
    if (rq.desc.bytes == 0 || rq.desc.pa == 0 || !dev_pa_in_asid0(d, rq.desc.pa, rq.desc.bytes)) {
        if (rq.desc.bytes > 0) xioctl(d->fd, AIPU_IOCTL_FREE_BUF, &rq.desc);
        return -1;
    }
    void *va = mmap(NULL, (size_t)rq.desc.bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                    d->fd, (off_t)rq.desc.dev_offset);
    if (va == MAP_FAILED) { xioctl(d->fd, AIPU_IOCTL_FREE_BUF, &rq.desc); return -1; }
    out->desc = rq.desc;
    out->raw_va = va;
    out->nbytes = nbytes;
    if (is_gm) {
        uint64_t aligned_pa = (rq.desc.pa + TRIPI_GM_WINDOW - 1u) & ~(uint64_t)(TRIPI_GM_WINDOW - 1u);
        uint64_t off = aligned_pa - rq.desc.pa;
        if (off + TRIPI_GM_WINDOW > rq.desc.bytes || !dev_pa_in_asid0(d, aligned_pa, TRIPI_GM_WINDOW)) {
            munmap(va, (size_t)rq.desc.bytes);
            xioctl(d->fd, AIPU_IOCTL_FREE_BUF, &rq.desc);
            return -1;
        }
        out->pa = aligned_pa;
        out->va = (uint8_t *)va + off;
        out->dev_addr = (uint32_t)(aligned_pa - d->asid0);
        d->stats.gm_window_bytes += rq.desc.bytes;
    } else {
        out->pa = rq.desc.pa;
        out->va = (uint8_t *)va;
        out->dev_addr = (uint32_t)(rq.desc.pa - d->asid0);
    }
    d->stats.dma_physical_bytes += rq.desc.bytes;
    return 0;
}

static void dev_close_aipu(NpuDev *d) {
    if (d->fd >= 0) {
        if (d->dma_uncertain) {
            fprintf(stderr, "[tripi_npu] warning: skipping DMA buffer free on uncertain runner\n");
        } else {
            for (uint32_t i = 0; i < d->n_bufs; i++) {
                if (d->bufs[i].raw_va) {
                    munmap(d->bufs[i].raw_va, (size_t)d->bufs[i].desc.bytes);
                    xioctl(d->fd, AIPU_IOCTL_FREE_BUF, &d->bufs[i].desc);
                }
            }
            for (int s = 0; s < TRIPI_NPU_MAX_SLOTS; s++) {
                if (d->slots[s].id) { __u64 sid = d->slots[s].id; xioctl(d->fd, AIPU_IOCTL_SLOT_FREE, &sid); }
            }
            if (d->wbufs) {
                for (int l = 0; l < d->n_wbufs; l++) {
                    if (d->wbufs[l].va) munmap(d->wbufs[l].va, (size_t)d->wbufs[l].bytes);
                    if (d->wbufs[l].id) { __u64 wid = d->wbufs[l].id; xioctl(d->fd, AIPU_IOCTL_WBUF_FREE, &wid); }
                }
            }
            if (d->pinned) {
                for (uint32_t i = 0; i < d->n_pinned; i++) {
                    if (d->pinned[i].sid) { __u64 sid = d->pinned[i].sid; xioctl(d->fd, AIPU_IOCTL_SLOT_FREE, &sid); }
                }
                for (uint32_t i = 0; i < d->n_pinned; i++) {
                    if (d->pinned[i].va) munmap(d->pinned[i].va, (size_t)d->pinned[i].bytes);
                    if (d->pinned[i].wid) { __u64 wid = d->pinned[i].wid; xioctl(d->fd, AIPU_IOCTL_WBUF_FREE, &wid); }
                }
            }
        }
        close(d->fd);
        d->fd = -1;
    }
    if (d->dma_lat_fd >= 0) { close(d->dma_lat_fd); d->dma_lat_fd = -1; }
    free(d->bufs);   d->bufs = NULL;   d->n_bufs = 0;
    free(d->wbufs);  d->wbufs = NULL;  d->n_wbufs = 0;
    free(d->pinned); d->pinned = NULL; d->n_pinned = 0;
}

static bool ext_fname_safe(const uint8_t *p, uint64_t len) {
    if (!p || len < 2 || len > 64 || p[len - 1] != '\0') return false;
    for (uint64_t i = 0; i + 1 < len; i++) {
        uint8_t c = p[i];
        if (c == '/' || c == '\\' || c == '\0') return false;
        if (c == '.' && i + 2 < len && p[i + 1] == '.') return false;
    }
    return true;
}

typedef struct {
    NpuDev                *d;
    const TriPiNpuBufDesc *bdescs;
    uint32_t               n_bufs;
    const uint8_t         *pay;
    const char            *cache_dir;
    uint32_t               next_i;
    pthread_mutex_t        mu;
    int                    err;
} ExtBufLoadCtx;

static void *ext_buf_loader(void *arg) {
    ExtBufLoadCtx *ctx = (ExtBufLoadCtx *)arg;
    for (;;) {
        uint32_t idx = 0;
        pthread_mutex_lock(&ctx->mu);
        while (ctx->next_i < ctx->n_bufs && !(ctx->bdescs[ctx->next_i].flags & TRIPI_NPU_BFLAG_EXT_FILE)) {
            ctx->next_i++;
        }
        if (ctx->err != 0 || ctx->next_i >= ctx->n_bufs) {
            pthread_mutex_unlock(&ctx->mu);
            return NULL;
        }
        idx = ctx->next_i++;
        pthread_mutex_unlock(&ctx->mu);

        const TriPiNpuBufDesc *bd = &ctx->bdescs[idx];
        const char *fname = (const char *)(ctx->pay + bd->init_off);
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", ctx->cache_dir, fname);
        if (pread_exact(path, ctx->d->bufs[idx].va, (size_t)bd->nbytes) != 0) {
            fprintf(stderr, "[tripi_npu] failed reading external DMA weight %s (%llu B)\n",
                    path, (unsigned long long)bd->nbytes);
            pthread_mutex_lock(&ctx->mu);
            ctx->err = -1;
            pthread_mutex_unlock(&ctx->mu);
            return NULL;
        }
        dev_cache_invalidate(ctx->d, idx);
    }
}

static int dev_alloc_pinned_chunk(NpuDev *d, uint64_t bytes, NpuPinnedChunk *out) {
    memset(out, 0, sizeof(*out));
    uint64_t chunk_sz = (bytes + 0x1FFFFFULL) & ~0x1FFFFFULL;
    if (chunk_sz == 0) chunk_sz = 0x200000ULL;
    struct aipu_wbuf_req wr;
    memset(&wr, 0, sizeof(wr));
    wr.bytes = chunk_sz;
    if (xioctl(d->fd, AIPU_IOCTL_WBUF_ALLOC, &wr) < 0) {
        fprintf(stderr, "[tripi_npu] pinned WBUF_ALLOC(%llu B) failed: %s\n",
                (unsigned long long)chunk_sz, strerror(errno));
        return -1;
    }
    void *va = mmap(NULL, (size_t)chunk_sz, PROT_READ | PROT_WRITE, MAP_SHARED,
                    d->fd, (off_t)wr.mmap_offset);
    if (va == MAP_FAILED) {
        __u64 wid = wr.id;
        xioctl(d->fd, AIPU_IOCTL_WBUF_FREE, &wid);
        return -1;
    }
    struct aipu_slot_req sr;
    memset(&sr, 0, sizeof(sr));
    sr.bytes = chunk_sz;
    if (xioctl(d->fd, AIPU_IOCTL_SLOT_ALLOC, &sr) < 0 ||
        !dev_pa_in_asid0(d, sr.pa, chunk_sz)) {
        fprintf(stderr, "[tripi_npu] pinned SLOT_ALLOC(%llu B) failed: %s\n",
                (unsigned long long)chunk_sz, strerror(errno));
        if (sr.id) { __u64 sid = sr.id; xioctl(d->fd, AIPU_IOCTL_SLOT_FREE, &sid); }
        munmap(va, (size_t)chunk_sz);
        __u64 wid = wr.id;
        xioctl(d->fd, AIPU_IOCTL_WBUF_FREE, &wid);
        return -1;
    }
    out->wid   = wr.id;
    out->sid   = sr.id;
    out->pa    = sr.pa;
    out->bytes = chunk_sz;
    out->va    = va;
    out->mapped = false;
    d->stats.wbuf_physical_bytes += chunk_sz;
    return 0;
}

static int dev_map_all_pinned(NpuDev *d, bool unmap_va) {
    for (uint32_t i = 0; i < d->n_pinned; i++) {
        if (d->pinned[i].mapped) continue;
        struct aipu_slot_map sm;
        memset(&sm, 0, sizeof(sm));
        sm.slot_id = d->pinned[i].sid;
        sm.wbuf_id = d->pinned[i].wid;
        sm.offset  = 0;
        sm.bytes   = d->pinned[i].bytes;
        if (xioctl(d->fd, AIPU_IOCTL_SLOT_MAP, &sm) < 0) {
            fprintf(stderr, "[tripi_npu] pinned SLOT_MAP(%u) failed: %s\n", i, strerror(errno));
            return -1;
        }
        d->pinned[i].mapped = true;
        if (unmap_va && d->pinned[i].va) {
            uint8_t *lo = (uint8_t *)d->pinned[i].va;
            uint8_t *hi = lo + d->pinned[i].bytes;
            for (uint32_t j = 0; j < d->n_bufs; j++) {
                if (d->bufs[j].va >= lo && d->bufs[j].va < hi) d->bufs[j].va = NULL;
            }
            munmap(d->pinned[i].va, (size_t)d->pinned[i].bytes);
            d->pinned[i].va = NULL;
        }
    }
    return 0;
}

static int dev_alloc_and_reloc_dir(NpuDev *d, const TriPiNpuBufDesc *bdescs, uint32_t n_bufs,
                                   const TriPiNpuReloc *relocs, uint32_t n_relocs,
                                   const uint8_t *pay, const char *cache_dir) {
    d->bufs = (NpuBuf *)calloc(n_bufs, sizeof(NpuBuf));
    if (!d->bufs) return -1;
    d->n_bufs = n_bufs;

    /* 1. Pack all zero-CMA WBUF+SLOT buffers (EXT_FILE & WBUF_PINNED) into <=256 MiB chunks */
    uint32_t *p_bids = (uint32_t *)malloc(n_bufs * sizeof(uint32_t));
    uint64_t *p_offs = (uint64_t *)malloc(n_bufs * sizeof(uint64_t));
    uint32_t *p_cidx = (uint32_t *)malloc(n_bufs * sizeof(uint32_t));
    uint64_t *c_szs  = (uint64_t *)calloc(n_bufs + 1u, sizeof(uint64_t));
    if (!p_bids || !p_offs || !p_cidx || !c_szs) {
        free(p_bids); free(p_offs); free(p_cidx); free(c_szs);
        return -1;
    }
    uint32_t n_pbuf = 0, n_chunks = 0;
    const uint64_t MAX_CHUNK = 256ULL << 20;
    bool has_ext = false;
    for (uint32_t i = 0; i < n_bufs; i++) {
        uint32_t fl = bdescs[i].flags;
        if (!(fl & (TRIPI_NPU_BFLAG_EXT_FILE | TRIPI_NPU_BFLAG_WBUF_PINNED))) continue;
        if (fl & TRIPI_NPU_BFLAG_EXT_FILE) {
            if (!cache_dir) { free(p_bids); free(p_offs); free(p_cidx); free(c_szs); return -1; }
            has_ext = true;
        }
        uint64_t need = (bdescs[i].nbytes + 16ULL + 4095ULL) & ~4095ULL;
        if (n_chunks == 0 || (c_szs[n_chunks - 1] > 0 && c_szs[n_chunks - 1] + need > MAX_CHUNK)) {
            n_chunks++;
        }
        uint32_t ci = n_chunks - 1;
        p_bids[n_pbuf] = i;
        p_cidx[n_pbuf] = ci;
        p_offs[n_pbuf] = c_szs[ci];
        c_szs[ci] += need;
        n_pbuf++;
    }
    if (n_chunks > 0) {
        d->pinned = (NpuPinnedChunk *)calloc(n_chunks, sizeof(NpuPinnedChunk));
        if (!d->pinned) { free(p_bids); free(p_offs); free(p_cidx); free(c_szs); return -1; }
        d->n_pinned = n_chunks;
        for (uint32_t ci = 0; ci < n_chunks; ci++) {
            if (dev_alloc_pinned_chunk(d, c_szs[ci], &d->pinned[ci]) != 0) {
                free(p_bids); free(p_offs); free(p_cidx); free(c_szs);
                return -1;
            }
        }
        for (uint32_t k = 0; k < n_pbuf; k++) {
            uint32_t i  = p_bids[k];
            uint32_t ci = p_cidx[k];
            uint64_t of = p_offs[k];
            d->bufs[i].raw_va   = NULL; /* Owned by d->pinned[ci], NOT REQ_BUF */
            d->bufs[i].va       = (uint8_t *)d->pinned[ci].va + of;
            d->bufs[i].pa       = d->pinned[ci].pa + of;
            d->bufs[i].dev_addr = (uint32_t)(d->bufs[i].pa - d->asid0);
            d->bufs[i].nbytes   = bdescs[i].nbytes;
        }
    }
    free(p_bids); free(p_offs); free(p_cidx); free(c_szs);

    /* 2. Allocate ordinary CMA REQ_BUF buffers */
    for (uint32_t i = 0; i < n_bufs; i++) {
        uint32_t fl = bdescs[i].flags;
        if (fl & (TRIPI_NPU_BFLAG_EXT_FILE | TRIPI_NPU_BFLAG_WBUF_PINNED)) {
            if ((fl & TRIPI_NPU_BFLAG_HAS_INIT) && bdescs[i].init_len > 0 && !(fl & TRIPI_NPU_BFLAG_EXT_FILE)) {
                memcpy(d->bufs[i].va, pay + bdescs[i].init_off, (size_t)bdescs[i].init_len);
            }
            continue;
        }
        bool is_gm = (fl & TRIPI_NPU_BFLAG_GM_WINDOW) != 0;
        if (dev_req_buf(d, bdescs[i].nbytes, bdescs[i].data_type, is_gm, &d->bufs[i]) != 0) return -1;
        if ((fl & TRIPI_NPU_BFLAG_HAS_INIT) && bdescs[i].init_len > 0) {
            memcpy(d->bufs[i].va, pay + bdescs[i].init_off, (size_t)bdescs[i].init_len);
            if (bdescs[i].init_len < bdescs[i].nbytes) {
                memset(d->bufs[i].va + bdescs[i].init_len, 0, (size_t)(bdescs[i].nbytes - bdescs[i].init_len));
            }
        } else {
            memset(d->bufs[i].va, 0, (size_t)bdescs[i].nbytes);
        }
        /* Invalidate cacheable kernel linear-map alias so subsequent host reads of Normal-NC
         * DMA buffers never hit stale clean lines left by page allocation/zeroing (dev.py:160). */
        dev_cache_invalidate(d, i);
    }
    if (has_ext) {
        ExtBufLoadCtx lctx = { d, bdescs, n_bufs, pay, cache_dir, 0, PTHREAD_MUTEX_INITIALIZER, 0 };
        pthread_t th[4];
        for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, ext_buf_loader, &lctx);
        for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
        pthread_mutex_destroy(&lctx.mu);
        if (lctx.err != 0) return -1;
    }
    for (uint32_t r = 0; r < n_relocs; r++) {
        const TriPiNpuReloc *rl = &relocs[r];
        if (rl->dst_bid >= d->n_bufs) return -1;
        uint8_t *dst = d->bufs[rl->dst_bid].va + rl->dst_off;
        switch (rl->src_kind) {
            case TRIPI_NPU_RELOC_BUF_ASID0_U32: {
                if (rl->src_id >= d->n_bufs) return -1;
                uint32_t v = (uint32_t)((int64_t)d->bufs[rl->src_id].dev_addr + rl->addend);
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_NPU_RELOC_SLOT_ASID0_U32: {
                if (rl->src_id >= TRIPI_NPU_MAX_SLOTS) return -1;
                uint32_t v = (uint32_t)((int64_t)d->slots[rl->src_id].dev_addr + rl->addend);
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_NPU_RELOC_GRID_ASID01_64: {
                uint64_t a0 = d->asid0 | AIPU_ASID_RD | AIPU_ASID_WR;
                uint64_t a1 = (d->asid0 + (uint64_t)rl->addend) | AIPU_ASID_RD | AIPU_ASID_WR;
                memcpy(dst, &a0, 8);
                memcpy(dst + 8, &a1, 8);
                break;
            }
            case TRIPI_NPU_RELOC_GRID_GM_PA_64: {
                if (rl->src_id >= d->n_bufs) return -1;
                uint64_t pa = (uint64_t)((int64_t)d->bufs[rl->src_id].pa + rl->addend);
                memcpy(dst, &pa, 8);
                break;
            }
            case TRIPI_NPU_RELOC_GRID_ID_HI16: {
                uint32_t v = d->grid_id << 16;
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_NPU_RELOC_TASK_GRID_ID16: {
                uint16_t v = (uint16_t)d->grid_id;
                memcpy(dst, &v, 2);
                break;
            }
            default: return -1;
        }
    }
    return 0;
}

static int dev_slot_map(NpuDev *d, int layer) {
    int par = layer % TRIPI_NPU_MAX_SLOTS;
    if (d->slot_layer[par] == layer) return 0;
    double t0 = mono_sec();
    struct aipu_slot_map sm;
    memset(&sm, 0, sizeof(sm));
    sm.slot_id = d->slots[par].id;
    sm.wbuf_id = d->wbufs[layer].id;
    sm.offset  = 0;
    sm.bytes   = d->slot_bytes;
    if (xioctl(d->fd, AIPU_IOCTL_SLOT_MAP, &sm) < 0) return -1;
    d->slot_layer[par] = layer;
    d->stats.slot_maps++;
    d->stats.total_map_s += (mono_sec() - t0);
    return 0;
}

static int dev_submit_and_wait(NpuDev *d, uint32_t tcb_bid, uint32_t tcb_off, uint32_t ntasks) {
    if (tcb_bid >= d->n_bufs || ntasks == 0) return -1;
    uint64_t head_pa  = d->bufs[tcb_bid].pa + (uint64_t)tcb_off;
    uint64_t first_pa = head_pa + 3ULL * TRIPI_TCB_LEN;
    uint64_t last_pa  = head_pa + (3ULL + (uint64_t)(ntasks - 1u)) * TRIPI_TCB_LEN;

    struct aipu_job_desc jd;
    memset(&jd, 0, sizeof(jd));
    jd.job_id            = ++d->next_job_id;
    jd.aipu_version      = d->isa_version;
    jd.exec_flag         = AIPU_JOB_EXEC_FLAG_QOS_SLOW | AIPU_JOB_EXEC_FLAG_MULTI_GROUP;
    jd.enable_poll_opt   = 1;
    jd.profile_fd        = -1;
    jd.asid0_base        = d->asid0;
    jd.head_tcb_pa       = head_pa;
    jd.first_task_tcb_pa = first_pa;
    jd.last_task_tcb_pa  = last_pa;
    jd.tail_tcb_pa       = last_pa;

    if (xioctl(d->fd, AIPU_IOCTL_SCHEDULE_JOB, &jd) < 0) {
        fprintf(stderr, "[tripi_npu] dev SCHEDULE_JOB failed: %s (head=0x%llx first=0x%llx last=0x%llx ntasks=%u)\n",
                strerror(errno), (unsigned long long)head_pa, (unsigned long long)first_pa, (unsigned long long)last_pa, ntasks);
        return -1;
    }
    d->stats.jobs_submitted++;

    struct aipu_job_status_desc st[16];
    double deadline = mono_sec() + 10.0;
    for (;;) {
        double rem = deadline - mono_sec();
        if (rem <= 0.0) {
            fprintf(stderr, "[tripi_npu] dev job 0x%llx timed out after 10s\n", (unsigned long long)jd.job_id);
            d->dma_uncertain = true; d->quarantined = true; return -2;
        }
        if (d->use_wait_status) {
            struct aipu_wait_status ws;
            memset(&ws, 0, sizeof(ws));
            ws.job_id     = jd.job_id;
            ws.timeout_ns = (uint64_t)(rem * 1e9);
            ws.statuses   = (uint64_t)(uintptr_t)st;
            ws.max_count  = 16;
            ws.flags      = AIPU_WAIT_FLAG_OF_THIS_THR | AIPU_WAIT_FLAG_BUSY_POLL;
            if (xioctl(d->fd, AIPU_IOCTL_WAIT_STATUS, &ws) == 0) {
                for (uint32_t k = 0; k < ws.completed_count; k++) {
                    if (st[k].state != AIPU_JOB_STATE_DONE) {
                        fprintf(stderr, "[tripi_npu] dev job 0x%llx EXCEPTION state=%u\n",
                                (unsigned long long)st[k].job_id, st[k].state);
                        return -1;
                    }
                    if (st[k].job_id == jd.job_id) { d->stats.jobs_completed++; return 0; }
                }
                continue;
            }
            if (errno == ENOTTY || errno == EINVAL) d->use_wait_status = false;
            else if (errno == ETIMEDOUT || errno == EAGAIN) continue;
            else {
                fprintf(stderr, "[tripi_npu] dev WAIT_STATUS failed: %s\n", strerror(errno));
                return -1;
            }
        }
        struct pollfd pfd = { d->fd, POLLIN | POLLERR, 0 };
        int pr = poll(&pfd, 1, (int)(rem * 1e3) + 1);
        if (pr < 0 && errno == EINTR) continue;
        struct aipu_job_status_query q;
        memset(&q, 0, sizeof(q));
        q.max_cnt = 16; q.of_this_thread = 1; q.status = st;
        if (xioctl(d->fd, AIPU_IOCTL_QUERY_STATUS, &q) < 0) {
            fprintf(stderr, "[tripi_npu] dev QUERY_STATUS failed: %s\n", strerror(errno));
            return -1;
        }
        for (uint32_t k = 0; k < q.poll_cnt; k++) {
            if (st[k].state != AIPU_JOB_STATE_DONE) {
                fprintf(stderr, "[tripi_npu] dev job 0x%llx EXCEPTION state=%u\n",
                        (unsigned long long)st[k].job_id, st[k].state);
                return -1;
            }
            if (st[k].job_id == jd.job_id) { d->stats.jobs_completed++; return 0; }
        }
    }
}

static int validate_common_bufs_relocs_jobs(
    const TriPiNpuBufDesc *bdescs, uint32_t n_bufs,
    const TriPiNpuReloc *relocs, uint32_t n_relocs,
    const TriPiNpuJobDesc *jobs, uint32_t n_jobs,
    uint64_t off_payload, size_t file_size, uint64_t pack_bytes,
    int32_t bid_gm, uint32_t gm_text_pages, int32_t preload_tcb_bid,
    uint32_t preload_tcb_off, uint32_t preload_ntasks,
    char *err_buf, size_t err_cap
) {
    for (uint32_t i = 0; i < n_bufs; i++) {
        if (bdescs[i].nbytes == 0 || bdescs[i].nbytes > 0x40000000ULL) {
            set_err(err_buf, err_cap, "buf[%u] bad nbytes", i); return -12;
        }
        if (bdescs[i].flags & TRIPI_NPU_BFLAG_EXT_FILE) {
            uint64_t po = 0, pe = 0;
            if (bdescs[i].init_len < 2 || bdescs[i].init_len > 64 ||
                !u64_add_ok(off_payload, bdescs[i].init_off, &po) ||
                !u64_add_ok(po, bdescs[i].init_len, &pe) || pe > file_size) {
                set_err(err_buf, err_cap, "buf[%u] ext filename OOB", i); return -13;
            }
        } else if (bdescs[i].flags & TRIPI_NPU_BFLAG_HAS_INIT) {
            uint64_t po = 0, pe = 0;
            if (bdescs[i].init_len > bdescs[i].nbytes ||
                !u64_add_ok(off_payload, bdescs[i].init_off, &po) ||
                !u64_add_ok(po, bdescs[i].init_len, &pe) || pe > file_size) {
                set_err(err_buf, err_cap, "buf[%u] init payload OOB", i); return -13;
            }
        }
    }
    if (bid_gm >= 0 && (uint32_t)bid_gm >= n_bufs) { set_err(err_buf, err_cap, "bad bid_gm"); return -14; }
    for (uint32_t r = 0; r < n_relocs; r++) {
        const TriPiNpuReloc *rl = &relocs[r];
        if (rl->dst_bid >= n_bufs) { set_err(err_buf, err_cap, "reloc[%u] dst_bid OOB", r); return -16; }
        uint64_t w = 0;
        switch (rl->src_kind) {
            case TRIPI_NPU_RELOC_BUF_ASID0_U32:
                if (rl->src_id >= n_bufs || rl->addend < 0 || (uint64_t)rl->addend > bdescs[rl->src_id].nbytes) return -17;
                w = 4; break;
            case TRIPI_NPU_RELOC_SLOT_ASID0_U32:
                if (rl->src_id >= TRIPI_NPU_MAX_SLOTS || rl->addend < 0 || (uint64_t)rl->addend > pack_bytes) return -17;
                w = 4; break;
            case TRIPI_NPU_RELOC_GRID_ASID01_64:
                if (rl->addend < 0) return -17;
                w = 16; break;
            case TRIPI_NPU_RELOC_GRID_GM_PA_64:
                if (rl->src_id >= n_bufs || rl->addend < 0 || (uint64_t)rl->addend > bdescs[rl->src_id].nbytes) return -17;
                w = 8; break;
            case TRIPI_NPU_RELOC_GRID_ID_HI16:   w = 4; break;
            case TRIPI_NPU_RELOC_TASK_GRID_ID16: w = 2; break;
            default: return -18;
        }
        uint64_t ew = 0;
        if (!u64_add_ok((uint64_t)rl->dst_off, w, &ew) || ew > bdescs[rl->dst_bid].nbytes) return -19;
    }
    for (uint32_t j = 0; j < n_jobs; j++) {
        if (jobs[j].tcb_bid >= n_bufs || jobs[j].ntasks == 0 || jobs[j].ntasks > 65536u) return -20;
        uint64_t tb = ((uint64_t)jobs[j].ntasks + 3ULL) * TRIPI_TCB_LEN, et = 0;
        if (!u64_add_ok((uint64_t)jobs[j].tcb_off, tb, &et) || et > bdescs[jobs[j].tcb_bid].nbytes) return -21;
    }
    if (gm_text_pages > 0 && preload_tcb_bid >= 0 && preload_ntasks > 0) {
        if ((uint32_t)preload_tcb_bid >= n_bufs || preload_ntasks > 65536u) return -22;
        uint64_t tb = ((uint64_t)preload_ntasks + 3ULL) * TRIPI_TCB_LEN, et = 0;
        if (!u64_add_ok((uint64_t)preload_tcb_off, tb, &et) || et > bdescs[preload_tcb_bid].nbytes) return -22;
    }
    return 0;
}

/* ============================================================================
 * TNPU0002 (Dense-27B 3-Phase Cooperative Runtime)
 * ============================================================================ */
struct TriPiNpuDense27B {
    NpuDev                 dev;
    TriPiDenseBundleHeader hdr;
    TriPiNpuDenseInfo      info;
    TriPiDenseGeomDesc    *geoms;
    uint32_t               n_geoms;
    TriPiDenseGraphDesc   *graphs;
    uint32_t               n_graphs;
    TriPiNpuJobDesc       *jobs;
    uint32_t               n_jobs;

    pthread_t              worker;
    bool                   worker_started;
    pthread_mutex_t        mu;
    pthread_cond_t         cv_go;
    pthread_cond_t         cv_done;
    int                    task_kind; /* 0=none, 1=map, 2=run, 3=stop */
    int                    task_phase;
    int                    task_layer;
    int                    task_m;
    bool                   busy;
    int                    last_err;
    double                 last_dt;
};

int tripi_npu_dense_validate_buffer(const uint8_t *data, size_t file_size,
                                    TriPiDenseBundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    if (!data || file_size < sizeof(TriPiDenseBundleHeader)) {
        set_err(err_buf, err_cap, "TNPU0002 bundle truncated"); return -1;
    }
    TriPiDenseBundleHeader h;
    memcpy(&h, data, sizeof(h));
    if (memcmp(h.magic, TRIPI_NPU_DENSE_MAGIC, 8) != 0 || h.version != 1u ||
        h.header_bytes != sizeof(TriPiDenseBundleHeader)) {
        set_err(err_buf, err_cap, "bad TNPU0002 magic/version/header_bytes"); return -2;
    }
    if (h.nl <= 0 || h.nl > 256 || h.H <= 0 || (h.H % 128) != 0 || h.FF <= 0 ||
        h.ff_npu <= 0 || h.ff_npu > h.FF || (h.ff_npu % 128) != 0 ||
        h.attn_npu < 0 || h.wo_npu < 0 || h.wo_k < 0 ||
        (h.fmt != TRIPI_NPU_DENSE_FMT_Q4T && h.fmt != TRIPI_NPU_DENSE_FMT_TERN) ||
        h.n_geoms == 0 || h.n_geoms > TRIPI_NPU_MAX_GEOMS ||
        h.n_bufs == 0 || h.n_bufs > 8192 || h.n_graphs == 0 || h.n_graphs > 512 ||
        h.n_jobs == 0 || h.n_jobs > 65536 || h.n_relocs > 2000000u ||
        h.pack_bytes == 0 || h.pack_bytes > 0x80000000ULL) {
        set_err(err_buf, err_cap, "invalid TNPU0002 geometry/counts"); return -4;
    }
    if ((h.ff_npu % 48) != 0 && !h.down_hadamard && (h.flags & TRIPI_NPU_DENSE_FLAG_SWIGLU_UPJ_V2) == 0u) {
        set_err(err_buf, err_cap, "stale TNPU0002 bundle (ff_npu % 48 != 0 requires rebuild with tripi-build-tnpu)");
        return -5;
    }
    uint64_t end_g = 0, end_d = 0, end_a = 0, end_w = 0;
    if (!u64_add_ok(h.off_gu, 2ULL * h.S_gu, &end_g) || end_g > h.pack_bytes ||
        !u64_add_ok(h.off_dn, h.S_dn, &end_d) || end_d > h.pack_bytes ||
        (h.attn_npu > 0 && (!u64_add_ok(h.off_ap, h.S_ap, &end_a) || end_a > h.pack_bytes)) ||
        (h.wo_npu   > 0 && (!u64_add_ok(h.off_wo, h.S_wo, &end_w) || end_w > h.pack_bytes))) {
        set_err(err_buf, err_cap, "TNPU0002 weight pack extents OOB"); return -9;
    }
    uint64_t sb = 0, sr = 0, sge = 0, sgr = 0, sjb = 0, eb = 0, er = 0, ege = 0, egr = 0, ejb = 0;
    if (!u64_mul_ok(h.n_bufs,   sizeof(TriPiNpuBufDesc),    &sb)  ||
        !u64_mul_ok(h.n_relocs, sizeof(TriPiNpuReloc),      &sr)  ||
        !u64_mul_ok(h.n_geoms,  sizeof(TriPiDenseGeomDesc), &sge) ||
        !u64_mul_ok(h.n_graphs, sizeof(TriPiDenseGraphDesc),&sgr) ||
        !u64_mul_ok(h.n_jobs,   sizeof(TriPiNpuJobDesc),    &sjb) ||
        h.off_bufs   < sizeof(h) || !u64_add_ok(h.off_bufs,   sb,  &eb)  || eb  > file_size ||
        h.off_relocs < sizeof(h) || !u64_add_ok(h.off_relocs, sr,  &er)  || er  > file_size ||
        h.off_geoms  < sizeof(h) || !u64_add_ok(h.off_geoms,  sge, &ege) || ege > file_size ||
        h.off_graphs < sizeof(h) || !u64_add_ok(h.off_graphs, sgr, &egr) || egr > file_size ||
        h.off_jobs   < sizeof(h) || !u64_add_ok(h.off_jobs,   sjb, &ejb) || ejb > file_size ||
        h.off_payload < sizeof(h) || h.off_payload > file_size) {
        set_err(err_buf, err_cap, "TNPU0002 section tables OOB"); return -11;
    }
    const TriPiNpuBufDesc    *bdescs = (const TriPiNpuBufDesc    *)(data + h.off_bufs);
    const TriPiNpuReloc      *relocs = (const TriPiNpuReloc      *)(data + h.off_relocs);
    const TriPiDenseGeomDesc *geoms  = (const TriPiDenseGeomDesc *)(data + h.off_geoms);
    const TriPiDenseGraphDesc *graphs = (const TriPiDenseGraphDesc *)(data + h.off_graphs);
    const TriPiNpuJobDesc    *jobs   = (const TriPiNpuJobDesc    *)(data + h.off_jobs);

    int rc = validate_common_bufs_relocs_jobs(bdescs, h.n_bufs, relocs, h.n_relocs, jobs, h.n_jobs,
                                              h.off_payload, file_size, h.pack_bytes, h.bid_gm,
                                              h.gm_text_pages, h.preload_tcb_bid, h.preload_tcb_off,
                                              h.preload_ntasks, err_buf, err_cap);
    if (rc != 0) return rc;
    if (h.bid_h_in < 0 || (uint32_t)h.bid_h_in >= h.n_bufs) { set_err(err_buf, err_cap, "bad bid_h_in"); return -14; }
    for (uint32_t i = 0; i < h.n_geoms; i++) {
        if (geoms[i].real_m <= 0 || geoms[i].phys_m < geoms[i].real_m || geoms[i].nrb <= 0) return -15;
        if (geoms[i].bid_y_out < 0 || (uint32_t)geoms[i].bid_y_out >= h.n_bufs) return -15;
        if (geoms[i].bid_a_out >= 0 && (uint32_t)geoms[i].bid_a_out >= h.n_bufs) return -15;
        if (geoms[i].bid_wo_out >= 0 && (uint32_t)geoms[i].bid_wo_out >= h.n_bufs) return -15;
    }
    for (uint32_t i = 0; i < h.n_graphs; i++) {
        if (graphs[i].phase < 0 || graphs[i].phase > 2 || graphs[i].par < 0 || graphs[i].par > 1 ||
            graphs[i].n_jobs == 0 || (uint64_t)graphs[i].job_first + graphs[i].n_jobs > h.n_jobs) return -23;
    }
    if (out_hdr) *out_hdr = h;
    return 0;
}

static int npu_dense_stat_weights(const char *npu_cache_dir, const TriPiDenseBundleHeader *h,
                                  char *err_buf, size_t err_cap) {
    for (int l = 0; l < h->nl; l++) {
        char wp[1024];
        struct stat wst;
        snprintf(wp, sizeof(wp), "%s/L%d_gate.bin", npu_cache_dir, l);
        if (stat(wp, &wst) != 0 || (uint64_t)wst.st_size != h->S_gu) { set_err(err_buf, err_cap, "bad %s", wp); return -26; }
        snprintf(wp, sizeof(wp), "%s/L%d_up.bin", npu_cache_dir, l);
        if (stat(wp, &wst) != 0 || (uint64_t)wst.st_size != h->S_gu) { set_err(err_buf, err_cap, "bad %s", wp); return -26; }
        snprintf(wp, sizeof(wp), "%s/L%d_down.bin", npu_cache_dir, l);
        if (stat(wp, &wst) != 0 || (uint64_t)wst.st_size != h->S_dn) { set_err(err_buf, err_cap, "bad %s", wp); return -26; }
        if (h->attn_npu > 0 && h->S_ap > 0) {
            snprintf(wp, sizeof(wp), "%s/L%d_attn.bin", npu_cache_dir, l);
            if (stat(wp, &wst) != 0 || (uint64_t)wst.st_size != h->S_ap) { set_err(err_buf, err_cap, "bad %s", wp); return -26; }
        }
        if (h->wo_npu > 0 && h->S_wo > 0) {
            snprintf(wp, sizeof(wp), "%s/L%d_wo.bin", npu_cache_dir, l);
            if (stat(wp, &wst) != 0 || (uint64_t)wst.st_size != h->S_wo) { set_err(err_buf, err_cap, "bad %s", wp); return -26; }
        }
    }
    return 0;
}

int tripi_npu_dense_validate_dir(const char *npu_cache_dir,
                                 TriPiDenseBundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    if (!npu_cache_dir || !npu_cache_dir[0]) return -1;
    char bp[1024];
    snprintf(bp, sizeof(bp), "%s/tripi_dense27b.tnpu", npu_cache_dir);
    int fd = open(bp, O_RDONLY);
    if (fd < 0) { set_err(err_buf, err_cap, "missing %s", bp); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiDenseBundleHeader)) { close(fd); return -2; }
    uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) return -3;
    TriPiDenseBundleHeader h;
    int rc = tripi_npu_dense_validate_buffer(mm, (size_t)st.st_size, &h, err_buf, err_cap);
    munmap(mm, (size_t)st.st_size);
    if (rc != 0) return rc;

    rc = npu_dense_stat_weights(npu_cache_dir, &h, err_buf, err_cap);
    if (rc != 0) return rc;
    if (out_hdr) *out_hdr = h;
    return 0;
}

typedef struct {
    TriPiNpuDense27B *npu;
    const char       *dir;
    int               next_layer;
    pthread_mutex_t   mu;
    int               err;
} DenseLoadCtx;

static void *dense_wbuf_loader(void *arg) {
    DenseLoadCtx *ctx = (DenseLoadCtx *)arg;
    TriPiNpuDense27B *npu = ctx->npu;
    char path[1024];
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        if (ctx->err != 0 || ctx->next_layer >= npu->hdr.nl) { pthread_mutex_unlock(&ctx->mu); return NULL; }
        int l = ctx->next_layer++;
        pthread_mutex_unlock(&ctx->mu);

        uint8_t *base = (uint8_t *)npu->dev.wbufs[l].va;
        snprintf(path, sizeof(path), "%s/L%d_gate.bin", ctx->dir, l);
        if (pread_exact(path, base + npu->hdr.off_gu, npu->hdr.S_gu) != 0) goto fail;
        snprintf(path, sizeof(path), "%s/L%d_up.bin", ctx->dir, l);
        if (pread_exact(path, base + npu->hdr.off_gu + npu->hdr.S_gu, npu->hdr.S_gu) != 0) goto fail;
        snprintf(path, sizeof(path), "%s/L%d_down.bin", ctx->dir, l);
        if (pread_exact(path, base + npu->hdr.off_dn, npu->hdr.S_dn) != 0) goto fail;
        if (npu->hdr.attn_npu > 0 && npu->hdr.S_ap > 0) {
            snprintf(path, sizeof(path), "%s/L%d_attn.bin", ctx->dir, l);
            if (pread_exact(path, base + npu->hdr.off_ap, npu->hdr.S_ap) != 0) goto fail;
        }
        if (npu->hdr.wo_npu > 0 && npu->hdr.S_wo > 0) {
            snprintf(path, sizeof(path), "%s/L%d_wo.bin", ctx->dir, l);
            if (pread_exact(path, base + npu->hdr.off_wo, npu->hdr.S_wo) != 0) goto fail;
        }
        continue;
    fail:
        pthread_mutex_lock(&ctx->mu);
        ctx->err = -1;
        pthread_mutex_unlock(&ctx->mu);
        return NULL;
    }
}

static int dense_run_graph(TriPiNpuDense27B *npu, int phase, int layer, int real_m) {
    if (dev_slot_map(&npu->dev, layer) != 0) return -1;
    int par = layer % TRIPI_NPU_MAX_SLOTS;
    const TriPiDenseGraphDesc *gd = NULL;
    for (uint32_t i = 0; i < npu->n_graphs; i++) {
        if (npu->graphs[i].phase == phase && npu->graphs[i].par == par && npu->graphs[i].real_m == real_m) {
            gd = &npu->graphs[i];
            break;
        }
    }
    if (!gd) return -1;
    for (uint32_t j = 0; j < gd->n_jobs; j++) {
        const TriPiNpuJobDesc *jb = &npu->jobs[gd->job_first + j];
        int rc = dev_submit_and_wait(&npu->dev, jb->tcb_bid, jb->tcb_off, jb->ntasks);
        if (rc != 0) return rc;
    }
    int gi = tripi_npu_dense_geom_index(npu, real_m);
    if (gi >= 0) {
        if (phase == TRIPI_NPU_DENSE_PHASE_FFN && npu->geoms[gi].bid_y_out >= 0) {
            dev_cache_invalidate(&npu->dev, (uint32_t)npu->geoms[gi].bid_y_out);
        } else if (phase == TRIPI_NPU_DENSE_PHASE_ATTN && npu->geoms[gi].bid_a_out >= 0) {
            dev_cache_invalidate(&npu->dev, (uint32_t)npu->geoms[gi].bid_a_out);
        } else if (phase == TRIPI_NPU_DENSE_PHASE_WO && npu->geoms[gi].bid_wo_out >= 0) {
            dev_cache_invalidate(&npu->dev, (uint32_t)npu->geoms[gi].bid_wo_out);
        }
    }
    return 0;
}

static void *dense_worker_loop(void *arg) {
    TriPiNpuDense27B *npu = (TriPiNpuDense27B *)arg;
    int pin_cpu = npu_parse_pin_cpu(tripi_cpu_topo()->valid ? tripi_cpu_topo()->host : 0);
    if (pin_cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(pin_cpu, &cs); /* Dedicated cpu0 for 3-way Dense-27B cooperative mode (7x A720 on cpu5..11) */
        (void)sched_setaffinity(0, sizeof(cs), &cs);
    }
    pthread_mutex_lock(&npu->mu);
    for (;;) {
        while (npu->task_kind == 0) pthread_cond_wait(&npu->cv_go, &npu->mu);
        int kind  = npu->task_kind;
        int phase = npu->task_phase;
        int layer = npu->task_layer;
        int m     = npu->task_m;
        npu->task_kind = 0;
        if (kind == 3) {
            npu->busy = false;
            pthread_cond_broadcast(&npu->cv_done);
            pthread_mutex_unlock(&npu->mu);
            return NULL;
        }
        pthread_mutex_unlock(&npu->mu);
        double t0 = mono_sec();
        int rc = (kind == 1) ? dev_slot_map(&npu->dev, layer) : dense_run_graph(npu, phase, layer, m);
        double dt = mono_sec() - t0;
        if (kind == 2 && rc == 0) npu->dev.stats.total_exec_s += dt;
        pthread_mutex_lock(&npu->mu);
        npu->last_err = rc;
        if (rc != 0) { npu->dev.quarantined = true; if (!npu->dev.sticky_err) npu->dev.sticky_err = rc; }
        npu->last_dt = (kind == 2) ? dt : 0.0;
        npu->busy = false;
        pthread_cond_broadcast(&npu->cv_done);
    }
}

static int dense_join(TriPiNpuDense27B *npu, double *out_dt) {
    pthread_mutex_lock(&npu->mu);
    while (npu->busy) pthread_cond_wait(&npu->cv_done, &npu->mu);
    int err = npu->last_err;
    if (out_dt) *out_dt = npu->last_dt;
    npu->last_err = 0;
    pthread_mutex_unlock(&npu->mu);
    return err;
}

TriPiNpuDense27B *tripi_npu_dense_open(const char *npu_cache_dir, char *err_buf, size_t err_cap) {
    double t0 = mono_sec();
    if (!npu_cache_dir || !npu_cache_dir[0]) return NULL;
    TriPiDenseBundleHeader h;
    char bp[1024];
    snprintf(bp, sizeof(bp), "%s/tripi_dense27b.tnpu", npu_cache_dir);
    int fd = open(bp, O_RDONLY);
    if (fd < 0) { set_err(err_buf, err_cap, "missing %s", bp); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiDenseBundleHeader)) { close(fd); return NULL; }
    uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) return NULL;
    if (tripi_npu_dense_validate_buffer(mm, (size_t)st.st_size, &h, err_buf, err_cap) != 0) {
        munmap(mm, (size_t)st.st_size); return NULL;
    }
    if (npu_dense_stat_weights(npu_cache_dir, &h, err_buf, err_cap) != 0) {
        munmap(mm, (size_t)st.st_size); return NULL;
    }

    TriPiNpuDense27B *npu = (TriPiNpuDense27B *)calloc(1, sizeof(TriPiNpuDense27B));
    if (!npu) { munmap(mm, (size_t)st.st_size); return NULL; }
    npu->hdr = h;
    npu->dev.fd = -1;
    npu->dev.dma_lat_fd = -1;
    npu->dev.slot_bytes = h.pack_bytes;
    pthread_mutex_init(&npu->mu, NULL);
    pthread_cond_init(&npu->cv_go, NULL);
    pthread_cond_init(&npu->cv_done, NULL);

    if (dev_open_aipu(&npu->dev, err_buf, err_cap) != 0) goto fail;
    for (int s = 0; s < TRIPI_NPU_MAX_SLOTS; s++) {
        struct aipu_slot_req sr;
        memset(&sr, 0, sizeof(sr));
        sr.bytes = h.pack_bytes;
        if (xioctl(npu->dev.fd, AIPU_IOCTL_SLOT_ALLOC, &sr) < 0 || !dev_pa_in_asid0(&npu->dev, sr.pa, h.pack_bytes)) {
            if (sr.id) { __u64 sid = sr.id; xioctl(npu->dev.fd, AIPU_IOCTL_SLOT_FREE, &sid); }
            set_err(err_buf, err_cap, "SLOT_ALLOC(%llu) failed", (unsigned long long)h.pack_bytes);
            goto fail;
        }
        npu->dev.slots[s].id = sr.id;
        npu->dev.slots[s].pa = sr.pa;
        npu->dev.slots[s].dev_addr = (uint32_t)(sr.pa - npu->dev.asid0);
    }

    npu->dev.wbufs = (NpuWbuf *)calloc((size_t)h.nl, sizeof(NpuWbuf));
    npu->dev.n_wbufs = h.nl;
    if (!npu->dev.wbufs) goto fail;
    for (int l = 0; l < h.nl; l++) {
        struct aipu_wbuf_req wr;
        memset(&wr, 0, sizeof(wr));
        wr.bytes = h.pack_bytes;
        if (xioctl(npu->dev.fd, AIPU_IOCTL_WBUF_ALLOC, &wr) < 0) {
            set_err(err_buf, err_cap, "WBUF_ALLOC(L%d) failed", l); goto fail;
        }
        void *va = mmap(NULL, (size_t)h.pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                        npu->dev.fd, (off_t)(wr.mmap_offset | AIPU_WBUF_MMAP_CACHED));
        if (va == MAP_FAILED) {
            va = mmap(NULL, (size_t)h.pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                      npu->dev.fd, (off_t)wr.mmap_offset);
        }
        if (va == MAP_FAILED) { __u64 wid = wr.id; xioctl(npu->dev.fd, AIPU_IOCTL_WBUF_FREE, &wid); goto fail; }
        npu->dev.wbufs[l].id = wr.id;
        npu->dev.wbufs[l].va = va;
        npu->dev.wbufs[l].bytes = h.pack_bytes;
        npu->dev.stats.wbuf_physical_bytes += h.pack_bytes;
    }

    {
        DenseLoadCtx lctx = { npu, npu_cache_dir, 0, PTHREAD_MUTEX_INITIALIZER, 0 };
        pthread_t th[4];
        for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, dense_wbuf_loader, &lctx);
        for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
        pthread_mutex_destroy(&lctx.mu);
        if (lctx.err != 0) { set_err(err_buf, err_cap, "weight load failed"); goto fail; }
        for (int l = 0; l < h.nl; l++) {
            munmap(npu->dev.wbufs[l].va, (size_t)npu->dev.wbufs[l].bytes);
            npu->dev.wbufs[l].va = NULL;
        }
    }

    npu->n_geoms  = h.n_geoms;
    npu->n_graphs = h.n_graphs;
    npu->n_jobs   = h.n_jobs;
    npu->geoms    = (TriPiDenseGeomDesc *)malloc(h.n_geoms * sizeof(TriPiDenseGeomDesc));
    npu->graphs   = (TriPiDenseGraphDesc *)malloc(h.n_graphs * sizeof(TriPiDenseGraphDesc));
    npu->jobs     = (TriPiNpuJobDesc *)malloc(h.n_jobs * sizeof(TriPiNpuJobDesc));
    if (!npu->geoms || !npu->graphs || !npu->jobs) goto fail;
    memcpy(npu->geoms,  mm + h.off_geoms,  h.n_geoms  * sizeof(TriPiDenseGeomDesc));
    memcpy(npu->graphs, mm + h.off_graphs, h.n_graphs * sizeof(TriPiDenseGraphDesc));
    memcpy(npu->jobs,   mm + h.off_jobs,   h.n_jobs   * sizeof(TriPiNpuJobDesc));

    if (dev_alloc_and_reloc_dir(&npu->dev,
                                (const TriPiNpuBufDesc *)(mm + h.off_bufs), h.n_bufs,
                                (const TriPiNpuReloc *)(mm + h.off_relocs), h.n_relocs,
                                mm + h.off_payload, NULL) != 0) {
        set_err(err_buf, err_cap, "DMA buffer allocation or relocation failed");
        goto fail;
    }
    munmap(mm, (size_t)st.st_size);
    mm = NULL;

    double gm_preload_s = 0.0;
    if (h.gm_text_pages > 0 && h.preload_tcb_bid >= 0 && h.preload_ntasks > 0) {
        double t_gm0 = mono_sec();
        if (dev_submit_and_wait(&npu->dev, (uint32_t)h.preload_tcb_bid, h.preload_tcb_off, h.preload_ntasks) != 0) {
            set_err(err_buf, err_cap, "SYNC_TO_GM preload failed");
            goto fail;
        }
        gm_preload_s = mono_sec() - t_gm0;
    }

    if (pthread_create(&npu->worker, NULL, dense_worker_loop, npu) != 0) goto fail;
    npu->worker_started = true;

    TriPiNpuDenseInfo *in = &npu->info;
    memset(in, 0, sizeof(*in));
    in->nl = h.nl; in->H = h.H; in->FF = h.FF; in->ff_npu = h.ff_npu;
    in->attn_npu = h.attn_npu; in->wo_npu = h.wo_npu; in->wo_k = h.wo_k;
    in->fmt = h.fmt; in->down_hadamard = h.down_hadamard;
    in->hadamard_bs = h.hadamard_bs; in->wo_min_m = h.wo_min_m;
    in->n_geoms = (int32_t)h.n_geoms;
    in->va_hin  = npu->dev.bufs[h.bid_h_in].va;
    for (uint32_t i = 0; i < h.n_geoms; i++) {
        in->geoms[i]      = npu->geoms[i].real_m;
        in->attn_npu_m[i] = npu->geoms[i].attn_npu_m;
        in->wo_enabled[i] = npu->geoms[i].wo_enabled;
        in->va_dout[i]    = npu->dev.bufs[npu->geoms[i].bid_y_out].va;
        in->va_aout[i]    = (npu->geoms[i].bid_a_out >= 0)  ? npu->dev.bufs[npu->geoms[i].bid_a_out].va  : NULL;
        in->va_woout[i]   = (npu->geoms[i].bid_wo_out >= 0) ? npu->dev.bufs[npu->geoms[i].bid_wo_out].va : NULL;
    }
    in->wbuf_gb      = ((double)h.nl * (double)h.pack_bytes) / 1e9;
    in->gm_preload_s = gm_preload_s;
    in->load_s       = mono_sec() - t0;
    return npu;

fail:
    if (mm && mm != MAP_FAILED) munmap(mm, (size_t)st.st_size);
    tripi_npu_dense_close(npu);
    return NULL;
}

void tripi_npu_dense_close(TriPiNpuDense27B *npu) {
    if (!npu) return;
    if (npu->worker_started) {
        pthread_mutex_lock(&npu->mu);
        while (npu->busy) pthread_cond_wait(&npu->cv_done, &npu->mu);
        npu->task_kind = 3;
        npu->busy = true;
        pthread_cond_signal(&npu->cv_go);
        pthread_mutex_unlock(&npu->mu);
        pthread_join(npu->worker, NULL);
        npu->worker_started = false;
    }
    dev_close_aipu(&npu->dev);
    free(npu->geoms);
    free(npu->graphs);
    free(npu->jobs);
    pthread_mutex_destroy(&npu->mu);
    pthread_cond_destroy(&npu->cv_go);
    pthread_cond_destroy(&npu->cv_done);
    free(npu);
}

void tripi_npu_dense_info(const TriPiNpuDense27B *npu, TriPiNpuDenseInfo *out) { if (npu && out) *out = npu->info; }
void tripi_npu_dense_stats(const TriPiNpuDense27B *npu, TriPiNpuMoeStats *out) { if (npu && out) *out = npu->dev.stats; }
void tripi_npu_dense_reset_stats(TriPiNpuDense27B *npu) {
    if (!npu) return;
    npu->dev.stats.jobs_submitted = npu->dev.stats.jobs_completed = npu->dev.stats.slot_maps = 0;
    npu->dev.stats.total_exec_s = npu->dev.stats.total_map_s = 0.0;
}
int tripi_npu_dense_geom_index(const TriPiNpuDense27B *npu, int real_m) {
    if (!npu) return -1;
    for (int i = 0; i < npu->info.n_geoms; i++) if (npu->info.geoms[i] == real_m) return i;
    return -1;
}
int tripi_npu_dense_is_quarantined(const TriPiNpuDense27B *npu) { return (!npu || npu->dev.quarantined) ? 1 : 0; }
int tripi_npu_dense_last_error(const TriPiNpuDense27B *npu) { return npu ? npu->dev.sticky_err : -1; }

int tripi_npu_dense_prefetch_async(TriPiNpuDense27B *npu, int layer) {
    if (!npu || layer < 0 || layer >= npu->hdr.nl) return 0;
    if (npu->dev.quarantined || dense_join(npu, NULL) != 0 || npu->dev.quarantined) return -2;
    if (npu->dev.slot_layer[layer % TRIPI_NPU_MAX_SLOTS] == layer) return 0;
    pthread_mutex_lock(&npu->mu);
    npu->task_kind = 1; npu->task_layer = layer; npu->busy = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

int tripi_npu_dense_submit_async(TriPiNpuDense27B *npu, int phase, int layer, int real_m) {
    if (!npu || phase < 0 || phase > 2 || layer < 0 || layer >= npu->hdr.nl || real_m <= 0) return -1;
    if (npu->dev.quarantined || dense_join(npu, NULL) != 0 || npu->dev.quarantined) return -2;
    pthread_mutex_lock(&npu->mu);
    npu->task_kind = 2; npu->task_phase = phase; npu->task_layer = layer; npu->task_m = real_m; npu->busy = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

double tripi_npu_dense_wait(TriPiNpuDense27B *npu) {
    if (!npu) return -1.0;
    double dt = 0.0;
    if (dense_join(npu, &dt) != 0 || npu->dev.quarantined) return -1.0;
    return dt;
}

/* ============================================================================
 * TNPU0003 / TNPU0004 (Gemma-4 4-Complex Runtime)
 * ============================================================================ */
struct TriPiNpuGemma4 {
    NpuDev                dev;
    TriPiG4BundleHeaderV4 hdr;
    TriPiNpuG4Info        info;
    TriPiG4GraphDesc     *graphs;
    uint32_t              n_graphs;
    TriPiNpuJobDesc      *jobs;
    uint32_t              n_jobs;
    TriPiNpuRuntimePatch *patches;
    uint32_t              n_patches;
    TriPiG4ChainStepDesc *steps;
    uint32_t              n_steps;
};

static void g4_hdr_v3_to_v4(const TriPiG4BundleHeader *v3, TriPiG4BundleHeaderV4 *v4) {
    memset(v4, 0, sizeof(*v4));
    memcpy(v4->magic, v3->magic, 8);
    v4->version          = v3->version;
    v4->header_bytes     = v3->header_bytes;
    v4->nl               = v3->nl;
    v4->H                = v3->H;
    v4->PLE              = v3->PLE;
    v4->vocab            = v3->vocab;
    v4->kv_is_f16        = v3->kv_is_f16;
    v4->global_kv_window = v3->global_kv_window;
    v4->global_kv_sinks  = v3->global_kv_sinks;
    v4->local_kv_ring    = v3->local_kv_ring;
    v4->global_kv_ring   = v3->global_kv_ring;
    v4->n_kv_layers      = (v3->n_kv_layers > 0 && v3->n_kv_layers <= 16) ? v3->n_kv_layers : 15;
    v4->n_aux_layers     = v3->n_aux_layers;
    /* Gemma-4 E2B TNPU0003 defaults */
    v4->NH                  = 8;
    v4->NKV                 = 1;
    v4->FF                  = 6144;
    v4->ff_double_wide      = 1;
    v4->own_lim             = v4->n_kv_layers;
    v4->swa_stride          = 5;
    v4->kv_src_swa          = 13;
    v4->kv_src_glob         = 14;
    v4->vsame_glob          = 1;
    v4->w_swa               = 512;
    v4->hd_swa              = 256;
    v4->hd_glob             = 512;
    v4->max_ctx             = 131072;
    v4->final_logit_softcap = 30.0f;
    v4->swa_mask            = 0ULL;
    for (int l = 0; l < v3->nl && l < 64; l++) {
        if ((l % 5) != 4) v4->swa_mask |= (1ULL << l);
    }

    v4->n_bufs           = v3->n_bufs;
    v4->n_relocs         = v3->n_relocs;
    v4->n_graphs         = v3->n_graphs;
    v4->n_jobs           = v3->n_jobs;
    v4->n_patches        = v3->n_patches;
    v4->n_chain_steps    = v3->n_chain_steps;
    v4->bid_gm           = v3->bid_gm;
    v4->bid_x_in         = v3->bid_x_in;
    v4->bid_ple_in       = v3->bid_ple_in;
    v4->bid_h_out        = v3->bid_h_out;
    v4->bid_x_l14        = v3->bid_x_l14;
    v4->bid_req_lines    = v3->bid_req_lines;
    v4->bid_ack_word     = v3->bid_ack_word;
    v4->bid_head_out     = v3->bid_head_out;
    for (int i = 0; i < 16; i++) {
        v4->bid_kv_k[i] = v3->bid_kv_k[i];
        v4->bid_kv_v[i] = v3->bid_kv_v[i];
    }
    for (int i = 16; i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) {
        v4->bid_kv_k[i] = -1;
        v4->bid_kv_v[i] = -1;
    }
    for (int i = 0; i < 8; i++) {
        v4->bid_aux[i]    = v3->bid_aux[i];
        v4->aux_layers[i] = v3->aux_layers[i];
    }
    v4->gm_text_pages     = v3->gm_text_pages;
    v4->preload_tcb_bid   = v3->preload_tcb_bid;
    v4->preload_tcb_off   = v3->preload_tcb_off;
    v4->preload_ntasks    = v3->preload_ntasks;
    v4->off_bufs          = v3->off_bufs;
    v4->off_relocs        = v3->off_relocs;
    v4->off_graphs        = v3->off_graphs;
    v4->off_jobs          = v3->off_jobs;
    v4->off_patches       = v3->off_patches;
    v4->off_chain_steps   = v3->off_chain_steps;
    v4->off_payload       = v3->off_payload;
    memcpy(v4->pack_sha256, v3->pack_sha256, 32);
    v4->bid_posb          = v3->bid_posb;
    v4->bid_ple_tok       = v3->bid_ple_tok;
    v4->bid_cs_local      = v3->bid_cs_local;
    v4->bid_cs_global     = v3->bid_cs_global;
    v4->tmax_rope         = v3->tmax_rope;
    v4->head_n_npu        = v3->head_n_npu;
    v4->rope_theta_local  = v3->rope_theta_local;
    v4->rope_theta_global = v3->rope_theta_global;
}

static void g4_hdr_v4_to_v3(const TriPiG4BundleHeaderV4 *v4, TriPiG4BundleHeader *v3) {
    memset(v3, 0, sizeof(*v3));
    memcpy(v3->magic, v4->magic, 8);
    v3->version          = v4->version;
    v3->header_bytes     = v4->header_bytes;
    v3->nl               = v4->nl;
    v3->H                = v4->H;
    v3->PLE              = v4->PLE;
    v3->vocab            = v4->vocab;
    v3->kv_is_f16        = v4->kv_is_f16;
    v3->global_kv_window = v4->global_kv_window;
    v3->global_kv_sinks  = v4->global_kv_sinks;
    v3->local_kv_ring    = v4->local_kv_ring;
    v3->global_kv_ring   = v4->global_kv_ring;
    v3->n_kv_layers      = v4->n_kv_layers;
    v3->n_aux_layers     = v4->n_aux_layers;
    v3->n_bufs           = v4->n_bufs;
    v3->n_relocs         = v4->n_relocs;
    v3->n_graphs         = v4->n_graphs;
    v3->n_jobs           = v4->n_jobs;
    v3->n_patches        = v4->n_patches;
    v3->n_chain_steps    = v4->n_chain_steps;
    v3->bid_gm           = v4->bid_gm;
    v3->bid_x_in         = v4->bid_x_in;
    v3->bid_ple_in       = v4->bid_ple_in;
    v3->bid_h_out        = v4->bid_h_out;
    v3->bid_x_l14        = v4->bid_x_l14;
    v3->bid_req_lines    = v4->bid_req_lines;
    v3->bid_ack_word     = v4->bid_ack_word;
    v3->bid_head_out     = v4->bid_head_out;
    for (int i = 0; i < 16; i++) {
        v3->bid_kv_k[i] = v4->bid_kv_k[i];
        v3->bid_kv_v[i] = v4->bid_kv_v[i];
    }
    for (int i = 0; i < 8; i++) {
        v3->bid_aux[i]    = v4->bid_aux[i];
        v3->aux_layers[i] = v4->aux_layers[i];
    }
    v3->gm_text_pages     = v4->gm_text_pages;
    v3->preload_tcb_bid   = v4->preload_tcb_bid;
    v3->preload_tcb_off   = v4->preload_tcb_off;
    v3->preload_ntasks    = v4->preload_ntasks;
    v3->off_bufs          = v4->off_bufs;
    v3->off_relocs        = v4->off_relocs;
    v3->off_graphs        = v4->off_graphs;
    v3->off_jobs          = v4->off_jobs;
    v3->off_patches       = v4->off_patches;
    v3->off_chain_steps   = v4->off_chain_steps;
    v3->off_payload       = v4->off_payload;
    memcpy(v3->pack_sha256, v4->pack_sha256, 32);
    v3->bid_posb          = v4->bid_posb;
    v3->bid_ple_tok       = v4->bid_ple_tok;
    v3->bid_cs_local      = v4->bid_cs_local;
    v3->bid_cs_global     = v4->bid_cs_global;
    v3->tmax_rope         = v4->tmax_rope;
    v3->head_n_npu        = v4->head_n_npu;
    v3->rope_theta_local  = v4->rope_theta_local;
    v3->rope_theta_global = v4->rope_theta_global;
}

int tripi_npu_g4_validate_buffer_v4(const uint8_t *data, size_t file_size,
                                    TriPiG4BundleHeaderV4 *out_hdr, char *err_buf, size_t err_cap) {
    if (!data || file_size < sizeof(TriPiG4BundleHeader)) {
        set_err(err_buf, err_cap, "TNPU0003/TNPU0004 bundle truncated"); return -1;
    }
    TriPiG4BundleHeaderV4 h;
    size_t min_hdr_bytes = 0;
    if (memcmp(data, TRIPI_NPU_G4_V4_MAGIC, 8) == 0) {
        if (file_size < sizeof(TriPiG4BundleHeaderV4)) {
            set_err(err_buf, err_cap, "TNPU0004 bundle truncated"); return -1;
        }
        memcpy(&h, data, sizeof(h));
        if (h.version != 1u || h.header_bytes != sizeof(TriPiG4BundleHeaderV4)) {
            set_err(err_buf, err_cap, "bad TNPU0004 version/header_bytes"); return -2;
        }
        min_hdr_bytes = sizeof(TriPiG4BundleHeaderV4);
        if (h.own_lim <= 0) h.own_lim = h.n_kv_layers;
        if (h.w_swa <= 0)   h.w_swa   = 512;
        if (h.hd_swa <= 0)  h.hd_swa  = 256;
        if (h.hd_glob <= 0) h.hd_glob = 512;
        if (h.max_ctx <= 0) h.max_ctx = 131072;
    } else if (memcmp(data, TRIPI_NPU_G4_MAGIC, 8) == 0) {
        TriPiG4BundleHeader h3;
        memcpy(&h3, data, sizeof(h3));
        if (h3.version != 1u || h3.header_bytes != sizeof(TriPiG4BundleHeader)) {
            set_err(err_buf, err_cap, "bad TNPU0003 version/header_bytes"); return -2;
        }
        g4_hdr_v3_to_v4(&h3, &h);
        min_hdr_bytes = sizeof(TriPiG4BundleHeader);
    } else {
        set_err(err_buf, err_cap, "bad TNPU0003/TNPU0004 magic"); return -2;
    }

    if (h.nl <= 0 || h.nl > 128 || h.H <= 0 || h.vocab <= 0 ||
        h.NH <= 0 || h.NKV <= 0 || (h.NH % h.NKV) != 0 || h.FF <= 0 ||
        h.n_kv_layers <= 0 || h.n_kv_layers > TRIPI_NPU_G4_MAX_KV_LAYERS ||
        h.own_lim <= 0 || h.own_lim > h.nl || h.own_lim > TRIPI_NPU_G4_MAX_KV_LAYERS ||
        h.swa_stride <= 0 ||
        h.n_bufs == 0 || h.n_bufs > 16384 || h.n_graphs == 0 || h.n_graphs > 512 ||
        h.n_jobs == 0 || h.n_jobs > 65536 || h.n_relocs > 4000000u ||
        h.n_patches > 1000000u || h.n_chain_steps > 100000u) {
        set_err(err_buf, err_cap, "invalid TNPU0003/TNPU0004 geometry/counts"); return -4;
    }
    uint64_t sb=0, sr=0, sgr=0, sjb=0, sp=0, ss=0, eb=0, er=0, egr=0, ejb=0, ep=0, es=0;
    if (!u64_mul_ok(h.n_bufs,        sizeof(TriPiNpuBufDesc),      &sb)  ||
        !u64_mul_ok(h.n_relocs,      sizeof(TriPiNpuReloc),        &sr)  ||
        !u64_mul_ok(h.n_graphs,      sizeof(TriPiG4GraphDesc),     &sgr) ||
        !u64_mul_ok(h.n_jobs,        sizeof(TriPiNpuJobDesc),      &sjb) ||
        !u64_mul_ok(h.n_patches,     sizeof(TriPiNpuRuntimePatch), &sp)  ||
        !u64_mul_ok(h.n_chain_steps, sizeof(TriPiG4ChainStepDesc), &ss)  ||
        h.off_bufs        < min_hdr_bytes || !u64_add_ok(h.off_bufs,        sb,  &eb)  || eb  > file_size ||
        h.off_relocs      < min_hdr_bytes || !u64_add_ok(h.off_relocs,      sr,  &er)  || er  > file_size ||
        h.off_graphs      < min_hdr_bytes || !u64_add_ok(h.off_graphs,      sgr, &egr) || egr > file_size ||
        h.off_jobs        < min_hdr_bytes || !u64_add_ok(h.off_jobs,        sjb, &ejb) || ejb > file_size ||
        h.off_patches     < min_hdr_bytes || !u64_add_ok(h.off_patches,     sp,  &ep)  || ep  > file_size ||
        h.off_chain_steps < min_hdr_bytes || !u64_add_ok(h.off_chain_steps, ss,  &es)  || es  > file_size ||
        h.off_payload     < min_hdr_bytes || h.off_payload > file_size) {
        set_err(err_buf, err_cap, "TNPU0003/TNPU0004 section tables OOB"); return -11;
    }
    const TriPiNpuBufDesc      *bdescs  = (const TriPiNpuBufDesc      *)(data + h.off_bufs);
    const TriPiNpuReloc        *relocs  = (const TriPiNpuReloc        *)(data + h.off_relocs);
    const TriPiG4GraphDesc     *graphs  = (const TriPiG4GraphDesc     *)(data + h.off_graphs);
    const TriPiNpuJobDesc      *jobs    = (const TriPiNpuJobDesc      *)(data + h.off_jobs);
    const TriPiNpuRuntimePatch *patches = (const TriPiNpuRuntimePatch *)(data + h.off_patches);

    int rc = validate_common_bufs_relocs_jobs(bdescs, h.n_bufs, relocs, h.n_relocs, jobs, h.n_jobs,
                                              h.off_payload, file_size, 0ULL, h.bid_gm,
                                              h.gm_text_pages, h.preload_tcb_bid, h.preload_tcb_off,
                                              h.preload_ntasks, err_buf, err_cap);
    if (rc != 0) return rc;
    for (uint32_t p = 0; p < h.n_patches; p++) {
        if (patches[p].dst_bid >= h.n_bufs) return -24;
        uint64_t sz = (patches[p].patch_kind == TRIPI_G4_PATCH_BLOCK_MASK_U8)
                      ? (uint64_t)(patches[p].extra > 0 ? patches[p].extra : 4) : 4ULL;
        uint64_t epw = 0;
        if (!u64_add_ok((uint64_t)patches[p].dst_off, sz, &epw) || epw > bdescs[patches[p].dst_bid].nbytes) return -24;
    }
    for (uint32_t i = 0; i < h.n_graphs; i++) {
        if (graphs[i].n_jobs == 0 ||
            (uint64_t)graphs[i].job_first   + graphs[i].n_jobs    > h.n_jobs ||
            (uint64_t)graphs[i].patch_first + graphs[i].n_patches > h.n_patches ||
            (uint64_t)graphs[i].step_first  + graphs[i].n_steps   > h.n_chain_steps) return -23;
    }
    if (out_hdr) *out_hdr = h;
    return 0;
}

int tripi_npu_g4_validate_buffer(const uint8_t *data, size_t file_size,
                                 TriPiG4BundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    TriPiG4BundleHeaderV4 h4;
    int rc = tripi_npu_g4_validate_buffer_v4(data, file_size, &h4, err_buf, err_cap);
    if (rc == 0 && out_hdr) g4_hdr_v4_to_v3(&h4, out_hdr);
    return rc;
}

int tripi_npu_g4_validate_file_v4(const char *npu_cache_dir, const char *bundle_name,
                                  TriPiG4BundleHeaderV4 *out_hdr, char *err_buf, size_t err_cap) {
    if (!npu_cache_dir || !npu_cache_dir[0]) return -1;
    if (!bundle_name || !bundle_name[0]) bundle_name = "tripi_gemma4.tnpu";
    char bp[1024];
    snprintf(bp, sizeof(bp), "%s/%s", npu_cache_dir, bundle_name);
    int fd = open(bp, O_RDONLY);
    if (fd < 0) { set_err(err_buf, err_cap, "missing %s", bp); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiG4BundleHeader)) { close(fd); return -2; }
    uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) return -3;
    TriPiG4BundleHeaderV4 h;
    int rc = tripi_npu_g4_validate_buffer_v4(mm, (size_t)st.st_size, &h, err_buf, err_cap);
    if (rc != 0) { munmap(mm, (size_t)st.st_size); return rc; }
    const TriPiNpuBufDesc *bdescs = (const TriPiNpuBufDesc *)(mm + h.off_bufs);
    const uint8_t *pay = mm + h.off_payload;
    for (uint32_t i = 0; i < h.n_bufs; i++) {
        if (bdescs[i].flags & TRIPI_NPU_BFLAG_EXT_FILE) {
            if (!ext_fname_safe(pay + bdescs[i].init_off, bdescs[i].init_len)) {
                set_err(err_buf, err_cap, "buf[%u] unsafe ext filename", i);
                munmap(mm, (size_t)st.st_size); return -25;
            }
            char wp[1024];
            struct stat wst;
            snprintf(wp, sizeof(wp), "%s/%s", npu_cache_dir, (const char *)(pay + bdescs[i].init_off));
            if (stat(wp, &wst) != 0 || (uint64_t)wst.st_size != bdescs[i].nbytes) {
                set_err(err_buf, err_cap, "missing/wrong-size %s (got %lld, need %llu B)",
                        wp, (stat(wp, &wst) == 0 ? (long long)wst.st_size : -1LL),
                        (unsigned long long)bdescs[i].nbytes);
                munmap(mm, (size_t)st.st_size); return -26;
            }
        }
    }
    munmap(mm, (size_t)st.st_size);
    if (out_hdr) *out_hdr = h;
    return 0;
}

int tripi_npu_g4_validate_file(const char *npu_cache_dir, const char *bundle_name,
                               TriPiG4BundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    TriPiG4BundleHeaderV4 h4;
    int rc = tripi_npu_g4_validate_file_v4(npu_cache_dir, bundle_name, &h4, err_buf, err_cap);
    if (rc == 0 && out_hdr) g4_hdr_v4_to_v3(&h4, out_hdr);
    return rc;
}

int tripi_npu_g4_validate_dir(const char *npu_cache_dir,
                              TriPiG4BundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    return tripi_npu_g4_validate_file(npu_cache_dir, "tripi_gemma4.tnpu", out_hdr, err_buf, err_cap);
}

static void *opt_buf_va(const NpuDev *d, int32_t bid) {
    return (bid >= 0 && (uint32_t)bid < d->n_bufs) ? (void *)d->bufs[bid].va : NULL;
}

TriPiNpuGemma4 *tripi_npu_g4_open(const char *npu_cache_dir, char *err_buf, size_t err_cap) {
    return tripi_npu_g4_open_file(npu_cache_dir, "tripi_gemma4.tnpu", err_buf, err_cap);
}

TriPiNpuGemma4 *tripi_npu_g4_open_file(const char *npu_cache_dir, const char *bundle_name,
                                       char *err_buf, size_t err_cap) {
    double t0 = mono_sec();
    if (!bundle_name || !bundle_name[0]) bundle_name = "tripi_gemma4.tnpu";
    TriPiG4BundleHeaderV4 h;
    if (tripi_npu_g4_validate_file_v4(npu_cache_dir, bundle_name, &h, err_buf, err_cap) != 0) return NULL;
    char bp[1024];
    snprintf(bp, sizeof(bp), "%s/%s", npu_cache_dir, bundle_name);
    int fd = open(bp, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) return NULL;
    if (tripi_npu_g4_validate_buffer_v4(mm, (size_t)st.st_size, &h, err_buf, err_cap) != 0) {
        munmap(mm, (size_t)st.st_size); return NULL;
    }

    TriPiNpuGemma4 *npu = (TriPiNpuGemma4 *)calloc(1, sizeof(TriPiNpuGemma4));
    if (!npu) { munmap(mm, (size_t)st.st_size); return NULL; }
    npu->hdr = h;
    npu->dev.fd = -1;
    npu->dev.dma_lat_fd = -1;
    if (dev_open_aipu(&npu->dev, err_buf, err_cap) != 0) goto fail;

    npu->n_graphs  = h.n_graphs;
    npu->n_jobs    = h.n_jobs;
    npu->n_patches = h.n_patches;
    npu->n_steps   = h.n_chain_steps;
    npu->graphs    = (TriPiG4GraphDesc *)malloc(h.n_graphs * sizeof(TriPiG4GraphDesc));
    npu->jobs      = (TriPiNpuJobDesc *)malloc(h.n_jobs * sizeof(TriPiNpuJobDesc));
    npu->patches   = h.n_patches ? (TriPiNpuRuntimePatch *)malloc(h.n_patches * sizeof(TriPiNpuRuntimePatch)) : NULL;
    npu->steps     = h.n_chain_steps ? (TriPiG4ChainStepDesc *)malloc(h.n_chain_steps * sizeof(TriPiG4ChainStepDesc)) : NULL;
    if (!npu->graphs || !npu->jobs || (h.n_patches && !npu->patches) || (h.n_chain_steps && !npu->steps)) goto fail;
    memcpy(npu->graphs,  mm + h.off_graphs,      h.n_graphs      * sizeof(TriPiG4GraphDesc));
    memcpy(npu->jobs,    mm + h.off_jobs,        h.n_jobs        * sizeof(TriPiNpuJobDesc));
    if (h.n_patches)     memcpy(npu->patches, mm + h.off_patches,     h.n_patches     * sizeof(TriPiNpuRuntimePatch));
    if (h.n_chain_steps) memcpy(npu->steps,   mm + h.off_chain_steps, h.n_chain_steps * sizeof(TriPiG4ChainStepDesc));

    if (dev_alloc_and_reloc_dir(&npu->dev,
                                (const TriPiNpuBufDesc *)(mm + h.off_bufs), h.n_bufs,
                                (const TriPiNpuReloc *)(mm + h.off_relocs), h.n_relocs,
                                mm + h.off_payload, npu_cache_dir) != 0) {
        set_err(err_buf, err_cap, "TNPU0003/TNPU0004 DMA alloc/reloc failed"); goto fail;
    }
    munmap(mm, (size_t)st.st_size);
    mm = NULL;

    /* Populate local & global RoPE cos/sin tables at runtime (<5 ms, avoids 120 MiB .tnpu bloat) */
    if (h.tmax_rope > 0) {
        if (h.bid_cs_local >= 0 && (uint32_t)h.bid_cs_local < npu->dev.n_bufs) {
            float *cs = (float *)npu->dev.bufs[h.bid_cs_local].va;
            double theta = (h.rope_theta_local > 0.0f) ? (double)h.rope_theta_local : 10000.0;
            double inv[128];
            for (int i = 0; i < 128; i++) inv[i] = 1.0 / pow(theta, (double)(2 * i) / 256.0);
            for (int p = 0; p < h.tmax_rope; p++) {
                float *row = cs + (size_t)p * 256u;
                for (int i = 0; i < 128; i++) {
                    double ang = (double)p * inv[i];
                    row[i]       = (float)cos(ang);
                    row[128 + i] = (float)sin(ang);
                }
            }
            dev_cache_invalidate(&npu->dev, (uint32_t)h.bid_cs_local);
        }
        if (h.bid_cs_global >= 0 && (uint32_t)h.bid_cs_global < npu->dev.n_bufs) {
            float *cs = (float *)npu->dev.bufs[h.bid_cs_global].va;
            double theta = (h.rope_theta_global > 0.0f) ? (double)h.rope_theta_global : 1000000.0;
            double inv[256];
            for (int i = 0; i < 256; i++) inv[i] = (i < 64) ? (1.0 / pow(theta, (double)(2 * i) / 512.0)) : 0.0;
            for (int p = 0; p < h.tmax_rope; p++) {
                float *row = cs + (size_t)p * 512u;
                for (int i = 0; i < 256; i++) {
                    if (i < 64) {
                        double ang = (double)p * inv[i];
                        row[i]       = (float)cos(ang);
                        row[256 + i] = (float)sin(ang);
                    } else {
                        row[i]       = 1.0f;
                        row[256 + i] = 0.0f;
                    }
                }
            }
            dev_cache_invalidate(&npu->dev, (uint32_t)h.bid_cs_global);
        }
    }
    /* Map all zero-CMA pinned WBUF+SLOT chunks (weights + RoPE) into SMMU ASID0 and release write-combine VAs */
    if (dev_map_all_pinned(&npu->dev, true) != 0) {
        set_err(err_buf, err_cap, "TNPU0003/TNPU0004 pinned WBUF SLOT_MAP failed"); goto fail;
    }

    double gm_preload_s = 0.0;
    if (h.gm_text_pages > 0 && h.preload_tcb_bid >= 0 && h.preload_ntasks > 0) {
        double t_gm0 = mono_sec();
        if (dev_submit_and_wait(&npu->dev, (uint32_t)h.preload_tcb_bid, h.preload_tcb_off, h.preload_ntasks) != 0) {
            set_err(err_buf, err_cap, "TNPU0003/TNPU0004 SYNC_TO_GM preload failed"); goto fail;
        }
        gm_preload_s = mono_sec() - t_gm0;
    }

    TriPiNpuG4Info *in = &npu->info;
    memset(in, 0, sizeof(*in));
    in->nl = h.nl; in->H = h.H; in->PLE = h.PLE; in->vocab = h.vocab; in->kv_is_f16 = h.kv_is_f16;
    in->NH = h.NH; in->NKV = h.NKV; in->FF = h.FF; in->ff_double_wide = h.ff_double_wide;
    in->own_lim = h.own_lim; in->swa_stride = h.swa_stride;
    in->kv_src_swa = h.kv_src_swa; in->kv_src_glob = h.kv_src_glob;
    in->vsame_glob = h.vsame_glob; in->w_swa = h.w_swa;
    in->hd_swa = h.hd_swa; in->hd_glob = h.hd_glob;
    in->max_ctx = h.max_ctx;
    in->final_logit_softcap = h.final_logit_softcap;
    in->swa_mask = h.swa_mask;
    in->global_kv_window = h.global_kv_window; in->global_kv_sinks = h.global_kv_sinks;
    in->local_kv_ring = h.local_kv_ring; in->global_kv_ring = h.global_kv_ring;
    in->n_kv_layers = h.n_kv_layers; in->n_aux_layers = h.n_aux_layers;
    in->va_x_in      = opt_buf_va(&npu->dev, h.bid_x_in);
    in->va_ple_in    = opt_buf_va(&npu->dev, h.bid_ple_in);
    in->va_ple_tok   = opt_buf_va(&npu->dev, h.bid_ple_tok);
    in->va_posb      = opt_buf_va(&npu->dev, h.bid_posb);
    in->va_h_out     = opt_buf_va(&npu->dev, h.bid_h_out);
    in->va_x_l14     = opt_buf_va(&npu->dev, h.bid_x_l14);
    in->va_req_lines = opt_buf_va(&npu->dev, h.bid_req_lines);
    in->va_ack_word  = opt_buf_va(&npu->dev, h.bid_ack_word);
    in->va_head_out  = opt_buf_va(&npu->dev, h.bid_head_out);
    in->tmax_rope         = h.tmax_rope;
    in->head_n_npu        = h.head_n_npu > 0 ? h.head_n_npu : h.vocab;
    in->rope_theta_local  = h.rope_theta_local > 0.0f ? h.rope_theta_local : 10000.0f;
    in->rope_theta_global = h.rope_theta_global > 0.0f ? h.rope_theta_global : 1000000.0f;
    in->is_split          = (h.n_chain_steps > 0 && h.bid_req_lines >= 0 && h.bid_ack_word >= 0) ? 1 : 0;
    {
        int max_m = 1;
        for (uint32_t i = 0; i < npu->n_graphs; i++) {
            if (npu->graphs[i].real_m > max_m) max_m = npu->graphs[i].real_m;
        }
        in->max_m = max_m;
        uint64_t ple_bytes = 0;
        (void)tripi_npu_g4_buf_va(npu, h.bid_ple_in, &ple_bytes);
        uint64_t denom = (uint64_t)h.nl * (uint64_t)h.PLE * 4ULL;
        in->ple_rows = (denom > 0 && ple_bytes >= denom) ? (int32_t)(ple_bytes / denom) : max_m;
    }
    for (int i = 0; i < h.n_kv_layers && i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) {
        in->va_kv_k[i] = opt_buf_va(&npu->dev, h.bid_kv_k[i]);
        in->va_kv_v[i] = opt_buf_va(&npu->dev, h.bid_kv_v[i]);
    }
    for (int i = 0; i < 8; i++) {
        in->va_aux[i]     = opt_buf_va(&npu->dev, h.bid_aux[i]);
        in->aux_layers[i] = h.aux_layers[i];
    }
    in->gm_preload_s = gm_preload_s;
    in->wbuf_bytes   = npu->dev.stats.wbuf_physical_bytes;
    in->load_s       = mono_sec() - t0;
    return npu;

fail:
    if (mm && mm != MAP_FAILED) munmap(mm, (size_t)st.st_size);
    tripi_npu_g4_close(npu);
    return NULL;
}

void tripi_npu_g4_close(TriPiNpuGemma4 *npu) {
    if (!npu) return;
    dev_close_aipu(&npu->dev);
    free(npu->graphs);
    free(npu->jobs);
    free(npu->patches);
    free(npu->steps);
    free(npu);
}

void tripi_npu_g4_info(const TriPiNpuGemma4 *npu, TriPiNpuG4Info *out) { if (npu && out) *out = npu->info; }
void tripi_npu_g4_stats(const TriPiNpuGemma4 *npu, TriPiNpuMoeStats *out) { if (npu && out) *out = npu->dev.stats; }
void tripi_npu_g4_reset_stats(TriPiNpuGemma4 *npu) {
    if (!npu) return;
    npu->dev.stats.jobs_submitted = npu->dev.stats.jobs_completed = 0;
    npu->dev.stats.total_exec_s = 0.0;
}

static const TriPiG4GraphDesc *g4_find_graph(const TriPiNpuGemma4 *npu, int kind, int real_m) {
    if (!npu) return NULL;
    for (uint32_t i = 0; i < npu->n_graphs; i++) {
        if (npu->graphs[i].kind == kind && npu->graphs[i].real_m == real_m) return &npu->graphs[i];
    }
    return NULL;
}

int tripi_npu_g4_has_graph(const TriPiNpuGemma4 *npu, int kind, int real_m) {
    return g4_find_graph(npu, kind, real_m) ? 1 : 0;
}

int tripi_npu_g4_get_chain_steps(const TriPiNpuGemma4 *npu, int kind, int real_m,
                                 const TriPiG4ChainStepDesc **out_steps) {
    const TriPiG4GraphDesc *gd = g4_find_graph(npu, kind, real_m);
    if (!gd) return -1;
    if (out_steps) *out_steps = (gd->n_steps > 0) ? &npu->steps[gd->step_first] : NULL;
    return (int)gd->n_steps;
}

void *tripi_npu_g4_buf_va(const TriPiNpuGemma4 *npu, int32_t bid, uint64_t *out_bytes) {
    if (!npu || bid < 0 || (uint32_t)bid >= npu->dev.n_bufs) return NULL;
    if (out_bytes) *out_bytes = npu->dev.bufs[bid].nbytes;
    return npu->dev.bufs[bid].va;
}

int tripi_npu_g4_is_quarantined(const TriPiNpuGemma4 *npu) { return (!npu || npu->dev.quarantined) ? 1 : 0; }
int tripi_npu_g4_last_error(const TriPiNpuGemma4 *npu) { return npu ? npu->dev.sticky_err : -1; }

int tripi_npu_g4_run_graph(TriPiNpuGemma4 *npu, int kind, int real_m,
                           uint32_t pos, uint32_t seq_len, uint32_t kv_ring_pos,
                           const uint8_t *block_mask_opt, size_t block_mask_bytes,
                           double *out_exec_s) {
    if (!npu || npu->dev.quarantined) return -2;
    const TriPiG4GraphDesc *gd = g4_find_graph(npu, kind, real_m);
    if (!gd) return -1;

    /* Update persistent posb[16] buffer (pos0, tree flag, optional tree/block_mask entries) */
    if (npu->hdr.bid_posb >= 0 && (uint32_t)npu->hdr.bid_posb < npu->dev.n_bufs) {
        int32_t *pb = (int32_t *)npu->dev.bufs[npu->hdr.bid_posb].va;
        pb[0] = (int32_t)pos;
        if (block_mask_opt && block_mask_bytes >= 4) {
            pb[1] = 1;
            size_t cp = block_mask_bytes > 14u * 4u ? 14u * 4u : block_mask_bytes;
            memcpy(&pb[2], block_mask_opt, cp);
        } else {
            pb[1] = 0;
        }
    }

    /* Apply dynamic runtime patch descriptors before dispatching */
    for (uint32_t p = 0; p < gd->n_patches; p++) {
        const TriPiNpuRuntimePatch *rp = &npu->patches[gd->patch_first + p];
        uint8_t *dst = npu->dev.bufs[rp->dst_bid].va + rp->dst_off;
        switch (rp->patch_kind) {
            case TRIPI_G4_PATCH_POS_U32: {
                uint32_t v = (uint32_t)((int64_t)pos + rp->addend);
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_G4_PATCH_SEQ_LEN_U32: {
                uint32_t v = (uint32_t)((int64_t)seq_len + rp->addend);
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_G4_PATCH_KV_RING_U32: {
                uint32_t v = (uint32_t)((int64_t)kv_ring_pos + rp->addend);
                memcpy(dst, &v, 4);
                break;
            }
            case TRIPI_G4_PATCH_BLOCK_MASK_U8: {
                size_t want = (size_t)(rp->extra > 0 ? rp->extra : 4);
                if (block_mask_opt && block_mask_bytes >= want) memcpy(dst, block_mask_opt, want);
                else memset(dst, 0, want);
                break;
            }
            default:
                return -1;
        }
    }

    double t0 = mono_sec();
    for (uint32_t j = 0; j < gd->n_jobs; j++) {
        const TriPiNpuJobDesc *jb = &npu->jobs[gd->job_first + j];
        int rc = dev_submit_and_wait(&npu->dev, jb->tcb_bid, jb->tcb_off, jb->ntasks);
        if (rc != 0) {
            npu->dev.quarantined = true;
            if (!npu->dev.sticky_err) npu->dev.sticky_err = rc;
            return rc;
        }
    }
    /* Split mode invalidates exact real rows in userspace via ARMv9 dc ivac (<5 us).
     * Standalone NPU-only mode invalidates only the exact output buffer produced by this graph kind. */
    if (!npu->info.is_split) {
        if ((kind == TRIPI_G4_GRAPH_FULL_35L || kind == TRIPI_G4_GRAPH_CONT_L14_34) && npu->hdr.bid_h_out >= 0) {
            dev_cache_invalidate(&npu->dev, (uint32_t)npu->hdr.bid_h_out);
        }
        if (kind == TRIPI_G4_GRAPH_KV_ONLY_15L && npu->hdr.bid_x_l14 >= 0) {
            dev_cache_invalidate(&npu->dev, (uint32_t)npu->hdr.bid_x_l14);
        }
        if (kind == TRIPI_G4_GRAPH_HEAD && npu->hdr.bid_head_out >= 0) {
            dev_cache_invalidate(&npu->dev, (uint32_t)npu->hdr.bid_head_out);
        }
        if (kind == TRIPI_G4_GRAPH_FULL_35L) {
            for (int i = 0; i < npu->hdr.n_aux_layers && i < 8; i++) {
                if (npu->hdr.bid_aux[i] >= 0) dev_cache_invalidate(&npu->dev, (uint32_t)npu->hdr.bid_aux[i]);
            }
        }
    }
    double dt = mono_sec() - t0;
    npu->dev.stats.total_exec_s += dt;
    if (out_exec_s) *out_exec_s = dt;
    return 0;
}

#include "tripi_anima_npu.c"
