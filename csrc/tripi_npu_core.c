/*
 * tripi_npu_core.c - Unified Low-Level Zhouyi V3 /dev/aipu Device Core (R5)
 *                    and Dependency-DAG Job Pipelining Engine (W3b).
 */
#define _GNU_SOURCE

#include "tripi_npu_core.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Default POSIX I/O Operations
 * ============================================================================ */

static int posix_open(const char *path, int flags, void *ctx) {
    (void)ctx;
    return open(path, flags);
}

static int posix_close(int fd, void *ctx) {
    (void)ctx;
    return close(fd);
}

static int posix_ioctl(int fd, unsigned long req, void *arg, void *ctx) {
    (void)ctx;
    int rc;
    do {
        rc = ioctl(fd, req, arg);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

static void *posix_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off, void *ctx) {
    (void)ctx;
    return mmap(addr, len, prot, flags, fd, off);
}

static int posix_munmap(void *addr, size_t len, void *ctx) {
    (void)ctx;
    return munmap(addr, len);
}

static int posix_poll(struct pollfd *fds, nfds_t nfds, int timeout_ms, void *ctx) {
    (void)ctx;
    return poll(fds, nfds, timeout_ms);
}

static double posix_mono_sec(void *ctx) {
    (void)ctx;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int dev_ioctl(const NpuDev *d, unsigned long req, void *arg) {
    return d->io.ioctl_fn(d->fd, req, arg, d->io.ctx);
}

static inline bool npu_align_up_u64(uint64_t val, uint64_t align, uint64_t *out) {
    if (align == 0 || (align & (align - 1u)) != 0 || val > UINT64_MAX - (align - 1u)) return false;
    *out = (val + (align - 1u)) & ~(align - 1u);
    return true;
}

static inline uint64_t mapped_extent(uint64_t nbytes) {
    uint64_t base = nbytes ? nbytes : 1u;
    if (base > UINT64_MAX - TRIPI_LOAD_OVERHANG) return 0u;
    uint64_t aligned = 0u;
    if (!npu_align_up_u64(base + TRIPI_LOAD_OVERHANG, TRIPI_PAGE_BYTES, &aligned)) return 0u;
    return aligned;
}

static void set_err(char *err_buf, size_t err_cap, const char *fmt, ...) {
    if (!err_buf || err_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

bool tripi_npu_dev_pipeline_env_default(void) {
    const char *e = getenv("TRIPI_NPU_PIPELINE");
    if (!e || !e[0]) return true;
    return (strcmp(e, "0") != 0 && strcmp(e, "off") != 0 && strcmp(e, "false") != 0);
}

static inline void npu_stats_lock(NpuDev *d) {
    if (d && d->stats_mu_init) pthread_mutex_lock(&d->stats_mu);
}

static inline void npu_stats_unlock(NpuDev *d) {
    if (d && d->stats_mu_init) pthread_mutex_unlock(&d->stats_mu);
}

void tripi_npu_dev_init(NpuDev *d, const TriPiNpuIoOps *io_opt) {
    memset(d, 0, sizeof(*d));
    d->fd               = -1;
    d->dma_lat_fd       = -1;
    d->next_job_id      = 0x5660000ULL;
    d->job_timeout_s    = 10.0;
    d->use_wait_status  = true;
    d->pipeline_enabled = tripi_npu_dev_pipeline_env_default();
    d->slot_layer[0]    = -1;
    d->slot_layer[1]    = -1;
    if (pthread_mutex_init(&d->stats_mu, NULL) == 0) {
        d->stats_mu_init = true;
    }

    d->io.open_fn     = (io_opt && io_opt->open_fn)     ? io_opt->open_fn     : posix_open;
    d->io.close_fn    = (io_opt && io_opt->close_fn)    ? io_opt->close_fn    : posix_close;
    d->io.ioctl_fn    = (io_opt && io_opt->ioctl_fn)    ? io_opt->ioctl_fn    : posix_ioctl;
    d->io.mmap_fn     = (io_opt && io_opt->mmap_fn)     ? io_opt->mmap_fn     : posix_mmap;
    d->io.munmap_fn   = (io_opt && io_opt->munmap_fn)   ? io_opt->munmap_fn   : posix_munmap;
    d->io.poll_fn     = (io_opt && io_opt->poll_fn)     ? io_opt->poll_fn     : posix_poll;
    d->io.mono_sec_fn = (io_opt && io_opt->mono_sec_fn) ? io_opt->mono_sec_fn : posix_mono_sec;
    d->io.ctx         = io_opt ? io_opt->ctx : NULL;
}

double tripi_npu_dev_mono_sec(const NpuDev *d) {
    if (d && d->io.mono_sec_fn) return d->io.mono_sec_fn(d->io.ctx);
    return posix_mono_sec(NULL);
}

bool tripi_npu_dev_pa_in_asid0(const NpuDev *d, uint64_t pa, uint64_t bytes) {
    if (!d || pa < d->asid0 || bytes == 0) return false;
    uint64_t off = pa - d->asid0;
    return (off < 0x100000000ULL) && (bytes <= 0x100000000ULL - off);
}

/* ============================================================================
 * Device Open / Close / Cache / Buffer Allocation
 * ============================================================================ */

int tripi_npu_dev_open(NpuDev *d, char *err_buf, size_t err_cap) {
    if (!d) return -1;
    if (!d->io.ioctl_fn) tripi_npu_dev_init(d, NULL);
    d->fd              = -1;
    d->dma_lat_fd      = -1;
    d->slot_layer[0]   = -1;
    d->slot_layer[1]   = -1;

    /* Hold /dev/cpu_dma_latency=0 if accessible (only with default POSIX open) */
    if (d->io.open_fn == posix_open) {
        int lfd = open("/dev/cpu_dma_latency", O_WRONLY);
        if (lfd >= 0) {
            int32_t zero = 0;
            if (write(lfd, &zero, sizeof(zero)) == (ssize_t)sizeof(zero)) d->dma_lat_fd = lfd;
            else close(lfd);
        }
    }

    d->fd = d->io.open_fn("/dev/aipu", O_RDWR, d->io.ctx);
    if (d->fd < 0) {
        set_err(err_buf, err_cap, "open(/dev/aipu) failed: %s", strerror(errno));
        return -1;
    }

    struct aipu_cap cap;
    memset(&cap, 0, sizeof(cap));
    if (dev_ioctl(d, AIPU_IOCTL_QUERY_CAP, &cap) < 0) {
        set_err(err_buf, err_cap, "QUERY_CAP failed: %s", strerror(errno));
        return -1;
    }
    if (cap.partition_cap.version != AIPU_ISA_VERSION_ZHOUYI_V3) {
        set_err(err_buf, err_cap, "unsupported AIPU ISA version %u", cap.partition_cap.version);
        return -1;
    }
    d->asid_cnt = cap.asid_cnt;
    for (int i = 0; i < 4; i++) d->asid_base[i] = cap.asid_base[i];
    d->asid0       = cap.asid_base[0];
    d->isa_version = cap.partition_cap.version;

    int gid = 0;
    if (dev_ioctl(d, AIPU_IOCTL_ALLOC_GRID_ID, &gid) < 0) {
        set_err(err_buf, err_cap, "ALLOC_GRID_ID failed: %s", strerror(errno));
        return -1;
    }
    d->grid_id = (uint32_t)gid;
    return 0;
}

void tripi_npu_dev_cache_invalidate(NpuDev *d, uint32_t bid) {
    if (!d || d->fd < 0 || bid >= d->n_bufs || !d->bufs[bid].raw_va) return;
    struct aipu_buf_desc desc = d->bufs[bid].desc;
    (void)dev_ioctl(d, AIPU_IOCTL_BUF_CACHE_INVALID, &desc);
}

int tripi_npu_dev_req_buf(NpuDev *d, uint64_t nbytes, uint32_t data_type, bool is_gm, NpuBuf *out) {
    memset(out, 0, sizeof(*out));
    if (is_gm) {
        if (nbytes > TRIPI_GM_WINDOW) return -1;
    } else if (nbytes > UINT64_MAX - 16ULL) {
        return -1;
    }
    uint64_t req_bytes = is_gm ? mapped_extent(2u * TRIPI_GM_WINDOW) : mapped_extent(nbytes + 16ULL);
    if (req_bytes == 0u || req_bytes > (uint64_t)SIZE_MAX) return -1;
    struct aipu_buf_request rq;
    memset(&rq, 0, sizeof(rq));
    rq.bytes         = req_bytes;
    rq.align_in_page = 1;
    rq.data_type     = data_type;
    rq.region        = 0;
    rq.asid          = 0;

    if (dev_ioctl(d, AIPU_IOCTL_REQ_BUF, &rq) < 0) {
        fprintf(stderr, "[tripi_npu] REQ_BUF(%llu B, dt=%u) failed: %s\n",
                (unsigned long long)req_bytes, data_type, strerror(errno));
        return -1;
    }
    if (rq.desc.bytes == 0 || rq.desc.pa == 0 || !tripi_npu_dev_pa_in_asid0(d, rq.desc.pa, rq.desc.bytes)) {
        fprintf(stderr, "[tripi_npu] REQ_BUF PA=0x%llx bytes=%llu outside ASID0 aperture (base=0x%llx)\n",
                (unsigned long long)rq.desc.pa, (unsigned long long)rq.desc.bytes,
                (unsigned long long)d->asid0);
        if (rq.desc.bytes > 0) (void)dev_ioctl(d, AIPU_IOCTL_FREE_BUF, &rq.desc);
        return -1;
    }
    void *va = d->io.mmap_fn(NULL, (size_t)rq.desc.bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                             d->fd, (off_t)rq.desc.dev_offset, d->io.ctx);
    if (va == MAP_FAILED) {
        fprintf(stderr, "[tripi_npu] mmap(REQ_BUF %llu B) failed: %s\n",
                (unsigned long long)rq.desc.bytes, strerror(errno));
        (void)dev_ioctl(d, AIPU_IOCTL_FREE_BUF, &rq.desc);
        return -1;
    }

    out->desc   = rq.desc;
    out->raw_va = va;
    out->nbytes = nbytes;
    if (is_gm) {
        uint64_t aligned_pa = 0u;
        if (!npu_align_up_u64(rq.desc.pa, TRIPI_GM_WINDOW, &aligned_pa)) {
            d->io.munmap_fn(va, (size_t)rq.desc.bytes, d->io.ctx);
            (void)dev_ioctl(d, AIPU_IOCTL_FREE_BUF, &rq.desc);
            return -1;
        }
        uint64_t off = aligned_pa - rq.desc.pa;
        if (off + TRIPI_GM_WINDOW > rq.desc.bytes || !tripi_npu_dev_pa_in_asid0(d, aligned_pa, TRIPI_GM_WINDOW)) {
            d->io.munmap_fn(va, (size_t)rq.desc.bytes, d->io.ctx);
            (void)dev_ioctl(d, AIPU_IOCTL_FREE_BUF, &rq.desc);
            return -1;
        }
        out->pa       = aligned_pa;
        out->va       = (uint8_t *)va + off;
        out->dev_addr = (uint32_t)(aligned_pa - d->asid0);
        npu_stats_lock(d);
        d->stats.gm_window_bytes += rq.desc.bytes;
        d->stats.dma_physical_bytes += rq.desc.bytes;
        npu_stats_unlock(d);
    } else {
        out->pa       = rq.desc.pa;
        out->va       = (uint8_t *)va;
        out->dev_addr = (uint32_t)(rq.desc.pa - d->asid0);
        npu_stats_lock(d);
        d->stats.dma_physical_bytes += rq.desc.bytes;
        npu_stats_unlock(d);
    }
    return 0;
}

int tripi_npu_dev_alloc_slots_and_wbufs(NpuDev *d, int n_layers, uint64_t pack_bytes,
                                        char *err_buf, size_t err_cap) {
    if (!d || n_layers <= 0 || pack_bytes == 0) return -1;
    d->slot_bytes = pack_bytes;

    for (int s = 0; s < TRIPI_NPU_MAX_SLOTS; s++) {
        struct aipu_slot_req sr;
        memset(&sr, 0, sizeof(sr));
        sr.bytes = pack_bytes;
        if (dev_ioctl(d, AIPU_IOCTL_SLOT_ALLOC, &sr) < 0 || !tripi_npu_dev_pa_in_asid0(d, sr.pa, pack_bytes)) {
            if (sr.id) { __u64 sid = sr.id; (void)dev_ioctl(d, AIPU_IOCTL_SLOT_FREE, &sid); }
            set_err(err_buf, err_cap, "SLOT_ALLOC(%llu) failed", (unsigned long long)pack_bytes);
            return -1;
        }
        d->slots[s].id       = sr.id;
        d->slots[s].pa       = sr.pa;
        d->slots[s].dev_addr = (uint32_t)(sr.pa - d->asid0);
    }

    d->wbufs   = (NpuWbuf *)calloc((size_t)n_layers, sizeof(NpuWbuf));
    d->n_wbufs = n_layers;
    if (!d->wbufs) return -1;

    for (int l = 0; l < n_layers; l++) {
        struct aipu_wbuf_req wr;
        memset(&wr, 0, sizeof(wr));
        wr.bytes = pack_bytes;
        if (dev_ioctl(d, AIPU_IOCTL_WBUF_ALLOC, &wr) < 0) {
            set_err(err_buf, err_cap, "WBUF_ALLOC(L%d) failed", l);
            return -1;
        }
        void *va = d->io.mmap_fn(NULL, (size_t)pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                                 d->fd, (off_t)(wr.mmap_offset | AIPU_WBUF_MMAP_CACHED), d->io.ctx);
        if (va == MAP_FAILED) {
            va = d->io.mmap_fn(NULL, (size_t)pack_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                               d->fd, (off_t)wr.mmap_offset, d->io.ctx);
        }
        if (va == MAP_FAILED) {
            __u64 wid = wr.id;
            (void)dev_ioctl(d, AIPU_IOCTL_WBUF_FREE, &wid);
            set_err(err_buf, err_cap, "mmap(WBUF L%d) failed", l);
            return -1;
        }
        d->wbufs[l].id    = wr.id;
        d->wbufs[l].va    = va;
        d->wbufs[l].bytes = pack_bytes;
        npu_stats_lock(d);
        d->stats.wbuf_physical_bytes += pack_bytes;
        npu_stats_unlock(d);
    }
    return 0;
}

void tripi_npu_dev_unmap_wbuf_vas(NpuDev *d) {
    if (!d || !d->wbufs) return;
    for (int l = 0; l < d->n_wbufs; l++) {
        if (d->wbufs[l].va) {
            d->io.munmap_fn(d->wbufs[l].va, (size_t)d->wbufs[l].bytes, d->io.ctx);
            d->wbufs[l].va = NULL;
        }
    }
}

void tripi_npu_dev_close(NpuDev *d) {
    if (!d) return;
    if (d->fd >= 0) {
        if (d->dma_uncertain) {
            fprintf(stderr, "[tripi_npu] warning: skipping DMA buffer free on uncertain runner\n");
        } else {
            for (uint32_t i = 0; i < d->n_bufs; i++) {
                if (d->bufs[i].raw_va) {
                    d->io.munmap_fn(d->bufs[i].raw_va, (size_t)d->bufs[i].desc.bytes, d->io.ctx);
                    (void)dev_ioctl(d, AIPU_IOCTL_FREE_BUF, &d->bufs[i].desc);
                }
            }
            for (int s = 0; s < TRIPI_NPU_MAX_SLOTS; s++) {
                if (d->slots[s].id) {
                    __u64 sid = d->slots[s].id;
                    (void)dev_ioctl(d, AIPU_IOCTL_SLOT_FREE, &sid);
                }
            }
            if (d->wbufs) {
                for (int l = 0; l < d->n_wbufs; l++) {
                    if (d->wbufs[l].va) d->io.munmap_fn(d->wbufs[l].va, (size_t)d->wbufs[l].bytes, d->io.ctx);
                    if (d->wbufs[l].id) {
                        __u64 wid = d->wbufs[l].id;
                        (void)dev_ioctl(d, AIPU_IOCTL_WBUF_FREE, &wid);
                    }
                }
            }
            if (d->pinned) {
                for (uint32_t i = 0; i < d->n_pinned; i++) {
                    if (d->pinned[i].sid) {
                        __u64 sid = d->pinned[i].sid;
                        (void)dev_ioctl(d, AIPU_IOCTL_SLOT_FREE, &sid);
                    }
                }
                for (uint32_t i = 0; i < d->n_pinned; i++) {
                    if (d->pinned[i].va) d->io.munmap_fn(d->pinned[i].va, (size_t)d->pinned[i].bytes, d->io.ctx);
                    if (d->pinned[i].wid) {
                        __u64 wid = d->pinned[i].wid;
                        (void)dev_ioctl(d, AIPU_IOCTL_WBUF_FREE, &wid);
                    }
                }
            }
        }
        d->io.close_fn(d->fd, d->io.ctx);
        d->fd = -1;
    }
    if (d->dma_lat_fd >= 0) { close(d->dma_lat_fd); d->dma_lat_fd = -1; }
    free(d->bufs);   d->bufs   = NULL; d->n_bufs   = 0;
    free(d->wbufs);  d->wbufs  = NULL; d->n_wbufs  = 0;
    free(d->pinned); d->pinned = NULL; d->n_pinned = 0;
    if (d->stats_mu_init) {
        pthread_mutex_destroy(&d->stats_mu);
        d->stats_mu_init = false;
    }
}

/* ============================================================================
 * File Pread, Pinned Chunks, and Relocation Application
 * ============================================================================ */

int tripi_npu_pread_exact(const char *path, uint8_t *dst, uint64_t nbytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[tripi_npu] open(%s) failed: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size != nbytes) {
        fprintf(stderr, "[tripi_npu] size mismatch on %s (got %lld, want %llu)\n",
                path, (long long)st.st_size, (unsigned long long)nbytes);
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
        if (!ctx->pay || !ctx->d->bufs[idx].va) {
            pthread_mutex_lock(&ctx->mu);
            ctx->err = -1;
            pthread_mutex_unlock(&ctx->mu);
            return NULL;
        }
        const char *fname = (const char *)(ctx->pay + bd->init_off);
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", ctx->cache_dir, fname);
        if (tripi_npu_pread_exact(path, ctx->d->bufs[idx].va, bd->nbytes) != 0) {
            fprintf(stderr, "[tripi_npu] failed reading external DMA weight %s (%llu B)\n",
                    path, (unsigned long long)bd->nbytes);
            pthread_mutex_lock(&ctx->mu);
            ctx->err = -1;
            pthread_mutex_unlock(&ctx->mu);
            return NULL;
        }
        tripi_npu_dev_cache_invalidate(ctx->d, idx);
    }
}

static int dev_alloc_pinned_chunk(NpuDev *d, uint64_t bytes, NpuPinnedChunk *out) {
    memset(out, 0, sizeof(*out));
    uint64_t chunk_sz = 0u;
    if (!npu_align_up_u64(bytes, 0x200000ULL, &chunk_sz)) return -1;
    if (chunk_sz == 0) chunk_sz = 0x200000ULL;
    if (chunk_sz > (uint64_t)SIZE_MAX) return -1;

    struct aipu_wbuf_req wr;
    memset(&wr, 0, sizeof(wr));
    wr.bytes = chunk_sz;
    if (dev_ioctl(d, AIPU_IOCTL_WBUF_ALLOC, &wr) < 0) {
        fprintf(stderr, "[tripi_npu] pinned WBUF_ALLOC(%llu B) failed: %s\n",
                (unsigned long long)chunk_sz, strerror(errno));
        return -1;
    }
    void *va = d->io.mmap_fn(NULL, (size_t)chunk_sz, PROT_READ | PROT_WRITE, MAP_SHARED,
                             d->fd, (off_t)wr.mmap_offset, d->io.ctx);
    if (va == MAP_FAILED) {
        __u64 wid = wr.id;
        (void)dev_ioctl(d, AIPU_IOCTL_WBUF_FREE, &wid);
        return -1;
    }
    struct aipu_slot_req sr;
    memset(&sr, 0, sizeof(sr));
    sr.bytes = chunk_sz;
    if (dev_ioctl(d, AIPU_IOCTL_SLOT_ALLOC, &sr) < 0 || !tripi_npu_dev_pa_in_asid0(d, sr.pa, chunk_sz)) {
        fprintf(stderr, "[tripi_npu] pinned SLOT_ALLOC(%llu B) failed: %s\n",
                (unsigned long long)chunk_sz, strerror(errno));
        if (sr.id) { __u64 sid = sr.id; (void)dev_ioctl(d, AIPU_IOCTL_SLOT_FREE, &sid); }
        d->io.munmap_fn(va, (size_t)chunk_sz, d->io.ctx);
        __u64 wid = wr.id;
        (void)dev_ioctl(d, AIPU_IOCTL_WBUF_FREE, &wid);
        return -1;
    }
    out->wid    = wr.id;
    out->sid    = sr.id;
    out->pa     = sr.pa;
    out->bytes  = chunk_sz;
    out->va     = va;
    out->mapped = false;
    npu_stats_lock(d);
    d->stats.wbuf_physical_bytes += chunk_sz;
    npu_stats_unlock(d);
    return 0;
}

int tripi_npu_dev_map_all_pinned(NpuDev *d, bool unmap_va) {
    for (uint32_t i = 0; i < d->n_pinned; i++) {
        if (d->pinned[i].mapped) continue;
        struct aipu_slot_map sm;
        memset(&sm, 0, sizeof(sm));
        sm.slot_id = d->pinned[i].sid;
        sm.wbuf_id = d->pinned[i].wid;
        sm.offset  = 0;
        sm.bytes   = d->pinned[i].bytes;
        if (dev_ioctl(d, AIPU_IOCTL_SLOT_MAP, &sm) < 0) {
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
            d->io.munmap_fn(d->pinned[i].va, (size_t)d->pinned[i].bytes, d->io.ctx);
            d->pinned[i].va = NULL;
        }
    }
    return 0;
}

int tripi_npu_dev_alloc_and_reloc_dir(NpuDev *d, const TriPiNpuBufDesc *bdescs, uint32_t n_bufs,
                                      const TriPiNpuReloc *relocs, uint32_t n_relocs,
                                      const uint8_t *pay, const char *cache_dir) {
    if (!d || (!bdescs && n_bufs > 0) || (!relocs && n_relocs > 0)) return -1;
    if (n_bufs == 0) return (n_relocs == 0) ? 0 : -1;
    d->bufs = (NpuBuf *)calloc(n_bufs, sizeof(NpuBuf));
    if (!d->bufs) return -1;
    d->n_bufs = n_bufs;

    /* 1. Pack zero-CMA WBUF+SLOT buffers (EXT_FILE & WBUF_PINNED) into <=256 MiB chunks */
    uint32_t *p_bids = (uint32_t *)malloc(n_bufs * sizeof(uint32_t));
    uint64_t *p_offs = (uint64_t *)malloc(n_bufs * sizeof(uint64_t));
    uint32_t *p_cidx = (uint32_t *)malloc(n_bufs * sizeof(uint32_t));
    uint64_t *c_szs  = (uint64_t *)calloc((size_t)n_bufs + 1u, sizeof(uint64_t));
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
        uint64_t need = 0u;
        if (bdescs[i].nbytes > UINT64_MAX - 16ULL ||
            !npu_align_up_u64(bdescs[i].nbytes + 16ULL, 4096ULL, &need)) {
            free(p_bids); free(p_offs); free(p_cidx); free(c_szs);
            return -1;
        }
        if (n_chunks == 0 ||
            (c_szs[n_chunks - 1] > 0 && (need > MAX_CHUNK || c_szs[n_chunks - 1] > MAX_CHUNK - need))) {
            n_chunks++;
        }
        uint32_t ci = n_chunks - 1;
        if (c_szs[ci] > UINT64_MAX - need) {
            free(p_bids); free(p_offs); free(p_cidx); free(c_szs);
            return -1;
        }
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
            if (!d->pinned[ci].va || of > d->pinned[ci].bytes ||
                bdescs[i].nbytes > d->pinned[ci].bytes - of) {
                free(p_bids); free(p_offs); free(p_cidx); free(c_szs);
                return -1;
            }
            d->bufs[i].raw_va   = NULL;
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
                if (!pay || !d->bufs[i].va || bdescs[i].init_len > d->bufs[i].nbytes) return -1;
                memcpy(d->bufs[i].va, pay + bdescs[i].init_off, (size_t)bdescs[i].init_len);
            }
            continue;
        }
        bool is_gm = (fl & TRIPI_NPU_BFLAG_GM_WINDOW) != 0;
        if (tripi_npu_dev_req_buf(d, bdescs[i].nbytes, bdescs[i].data_type, is_gm, &d->bufs[i]) != 0) return -1;
        if (!d->bufs[i].va) return -1;
        if ((fl & TRIPI_NPU_BFLAG_HAS_INIT) && bdescs[i].init_len > 0) {
            if (!pay || bdescs[i].init_len > d->bufs[i].nbytes) return -1;
            memcpy(d->bufs[i].va, pay + bdescs[i].init_off, (size_t)bdescs[i].init_len);
            if (bdescs[i].init_len < bdescs[i].nbytes) {
                memset(d->bufs[i].va + bdescs[i].init_len, 0, (size_t)(bdescs[i].nbytes - bdescs[i].init_len));
            }
        } else if (bdescs[i].nbytes > 0) {
            memset(d->bufs[i].va, 0, (size_t)bdescs[i].nbytes);
        }
        tripi_npu_dev_cache_invalidate(d, i);
    }

    if (has_ext) {
        ExtBufLoadCtx lctx = { d, bdescs, n_bufs, pay, cache_dir, 0, PTHREAD_MUTEX_INITIALIZER, 0 };
        pthread_t th[4];
        int n_created = 0;
        for (int t = 0; t < 4; t++) {
            if (pthread_create(&th[n_created], NULL, ext_buf_loader, &lctx) == 0) {
                n_created++;
            }
        }
        if (n_created == 0) {
            ext_buf_loader(&lctx);
        } else {
            for (int t = 0; t < n_created; t++) pthread_join(th[t], NULL);
        }
        pthread_mutex_destroy(&lctx.mu);
        if (lctx.err != 0) return -1;
    }

    /* 3. Apply relocations */
    for (uint32_t r = 0; r < n_relocs; r++) {
        const TriPiNpuReloc *rl = &relocs[r];
        if (rl->dst_bid >= d->n_bufs) return -1;
        uint8_t *base = d->bufs[rl->dst_bid].va;
        uint64_t dst_sz = d->bufs[rl->dst_bid].nbytes;
        if (!base) return -1;
        uint64_t write_sz = 0u;
        switch (rl->src_kind) {
            case TRIPI_NPU_RELOC_BUF_ASID0_U32:
            case TRIPI_NPU_RELOC_SLOT_ASID0_U32:
            case TRIPI_NPU_RELOC_GRID_ID_HI16:
                write_sz = 4u;
                break;
            case TRIPI_NPU_RELOC_GRID_ASID01_64:
                write_sz = 16u;
                break;
            case TRIPI_NPU_RELOC_GRID_GM_PA_64:
                write_sz = 8u;
                break;
            case TRIPI_NPU_RELOC_TASK_GRID_ID16:
                write_sz = 2u;
                break;
            default:
                fprintf(stderr, "[tripi_npu] unknown reloc kind %u\n", rl->src_kind);
                return -1;
        }
        if ((uint64_t)rl->dst_off > dst_sz || write_sz > dst_sz - (uint64_t)rl->dst_off) {
            fprintf(stderr, "[tripi_npu] reloc %u out of bounds (bid=%u off=%u need=%llu nbytes=%llu)\n",
                    r, rl->dst_bid, rl->dst_off, (unsigned long long)write_sz, (unsigned long long)dst_sz);
            return -1;
        }
        uint8_t *dst = base + rl->dst_off;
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
            default:
                fprintf(stderr, "[tripi_npu] unknown reloc kind %u\n", rl->src_kind);
                return -1;
        }
    }
    return 0;
}

/* ============================================================================
 * Single Slot Map, Job Submit, Job Wait, and W3b DAG Pipelining Core
 * ============================================================================ */

int tripi_npu_dev_slot_map(NpuDev *d, int layer) {
    if (!d || layer < 0 || layer >= d->n_wbufs) return -1;
    int par = layer % TRIPI_NPU_MAX_SLOTS;
    if (d->slot_layer[par] == layer) return 0;
    double t0 = tripi_npu_dev_mono_sec(d);
    struct aipu_slot_map sm;
    memset(&sm, 0, sizeof(sm));
    sm.slot_id = d->slots[par].id;
    sm.wbuf_id = d->wbufs[layer].id;
    sm.offset  = 0;
    sm.bytes   = d->slot_bytes;
    if (dev_ioctl(d, AIPU_IOCTL_SLOT_MAP, &sm) < 0) {
        fprintf(stderr, "[tripi_npu] SLOT_MAP(par=%d, layer=%d) failed: %s\n", par, layer, strerror(errno));
        return -1;
    }
    double dt = tripi_npu_dev_mono_sec(d) - t0;
    d->slot_layer[par] = layer;
    npu_stats_lock(d);
    d->stats.slot_maps++;
    d->stats.total_map_s += dt;
    d->telemetry.map_time_s += dt;
    npu_stats_unlock(d);
    return 0;
}

int tripi_npu_dev_submit_job(NpuDev *d, uint32_t tcb_bid, uint32_t tcb_off, uint32_t ntasks,
                             uint64_t *out_job_id) {
    if (!d || tcb_bid >= d->n_bufs || ntasks == 0 || ntasks > 65536u) return -1;
    if (tripi_npu_dev_is_quarantined(d)) return -2;

    uint64_t tcb_bytes = (3ULL + (uint64_t)ntasks) * (uint64_t)TRIPI_TCB_LEN;
    uint64_t tcb_end = 0;
    if (__builtin_add_overflow((uint64_t)tcb_off, tcb_bytes, &tcb_end) ||
        tcb_end > d->bufs[tcb_bid].nbytes ||
        tcb_end > UINT64_MAX - d->bufs[tcb_bid].pa) {
        fprintf(stderr, "[tripi_npu] SCHEDULE_JOB rejected: TCB chain OOB "
                "(bid=%u off=%u ntasks=%u need=%llu nbytes=%llu)\n",
                tcb_bid, tcb_off, ntasks, (unsigned long long)tcb_end,
                (unsigned long long)d->bufs[tcb_bid].nbytes);
        return -1;
    }

    uint64_t head_pa  = d->bufs[tcb_bid].pa + (uint64_t)tcb_off;
    uint64_t first_pa = head_pa + 3ULL * TRIPI_TCB_LEN;
    uint64_t last_pa  = head_pa + (3ULL + (uint64_t)(ntasks - 1u)) * TRIPI_TCB_LEN;

    struct aipu_job_desc jd;
    memset(&jd, 0, sizeof(jd));
    jd.job_id            = ++d->next_job_id;
    jd.aipu_arch         = 0;
    jd.aipu_version      = d->isa_version;
    jd.exec_flag         = AIPU_JOB_EXEC_FLAG_QOS_SLOW | AIPU_JOB_EXEC_FLAG_MULTI_GROUP;
    jd.enable_poll_opt   = 1;
    jd.profile_fd        = -1;
    jd.asid0_base        = d->asid0;
    jd.head_tcb_pa       = head_pa;
    jd.first_task_tcb_pa = first_pa;
    jd.last_task_tcb_pa  = last_pa;
    jd.tail_tcb_pa       = last_pa;

    if (dev_ioctl(d, AIPU_IOCTL_SCHEDULE_JOB, &jd) < 0) {
        fprintf(stderr, "[tripi_npu] SCHEDULE_JOB failed: %s (head=0x%llx first=0x%llx last=0x%llx ntasks=%u)\n",
                strerror(errno), (unsigned long long)head_pa, (unsigned long long)first_pa,
                (unsigned long long)last_pa, ntasks);
        return -1;
    }
    npu_stats_lock(d);
    d->stats.jobs_submitted++;
    d->telemetry.jobs_submitted++;
    npu_stats_unlock(d);
    if (out_job_id) *out_job_id = jd.job_id;
    return 0;
}

static bool remove_inflight(uint64_t *ids, uint32_t *io_n, uint64_t target) {
    for (uint32_t i = 0; i < *io_n; i++) {
        if (ids[i] == target) {
            ids[i] = ids[*io_n - 1u];
            (*io_n)--;
            return true;
        }
    }
    return false;
}

int tripi_npu_dev_wait_any(NpuDev *d, uint64_t *inflight_ids, uint32_t *io_n_inflight,
                           double deadline_s, uint64_t *out_done_ids, uint32_t *out_n_done) {
    if (!d || !inflight_ids || !io_n_inflight || *io_n_inflight == 0) return -1;
    if (out_n_done) *out_n_done = 0;

    struct aipu_job_status_desc st[16];
    double t_wait0 = tripi_npu_dev_mono_sec(d);

    for (;;) {
        double now = tripi_npu_dev_mono_sec(d);
        double rem = deadline_s - now;
        if (rem <= 0.0) {
            npu_stats_lock(d);
            d->telemetry.exposed_wait_s += (now - t_wait0);
            npu_stats_unlock(d);
            fprintf(stderr, "[tripi_npu] job 0x%llx timed out (quarantining runner)\n",
                    (unsigned long long)inflight_ids[0]);
            d->dma_uncertain = true;
            tripi_npu_dev_quarantine(d, -2);
            return -2;
        }

        uint32_t got_cnt = 0;
        bool got_status = false;

        if (d->use_wait_status) {
            struct aipu_wait_status ws;
            memset(&ws, 0, sizeof(ws));
            ws.job_id     = inflight_ids[0];
            ws.timeout_ns = (uint64_t)(rem * 1e9);
            ws.statuses   = (uint64_t)(uintptr_t)st;
            ws.max_count  = 16;
            ws.flags      = AIPU_WAIT_FLAG_OF_THIS_THR | AIPU_WAIT_FLAG_BUSY_POLL;
            if (dev_ioctl(d, AIPU_IOCTL_WAIT_STATUS, &ws) == 0) {
                got_cnt = ws.completed_count;
                if (got_cnt > 16u) got_cnt = 16u;
                got_status = true;
            } else if (errno == ENOTTY || errno == EINVAL) {
                d->use_wait_status = false;
            } else if (errno == ETIMEDOUT || errno == EAGAIN) {
                continue;
            } else {
                npu_stats_lock(d);
                d->telemetry.exposed_wait_s += (tripi_npu_dev_mono_sec(d) - t_wait0);
                npu_stats_unlock(d);
                fprintf(stderr, "[tripi_npu] WAIT_STATUS failed: %s\n", strerror(errno));
                d->dma_uncertain = true;
                tripi_npu_dev_quarantine(d, -1);
                return -1;
            }
        }

        if (!got_status) {
            struct pollfd pfd = { d->fd, POLLIN | POLLERR, 0 };
            int pr = d->io.poll_fn(&pfd, 1, (int)(rem * 1e3) + 1, d->io.ctx);
            if (pr < 0 && errno == EINTR) continue;
            struct aipu_job_status_query q;
            memset(&q, 0, sizeof(q));
            q.max_cnt        = 16;
            q.of_this_thread = 1;
            q.status         = st;
            if (dev_ioctl(d, AIPU_IOCTL_QUERY_STATUS, &q) < 0) {
                npu_stats_lock(d);
                d->telemetry.exposed_wait_s += (tripi_npu_dev_mono_sec(d) - t_wait0);
                npu_stats_unlock(d);
                fprintf(stderr, "[tripi_npu] QUERY_STATUS failed: %s\n", strerror(errno));
                d->dma_uncertain = true;
                tripi_npu_dev_quarantine(d, -1);
                return -1;
            }
            got_cnt = q.poll_cnt;
            if (got_cnt > 16u) got_cnt = 16u;
        }

        uint32_t matched = 0;
        for (uint32_t k = 0; k < got_cnt; k++) {
            if (st[k].state != AIPU_JOB_STATE_DONE) {
                npu_stats_lock(d);
                d->telemetry.exposed_wait_s += (tripi_npu_dev_mono_sec(d) - t_wait0);
                npu_stats_unlock(d);
                fprintf(stderr, "[tripi_npu] job 0x%llx EXCEPTION state=%u\n",
                        (unsigned long long)st[k].job_id, st[k].state);
                d->dma_uncertain = true;
                tripi_npu_dev_quarantine(d, -1);
                return -1;
            }
            if (remove_inflight(inflight_ids, io_n_inflight, st[k].job_id)) {
                npu_stats_lock(d);
                d->stats.jobs_completed++;
                d->telemetry.jobs_completed++;
                npu_stats_unlock(d);
                if (out_done_ids && matched < 16u) out_done_ids[matched] = st[k].job_id;
                matched++;
            }
        }
        if (matched > 0) {
            npu_stats_lock(d);
            d->telemetry.exposed_wait_s += (tripi_npu_dev_mono_sec(d) - t_wait0);
            npu_stats_unlock(d);
            if (out_n_done) *out_n_done = matched;
            return 0;
        }
    }
}

int tripi_npu_dev_submit_and_wait(NpuDev *d, uint32_t tcb_bid, uint32_t tcb_off, uint32_t ntasks) {
    uint64_t jid = 0;
    int rc = tripi_npu_dev_submit_job(d, tcb_bid, tcb_off, ntasks, &jid);
    if (rc != 0) return rc;
    double timeout_s = (d->job_timeout_s > 0.0) ? d->job_timeout_s : 10.0;
    double deadline  = tripi_npu_dev_mono_sec(d) + timeout_s;
    uint64_t inflight[1] = { jid };
    uint32_t n_inf = 1;
    return tripi_npu_dev_wait_any(d, inflight, &n_inf, deadline, NULL, NULL);
}

/* ============================================================================
 * W3b Dependency-DAG Pipelined Execution
 * ============================================================================ */

static int build_dep_masks(const TriPiNpuJobDesc *jobs, uint32_t n_jobs,
                           const uint64_t *dep_masks_opt, uint64_t *out_masks) {
    if (n_jobs > 64u) return -EINVAL;
    for (uint32_t i = 0; i < n_jobs; i++) {
        uint64_t mask = 0;
        if (dep_masks_opt) {
            mask = dep_masks_opt[i];
        } else if (jobs[i].flags & TRIPI_NPU_JOB_FLAG_HAS_DEP_MASK) {
            mask = (uint64_t)((jobs[i].flags >> TRIPI_NPU_JOB_DEP_MASK_SHIFT) & 0xFFFFu);
        } else if (jobs[i].flags & TRIPI_NPU_JOB_FLAG_INDEPENDENT) {
            mask = 0;
        } else if (i > 0) {
            /* Default legacy semantics (flags == 0): strict serial dependency on job i-1 */
            mask = (1ULL << (i - 1u));
        }
        /* Reject self-dependency or out-of-range job indices */
        uint64_t valid_bits = (n_jobs == 64u) ? ~0ULL : ((1ULL << n_jobs) - 1ULL);
        if ((mask & ~valid_bits) != 0 || (mask & (1ULL << i)) != 0) {
            return -EINVAL;
        }
        out_masks[i] = mask;
    }

    /* Validate acyclicity via Kahn's topological sweep before touching hardware */
    uint64_t done_mask = 0;
    uint32_t visited = 0;
    while (visited < n_jobs) {
        uint32_t progressed = 0;
        for (uint32_t i = 0; i < n_jobs; i++) {
            if (done_mask & (1ULL << i)) continue;
            if ((out_masks[i] & ~done_mask) == 0) {
                done_mask |= (1ULL << i);
                visited++;
                progressed++;
            }
        }
        if (progressed == 0) return -EINVAL; /* Cycle detected */
    }
    return 0;
}

int tripi_npu_dev_run_jobs_dag(NpuDev *d, const TriPiNpuJobDesc *jobs, uint32_t n_jobs,
                               const uint64_t *dep_masks_opt) {
    if (!d || (!jobs && n_jobs > 0)) return -1;
    if (n_jobs == 0) return 0;
    if (tripi_npu_dev_is_quarantined(d)) return -2;

    /* Fast serial path when pipelining is disabled or single job */
    if (!d->pipeline_enabled || n_jobs == 1u || n_jobs > 64u) {
        for (uint32_t i = 0; i < n_jobs; i++) {
            int rc = tripi_npu_dev_submit_and_wait(d, jobs[i].tcb_bid, jobs[i].tcb_off, jobs[i].ntasks);
            if (rc != 0) return rc;
        }
        return 0;
    }

    uint64_t deps[64];
    if (build_dep_masks(jobs, n_jobs, dep_masks_opt, deps) != 0) {
        return -EINVAL;
    }

    uint64_t submitted_mask = 0;
    uint64_t completed_mask = 0;
    uint64_t job_ids[64];
    memset(job_ids, 0, sizeof(job_ids));

    uint64_t inflight_ids[TRIPI_NPU_MAX_INFLIGHT];
    uint32_t n_inflight = 0;
    uint32_t n_completed = 0;

    double timeout_s = (d->job_timeout_s > 0.0) ? d->job_timeout_s : 10.0;

    while (n_completed < n_jobs) {
        /* 1. Submit all ready jobs whose prerequisites are satisfied (up to MAX_INFLIGHT) */
        uint32_t submitted_this_wave = 0;
        for (uint32_t i = 0; i < n_jobs && n_inflight < TRIPI_NPU_MAX_INFLIGHT; i++) {
            uint64_t bit = 1ULL << i;
            if (submitted_mask & bit) continue;
            if ((deps[i] & ~completed_mask) != 0) continue;

            uint64_t jid = 0;
            int rc = tripi_npu_dev_submit_job(d, jobs[i].tcb_bid, jobs[i].tcb_off, jobs[i].ntasks, &jid);
            if (rc != 0) {
                if (n_inflight > 0) d->dma_uncertain = true;
                tripi_npu_dev_quarantine(d, rc);
                return rc;
            }
            submitted_mask |= bit;
            job_ids[i] = jid;
            inflight_ids[n_inflight++] = jid;
            submitted_this_wave++;
        }

        npu_stats_lock(d);
        if (n_inflight > d->telemetry.max_inflight_observed) {
            d->telemetry.max_inflight_observed = n_inflight;
        }
        if (submitted_this_wave > 1u || n_inflight > 1u) {
            d->telemetry.pipelined_waves++;
        }
        npu_stats_unlock(d);
        if (n_inflight == 0) return -1;

        /* 2. Wait for at least one in-flight job to complete, then immediately unblock dependents */
        double deadline = tripi_npu_dev_mono_sec(d) + timeout_s;
        uint64_t done_ids[16];
        uint32_t n_done = 0;
        int wrc = tripi_npu_dev_wait_any(d, inflight_ids, &n_inflight, deadline, done_ids, &n_done);
        if (wrc != 0) {
            if (n_inflight > 0) d->dma_uncertain = true;
            return wrc;
        }
        for (uint32_t k = 0; k < n_done; k++) {
            for (uint32_t i = 0; i < n_jobs; i++) {
                if ((submitted_mask & (1ULL << i)) && !(completed_mask & (1ULL << i)) &&
                    job_ids[i] == done_ids[k]) {
                    completed_mask |= (1ULL << i);
                    n_completed++;
                    break;
                }
            }
        }
    }
    return 0;
}

void tripi_npu_dev_get_stats(const NpuDev *d, TriPiNpuMoeStats *out) {
    if (!d || !out) return;
    NpuDev *m = (NpuDev *)d;
    npu_stats_lock(m);
    *out = m->stats;
    npu_stats_unlock(m);
}

void tripi_npu_dev_add_exec_s(NpuDev *d, double dt) {
    if (!d) return;
    npu_stats_lock(d);
    d->stats.total_exec_s += dt;
    npu_stats_unlock(d);
}

void tripi_npu_dev_set_cold_to_ready_s(NpuDev *d, double dt) {
    if (!d) return;
    npu_stats_lock(d);
    d->telemetry.cold_to_ready_s = dt;
    npu_stats_unlock(d);
}

void tripi_npu_dev_get_telemetry(const NpuDev *d, TriPiNpuCoreTelemetry *out) {
    if (!d || !out) return;
    NpuDev *m = (NpuDev *)d;
    npu_stats_lock(m);
    *out = m->telemetry;
    out->pipeline_enabled = m->pipeline_enabled;
    npu_stats_unlock(m);
}

void tripi_npu_dev_reset_stats(NpuDev *d) {
    if (!d) return;
    npu_stats_lock(d);
    d->stats.jobs_submitted = 0;
    d->stats.jobs_completed = 0;
    d->stats.slot_maps      = 0;
    d->stats.total_exec_s   = 0.0;
    d->stats.total_map_s    = 0.0;
    d->telemetry.exposed_wait_s        = 0.0;
    d->telemetry.map_time_s            = 0.0;
    d->telemetry.jobs_submitted        = 0;
    d->telemetry.jobs_completed        = 0;
    d->telemetry.pipelined_waves       = 0;
    d->telemetry.max_inflight_observed = 0;
    npu_stats_unlock(d);
}
