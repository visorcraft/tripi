/*
 * tripi_anima_npu.c - Direct-C11 /dev/aipu Zhouyi V3 NPU Replay Runtime for Anima-Gem-2.9B (TNPU0005).
 *
 * Included by csrc/tripi_npu.c so it shares NpuDev (/dev/aipu ioctl, WBUF+SLOT, SYNC_TO_GM)
 * and exports tripi_npu_anima_* symbols through libtripi_npu.so.1.
 */
#include "tripi_anima_npu.h"

struct TriPiNpuAnima {
    NpuDev                 dev;
    TriPiAnimaBundleHeader hdr;
    TriPiAnimaGraphDesc   *graphs;
    uint32_t               n_graphs;
    TriPiNpuJobDesc       *jobs;
    uint32_t               n_jobs;
    TriPiNpuAnimaInfo      info;

    /* Dedicated cpu0-pinned async worker thread */
    pthread_t       worker;
    bool            worker_started;
    pthread_mutex_t mu;
    pthread_cond_t  cv_go;
    pthread_cond_t  cv_done;
    int             task_kind;   /* 0=idle, 1=prefetch, 2=run, 3=stop */
    int             task_layer;
    int             task_mat;
    int             task_tile;
    bool            busy;
    int             last_err;
    double          last_dt;
};

int tripi_npu_anima_validate_buffer(const uint8_t *data, size_t file_size,
                                    TriPiAnimaBundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    if (!data || file_size < sizeof(TriPiAnimaBundleHeader)) {
        set_err(err_buf, err_cap, "TNPU0005 buffer too small (%zu bytes)", file_size);
        return -1;
    }
    TriPiAnimaBundleHeader h;
    memcpy(&h, data, sizeof(h));
    if (memcmp(h.magic, TRIPI_NPU_ANIMA_MAGIC, 8) != 0) {
        set_err(err_buf, err_cap, "bad TNPU0005 magic");
        return -2;
    }
    if (h.version != 1u || h.header_bytes != sizeof(TriPiAnimaBundleHeader)) {
        set_err(err_buf, err_cap, "unsupported TNPU0005 version=%u header_bytes=%u", h.version, h.header_bytes);
        return -3;
    }
    if (h.nl <= 0 || h.nl > 128 || (h.fmt != TRIPI_NPU_ANIMA_FMT_Q8 && h.fmt != TRIPI_NPU_ANIMA_FMT_Q4T)) {
        set_err(err_buf, err_cap, "invalid TNPU0005 nl=%d fmt=%d", h.nl, h.fmt);
        return -4;
    }
    if (h.n_tiles == 0 || h.n_tiles > TRIPI_NPU_ANIMA_MAX_TILES ||
        h.n_bufs == 0 || h.n_graphs == 0 || h.n_jobs == 0 || h.pack_bytes == 0 || (h.pack_bytes & 4095ULL)) {
        set_err(err_buf, err_cap, "invalid TNPU0005 section counts or pack_bytes");
        return -5;
    }
    uint64_t end_bufs   = h.off_bufs   + (uint64_t)h.n_bufs   * sizeof(TriPiNpuBufDesc);
    uint64_t end_relocs = h.off_relocs + (uint64_t)h.n_relocs * sizeof(TriPiNpuReloc);
    uint64_t end_graphs = h.off_graphs + (uint64_t)h.n_graphs * sizeof(TriPiAnimaGraphDesc);
    uint64_t end_jobs   = h.off_jobs   + (uint64_t)h.n_jobs   * sizeof(TriPiNpuJobDesc);
    if (end_bufs > file_size || end_relocs > file_size || end_graphs > file_size ||
        end_jobs > file_size || h.off_payload > file_size) {
        set_err(err_buf, err_cap, "TNPU0005 section bounds exceed file size %zu", file_size);
        return -6;
    }
    if (h.bid_x_in < 0 || (uint32_t)h.bid_x_in >= h.n_bufs ||
        h.bid_y_out < 0 || (uint32_t)h.bid_y_out >= h.n_bufs) {
        set_err(err_buf, err_cap, "invalid TNPU0005 bid_x_in=%d bid_y_out=%d", h.bid_x_in, h.bid_y_out);
        return -7;
    }
    const TriPiNpuBufDesc *bufs = (const TriPiNpuBufDesc *)(data + h.off_bufs);
    uint64_t payload_sz = file_size - h.off_payload;
    for (uint32_t i = 0; i < h.n_bufs; i++) {
        if (bufs[i].flags & TRIPI_NPU_BFLAG_HAS_INIT) {
            if (bufs[i].init_off > payload_sz || bufs[i].init_len > payload_sz - bufs[i].init_off ||
                bufs[i].init_len > bufs[i].nbytes) {
                set_err(err_buf, err_cap, "TNPU0005 buf[%u] init out of bounds", i);
                return -8;
            }
        }
    }
    const TriPiNpuReloc *relocs = (const TriPiNpuReloc *)(data + h.off_relocs);
    for (uint32_t r = 0; r < h.n_relocs; r++) {
        if (relocs[r].dst_bid >= h.n_bufs) {
            set_err(err_buf, err_cap, "TNPU0005 reloc[%u] dst_bid out of range", r);
            return -9;
        }
        if (relocs[r].src_kind == TRIPI_NPU_RELOC_SLOT_ASID0_U32 && relocs[r].src_id >= TRIPI_NPU_MAX_SLOTS) {
            set_err(err_buf, err_cap, "TNPU0005 reloc[%u] slot out of range", r);
            return -10;
        }
    }
    const TriPiAnimaGraphDesc *graphs = (const TriPiAnimaGraphDesc *)(data + h.off_graphs);
    for (uint32_t g = 0; g < h.n_graphs; g++) {
        if (graphs[g].par < 0 || graphs[g].par >= TRIPI_NPU_MAX_SLOTS ||
            graphs[g].mat_idx < 0 || graphs[g].mat_idx >= TRIPI_ANIMA_MAT_COUNT ||
            graphs[g].n_jobs == 0 || (uint64_t)graphs[g].job_first + graphs[g].n_jobs > h.n_jobs) {
            set_err(err_buf, err_cap, "TNPU0005 graph[%u] invalid", g);
            return -11;
        }
    }
    if (out_hdr) *out_hdr = h;
    return 0;
}

static int npu_anima_stat_weights(const char *dir, const TriPiAnimaBundleHeader *h, char *err_buf, size_t err_cap) {
    char path[1024];
    for (int l = 0; l < h->nl; l++) {
        snprintf(path, sizeof(path), "%s/L%d_npu.bin", dir, l);
        struct stat st;
        if (stat(path, &st) != 0 || (uint64_t)st.st_size < h->pack_bytes) {
            set_err(err_buf, err_cap, "missing or truncated %s (need %llu bytes)",
                    path, (unsigned long long)h->pack_bytes);
            return -1;
        }
    }
    return 0;
}

int tripi_npu_anima_validate_dir(const char *npu_cache_dir,
                                 TriPiAnimaBundleHeader *out_hdr, char *err_buf, size_t err_cap) {
    if (!npu_cache_dir || !npu_cache_dir[0]) return -1;
    char bp[1024];
    snprintf(bp, sizeof(bp), "%s/tripi_anima.tnpu", npu_cache_dir);
    int fd = open(bp, O_RDONLY);
    if (fd < 0) { set_err(err_buf, err_cap, "missing %s", bp); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiAnimaBundleHeader)) { close(fd); return -1; }
    uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) return -1;
    TriPiAnimaBundleHeader h;
    int rc = tripi_npu_anima_validate_buffer(mm, (size_t)st.st_size, &h, err_buf, err_cap);
    munmap(mm, (size_t)st.st_size);
    if (rc != 0) return rc;
    if (npu_anima_stat_weights(npu_cache_dir, &h, err_buf, err_cap) != 0) return -20;
    if (out_hdr) *out_hdr = h;
    return 0;
}

typedef struct {
    TriPiNpuAnima  *npu;
    const char     *dir;
    int             next_l;
    pthread_mutex_t mu;
    int             err;
} AnimaLoadCtx;

static void *anima_wbuf_loader(void *arg) {
    AnimaLoadCtx *ctx = (AnimaLoadCtx *)arg;
    TriPiNpuAnima *npu = ctx->npu;
    char path[1024];
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        int l = ctx->next_l++;
        int err = ctx->err;
        pthread_mutex_unlock(&ctx->mu);
        if (err != 0 || l >= npu->hdr.nl) return NULL;

        uint8_t *base = (uint8_t *)npu->dev.wbufs[l].va;
        snprintf(path, sizeof(path), "%s/L%d_npu.bin", ctx->dir, l);
        if (pread_exact(path, base, npu->hdr.pack_bytes) != 0) {
            pthread_mutex_lock(&ctx->mu);
            ctx->err = -1;
            pthread_mutex_unlock(&ctx->mu);
            return NULL;
        }
    }
}

static void anima_dc_clean(const void *ptr, size_t nbytes) {
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + nbytes;
    for (; p < end; p += 64u) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

static void anima_dc_inval(void *ptr, size_t nbytes) {
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + nbytes;
    for (; p < end; p += 64u) {
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

static int anima_run_graph(TriPiNpuAnima *npu, int layer, int mat_idx, int tile_m) {
    if (dev_slot_map(&npu->dev, layer) != 0) return -1;
    int par = layer % TRIPI_NPU_MAX_SLOTS;
    const TriPiAnimaGraphDesc *gd = NULL;
    for (uint32_t i = 0; i < npu->n_graphs; i++) {
        if (npu->graphs[i].par == par && npu->graphs[i].mat_idx == mat_idx &&
            npu->graphs[i].tile_m == tile_m) {
            gd = &npu->graphs[i];
            break;
        }
    }
    if (!gd) return -2;
    for (uint32_t j = 0; j < gd->n_jobs; j++) {
        const TriPiNpuJobDesc *jb = &npu->jobs[gd->job_first + j];
        int rc = dev_submit_and_wait(&npu->dev, jb->tcb_bid, jb->tcb_off, jb->ntasks);
        if (rc != 0) return rc;
    }
    return 0;
}

static void *anima_worker_loop(void *arg) {
    TriPiNpuAnima *npu = (TriPiNpuAnima *)arg;
    /* Pin async NPU ioctl/cache worker to an A520 efficiency core so all 8 A720 big cores stay 100% active */
    int pin_cpu = npu_parse_pin_cpu(tripi_cpu_topo()->valid ? tripi_cpu_topo()->npu_helper : 1);
    if (pin_cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(pin_cpu, &cs);
        (void)sched_setaffinity(0, sizeof(cs), &cs);
    }
    pthread_mutex_lock(&npu->mu);
    for (;;) {
        while (npu->task_kind == 0) pthread_cond_wait(&npu->cv_go, &npu->mu);
        int kind  = npu->task_kind;
        int layer = npu->task_layer;
        int mat   = npu->task_mat;
        int tile  = npu->task_tile;
        npu->task_kind = 0;
        if (kind == 3) {
            npu->busy = false;
            pthread_cond_broadcast(&npu->cv_done);
            pthread_mutex_unlock(&npu->mu);
            return NULL;
        }
        pthread_mutex_unlock(&npu->mu);
        double t0 = mono_sec();
        int rc = (kind == 1) ? dev_slot_map(&npu->dev, layer) : anima_run_graph(npu, layer, mat, tile);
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

static int anima_join(TriPiNpuAnima *npu, double *out_dt) {
    pthread_mutex_lock(&npu->mu);
    while (npu->busy) pthread_cond_wait(&npu->cv_done, &npu->mu);
    int err = npu->last_err;
    if (out_dt) *out_dt = npu->last_dt;
    npu->last_err = 0;
    pthread_mutex_unlock(&npu->mu);
    return err;
}

TriPiNpuAnima *tripi_npu_anima_open(const char *npu_cache_dir, char *err_buf, size_t err_cap) {
    double t0 = mono_sec();
    if (!npu_cache_dir || !npu_cache_dir[0]) return NULL;
    TriPiAnimaBundleHeader h;
    char bp[1024];
    snprintf(bp, sizeof(bp), "%s/tripi_anima.tnpu", npu_cache_dir);
    int fd = open(bp, O_RDONLY);
    if (fd < 0) { set_err(err_buf, err_cap, "missing %s", bp); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiAnimaBundleHeader)) { close(fd); return NULL; }
    uint8_t *mm = (uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mm == MAP_FAILED) return NULL;
    if (tripi_npu_anima_validate_buffer(mm, (size_t)st.st_size, &h, err_buf, err_cap) != 0) {
        munmap(mm, (size_t)st.st_size);
        return NULL;
    }
    if (npu_anima_stat_weights(npu_cache_dir, &h, err_buf, err_cap) != 0) {
        munmap(mm, (size_t)st.st_size);
        return NULL;
    }

    TriPiNpuAnima *npu = (TriPiNpuAnima *)calloc(1, sizeof(TriPiNpuAnima));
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
            set_err(err_buf, err_cap, "WBUF_ALLOC(L%d) failed", l);
            goto fail;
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
        AnimaLoadCtx lctx = { npu, npu_cache_dir, 0, PTHREAD_MUTEX_INITIALIZER, 0 };
        pthread_t th[4];
        for (int t = 0; t < 4; t++) pthread_create(&th[t], NULL, anima_wbuf_loader, &lctx);
        for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
        pthread_mutex_destroy(&lctx.mu);
        if (lctx.err != 0) { set_err(err_buf, err_cap, "Anima NPU weight load failed"); goto fail; }
        for (int l = 0; l < h.nl; l++) {
            munmap(npu->dev.wbufs[l].va, (size_t)npu->dev.wbufs[l].bytes);
            npu->dev.wbufs[l].va = NULL;
        }
    }

    npu->n_graphs = h.n_graphs;
    npu->n_jobs   = h.n_jobs;
    npu->graphs   = (TriPiAnimaGraphDesc *)malloc(h.n_graphs * sizeof(TriPiAnimaGraphDesc));
    npu->jobs     = (TriPiNpuJobDesc *)malloc(h.n_jobs * sizeof(TriPiNpuJobDesc));
    if (!npu->graphs || !npu->jobs) goto fail;
    memcpy(npu->graphs, mm + h.off_graphs, h.n_graphs * sizeof(TriPiAnimaGraphDesc));
    memcpy(npu->jobs,   mm + h.off_jobs,   h.n_jobs   * sizeof(TriPiNpuJobDesc));

    if (dev_alloc_and_reloc_dir(&npu->dev,
                                (const TriPiNpuBufDesc *)(mm + h.off_bufs), h.n_bufs,
                                (const TriPiNpuReloc *)(mm + h.off_relocs), h.n_relocs,
                                mm + h.off_payload, NULL) != 0) {
        set_err(err_buf, err_cap, "Anima NPU DMA buffer allocation/relocation failed");
        goto fail;
    }
    munmap(mm, (size_t)st.st_size);
    mm = NULL;

    double gm_preload_s = 0.0;
    if (h.gm_text_pages > 0 && h.preload_tcb_bid >= 0 && h.preload_ntasks > 0) {
        double t_gm0 = mono_sec();
        if (dev_submit_and_wait(&npu->dev, (uint32_t)h.preload_tcb_bid, h.preload_tcb_off, h.preload_ntasks) != 0) {
            set_err(err_buf, err_cap, "Anima NPU SYNC_TO_GM preload failed");
            goto fail;
        }
        gm_preload_s = mono_sec() - t_gm0;
    }

    if (pthread_create(&npu->worker, NULL, anima_worker_loop, npu) != 0) {
        set_err(err_buf, err_cap, "pthread_create failed");
        goto fail;
    }
    npu->worker_started = true;

    memset(&npu->info, 0, sizeof(npu->info));
    npu->info.nl = h.nl;
    npu->info.fmt = h.fmt;
    for (int i = 0; i < 4; i++) {
        npu->info.n_npu[i] = h.n_npu[i];
        npu->info.n_cpu[i] = h.n_cpu[i];
        npu->info.k_dim[i] = h.k_dim[i];
    }
    npu->info.n_tiles = (int32_t)h.n_tiles;
    int32_t max_t = 0;
    for (uint32_t i = 0; i < h.n_tiles; i++) {
        npu->info.tiles[i] = h.tiles[i];
        if (h.tiles[i] > max_t) max_t = h.tiles[i];
    }
    npu->info.max_tile = max_t;
    npu->info.va_x_in  = npu->dev.bufs[h.bid_x_in].va;
    npu->info.va_y_out = npu->dev.bufs[h.bid_y_out].va;
    npu->info.load_s   = mono_sec() - t0;
    npu->info.gm_preload_s = gm_preload_s;
    npu->info.wbuf_bytes = npu->dev.stats.wbuf_physical_bytes;
    npu->info.wbuf_gb = (double)npu->dev.stats.wbuf_physical_bytes / 1e9;
    return npu;

fail:
    if (mm) munmap(mm, (size_t)st.st_size);
    tripi_npu_anima_close(npu);
    return NULL;
}

void tripi_npu_anima_close(TriPiNpuAnima *npu) {
    if (!npu) return;
    if (npu->worker_started) {
        pthread_mutex_lock(&npu->mu);
        while (npu->busy) pthread_cond_wait(&npu->cv_done, &npu->mu);
        npu->task_kind = 3;
        npu->busy = true;
        pthread_cond_signal(&npu->cv_go);
        pthread_mutex_unlock(&npu->mu);
        pthread_join(npu->worker, NULL);
    }
    dev_close_aipu(&npu->dev);
    free(npu->graphs);
    free(npu->jobs);
    pthread_mutex_destroy(&npu->mu);
    pthread_cond_destroy(&npu->cv_go);
    pthread_cond_destroy(&npu->cv_done);
    free(npu);
}

void tripi_npu_anima_info(const TriPiNpuAnima *npu, TriPiNpuAnimaInfo *out) {
    if (!npu || !out) return;
    *out = npu->info;
}

void tripi_npu_anima_stats(const TriPiNpuAnima *npu, TriPiNpuMoeStats *out) {
    if (!npu || !out) return;
    *out = npu->dev.stats;
}

void tripi_npu_anima_reset_stats(TriPiNpuAnima *npu) {
    if (!npu) return;
    npu->dev.stats.jobs_submitted = 0;
    npu->dev.stats.jobs_completed = 0;
    npu->dev.stats.slot_maps = 0;
    npu->dev.stats.total_exec_s = 0.0;
    npu->dev.stats.total_map_s = 0.0;
}

int tripi_npu_anima_is_quarantined(const TriPiNpuAnima *npu) {
    return (npu && npu->dev.quarantined) ? 1 : 0;
}

int tripi_npu_anima_last_error(const TriPiNpuAnima *npu) {
    return npu ? npu->dev.sticky_err : -1;
}

int tripi_npu_anima_prefetch_async(TriPiNpuAnima *npu, int layer) {
    if (!npu || layer < 0 || layer >= npu->hdr.nl) return -1;
    if (npu->dev.quarantined) return -2;
    if (npu->dev.slot_layer[layer % TRIPI_NPU_MAX_SLOTS] == layer) return 0;
    if (anima_join(npu, NULL) != 0) return -2;
    pthread_mutex_lock(&npu->mu);
    npu->task_kind = 1;
    npu->task_layer = layer;
    npu->busy = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

int tripi_npu_anima_submit_async(TriPiNpuAnima *npu, int layer, int mat_idx, int tile_m) {
    if (!npu || layer < 0 || layer >= npu->hdr.nl ||
        mat_idx < 0 || mat_idx >= TRIPI_ANIMA_MAT_COUNT || tile_m <= 0) return -1;
    if (npu->dev.quarantined) return -2;
    if (anima_join(npu, NULL) != 0) return -2;
    /* Clean x_in on the calling A720 core (where memcpy just populated L1/L2) before waking A520 ioctl thread */
    static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
    int s = MAT_SH[mat_idx];
    size_t x_bytes = (size_t)tile_m * (size_t)npu->hdr.k_dim[s] * sizeof(float);
    anima_dc_clean(npu->info.va_x_in, x_bytes);
    pthread_mutex_lock(&npu->mu);
    npu->task_kind = 2;
    npu->task_layer = layer;
    npu->task_mat = mat_idx;
    npu->task_tile = tile_m;
    npu->busy = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

double tripi_npu_anima_wait(TriPiNpuAnima *npu) {
    if (!npu) return -1.0;
    double dt = 0.0;
    int err = anima_join(npu, &dt);
    if (err == 0 && npu->task_mat >= 0 && npu->task_mat < TRIPI_ANIMA_MAT_COUNT && npu->task_tile > 0) {
        static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
        int s = MAT_SH[npu->task_mat];
        size_t y_bytes = (size_t)npu->task_tile * (size_t)npu->hdr.n_npu[s] * sizeof(float);
        anima_dc_inval(npu->info.va_y_out, y_bytes);
    }
    return (err == 0) ? dt : -1.0;
}
