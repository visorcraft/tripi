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
    int             done_kind;
    int             done_mat;
    int             done_tile;
    bool            busy;
    int             last_err;
    double          last_dt;
    int             task_valid_m;
    int             done_valid_m;
    bool            graph_lut_ready;
    int32_t         graph_lut[TRIPI_NPU_MAX_SLOTS][TRIPI_ANIMA_MAT_COUNT][TRIPI_NPU_ANIMA_MAX_TILES];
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
        h.n_bufs == 0 || h.n_bufs > 8192u ||
        h.n_graphs == 0 || h.n_graphs > 1024u ||
        h.n_jobs == 0 || h.n_jobs > 65536u ||
        h.n_relocs > 2000000u ||
        h.pack_bytes == 0 || h.pack_bytes > 0x80000000ULL || (h.pack_bytes & 4095ULL)) {
        set_err(err_buf, err_cap, "invalid TNPU0005 section counts or pack_bytes");
        return -5;
    }
    uint64_t sb = 0, sr = 0, sgr = 0, sjb = 0;
    uint64_t end_bufs = 0, end_relocs = 0, end_graphs = 0, end_jobs = 0;
    if (!u64_mul_ok(h.n_bufs,   sizeof(TriPiNpuBufDesc),     &sb)  ||
        !u64_mul_ok(h.n_relocs, sizeof(TriPiNpuReloc),       &sr)  ||
        !u64_mul_ok(h.n_graphs, sizeof(TriPiAnimaGraphDesc), &sgr) ||
        !u64_mul_ok(h.n_jobs,   sizeof(TriPiNpuJobDesc),     &sjb) ||
        h.off_bufs   < sizeof(h) || !u64_add_ok(h.off_bufs,   sb,  &end_bufs)   || end_bufs   > file_size ||
        h.off_relocs < sizeof(h) || !u64_add_ok(h.off_relocs, sr,  &end_relocs) || end_relocs > file_size ||
        h.off_graphs < sizeof(h) || !u64_add_ok(h.off_graphs, sgr, &end_graphs) || end_graphs > file_size ||
        h.off_jobs   < sizeof(h) || !u64_add_ok(h.off_jobs,   sjb, &end_jobs)   || end_jobs   > file_size ||
        h.off_payload < sizeof(h) || h.off_payload > file_size) {
        set_err(err_buf, err_cap, "TNPU0005 section bounds exceed file size %zu", file_size);
        return -6;
    }
    if (h.bid_x_in < 0 || (uint32_t)h.bid_x_in >= h.n_bufs ||
        h.bid_y_out < 0 || (uint32_t)h.bid_y_out >= h.n_bufs) {
        set_err(err_buf, err_cap, "invalid TNPU0005 bid_x_in=%d bid_y_out=%d", h.bid_x_in, h.bid_y_out);
        return -7;
    }
    const TriPiNpuBufDesc     *bufs   = (const TriPiNpuBufDesc     *)(data + h.off_bufs);
    const TriPiNpuReloc       *relocs = (const TriPiNpuReloc       *)(data + h.off_relocs);
    const TriPiAnimaGraphDesc *graphs = (const TriPiAnimaGraphDesc *)(data + h.off_graphs);
    const TriPiNpuJobDesc     *jobs   = (const TriPiNpuJobDesc     *)(data + h.off_jobs);

    int rc = validate_common_bufs_relocs_jobs(bufs, h.n_bufs, relocs, h.n_relocs, jobs, h.n_jobs,
                                              h.off_payload, file_size, h.pack_bytes, h.bid_gm,
                                              h.gm_text_pages, h.preload_tcb_bid, h.preload_tcb_off,
                                              h.preload_ntasks, err_buf, err_cap);
    if (rc != 0) return rc;

    int32_t max_tile = 0;
    for (uint32_t i = 0; i < h.n_tiles; i++) {
        if (h.tiles[i] <= 0 || h.tiles[i] > 4096) {
            set_err(err_buf, err_cap, "TNPU0005 invalid tiles[%u]=%d", i, h.tiles[i]);
            return -8;
        }
        if (h.tiles[i] > max_tile) max_tile = h.tiles[i];
    }

    int32_t max_k = 0, max_n = 0;
    for (int s = 0; s < 4; s++) {
        if (h.k_dim[s] <= 0 || h.k_dim[s] > 65536 ||
            h.n_npu[s] <= 0 || h.n_npu[s] > 65536 ||
            h.n_cpu[s] < 0  || h.n_cpu[s] > 65536) {
            set_err(err_buf, err_cap, "TNPU0005 invalid shape[%d] k_dim=%d n_npu=%d n_cpu=%d",
                    s, h.k_dim[s], h.n_npu[s], h.n_cpu[s]);
            return -8;
        }
        if (h.k_dim[s] > max_k) max_k = h.k_dim[s];
        if (h.n_npu[s] > max_n) max_n = h.n_npu[s];
    }

    for (int m = 0; m < TRIPI_ANIMA_MAT_COUNT; m++) {
        uint64_t mend = 0;
        if (!u64_add_ok(h.mat_off[m], h.mat_sz[m], &mend) || mend > h.pack_bytes) {
            set_err(err_buf, err_cap, "TNPU0005 mat[%d] range exceeds pack_bytes", m);
            return -8;
        }
    }

    uint64_t x_elems = 0, x_need = 0, y_elems = 0, y_need = 0;
    if (!u64_mul_ok((uint64_t)max_tile, (uint64_t)max_k, &x_elems) ||
        !u64_mul_ok(x_elems, sizeof(float), &x_need) ||
        !u64_mul_ok((uint64_t)max_tile, (uint64_t)max_n, &y_elems) ||
        !u64_mul_ok(y_elems, sizeof(float), &y_need)) {
        set_err(err_buf, err_cap, "TNPU0005 X/Y DMA capacity overflow");
        return -9;
    }
    if (bufs[h.bid_x_in].nbytes < x_need) {
        set_err(err_buf, err_cap, "TNPU0005 bid_x_in too small (%llu < %llu)",
                (unsigned long long)bufs[h.bid_x_in].nbytes, (unsigned long long)x_need);
        return -9;
    }
    if (bufs[h.bid_y_out].nbytes < y_need) {
        set_err(err_buf, err_cap, "TNPU0005 bid_y_out too small (%llu < %llu)",
                (unsigned long long)bufs[h.bid_y_out].nbytes, (unsigned long long)y_need);
        return -10;
    }

    for (uint32_t g = 0; g < h.n_graphs; g++) {
        uint64_t j_end = 0;
        if (graphs[g].par < 0 || graphs[g].par >= TRIPI_NPU_MAX_SLOTS ||
            graphs[g].mat_idx < 0 || graphs[g].mat_idx >= TRIPI_ANIMA_MAT_COUNT ||
            graphs[g].tile_m <= 0 || graphs[g].tile_m > max_tile ||
            graphs[g].n_jobs == 0 ||
            !u64_add_ok((uint64_t)graphs[g].job_first, (uint64_t)graphs[g].n_jobs, &j_end) ||
            j_end > h.n_jobs) {
            set_err(err_buf, err_cap, "TNPU0005 graph[%u] invalid", g);
            return -11;
        }
    }
    if (out_hdr) *out_hdr = h;
    return 0;
}

static int anima_open_reg_ro(const char *path, struct stat *out_st, char *err_buf, size_t err_cap) {
    int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        set_err(err_buf, err_cap, "missing or unreadable %s", path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        set_err(err_buf, err_cap, "not a regular file: %s", path);
        return -1;
    }
    if (out_st) *out_st = st;
    return fd;
}

static int anima_pread_exact_reg(const char *path, uint8_t *dst, uint64_t nbytes) {
    struct stat st;
    int fd = anima_open_reg_ro(path, &st, NULL, 0);
    if (fd < 0) return -1;
    if (st.st_size < 0 || (uint64_t)st.st_size < nbytes) {
        close(fd);
        return -1;
    }
    uint64_t off = 0;
    while (off < nbytes) {
        size_t chunk = (size_t)((nbytes - off > (64ULL << 20)) ? (64ULL << 20) : (nbytes - off));
        ssize_t n = pread(fd, dst + off, chunk, (off_t)off);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (n == 0) {
            close(fd);
            return -1;
        }
        off += (uint64_t)n;
    }
    close(fd);
    return 0;
}

static int npu_anima_stat_weights(const char *dir, const TriPiAnimaBundleHeader *h, char *err_buf, size_t err_cap) {
    char path[1024];
    for (int l = 0; l < h->nl; l++) {
        int pn = snprintf(path, sizeof(path), "%s/L%d_npu.bin", dir, l);
        if (pn < 0 || (size_t)pn >= sizeof(path)) {
            set_err(err_buf, err_cap, "Anima NPU weight path truncated");
            return -1;
        }
        struct stat st;
        int fd = anima_open_reg_ro(path, &st, err_buf, err_cap);
        if (fd < 0) return -1;
        close(fd);
        if (st.st_size < 0 || (uint64_t)st.st_size < h->pack_bytes) {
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
    int pn = snprintf(bp, sizeof(bp), "%s/tripi_anima.tnpu", npu_cache_dir);
    if (pn < 0 || (size_t)pn >= sizeof(bp)) {
        set_err(err_buf, err_cap, "Anima NPU cache path truncated");
        return -1;
    }
    struct stat st;
    int fd = anima_open_reg_ro(bp, &st, err_buf, err_cap);
    if (fd < 0) return -1;
    if (st.st_size < (off_t)sizeof(TriPiAnimaBundleHeader) ||
        (uint64_t)st.st_size > 0x40000000ULL) {
        close(fd);
        set_err(err_buf, err_cap, "invalid %s file size", bp);
        return -1;
    }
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
        int pn = snprintf(path, sizeof(path), "%s/L%d_npu.bin", ctx->dir, l);
        if (pn < 0 || (size_t)pn >= sizeof(path) ||
            anima_pread_exact_reg(path, base, npu->hdr.pack_bytes) != 0) {
            pthread_mutex_lock(&ctx->mu);
            ctx->err = -1;
            pthread_mutex_unlock(&ctx->mu);
            return NULL;
        }
    }
}

static void anima_dc_clean(const void *ptr, size_t nbytes) {
#if defined(__aarch64__)
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + nbytes;
    for (; p < end; p += 64u) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)ptr; (void)nbytes;
#endif
}

static void anima_dc_inval(void *ptr, size_t nbytes) {
#if defined(__aarch64__)
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)63u;
    uintptr_t end = (uintptr_t)ptr + nbytes;
    for (; p < end; p += 64u) {
        __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)ptr; (void)nbytes;
#endif
}

static void anima_build_graph_lut(TriPiNpuAnima *npu) {
    if (!npu) return;
    for (int p = 0; p < TRIPI_NPU_MAX_SLOTS; p++) {
        for (int m = 0; m < TRIPI_ANIMA_MAT_COUNT; m++) {
            for (int t = 0; t < TRIPI_NPU_ANIMA_MAX_TILES; t++) {
                npu->graph_lut[p][m][t] = -1;
            }
        }
    }
    uint32_t nt = npu->hdr.n_tiles;
    if (nt > TRIPI_NPU_ANIMA_MAX_TILES) nt = TRIPI_NPU_ANIMA_MAX_TILES;
    for (uint32_t i = 0; i < npu->n_graphs; i++) {
        int par = npu->graphs[i].par;
        int mat = npu->graphs[i].mat_idx;
        int tm  = npu->graphs[i].tile_m;
        if (par < 0 || par >= TRIPI_NPU_MAX_SLOTS ||
            mat < 0 || mat >= TRIPI_ANIMA_MAT_COUNT) continue;
        for (uint32_t ti = 0; ti < nt; ti++) {
            if (npu->hdr.tiles[ti] == tm && npu->graph_lut[par][mat][ti] < 0) {
                npu->graph_lut[par][mat][ti] = (int32_t)i;
                break;
            }
        }
    }
    npu->graph_lut_ready = true;
}

static int anima_run_graph(TriPiNpuAnima *npu, int layer, int mat_idx, int tile_m) {
    if (dev_slot_map(&npu->dev, layer) != 0) return -1;
    int par = layer % TRIPI_NPU_MAX_SLOTS;
    const TriPiAnimaGraphDesc *gd = NULL;
    if (npu->graph_lut_ready && par >= 0 && par < TRIPI_NPU_MAX_SLOTS &&
        mat_idx >= 0 && mat_idx < TRIPI_ANIMA_MAT_COUNT) {
        uint32_t nt = npu->hdr.n_tiles;
        if (nt > TRIPI_NPU_ANIMA_MAX_TILES) nt = TRIPI_NPU_ANIMA_MAX_TILES;
        for (uint32_t ti = 0; ti < nt; ti++) {
            if (npu->hdr.tiles[ti] == tile_m) {
                int32_t gidx = npu->graph_lut[par][mat_idx][ti];
                if (gidx >= 0 && (uint32_t)gidx < npu->n_graphs) {
                    gd = &npu->graphs[gidx];
                }
                break;
            }
        }
    }
    if (!gd) {
        for (uint32_t i = 0; i < npu->n_graphs; i++) {
            if (npu->graphs[i].par == par && npu->graphs[i].mat_idx == mat_idx &&
                npu->graphs[i].tile_m == tile_m) {
                gd = &npu->graphs[i];
                break;
            }
        }
    }
    if (!gd) return -2;
    return tripi_npu_dev_run_jobs_dag(&npu->dev, &npu->jobs[gd->job_first], gd->n_jobs, NULL);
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
        int kind    = npu->task_kind;
        int layer   = npu->task_layer;
        int mat     = npu->task_mat;
        int tile    = npu->task_tile;
        int valid_m = npu->task_valid_m;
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
        if (kind == 2 && rc == 0) tripi_npu_dev_add_exec_s(&npu->dev, dt);
        pthread_mutex_lock(&npu->mu);
        npu->last_err = rc;
        if (rc != 0) { tripi_npu_dev_quarantine(&npu->dev, rc); }
        npu->last_dt      = (kind == 2) ? dt : 0.0;
        npu->done_kind    = kind;
        npu->done_mat     = (kind == 2) ? mat  : -1;
        npu->done_tile    = (kind == 2) ? tile : 0;
        npu->done_valid_m = (kind == 2) ? valid_m : 0;
        npu->busy = false;
        pthread_cond_broadcast(&npu->cv_done);
    }
}

static int anima_join(TriPiNpuAnima *npu, double *out_dt, int *out_kind, int *out_mat,
                      int *out_tile, int *out_valid_m) {
    pthread_mutex_lock(&npu->mu);
    while (npu->busy) pthread_cond_wait(&npu->cv_done, &npu->mu);
    int err = npu->last_err;
    if (out_dt)      *out_dt      = npu->last_dt;
    if (out_kind)    *out_kind    = npu->done_kind;
    if (out_mat)     *out_mat     = npu->done_mat;
    if (out_tile)    *out_tile    = npu->done_tile;
    if (out_valid_m) *out_valid_m = npu->done_valid_m;
    npu->last_err     = 0;
    npu->done_kind    = 0;
    npu->done_mat     = -1;
    npu->done_tile    = 0;
    npu->done_valid_m = 0;
    pthread_mutex_unlock(&npu->mu);
    return err;
}

TriPiNpuAnima *tripi_npu_anima_open(const char *npu_cache_dir, char *err_buf, size_t err_cap) {
    double t0 = mono_sec();
    if (!npu_cache_dir || !npu_cache_dir[0]) return NULL;
    TriPiAnimaBundleHeader h;
    char bp[1024];
    int pn = snprintf(bp, sizeof(bp), "%s/tripi_anima.tnpu", npu_cache_dir);
    if (pn < 0 || (size_t)pn >= sizeof(bp)) {
        set_err(err_buf, err_cap, "Anima NPU cache path truncated");
        return NULL;
    }
    struct stat st;
    int fd = anima_open_reg_ro(bp, &st, err_buf, err_cap);
    if (fd < 0) return NULL;
    if (st.st_size < (off_t)sizeof(TriPiAnimaBundleHeader) ||
        (uint64_t)st.st_size > 0x40000000ULL) {
        close(fd);
        set_err(err_buf, err_cap, "invalid %s file size", bp);
        return NULL;
    }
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
    tripi_npu_dev_init(&npu->dev, NULL);
    npu->hdr = h;
    pthread_mutex_init(&npu->mu, NULL);
    pthread_cond_init(&npu->cv_go, NULL);
    pthread_cond_init(&npu->cv_done, NULL);

    if (dev_open_aipu(&npu->dev, err_buf, err_cap) != 0) goto fail;
    if (tripi_npu_dev_alloc_slots_and_wbufs(&npu->dev, h.nl, h.pack_bytes, err_buf, err_cap) != 0) goto fail;

    {
        AnimaLoadCtx lctx = { npu, npu_cache_dir, 0, PTHREAD_MUTEX_INITIALIZER, 0 };
        pthread_t th[4];
        int n_created = 0;
        for (int t = 0; t < 4; t++) {
            if (pthread_create(&th[n_created], NULL, anima_wbuf_loader, &lctx) == 0) {
                n_created++;
            }
        }
        if (n_created == 0) {
            anima_wbuf_loader(&lctx);
        } else {
            for (int t = 0; t < n_created; t++) pthread_join(th[t], NULL);
        }
        pthread_mutex_destroy(&lctx.mu);
        if (lctx.err != 0) { set_err(err_buf, err_cap, "Anima NPU weight load failed"); goto fail; }
        tripi_npu_dev_unmap_wbuf_vas(&npu->dev);
    }

    npu->n_graphs = h.n_graphs;
    npu->n_jobs   = h.n_jobs;
    npu->graphs   = (TriPiAnimaGraphDesc *)malloc(h.n_graphs * sizeof(TriPiAnimaGraphDesc));
    npu->jobs     = (TriPiNpuJobDesc *)malloc(h.n_jobs * sizeof(TriPiNpuJobDesc));
    if (!npu->graphs || !npu->jobs) goto fail;
    memcpy(npu->graphs, mm + h.off_graphs, h.n_graphs * sizeof(TriPiAnimaGraphDesc));
    memcpy(npu->jobs,   mm + h.off_jobs,   h.n_jobs   * sizeof(TriPiNpuJobDesc));
    anima_build_graph_lut(npu);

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
    tripi_npu_dev_get_stats(&npu->dev, out);
}

void tripi_npu_anima_reset_stats(TriPiNpuAnima *npu) {
    if (!npu) return;
    tripi_npu_dev_reset_stats(&npu->dev);
}

int tripi_npu_anima_is_quarantined(const TriPiNpuAnima *npu) {
    return (!npu || tripi_npu_dev_is_quarantined(&npu->dev)) ? 1 : 0;
}

int tripi_npu_anima_last_error(const TriPiNpuAnima *npu) {
    return npu ? tripi_npu_dev_sticky_err(&npu->dev) : -1;
}

int tripi_npu_anima_prefetch_async(TriPiNpuAnima *npu, int layer) {
    if (!npu || layer < 0 || layer >= npu->hdr.nl) return -1;
    if (tripi_npu_dev_is_quarantined(&npu->dev)) return -2;
    if (anima_join(npu, NULL, NULL, NULL, NULL, NULL) != 0) return -2;
    if (tripi_npu_dev_is_quarantined(&npu->dev)) return -2;
    if (npu->dev.slot_layer[layer % TRIPI_NPU_MAX_SLOTS] == layer) return 0;
    pthread_mutex_lock(&npu->mu);
    npu->task_kind    = 1;
    npu->task_layer   = layer;
    npu->task_mat     = -1;
    npu->task_tile    = 0;
    npu->task_valid_m = 0;
    npu->busy         = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

int tripi_npu_anima_submit_async_ex(TriPiNpuAnima *npu, int layer, int mat_idx,
                                    int tile_m, int valid_m, int flags) {
    if (!npu || layer < 0 || layer >= npu->hdr.nl ||
        mat_idx < 0 || mat_idx >= TRIPI_ANIMA_MAT_COUNT ||
        tile_m <= 0 || tile_m > npu->info.max_tile) return -1;
    if (valid_m <= 0) valid_m = tile_m;
    if (valid_m > tile_m) return -1;
    static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
    int s = MAT_SH[mat_idx];
    if (npu->hdr.k_dim[s] <= 0 || !npu->info.va_x_in) return -1;
    uint64_t x_elems = 0, x_bytes = 0;
    if (!u64_mul_ok((uint64_t)tile_m, (uint64_t)npu->hdr.k_dim[s], &x_elems) ||
        !u64_mul_ok(x_elems, sizeof(float), &x_bytes)) return -1;
    if (npu->dev.bufs && npu->hdr.bid_x_in >= 0 &&
        (uint32_t)npu->hdr.bid_x_in < npu->dev.n_bufs &&
        x_bytes > npu->dev.bufs[npu->hdr.bid_x_in].nbytes) return -1;
    if (tripi_npu_dev_is_quarantined(&npu->dev)) return -2;
    if (anima_join(npu, NULL, NULL, NULL, NULL, NULL) != 0) return -2;
    if (tripi_npu_dev_is_quarantined(&npu->dev)) return -2;
    /* Clean x_in unless the caller already performed parallel dc cvac + dsb sy across A720 workers */
    if ((flags & TRIPI_ANIMA_NPU_FLAG_X_CLEANED) == 0) {
        anima_dc_clean(npu->info.va_x_in, (size_t)x_bytes);
    }
    pthread_mutex_lock(&npu->mu);
    npu->task_kind    = 2;
    npu->task_layer   = layer;
    npu->task_mat     = mat_idx;
    npu->task_tile    = tile_m;
    npu->task_valid_m = valid_m;
    npu->busy         = true;
    pthread_cond_signal(&npu->cv_go);
    pthread_mutex_unlock(&npu->mu);
    return 0;
}

int tripi_npu_anima_submit_async(TriPiNpuAnima *npu, int layer, int mat_idx, int tile_m) {
    return tripi_npu_anima_submit_async_ex(npu, layer, mat_idx, tile_m, tile_m, 0);
}

double tripi_npu_anima_wait_ex(TriPiNpuAnima *npu, int skip_inval) {
    if (!npu) return -1.0;
    double dt = 0.0;
    int kind = 0, mat = -1, tile = 0, valid_m = 0;
    int err = anima_join(npu, &dt, &kind, &mat, &tile, &valid_m);
    if (err != 0 || tripi_npu_dev_is_quarantined(&npu->dev)) return -1.0;
    if (kind == 2) {
        if (mat < 0 || mat >= TRIPI_ANIMA_MAT_COUNT ||
            tile <= 0 || tile > npu->info.max_tile) return -1.0;
        static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
        int s = MAT_SH[mat];
        if (npu->hdr.n_npu[s] <= 0 || !npu->info.va_y_out) return -1.0;
        uint64_t y_elems = 0, y_bytes = 0;
        if (!u64_mul_ok((uint64_t)tile, (uint64_t)npu->hdr.n_npu[s], &y_elems) ||
            !u64_mul_ok(y_elems, sizeof(float), &y_bytes)) return -1.0;
        if (npu->dev.bufs && npu->hdr.bid_y_out >= 0 &&
            (uint32_t)npu->hdr.bid_y_out < npu->dev.n_bufs &&
            y_bytes > npu->dev.bufs[npu->hdr.bid_y_out].nbytes) return -1.0;
        if (!skip_inval) {
            int inval_m = (valid_m > 0 && valid_m <= tile) ? valid_m : tile;
            size_t inval_bytes = (size_t)inval_m * (size_t)npu->hdr.n_npu[s] * sizeof(float);
            anima_dc_inval(npu->info.va_y_out, inval_bytes);
        }
    }
    return dt;
}

double tripi_npu_anima_wait(TriPiNpuAnima *npu) {
    return tripi_npu_anima_wait_ex(npu, 0);
}
