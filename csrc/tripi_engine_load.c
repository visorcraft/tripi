/*
 * tripi_engine_load.c - GGUF tensor binding, weight packing, and model-family
 *                       loaders (Dense GQA, MoE, Qwen4, gpt-oss).
 */
#define _GNU_SOURCE
#include "tripi_engine_priv.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_paths.h"
#include "tripi_qwen4_mhsp.h"

#if defined(__GNUC__)
extern __typeof__(tripi_v4_moe_set_default_mrope_sec) tripi_v4_moe_set_default_mrope_sec __attribute__((weak));
#endif

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t read_mem_available_bytes(void) {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    char line[256];
    uint64_t avail = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long kb = 0;
        if (strncmp(line, "MemAvailable:", 13) == 0 && sscanf(line + 13, "%lu", &kb) == 1) {
            avail = (uint64_t)kb * 1024ULL;
            break;
        }
    }
    fclose(fp);
    return avail;
}

/* ============================================================================
 * Helpers for packing, stream store creation, and Mali-G720 GPU LM head
 * ============================================================================ */
typedef struct {
    int            gtype;
    const uint8_t *src;
    const int8_t  *post_signs;
    int            N;
    int            K;
    int            ne;
    size_t         in_stride;
    uint8_t       *out_buf;
    size_t         out_stride;
    int32_t        out_fmt;
    const uint8_t **dst_ptr;
    int32_t       *dst_fmt;
    uint64_t      *dst_stride;
} PackJob;

typedef struct {
    PackJob        *jobs;
    int             n_jobs;
    int             cap;
    int             next;
    bool            oom;
    pthread_mutex_t mu;
} PackBatch;

static int load_keep_add(KeepList *kl, void *p) {
    if (!kl || !p) return -1;
    size_t before = kl->len;
    tripi_eng_keep_add(kl, p);
    return (kl->len == before + 1u) ? 0 : -1;
}

static void pack_batch_init(PackBatch *pb) {
    memset(pb, 0, sizeof(*pb));
    pthread_mutex_init(&pb->mu, NULL);
}

static void pack_tq1_0_to_pq2_0(const uint8_t *src, int N, int K, const int8_t *post_signs, uint8_t *dst) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    const int nb256 = K / 256;
    const size_t in_rb  = (size_t)nb256 * 54u;
    const size_t out_rb = (size_t)(K / 128) * 34u;
    int8_t tr[256];
    for (int r = 0; r < N; r++) {
        const uint8_t *rr = src + (size_t)r * in_rb;
        uint8_t *dr = dst + (size_t)r * out_rb;
        for (int b = 0; b < nb256; b++) {
            const uint8_t *blk = rr + (size_t)b * 54u;
            const uint8_t *qs  = blk;
            const uint8_t *qh  = blk + 48;
            for (int i = 0; i < 160; i++) {
                uint8_t q = (uint8_t)(qs[i & 31] * pow3[i >> 5]);
                tr[i] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 80; s++) {
                uint8_t q = (uint8_t)(qs[32 + (s & 15)] * pow3[s >> 4]);
                tr[160 + s] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            for (int s = 0; s < 16; s++) {
                uint8_t q = (uint8_t)(qh[s & 3] * pow3[s >> 2]);
                tr[240 + s] = (int8_t)((int)(((uint32_t)q * 3u) >> 8) - 1);
            }
            if (post_signs) {
                const int8_t *ps = post_signs + (size_t)b * 256u;
                for (int i = 0; i < 256; i++) tr[i] = (int8_t)(tr[i] * ps[i]);
            }
            for (int half = 0; half < 2; half++) {
                uint8_t *ob = dr + (size_t)(2 * b + half) * 34u;
                ob[0] = blk[52];
                ob[1] = blk[53];
                const int8_t *th = tr + half * 128;
                uint8_t *oqs = ob + 2;
                for (int j = 0; j < 32; j++) {
                    uint8_t q0 = (uint8_t)(th[4 * j + 0] + 1);
                    uint8_t q1 = (uint8_t)(th[4 * j + 1] + 1);
                    uint8_t q2 = (uint8_t)(th[4 * j + 2] + 1);
                    uint8_t q3 = (uint8_t)(th[4 * j + 3] + 1);
                    oqs[j] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
                }
            }
        }
    }
}

static size_t pack_mat_calc_bytes(int gtype, int N, int K, int32_t *out_fmt) {
    if (gtype == 34 && (K % 256) == 0) { *out_fmt = 142; return (size_t)N * (size_t)(K / 128) * 34u; }
    if ((N & 3) != 0 || (K & 63) != 0) return 0;
    if (gtype == 11 && (K % 256) == 0) { *out_fmt = TRIPI_V4_FMT_Q3K_FAST;  return (size_t)(N / 4) * (size_t)(K / 256) * 464u; }
    if (gtype == 29 && (K % 256) == 0) { *out_fmt = TRIPI_V4_FMT_IQ1M_FAST; return (size_t)(N / 4) * (size_t)(K / 256) * 304u; }
    if (gtype == 12 && (K % 256) == 0) { *out_fmt = TRIPI_V4_FMT_Q4_G32;    return (size_t)(N / 4) * (size_t)(K / 64) * 160u; }
    if ((gtype == 13 || gtype == 14 || gtype == 20 || gtype == 23) && (K % 256) == 0) {
        *out_fmt = TRIPI_V4_FMT_Q8_I8MM4; return (size_t)(N / 4) * (size_t)(K / 64) * 272u;
    }
    if (gtype == 8) { *out_fmt = TRIPI_V4_FMT_Q8_I8MM4; return (size_t)(N / 4) * (size_t)(K / 64) * 272u; }
    return 0;
}

static void pack_one_slice(int gtype, const uint8_t *src, const int8_t *post_signs, int N, int K, uint8_t *dst) {
    if (gtype == 34)      pack_tq1_0_to_pq2_0(src, N, K, post_signs, dst);
    else if (gtype == 11) tripi_v4_pack_q3k_to_q3kfast(src, N, K, dst);
    else if (gtype == 29) tripi_v4_pack_iq1m_to_iq1mfast(src, N, K, dst);
    else if (gtype == 12) tripi_v4_pack_q4k_to_q4g32(src, N, K, dst);
    else if (gtype == 13) tripi_v4_pack_q5k_to_q8i8mm4(src, N, K, dst);
    else if (gtype == 14) tripi_v4_pack_q6k_to_q8i8mm4(src, N, K, dst);
    else if (gtype == 8)  tripi_v4_pack_q8_0_to_q8i8mm4(src, N, K, dst);
    else                  tripi_v4_pack_ggml_to_q8i8mm4(src, gtype, N, K, dst);
}

static void pack_batch_add_ex(PackBatch *pb, int gtype, const uint8_t *src, const int8_t *post_signs,
                              int N, int K, int ne, size_t in_stride, const uint8_t **dst_ptr,
                              int32_t *dst_fmt, uint64_t *dst_stride) {
    int32_t fmt = 0;
    size_t out_s = pack_mat_calc_bytes(gtype, N, K, &fmt);
    if (!out_s || !src || pb->oom) return;
    if (pb->n_jobs == pb->cap) {
        int ncap = pb->cap ? pb->cap * 2 : 128;
        if (ncap <= pb->cap || (size_t)ncap > SIZE_MAX / sizeof(PackJob)) {
            pb->oom = true;
            return;
        }
        PackJob *nj = (PackJob *)realloc(pb->jobs, (size_t)ncap * sizeof(PackJob));
        if (!nj) {
            pb->oom = true;
            return;
        }
        pb->jobs = nj;
        pb->cap = ncap;
    }
    PackJob *j = &pb->jobs[pb->n_jobs++];
    j->gtype      = gtype;
    j->src        = src;
    j->post_signs = post_signs;
    j->N          = N;
    j->K          = K;
    j->ne         = (ne > 1) ? ne : 1;
    j->in_stride  = in_stride;
    j->out_stride = out_s;
    j->out_fmt    = fmt;
    j->out_buf    = NULL; /* Allocated lazily only on persistent pack cache miss */
    j->dst_ptr    = dst_ptr;
    j->dst_fmt    = dst_fmt;
    j->dst_stride = dst_stride;
}

static void pack_batch_add(PackBatch *pb, int gtype, const uint8_t *src, int N, int K,
                           int ne, size_t in_stride, const uint8_t **dst_ptr, int32_t *dst_fmt,
                           uint64_t *dst_stride) {
    pack_batch_add_ex(pb, gtype, src, NULL, N, K, ne, in_stride, dst_ptr, dst_fmt, dst_stride);
}

static void pack_batch_abort(PackBatch *pb) {
    if (!pb) return;
    for (int i = 0; i < pb->n_jobs; i++) free(pb->jobs[i].out_buf);
    pthread_mutex_destroy(&pb->mu);
    free(pb->jobs);
    memset(pb, 0, sizeof(*pb));
}

static void *pack_batch_worker(void *arg) {
    PackBatch *pb = (PackBatch *)arg;
    for (;;) {
        pthread_mutex_lock(&pb->mu);
        int idx = pb->next++;
        pthread_mutex_unlock(&pb->mu);
        if (idx >= pb->n_jobs) return NULL;
        PackJob *j = &pb->jobs[idx];
        if (!j->out_buf) continue;
        for (int e = 0; e < j->ne; e++) {
            pack_one_slice(j->gtype, j->src + (size_t)e * j->in_stride, j->post_signs, j->N, j->K,
                           j->out_buf + (size_t)e * j->out_stride);
        }
    }
}

static int pack_batch_run_and_free(PackBatch *pb, KeepList *kl, int n_threads,
                                   const char *model_fp, TriPiPackCache **out_cache,
                                   TriPiLoadTimers *lt) {
    if (pb->oom) {
        pack_batch_abort(pb);
        return -1;
    }
    if (pb->n_jobs > 0) {
        TriPiPackItemDesc *descs = (TriPiPackItemDesc *)calloc((size_t)pb->n_jobs, sizeof(TriPiPackItemDesc));
        if (descs) {
            for (int i = 0; i < pb->n_jobs; i++) {
                PackJob *j = &pb->jobs[i];
                descs[i].key_hash   = tripi_pack_item_hash(i, j->gtype + (j->post_signs ? 1000 : 0), j->N, j->K, j->ne, j->out_fmt);
                descs[i].out_fmt    = j->out_fmt;
                descs[i].data_bytes = (uint64_t)j->ne * (uint64_t)j->out_stride;
            }
        }
        double t_pco0 = tripi_eng_now_sec();
        TriPiPackCache *pc = (descs && model_fp && model_fp[0] && out_cache)
                           ? tripi_pack_cache_open(model_fp, "cpu_v1", descs, (uint32_t)pb->n_jobs)
                           : NULL;
        double pco_ms = (tripi_eng_now_sec() - t_pco0) * 1e3;
        if (lt) lt->pack_cache_open_ms += pco_ms;
        if (pc) {
            if (lt) {
                lt->madvise_ms += tripi_pack_cache_madvise_ms(pc);
                lt->pack_cache_hit = true;
            }
            for (int i = 0; i < pb->n_jobs; i++) {
                PackJob *j = &pb->jobs[i];
                const uint8_t *p = tripi_pack_cache_ptr(pc, (uint32_t)i);
                if (j->dst_ptr)    *j->dst_ptr    = p;
                if (j->dst_fmt)    *j->dst_fmt    = j->out_fmt;
                if (j->dst_stride) *j->dst_stride = (uint64_t)j->out_stride;
            }
            *out_cache = pc;
            free(descs);
            pthread_mutex_destroy(&pb->mu);
            free(pb->jobs);
            memset(pb, 0, sizeof(*pb));
            return 0;
        }

        double t_pk0 = tripi_eng_now_sec();
        const uint8_t **save_ptrs = descs ? (const uint8_t **)calloc((size_t)pb->n_jobs, sizeof(const uint8_t *)) : NULL;
        bool all_alloc_ok = true;
        for (int i = 0; i < pb->n_jobs; i++) {
            PackJob *j = &pb->jobs[i];
            if (j->ne <= 0 || j->out_stride == 0u || (size_t)j->ne > SIZE_MAX / j->out_stride) {
                all_alloc_ok = false;
                break;
            }
            j->out_buf = (uint8_t *)tripi_eng_aligned64_alloc((size_t)j->ne * j->out_stride);
            if (!j->out_buf) {
                all_alloc_ok = false;
                break;
            }
            if (save_ptrs) save_ptrs[i] = j->out_buf;
        }
        if (!all_alloc_ok) {
            free(save_ptrs);
            free(descs);
            pack_batch_abort(pb);
            return -1;
        }
        int nt = (n_threads > 0 && n_threads <= 8) ? n_threads : 8;
        if (nt > pb->n_jobs) nt = pb->n_jobs;
        pthread_t th[8];
        int started = 0;
        for (int t = 0; t < nt; t++) {
            if (pthread_create(&th[started], NULL, pack_batch_worker, pb) == 0) {
                started++;
            }
        }
        if (started < nt) {
            pack_batch_worker(pb);
        }
        for (int t = 0; t < started; t++) {
            pthread_join(th[t], NULL);
        }
        bool keep_ok = true;
        for (int i = 0; i < pb->n_jobs; i++) {
            PackJob *j = &pb->jobs[i];
            if (j->out_buf) {
                if (load_keep_add(kl, j->out_buf) != 0) {
                    free(j->out_buf);
                    j->out_buf = NULL;
                    keep_ok = false;
                    continue;
                }
                if (j->dst_ptr)    *j->dst_ptr    = j->out_buf;
                if (j->dst_fmt)    *j->dst_fmt    = j->out_fmt;
                if (j->dst_stride) *j->dst_stride = (uint64_t)j->out_stride;
            }
        }
        if (all_alloc_ok && keep_ok && descs && save_ptrs && model_fp && model_fp[0]) {
            (void)tripi_pack_cache_save(model_fp, "cpu_v1", descs, save_ptrs, (uint32_t)pb->n_jobs);
        }
        if (lt) lt->weight_pack_ms += (tripi_eng_now_sec() - t_pk0) * 1e3;
        free(save_ptrs);
        free(descs);
        pthread_mutex_destroy(&pb->mu);
        free(pb->jobs);
        memset(pb, 0, sizeof(*pb));
        return (all_alloc_ok && keep_ok) ? 0 : -1;
    }
    pthread_mutex_destroy(&pb->mu);
    free(pb->jobs);
    memset(pb, 0, sizeof(*pb));
    return 0;
}

static uint8_t *pack_mat_v4(KeepList *kl, int32_t gtype, const uint8_t *ptr, int N, int K, int *out_fmt) {
    *out_fmt = 0;
    if (!ptr || (N % 4) != 0 || (K % 64) != 0) return NULL;
    if (gtype == 12 && (K % 256) == 0) {
        size_t sz = (size_t)(N / 4) * (size_t)(K / 64) * 160u;
        uint8_t *buf = (uint8_t *)tripi_eng_aligned64_alloc(sz);
        if (!buf) return NULL;
        tripi_v4_pack_q4k_to_q4g32(ptr, N, K, buf);
        if (load_keep_add(kl, buf) != 0) { free(buf); return NULL; }
        *out_fmt = TRIPI_V4_FMT_Q4_G32;
        return buf;
    }
    if ((gtype == 13 || gtype == 14 || gtype == 20 || gtype == 23) && (K % 256) == 0) {
        size_t sz = (size_t)(N / 4) * (size_t)(K / 64) * 272u;
        uint8_t *buf = (uint8_t *)tripi_eng_aligned64_alloc(sz);
        if (!buf) return NULL;
        if (gtype == 13)      tripi_v4_pack_q5k_to_q8i8mm4(ptr, N, K, buf);
        else if (gtype == 14) tripi_v4_pack_q6k_to_q8i8mm4(ptr, N, K, buf);
        else                  tripi_v4_pack_ggml_to_q8i8mm4(ptr, gtype, N, K, buf);
        if (load_keep_add(kl, buf) != 0) { free(buf); return NULL; }
        *out_fmt = TRIPI_V4_FMT_Q8_I8MM4;
        return buf;
    }
    if (gtype == 8) {
        size_t sz = (size_t)(N / 4) * (size_t)(K / 64) * 272u;
        uint8_t *buf = (uint8_t *)tripi_eng_aligned64_alloc(sz);
        if (!buf) return NULL;
        tripi_v4_pack_q8_0_to_q8i8mm4(ptr, N, K, buf);
        if (load_keep_add(kl, buf) != 0) { free(buf); return NULL; }
        *out_fmt = TRIPI_V4_FMT_Q8_I8MM4;
        return buf;
    }
    return NULL;
}

static const uint8_t *pin_raw_copy(KeepList *kl, const TriPiGgufTensor *t) {
    if (!t || !t->ptr || t->nbytes == 0) return NULL;
    uint8_t *cp = (uint8_t *)tripi_eng_aligned64_alloc((size_t)t->nbytes);
    if (!cp) return t->ptr;
    memcpy(cp, t->ptr, (size_t)t->nbytes);
    if (load_keep_add(kl, cp) != 0) { free(cp); return t->ptr; }
    return cp;
}

static float *keep_f32_tensor(KeepList *kl, const TriPiGguf *g, const char *name) {
    float *f = tripi_gguf_alloc_f32(g, name, NULL);
    if (f && load_keep_add(kl, f) != 0) { free(f); return NULL; }
    return f;
}

static float *keep_f32_tensor_fmt(KeepList *kl, const TriPiGguf *g, const char *fmt, int idx) {
    char buf[256];
    snprintf(buf, sizeof(buf), fmt, idx);
    return keep_f32_tensor(kl, g, buf);
}

static float *keep_f32_t_fmt(KeepList *kl, const TriPiGguf *g, const char *fmt, int idx) {
    char buf[256];
    snprintf(buf, sizeof(buf), fmt, idx);
    float *f = tripi_gguf_alloc_f32_transpose(g, buf, NULL, NULL);
    if (f && load_keep_add(kl, f) != 0) { free(f); return NULL; }
    return f;
}

static int add_stream_fd(TriPiEngine *eng, int fd) {
    if (!eng || fd < 0) return -1;
    if ((size_t)eng->n_stream_fds >= SIZE_MAX / sizeof(int) - 1u) return -1;
    int *nf = (int *)realloc(eng->stream_fds, (size_t)(eng->n_stream_fds + 1) * sizeof(int));
    if (!nf) return -1;
    eng->stream_fds = nf;
    eng->stream_fds[eng->n_stream_fds++] = fd;
    return 0;
}

static int init_stream_store(TriPiEngine *eng, int nl, int NE, bool has_biases) {
    const TriPiEngineConfig *cfg = &eng->cfg;
    uint64_t req_budget = (uint64_t)(cfg->cache_gib * 1024.0 * 1024.0 * 1024.0);
    uint64_t staging_b  = (uint64_t)(cfg->staging_mib > 0 ? cfg->staging_mib : 128) * 1024ULL * 1024ULL;
    uint64_t ple_b      = (uint64_t)(cfg->ple_cache_mib > 0 ? cfg->ple_cache_mib : 0) * 1024ULL * 1024ULL;

    /* Clamp cache budget against MemAvailable so we NEVER OOM */
    uint64_t avail = read_mem_available_bytes();
    uint64_t headroom = (uint64_t)(3.0 * 1024.0 * 1024.0 * 1024.0) + staging_b + ple_b;
    if (avail > headroom && req_budget > avail - headroom) {
        req_budget = avail - headroom;
    }

    int use_direct = (cfg->io_backend == TRIPI_STREAM_IO_URING_DIRECT ||
                      cfg->io_backend == TRIPI_STREAM_IO_PREAD_DIRECT);
    int open_flags = O_RDONLY | (use_direct ? O_DIRECT : 0);

    TriPiExpertDesc *descs = (TriPiExpertDesc *)calloc((size_t)nl * (size_t)NE, sizeof(TriPiExpertDesc));
    if (!descs) return -1;
    uint32_t max_exp = 0;
    int mmap_fd = -1;
    uint64_t mmap_sz = 0;

    if (cfg->tstream_path && cfg->tstream_path[0]) {
        char jpath[4200];
        snprintf(jpath, sizeof(jpath), "%s.json", cfg->tstream_path);
        TriPiJson *m = tripi_json_parse_file(jpath);
        if (!m) { free(descs); return -1; }
        int tfd = open(cfg->tstream_path, open_flags);
        if (tfd < 0 && use_direct) tfd = open(cfg->tstream_path, O_RDONLY);
        if (tfd < 0) { tripi_json_free(m); free(descs); return -1; }
        if (add_stream_fd(eng, tfd) != 0) {
            close(tfd);
            tripi_json_free(m);
            free(descs);
            return -1;
        }
        struct stat st;
        if (fstat(tfd, &st) == 0) { mmap_fd = tfd; mmap_sz = (uint64_t)st.st_size; }
        max_exp = (uint32_t)tripi_json_get_i64(m, "max_aligned_bytes", 0);
        const TriPiJson *entries = tripi_json_get(m, "entries");
        size_t nent = tripi_json_len(entries);
        size_t tot = (size_t)nl * (size_t)NE;
        for (size_t i = 0; i < nent && i < tot; i++) {
            const TriPiJson *e = tripi_json_at(entries, i);
            TriPiExpertDesc *d = &descs[i];
            d->fd_gate       = tfd;
            d->fd_up         = -1;
            d->fd_down       = -1;
            d->off_bundle    = (uint64_t)tripi_json_get_i64(e, "off", 0);
            d->aligned_bytes = (uint32_t)tripi_json_get_i64(e, "aligned", 0);
            d->total_bytes   = (uint32_t)tripi_json_get_i64(e, "useful", 0);
            d->off_gate      = (uint64_t)tripi_json_get_i64(e, "og", 0);
            d->gate_bytes    = (uint32_t)tripi_json_get_i64(e, "gb", 0);
            d->off_up        = (uint64_t)tripi_json_get_i64(e, "ou", 0);
            d->up_bytes      = (uint32_t)tripi_json_get_i64(e, "ub", 0);
            d->off_down      = (uint64_t)tripi_json_get_i64(e, "od", 0);
            d->down_bytes    = (uint32_t)tripi_json_get_i64(e, "db", 0);
            d->off_gb        = (uint64_t)tripi_json_get_i64(e, "ogb", 0);
            d->gb_bytes      = (uint32_t)tripi_json_get_i64(e, "gbb", 0);
            d->off_ub        = (uint64_t)tripi_json_get_i64(e, "oub", 0);
            d->ub_bytes      = (uint32_t)tripi_json_get_i64(e, "ubb", 0);
            d->off_db        = (uint64_t)tripi_json_get_i64(e, "odb", 0);
            d->db_bytes      = (uint32_t)tripi_json_get_i64(e, "dbb", 0);
            d->crc32c        = (uint32_t)tripi_json_get_i64(e, "crc32c", 0);
            d->flags         = TRIPI_EXP_FLAG_CONTIGUOUS;
        }
        tripi_json_free(m);
    } else {
        /* Raw GGUF fallback streaming */
        for (int l = 0; l < nl; l++) {
            const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_gate_exps.weight", l);
            const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_up_exps.weight", l);
            const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_down_exps.weight", l);
            if (!tg || !tu || !td) continue;
            uint64_t gs = tg->nbytes / (uint64_t)NE;
            uint64_t us = tu->nbytes / (uint64_t)NE;
            uint64_t ds = td->nbytes / (uint64_t)NE;
            const TriPiGgufTensor *tgb = has_biases ? tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_gate_exps.bias", l) : NULL;
            const TriPiGgufTensor *tub = has_biases ? tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_up_exps.bias", l) : NULL;
            const TriPiGgufTensor *tdb = has_biases ? tripi_gguf_find_tensor_fmt(eng->gguf, "blk.%d.ffn_down_exps.bias", l) : NULL;
            uint64_t gbs = tgb ? (tgb->nbytes / (uint64_t)NE) : 0;
            uint64_t ubs = tub ? (tub->nbytes / (uint64_t)NE) : 0;
            uint64_t dbs = tdb ? (tdb->nbytes / (uint64_t)NE) : 0;
            uint32_t tot_b = (uint32_t)(gs + us + ds + gbs + ubs + dbs);
            if (tot_b > max_exp) max_exp = tot_b;
            for (int e = 0; e < NE; e++) {
                TriPiExpertDesc *d = &descs[(size_t)l * (size_t)NE + (size_t)e];
                d->fd_gate     = tg->fd;
                d->fd_up       = tu->fd;
                d->fd_down     = td->fd;
                d->total_bytes = tot_b;
                d->off_gate    = tg->file_off + (uint64_t)e * gs;
                d->gate_bytes  = (uint32_t)gs;
                d->off_up      = tu->file_off + (uint64_t)e * us;
                d->up_bytes    = (uint32_t)us;
                d->off_down    = td->file_off + (uint64_t)e * ds;
                d->down_bytes  = (uint32_t)ds;
                if (tgb) { d->off_gb = tgb->file_off + (uint64_t)e * gbs; d->gb_bytes = (uint32_t)gbs; }
                if (tub) { d->off_ub = tub->file_off + (uint64_t)e * ubs; d->ub_bytes = (uint32_t)ubs; }
                if (tdb) { d->off_db = tdb->file_off + (uint64_t)e * dbs; d->db_bytes = (uint32_t)dbs; }
            }
        }
    }

    TriPiStreamConfig sc;
    memset(&sc, 0, sizeof(sc));
    sc.n_layers           = nl;
    sc.n_experts          = NE;
    sc.max_expert_bytes   = max_exp;
    sc.cache_budget_bytes = req_budget;
    sc.staging_bytes      = staging_b;
    sc.ple_cache_bytes    = ple_b;
    sc.io_backend         = cfg->io_backend;
    sc.io_queue_depth     = cfg->io_queue_depth > 0 ? cfg->io_queue_depth : 32;
    sc.io_cpu_mask        = 0x1C; /* Cortex-A520 cpu2..4 */
    sc.use_hugepages      = 1;
    sc.verify_crc32c      = cfg->verify_crc32c;
    sc.quarantine_pct     = cfg->quarantine_pct;
    sc.mmap_fd            = (cfg->io_backend == TRIPI_STREAM_IO_MMAP_MADVISE) ? mmap_fd : -1;
    sc.mmap_file_size     = (cfg->io_backend == TRIPI_STREAM_IO_MMAP_MADVISE) ? mmap_sz : 0;

    eng->stream_store = tripi_stream_create(&sc);
    if (!eng->stream_store) {
        free(descs);
        return -1;
    }
    int rc = tripi_stream_set_descs(eng->stream_store, descs, nl * NE);
    free(descs);
    if (rc != 0) {
        tripi_stream_destroy(eng->stream_store);
        eng->stream_store = NULL;
        return -1;
    }
    eng->info.has_stream = true;
    return 0;
}

/* ============================================================================
 * Architecture Loaders: Dense GQA, MoE/Hybrid/Dense-27B, Qwen4, gpt-oss+Eagle3
 * ============================================================================ */
int tripi_eng_load_dense_gqa(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    const char *arch = tripi_gguf_arch(g);
    int nl   = (int)tripi_gguf_arch_i64(g, "block_count", 0);
    int H    = (int)tripi_gguf_arch_i64(g, "embedding_length", 0);
    int NH   = (int)tripi_gguf_arch_i64(g, "attention.head_count", 0);
    int NKV  = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", NH);
    int HD   = (int)tripi_gguf_arch_i64(g, "attention.key_length", NH > 0 ? H / NH : 0);
    int FF   = (int)tripi_gguf_arch_i64(g, "feed_forward_length", 0);
    int V    = tripi_tok_vocab_size(eng->tok);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-5);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 10000.0);
    int rope_type = (strcmp(arch, "ernie4_5") == 0 || strcmp(arch, "llama") == 0) ? 0 : 1;
    bool do_pack = (eng->cfg.pack_attn != 0);

    TriPiV4DenseLayer *layers = (TriPiV4DenseLayer *)calloc((size_t)nl, sizeof(TriPiV4DenseLayer));
    if (!layers) return -1;
    tripi_eng_keep_add(&eng->keep, layers);

    int q_dim = NH * HD, kv_dim = NKV * HD;
    for (int l = 0; l < nl; l++) {
        TriPiV4DenseLayer *L = &layers[l];
        L->attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_norm.weight", l);
        L->ffn_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_norm.weight", l);
        L->q_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q_norm.weight", l);
        L->k_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k_norm.weight", l);

        const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
        const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
        const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
        const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
        const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", l);
        const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up.weight", l);
        const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down.weight", l);
        if (!tq || !tk || !tv || !to || !tg || !tu || !td) return -1;

        L->wq = tq->ptr; L->tq = tq->ggml_type;
        L->wk = tk->ptr; L->tk = tk->ggml_type;
        L->wv = tv->ptr; L->tv = tv->ggml_type;
        L->wo = to->ptr; L->to = to->ggml_type;
        L->wgate = tg->ptr; L->tgate = tg->ggml_type;
        L->wup   = tu->ptr; L->tup   = tu->ggml_type;
        L->wdown = td->ptr; L->tdown = td->ggml_type;

        if (do_pack) {
            int fq = 0, fk = 0, fv = 0, fo = 0, fg = 0, fu = 0, fd = 0;
            uint8_t *pq = pack_mat_v4(&eng->keep, tq->ggml_type, tq->ptr, q_dim, H, &fq);
            uint8_t *pk = pack_mat_v4(&eng->keep, tk->ggml_type, tk->ptr, kv_dim, H, &fk);
            uint8_t *pv = pack_mat_v4(&eng->keep, tv->ggml_type, tv->ptr, kv_dim, H, &fv);
            uint8_t *po = pack_mat_v4(&eng->keep, to->ggml_type, to->ptr, H, q_dim, &fo);
            uint8_t *pg = pack_mat_v4(&eng->keep, tg->ggml_type, tg->ptr, FF, H, &fg);
            uint8_t *pu = pack_mat_v4(&eng->keep, tu->ggml_type, tu->ptr, FF, H, &fu);
            uint8_t *pd = pack_mat_v4(&eng->keep, td->ggml_type, td->ptr, H, FF, &fd);

            if (fq == TRIPI_V4_FMT_Q4_G32 || fq == TRIPI_V4_FMT_Q8_I8MM4) { L->wq = pq; L->tq = fq; }
            if (fk == TRIPI_V4_FMT_Q4_G32 || fk == TRIPI_V4_FMT_Q8_I8MM4) { L->wk = pk; L->tk = fk; }
            if (fv == TRIPI_V4_FMT_Q4_G32 || fv == TRIPI_V4_FMT_Q8_I8MM4) { L->wv = pv; L->tv = fv; }
            if (fo == TRIPI_V4_FMT_Q4_G32 || fo == TRIPI_V4_FMT_Q8_I8MM4) { L->wo = po; L->to = fo; }
            if (fg == TRIPI_V4_FMT_Q4_G32 || fg == TRIPI_V4_FMT_Q8_I8MM4) { L->wgate = pg; L->tgate = fg; }
            if (fu == TRIPI_V4_FMT_Q4_G32 || fu == TRIPI_V4_FMT_Q8_I8MM4) { L->wup   = pu; L->tup   = fu; }
            if (fd == TRIPI_V4_FMT_Q4_G32 || fd == TRIPI_V4_FMT_Q8_I8MM4) { L->wdown = pd; L->tdown = fd; }

            /* Fused QKV prefill buffer when Q,K,V share identical packed format */
            if (pq && pk && pv && fq == fk && fk == fv && fq != 0) {
                size_t bp4 = (fq == TRIPI_V4_FMT_Q4_G32) ? 160u : 272u;
                size_t sq = (size_t)(q_dim / 4) * (size_t)(H / 64) * bp4;
                size_t sk = (size_t)(kv_dim / 4) * (size_t)(H / 64) * bp4;
                uint8_t *cat = (uint8_t *)tripi_eng_aligned64_alloc(sq + 2 * sk);
                if (cat) {
                    memcpy(cat, pq, sq);
                    memcpy(cat + sq, pk, sk);
                    memcpy(cat + sq + sk, pv, sk);
                    tripi_eng_keep_add(&eng->keep, cat);
                    L->wqkv_pf = cat;
                    L->tqkv_pf = fq;
                }
            }
            if (pg && pu && fg == fu && fg != 0) {
                size_t bp4 = (fg == TRIPI_V4_FMT_Q4_G32) ? 160u : 272u;
                size_t sg = (size_t)(FF / 4) * (size_t)(H / 64) * bp4;
                uint8_t *cat = (uint8_t *)tripi_eng_aligned64_alloc(2 * sg);
                if (cat) {
                    memcpy(cat, pg, sg);
                    memcpy(cat + sg, pu, sg);
                    tripi_eng_keep_add(&eng->keep, cat);
                    L->wgu_pf = cat;
                    L->tgu_pf = fg;
                }
            }
            L->wo_pf = po; L->to_pf = fo;
            L->wdown_pf = pd; L->tdown_pf = fd;
        }
    }

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    float *onorm = keep_f32_tensor(&eng->keep, g, "output_norm.weight");
    if (!emb || !out || !onorm) return -1;

    TriPiV4DenseSpec *sp = &eng->dense_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->H = H; sp->NH = NH; sp->NKV = NKV; sp->HD = HD; sp->FF = FF;
    sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->rope_type = rope_type; sp->eps = eps; sp->rope_theta = theta;
    sp->tok_embd = emb->ptr; sp->tok_embd_type = emb->ggml_type;
    sp->out_norm = onorm;
    sp->output_w = out->ptr; sp->output_type = out->ggml_type;
    sp->layers = layers;

    if (tripi_v4_dense_create(eng->v4_rt, sp, &eng->v4_dense) != 0) return -1;
    eng->out_norm_ref = onorm;
    eng->eps = eps;
    eng->HC = 1;
    eng->info.family = TRIPI_FAMILY_DENSE;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.FF = FF; eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    eng->info.kv_bytes = (uint64_t)nl * (uint64_t)eng->cfg.tmax * (uint64_t)(NKV * HD) * 4ULL;

    if (!eng->unreserved_cpu_only &&
        eng->cfg.gpu_head_policy != TRIPI_POLICY_OFF &&
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
        eng->cfg.gpu_head_frac > 0.0f) {
        tripi_eng_init_gpu_head(eng, out, eng->cfg.gpu_head_frac);
    }
    return 0;
}

static void init_moe_hadamard(TriPiEngine *eng, int nl) {
    const TriPiGguf *g = eng->gguf;
    int ver = (int)tripi_gguf_get_i64(g, "prism.hadamard.version", 0);
    if (ver <= 0) return;
    int bs = (int)tripi_gguf_get_i64(g, "prism.hadamard.block_size", 0);
    if (bs <= 0) return;
    int gdn_vg = tripi_gguf_get_bool(g, "prism.hadamard.gdn_v_grouped", false) ? 1 : 0;
    const char *sign_mode = tripi_gguf_get_str(g, "prism.hadamard.sign_mode", "identity");

    uint32_t gmask = 0;
    uint32_t *lmasks = (uint32_t *)calloc((size_t)nl, sizeof(uint32_t));
    if (!lmasks) return;

    const TriPiGgufKv *kv_w = tripi_gguf_find_kv(g, "prism.hadamard.weight_names");
    if (kv_w && kv_w->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_w->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) {
        for (uint64_t i = 0; i < kv_w->v.arr.count; i++) {
            const char *nm = kv_w->v.arr.data.strs[i].data;
            if (!nm) continue;
            if (strcmp(nm, "output.weight") == 0) { gmask |= TRIPI_V4_HDMD_OUTPUT; continue; }
            if (strncmp(nm, "blk.", 4) != 0) continue;
            char *dot = NULL;
            long li = strtol(nm + 4, &dot, 10);
            if (!dot || *dot != '.' || li < 0 || li >= nl) continue;
            const char *suf = dot + 1;
            if (strcmp(suf, "attn_qkv_gate.weight") == 0) lmasks[li] |= (TRIPI_V4_HDMD_WQ | TRIPI_V4_HDMD_WK);
            else if (strcmp(suf, "attn_q.weight") == 0 || strcmp(suf, "attn_qkv.weight") == 0) lmasks[li] |= TRIPI_V4_HDMD_WQ;
            else if (strcmp(suf, "attn_k.weight") == 0 || strcmp(suf, "attn_gate.weight") == 0) lmasks[li] |= TRIPI_V4_HDMD_WK;
            else if (strcmp(suf, "attn_v.weight") == 0) lmasks[li] |= TRIPI_V4_HDMD_WV;
            else if (strcmp(suf, "attn_output.weight") == 0 || strcmp(suf, "ssm_out.weight") == 0) lmasks[li] |= TRIPI_V4_HDMD_WO;
            else if (strcmp(suf, "ffn_gate.weight") == 0) lmasks[li] |= TRIPI_V4_HDMD_GATE;
            else if (strcmp(suf, "ffn_up.weight") == 0) lmasks[li] |= TRIPI_V4_HDMD_UP;
            else if (strcmp(suf, "ffn_down.weight") == 0) lmasks[li] |= TRIPI_V4_HDMD_DOWN;
        }
    }
    const TriPiGgufKv *kv_inv = tripi_gguf_find_kv(g, "prism.hadamard.inverse_weight_names");
    bool tied = tripi_gguf_get_bool(g, "prism.hadamard.tied_output", false);
    if (kv_inv && kv_inv->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_inv->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) {
        for (uint64_t i = 0; i < kv_inv->v.arr.count; i++) {
            const char *nm = kv_inv->v.arr.data.strs[i].data;
            if (nm && strcmp(nm, "token_embd.weight") == 0) {
                gmask |= TRIPI_V4_HDMD_EMBD;
                if (tied) gmask |= TRIPI_V4_HDMD_OUTPUT;
            }
        }
    }

    int32_t s_widths[16];
    const float *s_ptrs[16];
    int n_sw = 0;
    if (strcmp(sign_mode, "explicit") == 0) {
        const TriPiGgufKv *kv_sw = tripi_gguf_find_kv(g, "prism.hadamard.sign_widths");
        const TriPiGgufKv *kv_sv = tripi_gguf_find_kv(g, "prism.hadamard.sign_values");
        if (kv_sw && kv_sv && kv_sw->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_sv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
            uint64_t off = 0;
            for (uint64_t i = 0; i < kv_sw->v.arr.count && n_sw < 16; i++) {
                int w = (int)tripi_gguf_arr_i64(&kv_sw->v.arr, i);
                if (w <= 0 || off + (uint64_t)w > kv_sv->v.arr.count) break;
                float *arr = (float *)tripi_eng_aligned64_alloc((size_t)w * sizeof(float));
                if (!arr) break;
                for (int k = 0; k < w; k++) arr[k] = (float)tripi_gguf_arr_f64(&kv_sv->v.arr, off + (uint64_t)k);
                off += (uint64_t)w;
                tripi_eng_keep_add(&eng->keep, arr);
                s_widths[n_sw] = w;
                s_ptrs[n_sw]   = arr;
                n_sw++;
            }
        }
    }

    tripi_v4_moe_set_hadamard(eng->v4_moe, bs, gdn_vg, gmask, lmasks, nl, n_sw, n_sw ? s_widths : NULL, n_sw ? s_ptrs : NULL);
    eng->hdmd_output = (gmask & TRIPI_V4_HDMD_OUTPUT) != 0;
    free(lmasks);
}

static void init_moe_mtp(TriPiEngine *eng, int nl) {
    const TriPiGguf *mg = eng->gguf;
    if (eng->cfg.mtp_gguf_path && eng->cfg.mtp_gguf_path[0]) {
        eng->mtp_gguf = tripi_gguf_open(eng->cfg.mtp_gguf_path);
        if (eng->mtp_gguf) mg = eng->mtp_gguf;
    }
    const TriPiGgufTensor *eh = tripi_gguf_find_tensor_fmt(mg, "blk.%d.nextn.eh_proj.weight", nl);
    if (!eh) return;

    const TriPiGgufTensor *wq = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_q.weight", nl);
    const TriPiGgufTensor *wk = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_k.weight", nl);
    const TriPiGgufTensor *wv = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_v.weight", nl);
    const TriPiGgufTensor *wo = tripi_gguf_find_tensor_fmt(mg, "blk.%d.attn_output.weight", nl);
    const TriPiGgufTensor *wg = tripi_gguf_find_tensor_fmt(mg, "blk.%d.ffn_gate.weight", nl);
    const TriPiGgufTensor *wu = tripi_gguf_find_tensor_fmt(mg, "blk.%d.ffn_up.weight", nl);
    const TriPiGgufTensor *wd = tripi_gguf_find_tensor_fmt(mg, "blk.%d.ffn_down.weight", nl);
    if (!wq || !wk || !wv || !wo || !wg || !wu || !wd) return;

    TriPiV4MoeMtpSpec ms;
    memset(&ms, 0, sizeof(ms));
    ms.enorm            = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.nextn.enorm.weight", nl);
    ms.hnorm            = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.nextn.hnorm.weight", nl);
    ms.eh_proj          = eh->ptr; ms.t_eh_proj = eh->ggml_type;
    ms.attn_norm        = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.attn_norm.weight", nl);
    ms.ffn_norm         = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.post_attention_norm.weight", nl);
    if (!ms.ffn_norm) ms.ffn_norm = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.ffn_norm.weight", nl);
    ms.q_norm           = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.attn_q_norm.weight", nl);
    ms.k_norm           = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.attn_k_norm.weight", nl);
    ms.shared_head_norm = keep_f32_tensor_fmt(&eng->keep, mg, "blk.%d.nextn.shared_head_norm.weight", nl);
    ms.wq = wq->ptr; ms.tq = wq->ggml_type;
    ms.wk = wk->ptr; ms.tk = wk->ggml_type;
    ms.wv = wv->ptr; ms.tv = wv->ggml_type;
    ms.wo = wo->ptr; ms.to = wo->ggml_type;
    ms.wgate = wg->ptr; ms.tgate = wg->ggml_type;
    ms.wup   = wu->ptr; ms.tup   = wu->ggml_type;
    ms.wdown = wd->ptr; ms.tdown = wd->ggml_type;
    ms.ff    = (int32_t)wg->dims[1];
    if (mg != eng->gguf) {
        const TriPiGgufTensor *oh = tripi_gguf_find_tensor(mg, "output.weight");
        if (oh) { ms.head_w_opt = oh->ptr; ms.head_type_opt = oh->ggml_type; }
    }
    ms.head_use_hdmd = eng->hdmd_output ? 1 : 0;

    if (tripi_v4_moe_mtp_init(eng->v4_moe, &ms) == 0) {
        eng->info.has_mtp = true;
        eng->mtp_has_own_head = (ms.head_w_opt != NULL);
    }
}

bool tripi_eng_gguf_has_loopres_tensors(const TriPiGguf *g) {
    if (!g) return false;
    return tripi_gguf_find_tensor(g, "loopres.norm_key.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.norm_query.weight") != NULL ||
           tripi_gguf_find_tensor(g, "loopres.k_loop.weight")     != NULL ||
           tripi_gguf_find_tensor(g, "loopres.w_pseudo.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.rel_bias.weight")   != NULL ||
           tripi_gguf_find_tensor(g, "loopres.a_q.weight")        != NULL ||
           tripi_gguf_find_tensor(g, "loopres.b_q.weight")        != NULL;
}

static int init_moe_loopres(TriPiEngine *eng, int nl, int H) {
    const TriPiGguf *g = eng->gguf;
    int64_t num_loops = tripi_gguf_arch_i64(g, "loopres.num_loops", 0);
    bool has_tensors = tripi_eng_gguf_has_loopres_tensors(g);
    if (num_loops < 2) {
        if (has_tensors) {
            fprintf(stderr,
                    "tripi_engine: error: GGUF contains loopres.* tensors but loopres.num_loops=%lld (<2); "
                    "refusing to silently skip LoopRes pass\n",
                    (long long)num_loops);
            return -1;
        }
        return 0;
    }

    int64_t max_loops       = tripi_gguf_arch_i64(g, "loopres.max_loops", num_loops);
    if (max_loops < num_loops) max_loops = num_loops;
    int64_t loop_start      = tripi_gguf_arch_i64(g, "loopres.loop_start", -1);
    int64_t loop_end        = tripi_gguf_arch_i64(g, "loopres.loop_end", -1);
    int64_t window          = tripi_gguf_arch_i64(g, "loopres.window", 1);
    bool    include_prelude = tripi_gguf_arch_bool(g, "loopres.include_prelude", true);
    int64_t query_rank      = tripi_gguf_arch_i64(g, "loopres.query_rank", 0);
    bool    exit_attn       = tripi_gguf_arch_bool(g, "loopres.exit_attn", true);
    int64_t num_heads       = tripi_gguf_arch_i64(g, "loopres.num_heads", 1);
    int     gran_loop       = 0;

    const TriPiGgufKv *kv_gran = tripi_gguf_arch_kv(g, "loopres.granularity");
    if (kv_gran) {
        if (kv_gran->vtype != TRIPI_GGUF_TYPE_STRING || !kv_gran->v.str.data) {
            fprintf(stderr, "tripi_engine: error: loopres.granularity must be a string\n");
            return -1;
        }
        if (strcmp(kv_gran->v.str.data, "loop") == 0) {
            gran_loop = 1;
        } else if (strcmp(kv_gran->v.str.data, "superblock") == 0) {
            gran_loop = 0;
        } else {
            fprintf(stderr, "tripi_engine: error: unsupported loopres.granularity='%s'\n", kv_gran->v.str.data);
            return -1;
        }
    }

    if (num_loops > 16 || max_loops > 16 ||
        loop_start < 0 || loop_start >= loop_end || loop_end > nl ||
        ((loop_end - loop_start) % 4) != 0 ||
        window < 0 || query_rank < 0 ||
        num_heads < 1 || (H % (int)num_heads) != 0) {
        fprintf(stderr,
                "tripi_engine: error: invalid LoopRes metadata (R=%lld max=%lld L%lld..%lld nl=%d H=%d heads=%lld q_rank=%lld W=%lld)\n",
                (long long)num_loops, (long long)max_loops, (long long)loop_start, (long long)loop_end,
                nl, H, (long long)num_heads, (long long)query_rank, (long long)window);
        return -1;
    }

    const int64_t num_sb         = (loop_end - loop_start) / 4;
    const int64_t num_sites      = num_sb + (exit_attn ? 1 : 0);
    const int64_t num_pass_slots = (max_loops > 1) ? (max_loops - 1) : 1;
    const int64_t num_key_ids    = 1 + max_loops * num_sb;
    const int64_t num_rel_slots  = 1 + max_loops * num_sb;

    const TriPiGgufTensor *t_nk = tripi_gguf_find_tensor(g, "loopres.norm_key.weight");
    const TriPiGgufTensor *t_kl = tripi_gguf_find_tensor(g, "loopres.k_loop.weight");
    const TriPiGgufTensor *t_wp = tripi_gguf_find_tensor(g, "loopres.w_pseudo.weight");
    const TriPiGgufTensor *t_rb = tripi_gguf_find_tensor(g, "loopres.rel_bias.weight");
    if (!t_nk || !t_kl || !t_wp || !t_rb) {
        fprintf(stderr, "tripi_engine: error: missing required LoopRes router tensors in GGUF\n");
        return -1;
    }
    if (!tripi_gguf_tensor_match_1d(t_nk, (uint64_t)H) ||
        !tripi_gguf_tensor_match_2d(t_kl, (uint64_t)H, (uint64_t)num_key_ids) ||
        !tripi_gguf_tensor_match_3d(t_wp, (uint64_t)H, (uint64_t)num_sites, (uint64_t)num_pass_slots)) {
        fprintf(stderr, "tripi_engine: error: LoopRes core tensor shape mismatch\n");
        return -1;
    }
    bool rb_ok = tripi_gguf_tensor_match_3d(t_rb, (uint64_t)num_rel_slots, (uint64_t)num_heads, (uint64_t)num_sites) ||
                 (num_heads == 1 && tripi_gguf_tensor_match_2d(t_rb, (uint64_t)num_rel_slots, (uint64_t)num_sites));
    if (!rb_ok) {
        fprintf(stderr, "tripi_engine: error: loopres.rel_bias.weight shape mismatch\n");
        return -1;
    }

    const TriPiGgufTensor *t_nq = NULL, *t_aq = NULL, *t_bq = NULL;
    if (query_rank > 0) {
        t_nq = tripi_gguf_find_tensor(g, "loopres.norm_query.weight");
        t_aq = tripi_gguf_find_tensor(g, "loopres.a_q.weight");
        t_bq = tripi_gguf_find_tensor(g, "loopres.b_q.weight");
        if (!t_nq || !t_aq || !t_bq) {
            fprintf(stderr, "tripi_engine: error: missing LoopRes query_rank=%lld tensors in GGUF\n", (long long)query_rank);
            return -1;
        }
        if (!tripi_gguf_tensor_match_1d(t_nq, (uint64_t)H) ||
            !tripi_gguf_tensor_match_3d(t_aq, (uint64_t)H, (uint64_t)query_rank, (uint64_t)num_sites) ||
            !tripi_gguf_tensor_match_3d(t_bq, (uint64_t)query_rank, (uint64_t)H, (uint64_t)num_sites)) {
            fprintf(stderr, "tripi_engine: error: LoopRes query tensor shape mismatch\n");
            return -1;
        }
    }

    TriPiV4LoopResSpec lrs;
    memset(&lrs, 0, sizeof(lrs));
    lrs.num_loops        = (int32_t)num_loops;
    lrs.max_loops        = (int32_t)max_loops;
    lrs.loop_start       = (int32_t)loop_start;
    lrs.loop_end         = (int32_t)loop_end;
    lrs.window           = (int32_t)window;
    lrs.include_prelude  = include_prelude ? 1 : 0;
    lrs.query_rank       = (int32_t)query_rank;
    lrs.exit_attn        = exit_attn ? 1 : 0;
    lrs.num_heads        = (int32_t)num_heads;
    lrs.granularity_loop = gran_loop;

    lrs.norm_key = keep_f32_tensor(&eng->keep, g, "loopres.norm_key.weight");
    lrs.k_loop   = keep_f32_tensor(&eng->keep, g, "loopres.k_loop.weight");
    lrs.w_pseudo = keep_f32_tensor(&eng->keep, g, "loopres.w_pseudo.weight");
    lrs.rel_bias = keep_f32_tensor(&eng->keep, g, "loopres.rel_bias.weight");
    if (!lrs.norm_key || !lrs.k_loop || !lrs.w_pseudo || !lrs.rel_bias) {
        fprintf(stderr, "tripi_engine: error: failed to allocate LoopRes FP32 router tensors\n");
        return -1;
    }
    if (query_rank > 0) {
        lrs.norm_query = keep_f32_tensor(&eng->keep, g, "loopres.norm_query.weight");
        lrs.a_q        = keep_f32_tensor(&eng->keep, g, "loopres.a_q.weight");
        lrs.b_q        = keep_f32_tensor(&eng->keep, g, "loopres.b_q.weight");
        if (!lrs.norm_query || !lrs.a_q || !lrs.b_q) {
            fprintf(stderr, "tripi_engine: error: failed to allocate LoopRes FP32 query tensors\n");
            return -1;
        }
    }

    if (tripi_v4_moe_set_loopres(eng->v4_moe, &lrs) != 0) {
        fprintf(stderr, "tripi_engine: error: tripi_v4_moe_set_loopres failed\n");
        return -1;
    }

    TriPiV4LoopResInfo lri;
    tripi_v4_moe_get_loopres_info(eng->v4_moe, &lri);
    eng->info.has_loopres          = true;
    eng->info.loopres_num_loops    = lri.num_loops;
    eng->info.loopres_loop_start   = lri.loop_start;
    eng->info.loopres_loop_end     = lri.loop_end;
    eng->info.loopres_effective_nl = lri.nl_mem;
    if (eng->cfg.log_plan) {
        fprintf(stderr,
                "tripi_engine: LoopRes active (R=%d, max=%d, L%d..%d, effective_layers=%d, heads=%d, q_rank=%d, W=%d, pre=%d, exit=%d, gran=%s)\n",
                lri.num_loops, lri.max_loops, lri.loop_start, lri.loop_end, lri.nl_mem,
                lri.num_heads, lri.query_rank, lri.window, lri.include_prelude, lri.exit_attn,
                lri.granularity_loop ? "loop" : "superblock");
    }
    return 0;
}

int tripi_eng_load_moe_family(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    const char *arch = tripi_gguf_arch(g);
    int n_nextn = 0;
    int nl = tripi_gguf_base_block_count(g, &n_nextn);
    bool has_builtin_mtp = (n_nextn > 0 &&
                            tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", nl) != NULL);
    int H  = (int)tripi_gguf_arch_i64(g, "embedding_length", 0);
    int NH = (int)tripi_gguf_arch_i64(g, "attention.head_count", 0);

    int *nkv_per = (int *)calloc((size_t)nl, sizeof(int));
    int NKV = 0;
    const TriPiGgufKv *kv_nkv = tripi_gguf_arch_kv(g, "attention.head_count_kv");
    if (kv_nkv && kv_nkv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (int l = 0; l < nl && (uint64_t)l < kv_nkv->v.arr.count; l++) {
            nkv_per[l] = (int)tripi_gguf_arr_i64(&kv_nkv->v.arr, (uint64_t)l);
            if (nkv_per[l] > NKV) NKV = nkv_per[l];
        }
    } else {
        NKV = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", NH);
        for (int l = 0; l < nl; l++) nkv_per[l] = NKV;
    }

    int HD = (int)tripi_gguf_arch_i64(g, "attention.key_length", NH > 0 ? H / NH : 0);
    int NE = (int)tripi_gguf_arch_i64(g, "expert_count", 0);
    int TOPK = (int)tripi_gguf_arch_i64(g, "expert_used_count", 0);
    int leading_dense = (NE == 0) ? nl : (int)tripi_gguf_arch_i64(g, "leading_dense_block_count", 0);
    int dense_ff = (int)tripi_gguf_arch_i64(g, "feed_forward_length", 0);
    int FF = 0;
    const TriPiGgufKv *kv_eff = tripi_gguf_arch_kv(g, "expert_feed_forward_length");
    if (kv_eff && kv_eff->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_eff->v.arr.count > 0) {
        uint64_t idx = (leading_dense >= 0 && (uint64_t)leading_dense < kv_eff->v.arr.count) ? (uint64_t)leading_dense : 0;
        FF = (int)tripi_gguf_arr_i64(&kv_eff->v.arr, idx);
        if (FF <= 0) {
            for (uint64_t i = 0; i < kv_eff->v.arr.count; i++) {
                int v = (int)tripi_gguf_arr_i64(&kv_eff->v.arr, i);
                if (v > 0) { FF = v; break; }
            }
        }
    } else {
        FF = (int)tripi_gguf_arch_i64(g, "expert_feed_forward_length", dense_ff);
    }
    if (FF <= 0) FF = dense_ff;
    int shexp_ff = (int)tripi_gguf_arch_i64(g, "expert_shared_feed_forward_length", 0);
    if (shexp_ff <= 0) {
        int nsh = (int)tripi_gguf_arch_i64(g, "expert_shared_count", 0);
        if (nsh > 0 && FF > 0) shexp_ff = FF * nsh;
    }
    int V = tripi_tok_vocab_size(eng->tok);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-6);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 1000000.0);
    float theta_swa = (float)tripi_gguf_arch_f64(g, "rope.freq_base_swa", theta);
    float exp_scale = (float)tripi_gguf_arch_f64(g, "expert_weights_scale", 1.0);
    int rope_dim = (int)tripi_gguf_arch_i64(g, "rope.dimension_count", 0);
    int fai = (int)tripi_gguf_arch_i64(g, "full_attention_interval", 0);

    int rope_type = 1, pre_attn_router = 0, act_type = 0, router_func = 0, norm_topk = 1, swa_win = 0, attn_q_gated = 0;
    int gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_dconv = 0;
    int shortconv_l_cache = 0;
    int num_loops = 1, skip_loop_final_norm = 0;
    int relay_after_layer = -1;
    int router_type = 0, router_hidden = 0;
    const bool is_lfm3     = (strcmp(arch, "lfm3") == 0);
    const bool is_nanbeige = (strcmp(arch, "nanbeige") == 0);
    const bool is_quokka       = (strcmp(arch, "quokka") == 0);
    const bool is_zaya1        = (strcmp(arch, "zaya1") == 0);
    const bool is_muse_glimmer = (strcmp(arch, "muse-glimmer") == 0);

    if (strcmp(arch, "smallthinker") == 0) {
        pre_attn_router = 1;
        act_type = 1; /* ReLU */
        int gf = (int)tripi_gguf_arch_i64(g, "expert_gating_func", 1);
        router_func = (gf == 2) ? 1 : 0;
        norm_topk   = (router_func == 1) ? 0 : 1;
        swa_win     = (tripi_gguf_arch_i64(g, "attention.sliding_window", 0) > 0) ? 4096 : 0;
    } else if (strcmp(arch, "lfm2moe") == 0) {
        int gf = (int)tripi_gguf_arch_i64(g, "expert_gating_func", 2);
        router_func = (gf == 2) ? 1 : 0;
        norm_topk   = 1;
    } else if (is_lfm3) {
        attn_q_gated      = 3; /* per-head scalar sigmoid gate [NH, H] */
        shortconv_l_cache = (int)tripi_gguf_arch_i64(g, "shortconv.l_cache", 7);
        swa_win           = (int)tripi_gguf_arch_i64(g, "attention.sliding_window", 256);
        rope_dim          = 0; /* Full HD=128; rope_freqs.weight zeroes tail on full-attn layers */
    } else if (is_nanbeige) {
        rope_type            = 0; /* NORM interleaved RoPE! */
        num_loops            = (int)tripi_gguf_arch_i64(g, "num_loops", 1);
        skip_loop_final_norm = tripi_gguf_arch_bool(g, "skip_loop_final_norm", false) ? 1 : 0;
    } else if (is_zaya1) {
        router_type   = 1; /* Nonlinear cross-layer EDA router with 17th skip-expert class */
        router_hidden = (int)tripi_gguf_arch_i64(g, "router_hidden_size", 256);
        norm_topk     = 0;
    } else if (is_muse_glimmer) {
        rope_type    = 0; /* NORM interleaved pairs (LLAMA_ROPE_TYPE_NORM) */
        attn_q_gated = 2; /* separate [NH*HD, H] attn_gate.weight */
        swa_win      = (int)tripi_gguf_arch_i64(g, "attention.sliding_window", 2048);
    } else if (strcmp(arch, "minicpm5_moe") == 0) {
        attn_q_gated = 2;
        int gf = (int)tripi_gguf_arch_i64(g, "expert_gating_func", 2);
        router_func = (gf == 2) ? 1 : 0;
        norm_topk   = (int)tripi_gguf_arch_i64(g, "expert_weights_norm", 1);
    } else if (strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen35") == 0 || is_quokka) {
        attn_q_gated = 1;
        if (fai <= 0) fai = 4;
        gdn_dconv = (int)tripi_gguf_arch_i64(g, "ssm.conv_kernel", 4);
        gdn_dk    = (int)tripi_gguf_arch_i64(g, "ssm.state_size", 128);
        gdn_nk    = (int)tripi_gguf_arch_i64(g, "ssm.group_count", 16);
        gdn_nv    = (int)tripi_gguf_arch_i64(g, "ssm.time_step_rank", 32);
        int inner = (int)tripi_gguf_arch_i64(g, "ssm.inner_size", gdn_nv * gdn_dk);
        gdn_dv    = (gdn_nv > 0) ? (inner / gdn_nv) : 128;
        if (is_quokka) {
            relay_after_layer = (int)tripi_gguf_arch_i64(g, "relay_after_layer", -1);
        }
    }

    const TriPiGgufKv *kv_swa_pat = (is_lfm3 || is_muse_glimmer) ? tripi_gguf_arch_kv(g, "attention.sliding_window_pattern") : NULL;
    const char *q35_pa = getenv("TRIPI_QWEN35_PACK_ATTN");
    const char *q35_pf = getenv("TRIPI_QWEN35_PACK_FFN");
    bool q35_auto_pa = (strcmp(arch, "qwen35") == 0 && eng->plan.mem.file_map_bytes > 0 &&
                        eng->plan.mem.file_map_bytes <= (4ULL << 30));
    bool do_pack_attn = (eng->cfg.pack_attn >= 0) ? (eng->cfg.pack_attn != 0) :
                        (q35_pa && q35_pa[0] ? (atoi(q35_pa) != 0) :
                         ((strcmp(arch, "qwen35") != 0 && !is_quokka && !is_muse_glimmer) || q35_auto_pa));
    /* Lossless prefill-only Q8_I8MM4 dense FFN packing for qwen35 (raw Q8_0 decode untouched).
     * Capped at <= 2 GiB packed FFN bytes and <= 25% of MemAvailable so 9B/27B models never blow RAM. */
    bool q35_pack_ffn_q8_only = false;
    bool q35_pack_ffn_any     = false;
    if (strcmp(arch, "qwen35") == 0 && leading_dense > 0) {
        if (q35_pf && q35_pf[0]) {
            if (atoi(q35_pf) != 0) {
                q35_pack_ffn_any = true;
            }
        } else if (do_pack_attn) {
            uint64_t q8_ffn_bytes = 0;
            for (int l = 0; l < leading_dense && l < nl; l++) {
                const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", l);
                const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up.weight", l);
                const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down.weight", l);
                int32_t fmt_tmp = 0;
                if (tg && tg->ggml_type == 8) q8_ffn_bytes += (uint64_t)pack_mat_calc_bytes(8, (int)tg->dims[1], (int)tg->dims[0], &fmt_tmp);
                if (tu && tu->ggml_type == 8) q8_ffn_bytes += (uint64_t)pack_mat_calc_bytes(8, (int)tu->dims[1], (int)tu->dims[0], &fmt_tmp);
                if (td && td->ggml_type == 8) q8_ffn_bytes += (uint64_t)pack_mat_calc_bytes(8, (int)td->dims[1], (int)td->dims[0], &fmt_tmp);
            }
            uint64_t mem_avail = read_mem_available_bytes();
            if (q8_ffn_bytes > 0 && q8_ffn_bytes <= (2ULL << 30) &&
                (mem_avail == 0 || q8_ffn_bytes <= mem_avail / 4ULL)) {
                q35_pack_ffn_q8_only = true;
            }
        }
    }
    bool do_pack_experts = (eng->cfg.pack_experts >= 0) ? (eng->cfg.pack_experts != 0) : (strcmp(arch, "lfm2moe") == 0);
    eng->leading_dense   = leading_dense;
    bool pack_q3k        = (strcmp(arch, "smallthinker") == 0);
    bool do_stream       = (eng->cfg.stream_experts != 0 && NE > 0);

    TriPiV4MoeLayer *layers = (TriPiV4MoeLayer *)calloc((size_t)nl, sizeof(TriPiV4MoeLayer));
    if (!layers) { free(nkv_per); return -1; }
    tripi_eng_keep_add(&eng->keep, layers);

    const TriPiGgufKv *kv_hdmd_w = tripi_gguf_find_kv(g, "prism.hadamard.weight_names");
    const char *hdmd_sm = tripi_gguf_get_str(g, "prism.hadamard.sign_mode", "identity");
    bool is_explicit_post = (tripi_gguf_get_i64(g, "prism.hadamard.version", 0) > 0 &&
                             strcmp(hdmd_sm, "explicit-post") == 0);
    int32_t post_w[16];
    int8_t *post_s[16] = { 0 };
    int n_post = 0;
    if (is_explicit_post) {
        const TriPiGgufKv *kv_sw = tripi_gguf_find_kv(g, "prism.hadamard.sign_widths");
        const TriPiGgufKv *kv_sv = tripi_gguf_find_kv(g, "prism.hadamard.sign_values");
        if (kv_sw && kv_sv && kv_sw->vtype == TRIPI_GGUF_TYPE_ARRAY && kv_sv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
            uint64_t off = 0;
            for (uint64_t i = 0; i < kv_sw->v.arr.count && n_post < 16; i++) {
                int w = (int)tripi_gguf_arr_i64(&kv_sw->v.arr, i);
                if (w <= 0 || off + (uint64_t)w > kv_sv->v.arr.count) break;
                int8_t *arr = (int8_t *)malloc((size_t)w);
                if (!arr) break;
                for (int k = 0; k < w; k++) {
                    double v = tripi_gguf_arr_f64(&kv_sv->v.arr, off + (uint64_t)k);
                    arr[k] = (v < 0.0) ? (int8_t)-1 : (int8_t)1;
                }
                off += (uint64_t)w;
                post_w[n_post] = w;
                post_s[n_post] = arr;
                n_post++;
            }
        }
    }
    int n_tq1_jobs = 0;
    int n_iq1m_jobs = 0;
    const char *iq1mf_env = getenv("TRIPI_IQ1M_FAST");
    bool use_iq1m_fast = (!iq1mf_env || !iq1mf_env[0] || atoi(iq1mf_env) != 0);

    PackBatch pbatch;
    pack_batch_init(&pbatch);

#define MAYBE_ADD_IQ1M_RAW(PTR, GTYPE, N_ROWS, K_COLS, DST_P, DST_T) do { \
    if (use_iq1m_fast && (PTR) && (GTYPE) == 29 && ((N_ROWS) % 4) == 0 && ((K_COLS) % 256) == 0) { \
        pack_batch_add(&pbatch, 29, (PTR), (N_ROWS), (K_COLS), 1, 0, (DST_P), (DST_T), NULL); \
        n_iq1m_jobs++; \
    } \
} while (0)

#define MAYBE_ADD_TQ1_SLICE(T_PTR, SLICE_PTR, N_ROWS, K_COLS, DST_P, DST_T) do { \
    if ((T_PTR) && (SLICE_PTR) && (T_PTR)->ggml_type == 34) { \
        const int8_t *_ps = NULL; \
        if (is_explicit_post && kv_hdmd_w && kv_hdmd_w->vtype == TRIPI_GGUF_TYPE_ARRAY && \
            kv_hdmd_w->v.arr.elem_type == TRIPI_GGUF_TYPE_STRING) { \
            bool _found = false; \
            for (uint64_t _hi = 0; _hi < kv_hdmd_w->v.arr.count; _hi++) { \
                const char *_hn = kv_hdmd_w->v.arr.data.strs[_hi].data; \
                if (_hn && strcmp(_hn, (T_PTR)->name) == 0) { _found = true; break; } \
            } \
            if (_found) { \
                int _kw = (K_COLS); \
                for (int _pi = 0; _pi < n_post; _pi++) { if (post_w[_pi] == _kw) { _ps = post_s[_pi]; break; } } \
            } \
        } \
        pack_batch_add_ex(&pbatch, 34, (SLICE_PTR), _ps, (N_ROWS), (K_COLS), 1, 0, (DST_P), (DST_T), NULL); \
        n_tq1_jobs++; \
    } else if ((T_PTR) && (SLICE_PTR) && (T_PTR)->ggml_type == 29) { \
        MAYBE_ADD_IQ1M_RAW((SLICE_PTR), 29, (N_ROWS), (K_COLS), (DST_P), (DST_T)); \
    } \
} while (0)

#define MAYBE_ADD_TQ1(T_PTR, DST_P, DST_T) \
    MAYBE_ADD_TQ1_SLICE((T_PTR), (T_PTR) ? (T_PTR)->ptr : NULL, (T_PTR) ? (int)(T_PTR)->dims[1] : 0, (T_PTR) ? (int)(T_PTR)->dims[0] : 0, (DST_P), (DST_T))

    for (int l = 0; l < nl; l++) {
        TriPiV4MoeLayer *L = &layers[l];
        L->attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_norm.weight", l);
        L->ffn_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_norm.weight", l);
        if (L->ffn_norm) {
            L->post_attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_attention_norm.weight", l);
            L->post_ffw_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_ffw_norm.weight", l);
        } else {
            L->ffn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_attention_norm.weight", l);
        }
        L->q_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q_norm.weight", l);
        L->k_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k_norm.weight", l);

        bool is_gdn = ((strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen35") == 0 || is_quokka) &&
                       ((l + 1) % fai != 0));
        if (nkv_per[l] == 0) {
            L->is_conv = 1;
            const TriPiGgufTensor *ti = tripi_gguf_find_tensor_fmt(g, "blk.%d.shortconv.in_proj.weight", l);
            const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.shortconv.out_proj.weight", l);
            if (!ti || !to) goto fail_pbatch;
            L->wq = ti->ptr; L->tq = ti->ggml_type;
            L->wo = to->ptr; L->to = to->ggml_type;
            if (do_pack_attn) {
                if (ti->ggml_type != 29) pack_batch_add(&pbatch, ti->ggml_type, ti->ptr, (int)ti->dims[1], (int)ti->dims[0], 1, 0, &L->wq_pf, &L->tq_pf, NULL);
                if (to->ggml_type != 29) pack_batch_add(&pbatch, to->ggml_type, to->ptr, (int)to->dims[1], (int)to->dims[0], 1, 0, &L->wo_pf, &L->to_pf, NULL);
            }
            L->conv_w = keep_f32_t_fmt(&eng->keep, g, "blk.%d.shortconv.conv.weight", l);
        } else if (is_gdn) {
            L->is_conv = 2;
            const int gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
            const int gdn_z = gdn_nv * gdn_dv;
            const TriPiGgufTensor *tqkv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv.weight", l);
            const TriPiGgufTensor *tgat = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_gate.weight", l);
            const TriPiGgufTensor *tqz  = (!tqkv || !tgat) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv_gate.weight", l) : NULL;
            const TriPiGgufTensor *tout = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_out.weight", l);
            const TriPiGgufTensor *ta   = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_alpha.weight", l);
            const TriPiGgufTensor *tb   = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta.weight", l);
            const TriPiGgufTensor *tba  = (!ta || !tb) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta_alpha.weight", l) : NULL;
            if (((!tqkv || !tgat) && (!tqz || !tripi_gguf_tensor_match_2d(tqz, (uint64_t)H, (uint64_t)(gdn_c + gdn_z)))) ||
                !tout ||
                ((!ta || !tb) && (!tba || !tripi_gguf_tensor_match_2d(tba, (uint64_t)H, (uint64_t)(2 * gdn_nv))))) {
                goto fail_pbatch;
            }
            if (tqkv && tgat) {
                L->wq = tqkv->ptr; L->tq = tqkv->ggml_type;
                L->wk = tgat->ptr; L->tk = tgat->ggml_type;
                MAYBE_ADD_TQ1(tqkv, &L->wq, &L->tq);
                MAYBE_ADD_TQ1(tgat, &L->wk, &L->tk);
            } else {
                L->wq = tqz->ptr; L->tq = tqz->ggml_type;
                L->wk = tqz->ptr + (size_t)gdn_c * (size_t)tqz->row_bytes; L->tk = tqz->ggml_type;
                MAYBE_ADD_TQ1_SLICE(tqz, L->wq, gdn_c, H, &L->wq, &L->tq);
                MAYBE_ADD_TQ1_SLICE(tqz, L->wk, gdn_z, H, &L->wk, &L->tk);
            }
            L->wo = tout->ptr; L->to = tout->ggml_type;
            MAYBE_ADD_TQ1(tout, &L->wo, &L->to);
            if (do_pack_attn) {
                int k_in = (int)(tqkv ? tqkv->dims[0] : tqz->dims[0]);
                int t_q = tqkv ? tqkv->ggml_type : tqz->ggml_type;
                int t_k = tgat ? tgat->ggml_type : tqz->ggml_type;
                if (t_q != 29) pack_batch_add(&pbatch, t_q, L->wq, gdn_c, k_in, 1, 0, &L->wq_pf, &L->tq_pf, NULL);
                if (t_k != 29) pack_batch_add(&pbatch, t_k, L->wk, gdn_z, k_in, 1, 0, &L->wk_pf, &L->tk_pf, NULL);
                if (tout->ggml_type != 29) pack_batch_add(&pbatch, tout->ggml_type, tout->ptr, (int)tout->dims[1], (int)tout->dims[0], 1, 0, &L->wo_pf, &L->to_pf, NULL);
            }
            L->conv_w      = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.weight", l);
            if (ta && tb) {
                L->ssm_alpha_w = ta->ptr; L->t_alpha = ta->ggml_type;
                L->ssm_beta_w  = tb->ptr; L->t_beta  = tb->ggml_type;
                MAYBE_ADD_TQ1(ta, &L->ssm_alpha_w, &L->t_alpha);
                MAYBE_ADD_TQ1(tb, &L->ssm_beta_w,  &L->t_beta);
            } else {
                L->ssm_beta_w  = tba->ptr; L->t_beta = tba->ggml_type;
                L->ssm_alpha_w = tba->ptr + (size_t)gdn_nv * (size_t)tba->row_bytes; L->t_alpha = tba->ggml_type;
                MAYBE_ADD_TQ1_SLICE(tba, L->ssm_beta_w,  gdn_nv, H, &L->ssm_beta_w,  &L->t_beta);
                MAYBE_ADD_TQ1_SLICE(tba, L->ssm_alpha_w, gdn_nv, H, &L->ssm_alpha_w, &L->t_alpha);
            }
            L->ssm_a       = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_a", l);
            L->ssm_dt_bias = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_dt.bias", l);
            L->ssm_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_norm.weight", l);
        } else {
            L->is_conv = is_zaya1 ? 3 : 0;
            const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
            const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
            const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
            const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
            if (!tq || !tk || !tv || !to) goto fail_pbatch;
            L->wq = tq->ptr; L->tq = tq->ggml_type;
            L->wk = tk->ptr; L->tk = tk->ggml_type;
            L->wv = tv->ptr; L->tv = tv->ggml_type;
            L->wo = to->ptr; L->to = to->ggml_type;
            MAYBE_ADD_TQ1(tq, &L->wq, &L->tq);
            MAYBE_ADD_TQ1(tk, &L->wk, &L->tk);
            MAYBE_ADD_TQ1(tv, &L->wv, &L->tv);
            MAYBE_ADD_TQ1(to, &L->wo, &L->to);
            const TriPiGgufTensor *tag = (attn_q_gated == 2 || attn_q_gated == 3)
                                       ? tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_gate.weight", l) : NULL;
            if ((attn_q_gated == 2 || attn_q_gated == 3) && !tag) {
                goto fail_pbatch;
            }
            if (tag) { L->wattn_gate = tag->ptr; L->tattn_gate = tag->ggml_type; MAYBE_ADD_TQ1(tag, &L->wattn_gate, &L->tattn_gate); }
            if (is_zaya1) {
                L->conv_w         = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.weight", l);
                L->cca_conv_dw_b  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.bias", l);
                L->cca_conv_grp_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.cca_conv_grp.weight", l);
                L->cca_conv_grp_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.cca_conv_grp.bias", l);
                L->cca_temp       = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.cca_temp.weight", l);
                L->attn_res_hs    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_res_scale_hs.weight", l);
                L->attn_res_s     = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_resid_scale.weight", l);
                L->attn_res_b     = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_resid_scale.bias", l);
                L->ffn_res_hs     = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_res_scale_hs.weight", l);
                L->ffn_res_s      = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_resid_scale.weight", l);
                L->ffn_res_b      = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_resid_scale.bias", l);
                if (!L->conv_w || !L->cca_conv_grp_w) {
                    goto fail_pbatch;
                }
            }
            if (pack_q3k) {
                if (tq->ggml_type == 11) pack_batch_add(&pbatch, 11, tq->ptr, (int)tq->dims[1], (int)tq->dims[0], 1, 0, &L->wq, &L->tq, NULL);
                if (tk->ggml_type == 11) pack_batch_add(&pbatch, 11, tk->ptr, (int)tk->dims[1], (int)tk->dims[0], 1, 0, &L->wk, &L->tk, NULL);
                if (tv->ggml_type == 11) pack_batch_add(&pbatch, 11, tv->ptr, (int)tv->dims[1], (int)tv->dims[0], 1, 0, &L->wv, &L->tv, NULL);
                if (to->ggml_type == 11) pack_batch_add(&pbatch, 11, to->ptr, (int)to->dims[1], (int)to->dims[0], 1, 0, &L->wo, &L->to, NULL);
            }
            if (do_pack_attn) {
                if (tq->ggml_type != 11 && tq->ggml_type != 29) pack_batch_add(&pbatch, tq->ggml_type, tq->ptr, (int)tq->dims[1], (int)tq->dims[0], 1, 0, &L->wq_pf, &L->tq_pf, NULL);
                if (tk->ggml_type != 11 && tk->ggml_type != 29) pack_batch_add(&pbatch, tk->ggml_type, tk->ptr, (int)tk->dims[1], (int)tk->dims[0], 1, 0, &L->wk_pf, &L->tk_pf, NULL);
                if (tv->ggml_type != 11 && tv->ggml_type != 29) pack_batch_add(&pbatch, tv->ggml_type, tv->ptr, (int)tv->dims[1], (int)tv->dims[0], 1, 0, &L->wv_pf, &L->tv_pf, NULL);
                if (to->ggml_type != 11 && to->ggml_type != 29) pack_batch_add(&pbatch, to->ggml_type, to->ptr, (int)to->dims[1], (int)to->dims[0], 1, 0, &L->wo_pf, &L->to_pf, NULL);
                if (tag && tag->ggml_type != 11 && tag->ggml_type != 29) pack_batch_add(&pbatch, tag->ggml_type, tag->ptr, (int)tag->dims[1], (int)tag->dims[0], 1, 0, &L->wattn_gate_pf, &L->tattn_gate_pf, NULL);
            }
        }

        if (l < leading_dense) {
            L->is_dense_ffn = 1;
            const TriPiGgufTensor *tg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate.weight", l);
            const TriPiGgufTensor *tu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up.weight", l);
            const TriPiGgufTensor *td = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down.weight", l);
            if (!tg || !tu || !td) goto fail_pbatch;
            L->wgate_exps = tg->ptr; L->tgate = tg->ggml_type;
            L->wup_exps   = tu->ptr; L->tup   = tu->ggml_type;
            L->wdown_exps = td->ptr; L->tdown = td->ggml_type;
            MAYBE_ADD_TQ1(tg, &L->wgate_exps, &L->tgate);
            MAYBE_ADD_TQ1(tu, &L->wup_exps,   &L->tup);
            MAYBE_ADD_TQ1(td, &L->wdown_exps, &L->tdown);
            if ((do_pack_attn && strcmp(arch, "qwen35") != 0 && !is_quokka && !is_muse_glimmer) ||
                q35_pack_ffn_any) {
                if (tg->ggml_type != 29) pack_batch_add(&pbatch, tg->ggml_type, tg->ptr, (int)tg->dims[1], (int)tg->dims[0], 1, 0, &L->wgate_pf_exps, &L->tgate_pf, NULL);
                if (tu->ggml_type != 29) pack_batch_add(&pbatch, tu->ggml_type, tu->ptr, (int)tu->dims[1], (int)tu->dims[0], 1, 0, &L->wup_pf_exps,   &L->tup_pf,   NULL);
                if (td->ggml_type != 29) pack_batch_add(&pbatch, td->ggml_type, td->ptr, (int)td->dims[1], (int)td->dims[0], 1, 0, &L->wdown_pf_exps, &L->tdown_pf, NULL);
            } else if (q35_pack_ffn_q8_only) {
                if (tg->ggml_type == 8) pack_batch_add(&pbatch, tg->ggml_type, tg->ptr, (int)tg->dims[1], (int)tg->dims[0], 1, 0, &L->wgate_pf_exps, &L->tgate_pf, NULL);
                if (tu->ggml_type == 8) pack_batch_add(&pbatch, tu->ggml_type, tu->ptr, (int)tu->dims[1], (int)tu->dims[0], 1, 0, &L->wup_pf_exps,   &L->tup_pf,   NULL);
                if (td->ggml_type == 8) pack_batch_add(&pbatch, td->ggml_type, td->ptr, (int)td->dims[1], (int)td->dims[0], 1, 0, &L->wdown_pf_exps, &L->tdown_pf, NULL);
            }
            L->ff_exp = dense_ff;
        } else {
            L->is_dense_ffn = 0;
            L->router_w    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.weight", l);
            L->router_bias = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.exp_probs_b.bias", l);
            if (is_zaya1) {
                L->router_inp_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.bias", l);
                L->router_eda   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_eda.weight", l);
                L->router_norm  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_norm.weight", l);
                L->router_fc1_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc1.weight", l);
                L->router_fc1_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc1.bias", l);
                L->router_fc2_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc2.weight", l);
                L->router_fc2_b = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_fc2.bias", l);
                L->router_out_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_router_out.weight", l);
                if (!L->router_w || !L->router_norm || !L->router_fc1_w || !L->router_fc2_w || !L->router_out_w) {
                    goto fail_pbatch;
                }
            }
            const TriPiGgufTensor *tg  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", l);
            const TriPiGgufTensor *tu  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.weight", l);
            const TriPiGgufTensor *tgu = (!tg || !tu) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_up_exps.weight", l) : NULL;
            const TriPiGgufTensor *td  = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.weight", l);
            if (((!tg || !tu) && !tgu) || !td) goto fail_pbatch;
            if (tgu) {
                if ((int)tgu->dims[0] != H || (int)tgu->dims[1] != 2 * FF || (int)tgu->dims[2] != NE ||
                    (int)td->dims[0] != FF || (int)td->dims[1] != H || (int)td->dims[2] != NE) {
                    fprintf(stderr, "tripi_engine: layer %d fused gate_up expert shape mismatch (expected H=%d 2*FF=%d NE=%d)\n",
                            l, H, 2 * FF, NE);
                    goto fail_pbatch;
                }
                L->tgate = tgu->ggml_type; L->tup = tgu->ggml_type; L->tdown = td->ggml_type;
                L->gate_stride = tgu->nbytes / (uint64_t)NE;
                L->up_stride   = tgu->nbytes / (uint64_t)NE;
                L->down_stride = td->nbytes  / (uint64_t)NE;
                if (do_stream) {
                    L->wgate_exps = L->wup_exps = L->wdown_exps = NULL;
                } else {
                    L->wgate_exps = tgu->ptr;
                    L->wup_exps   = tgu->ptr + (size_t)FF * (size_t)tgu->row_bytes;
                    L->wdown_exps = td->ptr;
                    if (do_pack_experts) {
                        if (tgu->ggml_type != 29) {
                            pack_batch_add(&pbatch, tgu->ggml_type, L->wgate_exps, FF, H, NE, (size_t)L->gate_stride, &L->wgate_pf_exps, &L->tgate_pf, &L->gate_pf_stride);
                            pack_batch_add(&pbatch, tgu->ggml_type, L->wup_exps,   FF, H, NE, (size_t)L->up_stride,   &L->wup_pf_exps,   &L->tup_pf,   &L->up_pf_stride);
                        }
                        if (td->ggml_type != 29) {
                            pack_batch_add(&pbatch, td->ggml_type, td->ptr, H, FF, NE, (size_t)L->down_stride, &L->wdown_pf_exps, &L->tdown_pf, &L->down_pf_stride);
                        }
                    }
                }
            } else {
                if ((int)tg->dims[0] != H || (int)tg->dims[1] != FF || (int)tg->dims[2] != NE ||
                    (int)tu->dims[0] != H || (int)tu->dims[1] != FF || (int)tu->dims[2] != NE ||
                    (int)td->dims[0] != FF || (int)td->dims[1] != H || (int)td->dims[2] != NE) {
                    fprintf(stderr, "tripi_engine: layer %d expert tensor shape mismatch (expected H=%d FF=%d NE=%d)\n",
                            l, H, FF, NE);
                    goto fail_pbatch;
                }
                L->tgate = tg->ggml_type; L->tup = tu->ggml_type; L->tdown = td->ggml_type;
                L->gate_stride = tg->nbytes / (uint64_t)NE;
                L->up_stride   = tu->nbytes / (uint64_t)NE;
                L->down_stride = td->nbytes / (uint64_t)NE;
                if (do_stream) {
                    L->wgate_exps = L->wup_exps = L->wdown_exps = NULL;
                } else if (pack_q3k && tg->ggml_type == 11 && tu->ggml_type == 11 && td->ggml_type == 11) {
                    L->wgate_exps = tg->ptr; L->wup_exps = tu->ptr; L->wdown_exps = td->ptr;
                    pack_batch_add(&pbatch, 11, tg->ptr, (int)tg->dims[1], (int)tg->dims[0], NE, (size_t)L->gate_stride, &L->wgate_exps, &L->tgate, &L->gate_stride);
                    pack_batch_add(&pbatch, 11, tu->ptr, (int)tu->dims[1], (int)tu->dims[0], NE, (size_t)L->up_stride,   &L->wup_exps,   &L->tup,   &L->up_stride);
                    pack_batch_add(&pbatch, 11, td->ptr, (int)td->dims[1], (int)td->dims[0], NE, (size_t)L->down_stride, &L->wdown_exps, &L->tdown, &L->down_stride);
                } else {
                    L->wgate_exps = tg->ptr; L->wup_exps = tu->ptr; L->wdown_exps = td->ptr;
                    if (do_pack_experts) {
                        if (tg->ggml_type != 29) pack_batch_add(&pbatch, tg->ggml_type, tg->ptr, (int)tg->dims[1], (int)tg->dims[0], NE, (size_t)L->gate_stride, &L->wgate_pf_exps, &L->tgate_pf, &L->gate_pf_stride);
                        if (tu->ggml_type != 29) pack_batch_add(&pbatch, tu->ggml_type, tu->ptr, (int)tu->dims[1], (int)tu->dims[0], NE, (size_t)L->up_stride,   &L->wup_pf_exps,   &L->tup_pf,   &L->up_pf_stride);
                        if (td->ggml_type != 29) pack_batch_add(&pbatch, td->ggml_type, td->ptr, (int)td->dims[1], (int)td->dims[0], NE, (size_t)L->down_stride, &L->wdown_pf_exps, &L->tdown_pf, &L->down_pf_stride);
                    }
                }
            }
            L->ff_exp = FF;
        }

        const TriPiGgufTensor *sg = (shexp_ff > 0) ? tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_shexp.weight", l) : NULL;
        if (sg) {
            const TriPiGgufTensor *su = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_shexp.weight", l);
            const TriPiGgufTensor *sd = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_shexp.weight", l);
            L->shexp_ff       = shexp_ff;
            L->shexp_gate_inp = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp_shexp.weight", l);
            L->wshexp_gate = sg->ptr; L->tshexp_gate = sg->ggml_type;
            L->wshexp_up   = su->ptr; L->tshexp_up   = su->ggml_type;
            L->wshexp_down = sd->ptr; L->tshexp_down = sd->ggml_type;
            if (do_pack_attn) {
                if (sg->ggml_type != 29) pack_batch_add(&pbatch, sg->ggml_type, sg->ptr, (int)sg->dims[1], (int)sg->dims[0], 1, 0, &L->wshexp_gate_pf, &L->tshexp_gate_pf, NULL);
                if (su->ggml_type != 29) pack_batch_add(&pbatch, su->ggml_type, su->ptr, (int)su->dims[1], (int)su->dims[0], 1, 0, &L->wshexp_up_pf,   &L->tshexp_up_pf,   NULL);
                if (sd->ggml_type != 29) pack_batch_add(&pbatch, sd->ggml_type, sd->ptr, (int)sd->dims[1], (int)sd->dims[0], 1, 0, &L->wshexp_down_pf, &L->tshexp_down_pf, NULL);
            }
        }

        if ((is_lfm3 || is_muse_glimmer) && swa_win > 0 && kv_swa_pat && kv_swa_pat->vtype == TRIPI_GGUF_TYPE_ARRAY && (uint64_t)l < kv_swa_pat->v.arr.count) {
            L->is_swa = (tripi_gguf_arr_i64(&kv_swa_pat->v.arr, (uint64_t)l) != 0) ? 1 : 0;
        } else {
            L->is_swa = ((strcmp(arch, "smallthinker") == 0 || is_muse_glimmer) && swa_win > 0 && (l % 4 != 3)) ? 1 : 0;
        }
        L->use_rope = is_muse_glimmer ? L->is_swa : 1;
    }
#undef MAYBE_ADD_TQ1
#undef MAYBE_ADD_TQ1_SLICE
#undef MAYBE_ADD_IQ1M_RAW
    if (pack_batch_run_and_free(&pbatch, &eng->keep, eng->cfg.n_threads, eng->model_fp,
                                &eng->cpu_pack_cache, &eng->info.load_timers) != 0) {
        goto fail_post;
    }
    for (int _pi = 0; _pi < n_post; _pi++) free(post_s[_pi]);
    if (n_tq1_jobs > 0 || n_iq1m_jobs > 0) {
        /* Release raw TQ1_0 / IQ1_M page cache pages now that lossless packed tensors are active */
        uint64_t nt_g = tripi_gguf_num_tensors(g);
        for (uint64_t ti = 0; ti < nt_g; ti++) {
            const TriPiGgufTensor *tt = tripi_gguf_tensor_at(g, ti);
            if (!tt) continue;
            if ((n_tq1_jobs > 0 && tt->ggml_type == 34) || (n_iq1m_jobs > 0 && tt->ggml_type == 29)) {
                tripi_gguf_fadvise_tensor(g, tt, 4);
            }
        }
    }
    free(nkv_per);

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    float *onorm = keep_f32_tensor(&eng->keep, g, "output_norm.weight");
    if (!onorm) onorm = keep_f32_tensor(&eng->keep, g, "token_embd_norm.weight");
    if (!emb || !out || !onorm) return -1;

    TriPiV4MoeSpec *sp = &eng->moe_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->H = H; sp->NH = NH; sp->NKV = NKV; sp->HD = HD;
    sp->NE = NE; sp->TOPK = TOPK; sp->FF = FF; sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->rope_type = rope_type; sp->pre_attn_router = pre_attn_router;
    sp->act_type = act_type; sp->norm_topk_prob = norm_topk; sp->router_func = router_func;
    sp->swa_window = swa_win; sp->rope_dim = rope_dim; sp->attn_q_gated = attn_q_gated;
    sp->gdn_nk = gdn_nk; sp->gdn_nv = gdn_nv; sp->gdn_dk = gdn_dk; sp->gdn_dv = gdn_dv; sp->gdn_dconv = gdn_dconv;
    sp->shortconv_l_cache = shortconv_l_cache;
    sp->num_loops = num_loops;
    sp->skip_loop_final_norm = skip_loop_final_norm;
    sp->relay_after_layer = relay_after_layer;
    if (relay_after_layer >= 0) {
        const TriPiGgufTensor *t_rw = tripi_gguf_find_tensor(g, "relay.weight");
        if (!t_rw || (int)t_rw->dims[0] != H || (int)t_rw->dims[1] != H) {
            fprintf(stderr, "tripi_engine: error: missing or invalid relay.weight for arch=%s\n", arch);
            return -1;
        }
        sp->relay_w    = t_rw->ptr;
        sp->relay_type = t_rw->ggml_type;
        sp->relay_b    = keep_f32_tensor(&eng->keep, g, "relay.bias");
    }
    sp->router_type   = router_type;
    sp->router_hidden = router_hidden;
    if (is_lfm3) {
        sp->rope_freq_factors = keep_f32_tensor(&eng->keep, g, "rope_freqs.weight");
    }
    if (is_muse_glimmer) {
        sp->embd_rms_norm           = 1;
        sp->post_norm_eps           = 1e-8f;
        sp->logit_scale             = (float)tripi_gguf_arch_f64(g, "logit_scale", 1.0);
        sp->final_logit_softcapping = (float)tripi_gguf_arch_f64(g, "final_logit_softcapping", 0.0);
    }
    if (is_zaya1) {
        sp->res_scale_in_w = keep_f32_tensor(&eng->keep, g, "res_scale_in.weight");
        sp->res_scale_in_b = keep_f32_tensor(&eng->keep, g, "res_scale_in.bias");
    }
    sp->eps = eps; sp->rope_theta = theta; sp->rope_theta_swa = theta_swa;
    sp->expert_weights_scale = exp_scale;
    sp->tok_embd = emb->ptr; sp->tok_embd_type = emb->ggml_type;
    sp->out_norm = onorm;
    sp->output_w = out->ptr; sp->output_type = out->ggml_type;
    if ((pack_q3k || out->ggml_type == 11) && out->ggml_type == 11 && (out->dims[1] % 4 == 0) && (out->dims[0] % 256 == 0)) {
        size_t osz = (size_t)(out->dims[1] / 4) * (size_t)(out->dims[0] / 256) * 464u;
        uint8_t *ob = (uint8_t *)tripi_eng_aligned64_alloc(osz);
        if (ob) {
            tripi_v4_pack_q3k_to_q3kfast(out->ptr, (int)out->dims[1], (int)out->dims[0], ob);
            tripi_eng_keep_add(&eng->keep, ob);
            sp->output_w = ob;
            sp->output_type = TRIPI_V4_FMT_Q3K_FAST;
        }
    }
    sp->layers = layers;

    int kv_type = (eng->cfg.kv_type == 1) ? 1 : 0;
    if (tripi_v4_moe_create_kv(eng->v4_rt, sp, kv_type, eng->cfg.kv_window, eng->cfg.kv_sinks, &eng->v4_moe) != 0) {
        return -1;
    }
    if (tripi_v4_moe_set_default_mrope_sec) {
        const TriPiGgufKv *ks = tripi_gguf_arch_kv(g, "rope.dimension_sections");
        if (ks && ks->vtype == TRIPI_GGUF_TYPE_ARRAY && ks->v.arr.count >= 3u) {
            int64_t s0 = tripi_gguf_arr_i64(&ks->v.arr, 0);
            int64_t s1 = tripi_gguf_arr_i64(&ks->v.arr, 1);
            int64_t s2 = tripi_gguf_arr_i64(&ks->v.arr, 2);
            if (s0 > 0 && s1 > 0 && s2 > 0 && s0 <= 256 && s1 <= 256 && s2 <= 256) {
                const int32_t m_sec[3] = { (int32_t)s0, (int32_t)s1, (int32_t)s2 };
                (void)tripi_v4_moe_set_default_mrope_sec(eng->v4_moe, m_sec);
            }
        }
    }
    eng->info.family = TRIPI_FAMILY_MOE;

    init_moe_hadamard(eng, nl);
    if (init_moe_loopres(eng, nl, H) != 0) {
        return -1;
    }
    if (eng->cfg.load_mtp && (has_builtin_mtp || (eng->cfg.mtp_gguf_path && eng->cfg.mtp_gguf_path[0]))) {
        init_moe_mtp(eng, nl);
    }

    if (do_stream) {
        if (init_stream_store(eng, nl, NE, false) != 0) {
            return -1;
        }
        tripi_v4_moe_set_stream_store(eng->v4_moe, eng->stream_store, eng->cfg.prefetch_mode, 1);
        tripi_gguf_fadvise_dontneed_all(g);
    }

    eng->out_norm_ref = onorm;
    eng->eps = eps;
    eng->HC = 1;
    eng->info.family = TRIPI_FAMILY_MOE;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.NE = NE; eng->info.TOPK = TOPK; eng->info.FF = FF;
    eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    eng->info.num_loops = num_loops;
    eng->info.kv_type  = tripi_v4_moe_get_kv_type(eng->v4_moe);
    eng->info.kv_bytes = tripi_v4_moe_get_kv_bytes(eng->v4_moe);
    for (int l = 0; l < nl; l++) {
        if (layers[l].is_conv != 0) { eng->info.has_recurrent = true; break; }
    }

    eng->model_nl = nl;
    eng->layer_to_wbuf = (int32_t *)tripi_eng_aligned64_alloc((size_t)nl * sizeof(int32_t));
    eng->wbuf_to_layer = (int32_t *)tripi_eng_aligned64_alloc((size_t)(nl > 0 ? nl : 1) * sizeof(int32_t));
    if (eng->layer_to_wbuf && eng->wbuf_to_layer) {
        tripi_eng_keep_add(&eng->keep, eng->layer_to_wbuf);
        tripi_eng_keep_add(&eng->keep, eng->wbuf_to_layer);
        int nw = 0;
        for (int l = 0; l < nl; l++) {
            if (layers[l].is_dense_ffn || NE <= 0) {
                eng->layer_to_wbuf[l] = -1;
            } else {
                eng->layer_to_wbuf[l] = nw;
                eng->wbuf_to_layer[nw] = l;
                nw++;
            }
        }
        eng->n_expert_layers = nw;
    }

    if (!eng->unreserved_cpu_only &&
        eng->cfg.gpu_head_policy != TRIPI_POLICY_OFF &&
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
        eng->cfg.gpu_head_frac > 0.0f) {
        tripi_eng_init_gpu_head(eng, out, eng->cfg.gpu_head_frac);
    }
    return 0;

fail_pbatch:
    pack_batch_abort(&pbatch);
fail_post:
    for (int _pi = 0; _pi < n_post; _pi++) free(post_s[_pi]);
    free(nkv_per);
    return -1;
}

int tripi_eng_load_qwen4(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    int n_mtp = 0;
    int nl = tripi_gguf_base_block_count(g, &n_mtp);
    if (nl <= 0) nl = 40;
    int has_mtp = (eng->cfg.load_mtp && n_mtp >= 1 &&
                   tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", nl) != NULL) ? 1 : 0;

    int H = (int)tripi_gguf_arch_i64(g, "embedding_length", 2048);
    int HC = (int)tripi_gguf_arch_i64(g, "hyper_connection.count", 4);
    int HC_LR = (int)tripi_gguf_arch_i64(g, "hyper_connection.low_rank", 256);
    int NH = (int)tripi_gguf_arch_i64(g, "attention.head_count", 16);
    int NKV = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", 2);
    int HD = (int)tripi_gguf_arch_i64(g, "attention.key_length", 256);
    int rope_dim = (int)tripi_gguf_arch_i64(g, "rope.dimension_count", 64);
    int NE = (int)tripi_gguf_arch_i64(g, "expert_count", 256);
    int TOPK = (int)tripi_gguf_arch_i64(g, "expert_used_count", 8);
    int FF = (int)tripi_gguf_arch_i64(g, "expert_feed_forward_length", 512);
    int shexp_ff = (int)tripi_gguf_arch_i64(g, "expert_shared_feed_forward_length", 512);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-6);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 10000000.0);

    int gdn_nk = (int)tripi_gguf_arch_i64(g, "ssm.group_count", 16);
    int gdn_nv = (int)tripi_gguf_arch_i64(g, "ssm.time_step_rank", 32);
    int gdn_dk = (int)tripi_gguf_arch_i64(g, "ssm.state_size", 128);
    int gdn_dconv = (int)tripi_gguf_arch_i64(g, "ssm.conv_kernel", 4);

    int idx_nh = (int)tripi_gguf_arch_i64(g, "attention.indexer.head_count", 4);
    int idx_hd = (int)tripi_gguf_arch_i64(g, "attention.indexer.key_length", 128);
    int idx_topk = (int)tripi_gguf_arch_i64(g, "attention.indexer.top_k", 2048);

    const TriPiGgufKv *kv_cr = tripi_gguf_arch_kv(g, "attention.compress_ratios");
    int idx_kpool = 4;
    if (kv_cr && kv_cr->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        idx_kpool = 0;
        for (uint64_t i = 0; i < kv_cr->v.arr.count; i++) {
            int v = (int)tripi_gguf_arr_i64(&kv_cr->v.arr, i);
            if (v > idx_kpool) idx_kpool = v;
        }
        if (idx_kpool <= 0) idx_kpool = 4;
    }

    int rec_list[128] = {0};
    const TriPiGgufKv *kv_rec = tripi_gguf_arch_kv(g, "attention.recurrent_layers");
    if (kv_rec && kv_rec->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < kv_rec->v.arr.count && i < 128; i++) {
            rec_list[i] = tripi_gguf_arr_i64(&kv_rec->v.arr, i) ? 1 : 0;
        }
    } else {
        int fai = (int)tripi_gguf_arch_i64(g, "full_attention_interval", 4);
        for (int l = 0; l < nl && l < 128; l++) rec_list[l] = ((l + 1) % fai != 0) ? 1 : 0;
    }

    int ple_mask[128] = {0};
    const TriPiGgufKv *kv_ple = tripi_gguf_arch_kv(g, "ple.layers");
    if (kv_ple && kv_ple->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < kv_ple->v.arr.count; i++) {
            int pl = (int)tripi_gguf_arr_i64(&kv_ple->v.arr, i);
            if (pl >= 0 && pl < 128) ple_mask[pl] = 1;
        }
    }

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    const TriPiGgufTensor *ple_t = tripi_gguf_find_tensor(g, "per_layer_token_embd.weight");
    if (!emb || !out || !ple_t) return -1;
    tripi_gguf_fadvise_tensor(g, ple_t, POSIX_FADV_RANDOM);
    int V = (int)emb->dims[1];

    float ple_scale = 1.0f;
    if (tripi_gguf_find_tensor(g, "per_layer_token_embd.scale")) {
        float *ps = tripi_gguf_alloc_f32(g, "per_layer_token_embd.scale", NULL);
        if (ps) { ple_scale = ps[0]; free(ps); }
    }

    bool do_pack = (eng->cfg.pack_attn > 0);
    bool do_stream = (eng->cfg.stream_experts != 0);
    int n_all = nl + has_mtp;
    TriPiV4Q4Layer *layers = (TriPiV4Q4Layer *)calloc((size_t)n_all, sizeof(TriPiV4Q4Layer));
    if (!layers) return -1;
    tripi_eng_keep_add(&eng->keep, layers);

    for (int l = 0; l < n_all; l++) {
        TriPiV4Q4Layer *L = &layers[l];
        /* HC Attn */
        L->hc_attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.hc_attn_norm.weight", l);
        const TriPiGgufTensor *adi = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_down_inject.weight", l);
        if (adi) {
            L->hc_attn_di = adi->ptr; L->t_hc_attn_di = adi->ggml_type;
            if (do_pack && adi->ggml_type != 8)
                L->hc_attn_di_pf = pack_mat_v4(&eng->keep, adi->ggml_type, adi->ptr, (int)adi->dims[1], (int)adi->dims[0], &L->t_hc_attn_di_pf);
        } else {
            const TriPiGgufTensor *ad = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_down.weight", l);
            const TriPiGgufTensor *ai = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_inject.weight", l);
            if (!ad || !ai) return -1;
            L->hc_attn_down = ad->ptr; L->t_hc_attn_down = ad->ggml_type;
            L->hc_attn_inject = ai->ptr; L->t_hc_attn_inject = ai->ggml_type;
        }
        const TriPiGgufTensor *au = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_attn_up.weight", l);
        if (!au) return -1;
        L->hc_attn_up = au->ptr; L->t_hc_attn_up = au->ggml_type;
        if (do_pack && au->ggml_type != 8)
            L->hc_attn_up_pf = pack_mat_v4(&eng->keep, au->ggml_type, au->ptr, (int)au->dims[1], (int)au->dims[0], &L->t_hc_attn_up_pf);

        /* HC FFN */
        L->hc_ffn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.hc_ffn_norm.weight", l);
        const TriPiGgufTensor *fdi = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_down_inject.weight", l);
        if (fdi) {
            L->hc_ffn_di = fdi->ptr; L->t_hc_ffn_di = fdi->ggml_type;
            if (do_pack && fdi->ggml_type != 8)
                L->hc_ffn_di_pf = pack_mat_v4(&eng->keep, fdi->ggml_type, fdi->ptr, (int)fdi->dims[1], (int)fdi->dims[0], &L->t_hc_ffn_di_pf);
        } else {
            const TriPiGgufTensor *fd = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_down.weight", l);
            const TriPiGgufTensor *fi = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_inject.weight", l);
            if (!fd || !fi) return -1;
            L->hc_ffn_down = fd->ptr; L->t_hc_ffn_down = fd->ggml_type;
            L->hc_ffn_inject = fi->ptr; L->t_hc_ffn_inject = fi->ggml_type;
        }
        const TriPiGgufTensor *fu = tripi_gguf_find_tensor_fmt(g, "blk.%d.hc_ffn_up.weight", l);
        if (!fu) return -1;
        L->hc_ffn_up = fu->ptr; L->t_hc_ffn_up = fu->ggml_type;
        if (do_pack && fu->ggml_type != 8)
            L->hc_ffn_up_pf = pack_mat_v4(&eng->keep, fu->ggml_type, fu->ptr, (int)fu->dims[1], (int)fu->dims[0], &L->t_hc_ffn_up_pf);

        L->is_recr = (l < 128) ? rec_list[l] : 0;
        L->is_ple  = (l < 128) ? ple_mask[l] : 0;

        if (L->is_recr) {
            const TriPiGgufTensor *qz = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv_gate.weight", l);
            if (qz) {
                L->wqkv_z = qz->ptr; L->t_qkv_z = qz->ggml_type;
            } else {
                const TriPiGgufTensor *qkv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_qkv.weight", l);
                const TriPiGgufTensor *zz  = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_gate.weight", l);
                if (!qkv || !zz) return -1;
                L->wqkv = qkv->ptr; L->t_qkv = qkv->ggml_type;
                L->wz   = zz->ptr;  L->t_z   = zz->ggml_type;
            }
            const TriPiGgufTensor *ba = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta_alpha.weight", l);
            if (ba) {
                L->wba = ba->ptr; L->t_ba = ba->ggml_type;
            } else {
                const TriPiGgufTensor *bt = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_beta.weight", l);
                const TriPiGgufTensor *al = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_alpha.weight", l);
                if (!bt || !al) return -1;
                L->wbeta  = bt->ptr; L->t_beta  = bt->ggml_type;
                L->walpha = al->ptr; L->t_alpha = al->ggml_type;
            }
            const TriPiGgufTensor *so = tripi_gguf_find_tensor_fmt(g, "blk.%d.ssm_out.weight", l);
            if (!so) return -1;
            L->ssm_out = so->ptr; L->t_ssm_out = so->ggml_type;
            L->conv_w      = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ssm_conv1d.weight", l);
            L->ssm_a       = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_a", l);
            L->ssm_dt_bias = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_dt.bias", l);
            L->ssm_norm    = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ssm_norm.weight", l);
        } else {
            const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
            const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
            const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
            const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
            if (!tq || !tk || !tv || !to) return -1;
            L->wq = tq->ptr; L->tq = tq->ggml_type;
            L->wk = tk->ptr; L->tk = tk->ggml_type;
            L->wv = tv->ptr; L->tv = tv->ggml_type;
            L->wo = to->ptr; L->to = to->ggml_type;
            L->q_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q_norm.weight", l);
            L->k_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k_norm.weight", l);

            const TriPiGgufTensor *iq = tripi_gguf_find_tensor_fmt(g, "blk.%d.indexer.q_proj.weight", l);
            if (iq) {
                const TriPiGgufTensor *ik = tripi_gguf_find_tensor_fmt(g, "blk.%d.indexer.k_proj.weight", l);
                L->idx_q_w = iq->ptr; L->t_idx_q = iq->ggml_type;
                L->idx_k_w = ik->ptr; L->t_idx_k = ik->ggml_type;
                L->idx_q_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.indexer.q_norm.weight", l);
                L->idx_k_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.indexer.k_norm.weight", l);
                L->qsa_kpool  = (kv_cr && kv_cr->vtype == TRIPI_GGUF_TYPE_ARRAY && (uint64_t)l < kv_cr->v.arr.count)
                                ? (int)tripi_gguf_arr_i64(&kv_cr->v.arr, (uint64_t)l) : idx_kpool;
            }
        }

        if (L->is_ple) {
            const TriPiGgufTensor *pk = tripi_gguf_find_tensor_fmt(g, "blk.%d.ple_key.weight", l);
            const TriPiGgufTensor *pv = tripi_gguf_find_tensor_fmt(g, "blk.%d.ple_value.weight", l);
            if (!pk || !pv) return -1;
            L->ple_key_w = pk->ptr; L->t_ple_key = pk->ggml_type;
            L->ple_val_w = pv->ptr; L->t_ple_val = pv->ggml_type;
            L->ple_norm_key   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ple_norm_key.weight", l);
            L->ple_norm_query = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ple_norm_query.weight", l);
            L->ple_norm_conv  = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ple_norm_conv.weight", l);
            L->ple_conv_w     = keep_f32_t_fmt(&eng->keep, g, "blk.%d.ple_conv1d.weight", l);
        }

        L->router_w = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.weight", l);
        const TriPiGgufTensor *eg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", l);
        const TriPiGgufTensor *eu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.weight", l);
        const TriPiGgufTensor *ed = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.weight", l);
        if (!eg || !eu || !ed) return -1;
        L->tgate = eg->ggml_type; L->tup = eu->ggml_type; L->tdown = ed->ggml_type;
        L->gate_stride = eg->nbytes / (uint64_t)NE;
        L->up_stride   = eu->nbytes / (uint64_t)NE;
        L->down_stride = ed->nbytes / (uint64_t)NE;
        if (do_stream && l < nl) {
            L->wgate_exps = L->wup_exps = L->wdown_exps = NULL;
        } else {
            L->wgate_exps = eg->ptr; L->wup_exps = eu->ptr; L->wdown_exps = ed->ptr;
        }

        const TriPiGgufTensor *sg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_shexp.weight", l);
        const TriPiGgufTensor *su = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_shexp.weight", l);
        const TriPiGgufTensor *sd = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_shexp.weight", l);
        L->shexp_ff = shexp_ff;
        L->shexp_gate_inp = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp_shexp.weight", l);
        L->wshexp_gate = sg->ptr; L->tshexp_gate = sg->ggml_type;
        L->wshexp_up   = su->ptr; L->tshexp_up   = su->ggml_type;
        L->wshexp_down = sd->ptr; L->tshexp_down = sd->ggml_type;
    }

    TriPiV4Q4Spec *sp = &eng->q4_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->has_mtp = has_mtp;
    sp->H = H; sp->HC = HC; sp->HC_LR = HC_LR;
    sp->NH = NH; sp->NKV = NKV; sp->HD = HD; sp->rope_dim = rope_dim;
    sp->NE = NE; sp->TOPK = TOPK; sp->FF = FF; sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->gdn_nk = gdn_nk; sp->gdn_nv = gdn_nv; sp->gdn_dk = gdn_dk; sp->gdn_dv = gdn_dk; sp->gdn_dconv = gdn_dconv;
    sp->idx_nh = idx_nh; sp->idx_hd = idx_hd; sp->idx_top_k = idx_topk; sp->idx_kpool = idx_kpool;
    sp->eps = eps; sp->rope_theta = theta;

    sp->ple_fd        = ple_t->fd;
    sp->ple_file_off  = ple_t->file_off;
    sp->ple_type      = ple_t->ggml_type;
    sp->ple_row_bytes = (uint32_t)ple_t->row_bytes;
    sp->ple_n_rows    = ple_t->dims[1];
    sp->ple_head_dim  = (int)tripi_gguf_arch_i64(g, "embedding_length_per_layer_input", 256);
    sp->ple_ngram     = (int)tripi_gguf_arch_i64(g, "ple.ngram_size", 3);
    sp->ple_hpn       = (int)tripi_gguf_arch_i64(g, "ple.heads_per_ngram", 4);
    sp->ple_conv_k    = (int)tripi_gguf_arch_i64(g, "ple.conv_kernel", 4);
    sp->ple_eos_id    = (int)tripi_gguf_arch_i64(g, "ple.eos_token_id", 248044);
    sp->ple_scale     = ple_scale;

    const TriPiGgufKv *km = tripi_gguf_arch_kv(g, "ple.layer_multipliers");
    const TriPiGgufKv *ko = tripi_gguf_arch_kv(g, "ple.head_offsets");
    const TriPiGgufKv *kv = tripi_gguf_arch_kv(g, "ple.head_vocab_sizes");
    if (km && km->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < km->v.arr.count && i < 4; i++) sp->ple_mult[i] = (uint64_t)tripi_gguf_arr_i64(&km->v.arr, i);
    }
    if (ko && ko->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < ko->v.arr.count && i < 32; i++) sp->ple_offsets[i] = (uint32_t)tripi_gguf_arr_i64(&ko->v.arr, i);
    }
    if (kv && kv->vtype == TRIPI_GGUF_TYPE_ARRAY) {
        for (uint64_t i = 0; i < kv->v.arr.count && i < 32; i++) sp->ple_vocabs[i] = (uint32_t)tripi_gguf_arr_i64(&kv->v.arr, i);
    }

    sp->tok_embd = emb->ptr; sp->tok_embd_type = emb->ggml_type;
    sp->hc_head_norm = keep_f32_tensor(&eng->keep, g, "output_hc_norm.weight");
    const TriPiGgufTensor *hdn = tripi_gguf_find_tensor(g, "output_hc_down.weight");
    const TriPiGgufTensor *hup = tripi_gguf_find_tensor(g, "output_hc_up.weight");
    if (!sp->hc_head_norm || !hdn || !hup) return -1;
    sp->hc_head_down = hdn->ptr; sp->t_hc_head_down = hdn->ggml_type;
    sp->hc_head_up   = hup->ptr; sp->t_hc_head_up   = hup->ggml_type;
    sp->output_w = out->ptr; sp->output_type = out->ggml_type;

    if (has_mtp) {
        const TriPiGgufTensor *eh = tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.eh_proj.weight", nl);
        const TriPiGgufTensor *md = tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.hc_head_down.weight", nl);
        const TriPiGgufTensor *mu = tripi_gguf_find_tensor_fmt(g, "blk.%d.nextn.hc_head_up.weight", nl);
        if (!eh || !md || !mu) return -1;
        sp->mtp_eh_proj = eh->ptr; sp->t_mtp_eh_proj = eh->ggml_type;
        sp->mtp_enorm        = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.nextn.enorm.weight", nl);
        sp->mtp_hnorm        = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.nextn.hnorm.weight", nl);
        sp->mtp_hc_head_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.nextn.hc_head_norm.weight", nl);
        sp->mtp_hc_head_down = md->ptr; sp->t_mtp_hc_head_down = md->ggml_type;
        sp->mtp_hc_head_up   = mu->ptr; sp->t_mtp_hc_head_up   = mu->ggml_type;
    }
    sp->layers = layers;

    int kv_type = (eng->cfg.kv_type == 1) ? 1 : 0;
    if (tripi_v4_q4_create_kv(eng->v4_rt, sp, kv_type, &eng->v4_q4) != 0) {
        return -1;
    }

    if (do_stream) {
        if (init_stream_store(eng, nl, NE, false) != 0) {
            return -1;
        }
        int ple_rc = tripi_stream_ple_init(eng->stream_store, ple_t->fd, ple_t->file_off,
                                           (uint32_t)ple_t->row_bytes, ple_t->dims[1], 0);
        if (ple_rc != 0) {
            fprintf(stderr,
                    "[tripi] warning: streaming PLE cache init failed (rc=%d); falling back to direct PLE reads\n",
                    ple_rc);
        } else {
            TriPiStreamStats st_cur;
            tripi_stream_get_stats(eng->stream_store, &st_cur);
            TriPiPlePolicyInput pin;
            TriPiPlePolicyDecision pdec;
            memset(&pin, 0, sizeof(pin));
            pin.model_kind = TRIPI_STREAM_MODEL_QWEN4;
            pin.is_resident_mode = 0;
            pin.ple_table_bytes = ple_t->nbytes;
            pin.ple_row_bytes = (uint32_t)ple_t->row_bytes;
            pin.available_ram_bytes = read_mem_available_bytes();
            pin.expected_ple_io_stall_frac = 0.08;
            pin.rss_overhead_factor = 2.0;
            pin.min_speedup_per_gib = 0.02;
            pin.force_enable = 0; /* let prewarm admission be evaluated on actual cache budget */
            if (st_cur.ple_cache_bytes > 0) {
                pin.requested_cache_bytes = st_cur.ple_cache_bytes;
            } else if (eng->cfg.ple_cache_mib > 0) {
                pin.requested_cache_bytes = (uint64_t)eng->cfg.ple_cache_mib * 1024ULL * 1024ULL;
            } else {
                pin.requested_cache_bytes = 64ULL * 1024ULL * 1024ULL;
            }
            tripi_stream_policy_recommend_ple(&pin, &pdec);
            int bind_rc = tripi_stream_ple_bind_mmap(eng->stream_store, ple_t->ptr, ple_t->nbytes);
            if (pdec.admit_prewarm && pdec.prewarm_rows > 0) {
                int pw_rc = tripi_stream_ple_apply_prewarm(eng->stream_store, 1, pdec.prewarm_rows);
                fprintf(stderr, "[tripi] PLE prewarm %s: rows=%u bind_rc=%d reason=%s\n",
                        (pw_rc == 0) ? "started" : "failed",
                        pdec.prewarm_rows, bind_rc, pdec.reason[0] ? pdec.reason : "admitted");
            }
        }
        tripi_v4_q4_set_stream_store(eng->v4_q4, eng->stream_store, eng->cfg.prefetch_mode, 1);
    } else if (eng->cfg.ple_cache_mib > 0) {
        TriPiPlePolicyInput pin;
        TriPiPlePolicyDecision pdec;
        memset(&pin, 0, sizeof(pin));
        pin.model_kind = TRIPI_STREAM_MODEL_QWEN4;
        pin.is_resident_mode = 1;
        pin.ple_table_bytes = ple_t->nbytes;
        pin.ple_row_bytes = (uint32_t)ple_t->row_bytes;
        pin.requested_cache_bytes = (uint64_t)eng->cfg.ple_cache_mib * 1024ULL * 1024ULL;
        pin.available_ram_bytes = read_mem_available_bytes();
        // Resident Qwen4 PLE decode I/O is ~0.09 ms (~0.3% warm prefill, -0.02% decode)
        pin.expected_ple_io_stall_frac = 0.003;
        pin.rss_overhead_factor = 2.0;
        pin.min_speedup_per_gib = 0.02;
        /* Explicit user/bench --ple-cache-mb > 0 takes precedence over auto cost-gate rejection,
         * while retaining RAM, table-size, and minimum-row safety ceilings inside recommend_ple. */
        const char *env_force = getenv("TRIPI_PLE_CACHE_FORCE");
        pin.force_enable = (env_force && atoi(env_force) == 0) ? 0 : 1;
        tripi_stream_policy_recommend_ple(&pin, &pdec);
        if (pdec.admit_cache && pdec.recommended_cache_bytes > 0) {
            TriPiStreamConfig pcfg;
            memset(&pcfg, 0, sizeof(pcfg));
            pcfg.ple_cache_bytes = pdec.recommended_cache_bytes;
            pcfg.io_backend = TRIPI_STREAM_IO_PREAD_BUFFERED;
            pcfg.io_queue_depth = 32;
            pcfg.io_cpu_mask = 0x1C;
            eng->ple_store = tripi_stream_create(&pcfg);
            if (eng->ple_store) {
                int ple_rc = tripi_stream_ple_init(eng->ple_store, ple_t->fd, ple_t->file_off,
                                                   (uint32_t)ple_t->row_bytes, ple_t->dims[1], 0);
                if (ple_rc == 0) {
                    tripi_v4_q4_set_ple_store(eng->v4_q4, eng->ple_store);
                    int bind_rc = tripi_stream_ple_bind_mmap(eng->ple_store, ple_t->ptr, ple_t->nbytes);
                    int pw_started = 0;
                    if (pdec.admit_prewarm && pdec.prewarm_rows > 0) {
                        pw_started = (tripi_stream_ple_apply_prewarm(eng->ple_store, 1, pdec.prewarm_rows) == 0);
                    }
                    TriPiStreamStats pst;
                    tripi_stream_get_stats(eng->ple_store, &pst);
                    fprintf(stderr, "[tripi] PLE cache allocated: %.1f MiB (requested %d MiB, reason=%s, bind_rc=%d, prewarm_started=%d/%u)\n",
                            (double)pst.ple_cache_bytes / (1024.0 * 1024.0),
                            eng->cfg.ple_cache_mib,
                            pdec.reason[0] ? pdec.reason : "admitted",
                            bind_rc, pw_started, pdec.prewarm_rows);
                } else {
                    fprintf(stderr, "[tripi] PLE cache init failed (rc=%d, requested %d MiB)\n",
                            ple_rc, eng->cfg.ple_cache_mib);
                    tripi_stream_destroy(eng->ple_store);
                    eng->ple_store = NULL;
                }
            } else {
                fprintf(stderr, "[tripi] PLE cache allocation failed for %.1f MiB (requested %d MiB)\n",
                        (double)pdec.recommended_cache_bytes / (1024.0 * 1024.0),
                        eng->cfg.ple_cache_mib);
            }
        } else {
            fprintf(stderr, "[tripi] PLE cache skipped (requested %d MiB, reason=%s)\n",
                    eng->cfg.ple_cache_mib,
                    pdec.reason[0] ? pdec.reason : "rejected");
        }
    }

    eng->HC = HC;
    eng->eps = eps;
    eng->info.family = TRIPI_FAMILY_QWEN4;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.NE = NE; eng->info.TOPK = TOPK; eng->info.FF = FF;
    eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    eng->info.has_mtp  = (has_mtp != 0);
    eng->info.kv_type  = tripi_v4_q4_get_kv_type(eng->v4_q4);
    eng->info.kv_bytes = tripi_v4_q4_get_kv_bytes(eng->v4_q4);
    eng->info.has_recurrent = true;

    eng->model_nl = nl;
    eng->n_expert_layers = nl;
    eng->layer_to_wbuf = (int32_t *)tripi_eng_aligned64_alloc((size_t)nl * sizeof(int32_t));
    eng->wbuf_to_layer = (int32_t *)tripi_eng_aligned64_alloc((size_t)nl * sizeof(int32_t));
    if (eng->layer_to_wbuf && eng->wbuf_to_layer) {
        tripi_eng_keep_add(&eng->keep, eng->layer_to_wbuf);
        tripi_eng_keep_add(&eng->keep, eng->wbuf_to_layer);
        for (int l = 0; l < nl; l++) {
            eng->layer_to_wbuf[l] = l;
            eng->wbuf_to_layer[l] = l;
        }
    }

    if (!eng->unreserved_cpu_only &&
        eng->cfg.gpu_head_policy != TRIPI_POLICY_OFF &&
        (eng->reserved_dev_mask & TRIPI_LEASE_DEV_GPU_HEAD) != 0u &&
        eng->cfg.gpu_head_frac > 0.0f) {
        tripi_eng_init_gpu_head(eng, out, eng->cfg.gpu_head_frac);
    }
    return 0;
}

int tripi_eng_load_gptoss(TriPiEngine *eng) {
    const TriPiGguf *g = eng->gguf;
    int nl   = (int)tripi_gguf_arch_i64(g, "block_count", 36);
    int H    = (int)tripi_gguf_arch_i64(g, "embedding_length", 2880);
    int NH   = (int)tripi_gguf_arch_i64(g, "attention.head_count", 64);
    int NKV  = (int)tripi_gguf_arch_i64(g, "attention.head_count_kv", 8);
    int HD   = (int)tripi_gguf_arch_i64(g, "attention.key_length", 64);
    int NE   = (int)tripi_gguf_arch_i64(g, "expert_count", 128);
    int TOPK = (int)tripi_gguf_arch_i64(g, "expert_used_count", 4);
    int FF   = (int)tripi_gguf_arch_i64(g, "expert_feed_forward_length",
                tripi_gguf_arch_i64(g, "feed_forward_length", H));
    int swa  = (int)tripi_gguf_arch_i64(g, "attention.sliding_window", 128);
    float eps = (float)tripi_gguf_arch_f64(g, "attention.layer_norm_rms_epsilon", 1e-5);
    float theta = (float)tripi_gguf_arch_f64(g, "rope.freq_base", 150000.0);
    bool do_stream = (eng->cfg.stream_experts != 0);

    const TriPiGgufTensor *emb = tripi_gguf_find_tensor(g, "token_embd.weight");
    const TriPiGgufTensor *out = tripi_gguf_find_tensor(g, "output.weight");
    if (!out) out = emb;
    if (!emb || !out) return -1;
    int V = (int)emb->dims[1];

    const uint8_t *tok_p = do_stream ? pin_raw_copy(&eng->keep, emb) : emb->ptr;
    const uint8_t *out_p = (out == emb) ? tok_p : (do_stream ? pin_raw_copy(&eng->keep, out) : out->ptr);

    TriPiV4GptOssLayer *layers = (TriPiV4GptOssLayer *)calloc((size_t)nl, sizeof(TriPiV4GptOssLayer));
    if (!layers) return -1;
    tripi_eng_keep_add(&eng->keep, layers);

    for (int l = 0; l < nl; l++) {
        TriPiV4GptOssLayer *L = &layers[l];
        L->attn_norm      = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_norm.weight", l);
        L->post_attn_norm = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.post_attention_norm.weight", l);
        const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_q.weight", l);
        const TriPiGgufTensor *tk = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_k.weight", l);
        const TriPiGgufTensor *tv = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_v.weight", l);
        const TriPiGgufTensor *to = tripi_gguf_find_tensor_fmt(g, "blk.%d.attn_output.weight", l);
        if (!tq || !tk || !tv || !to) return -1;
        L->wq = do_stream ? pin_raw_copy(&eng->keep, tq) : tq->ptr; L->tq = tq->ggml_type;
        L->wk = do_stream ? pin_raw_copy(&eng->keep, tk) : tk->ptr; L->tk = tk->ggml_type;
        L->wv = do_stream ? pin_raw_copy(&eng->keep, tv) : tv->ptr; L->tv = tv->ggml_type;
        L->wo = do_stream ? pin_raw_copy(&eng->keep, to) : to->ptr; L->to = to->ggml_type;
        L->bq = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_q.bias", l);
        L->bk = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_k.bias", l);
        L->bv = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_v.bias", l);
        L->bo = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_output.bias", l);
        L->attn_sinks = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.attn_sinks.weight", l);
        L->router_w   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.weight", l);
        L->router_b   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_inp.bias", l);
        L->is_swa     = (l % 2 == 0) ? 1 : 0;

        const TriPiGgufTensor *eg = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_gate_exps.weight", l);
        const TriPiGgufTensor *eu = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_up_exps.weight", l);
        const TriPiGgufTensor *ed = tripi_gguf_find_tensor_fmt(g, "blk.%d.ffn_down_exps.weight", l);
        if (!eg || !eu || !ed) return -1;
        L->tgate = eg->ggml_type; L->tup = eu->ggml_type; L->tdown = ed->ggml_type;
        L->gate_stride = (size_t)(eg->nbytes / (uint64_t)NE);
        L->up_stride   = (size_t)(eu->nbytes / (uint64_t)NE);
        L->down_stride = (size_t)(ed->nbytes / (uint64_t)NE);
        if (!do_stream) {
            L->wgate_exps = eg->ptr; L->wup_exps = eu->ptr; L->wdown_exps = ed->ptr;
            L->bgate_exps = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_gate_exps.bias", l);
            L->bup_exps   = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_up_exps.bias", l);
            L->bdown_exps = keep_f32_tensor_fmt(&eng->keep, g, "blk.%d.ffn_down_exps.bias", l);
        }
    }

    int tap_layers[3] = { -1, -1, -1 };
    if (eng->cfg.eagle3_path && eng->cfg.eagle3_path[0]) {
        eng->eagle3_gguf = tripi_gguf_open(eng->cfg.eagle3_path);
        if (eng->eagle3_gguf) {
            const TriPiGgufKv *tl = tripi_gguf_find_kv(eng->eagle3_gguf, "eagle3.target_layers");
            if (tl && tl->vtype == TRIPI_GGUF_TYPE_ARRAY) {
                for (int i = 0; i < 3 && (uint64_t)i < tl->v.arr.count; i++) {
                    tap_layers[i] = (int)tripi_gguf_arr_i64(&tl->v.arr, (uint64_t)i);
                }
            } else {
                tap_layers[0] = 24; tap_layers[1] = 30; tap_layers[2] = 36;
            }
        }
    }

    TriPiV4GptOssSpec *sp = &eng->go_spec;
    memset(sp, 0, sizeof(*sp));
    sp->nl = nl; sp->H = H; sp->NH = NH; sp->NKV = NKV; sp->HD = HD;
    sp->NE = NE; sp->TOPK = TOPK; sp->FF = FF; sp->vocab = V; sp->tmax = eng->cfg.tmax;
    sp->swa_window = swa; sp->eps = eps; sp->rope_theta = theta;
    sp->rope_factor      = (float)tripi_gguf_arch_f64(g, "rope.scaling.factor", 1.0);
    sp->rope_orig_ctx    = (int)tripi_gguf_arch_i64(g, "rope.scaling.original_context_length", 4096);
    sp->yarn_beta_fast   = (float)tripi_gguf_arch_f64(g, "rope.scaling.yarn_beta_fast", 32.0);
    sp->yarn_beta_slow   = (float)tripi_gguf_arch_f64(g, "rope.scaling.yarn_beta_slow", 1.0);
    sp->yarn_attn_factor = (float)tripi_gguf_arch_f64(g, "rope.scaling.attn_factor", 1.0);
    sp->yarn_log_mul     = (float)tripi_gguf_arch_f64(g, "rope.scaling.yarn_log_multiplier", 0.0);
    sp->tok_embd = tok_p; sp->tok_embd_type = emb->ggml_type;
    sp->output_norm = keep_f32_tensor(&eng->keep, g, "output_norm.weight");
    sp->output_w = out_p; sp->output_type = out->ggml_type;
    for (int i = 0; i < 3; i++) sp->tap_layers[i] = tap_layers[i];
    sp->layers = layers;

    if (tripi_v4_gptoss_create(eng->v4_rt, sp, &eng->v4_gptoss) != 0) {
        return -1;
    }

    /* Load optional native Eagle3 drafter */
    if (eng->eagle3_gguf) {
        const TriPiGguf *eg = eng->eagle3_gguf;
        TriPiV4Eagle3Spec *es = &eng->e3_spec;
        memset(es, 0, sizeof(*es));
        es->H        = (int)tripi_gguf_get_i64(eg, "eagle3.embedding_length", H);
        es->H_in_enc = 3 * (int)tripi_gguf_get_i64(eg, "eagle3.target_hidden_size", es->H);
        es->FF       = (int)tripi_gguf_get_i64(eg, "eagle3.feed_forward_length", FF);
        es->NH       = (int)tripi_gguf_get_i64(eg, "eagle3.attention.head_count", NH);
        es->NKV      = (int)tripi_gguf_get_i64(eg, "eagle3.attention.head_count_kv", NKV);
        es->HD       = (int)tripi_gguf_get_i64(eg, "eagle3.attention.key_length", HD);
        es->vocab    = (int)tripi_gguf_get_i64(eg, "eagle3.vocab_size", V);
        es->tmax     = eng->cfg.tmax;
        es->norm_before_fc       = tripi_gguf_get_bool(eg, "eagle3.norm_before_fc", false) ? 1 : 0;
        es->norm_before_residual = tripi_gguf_get_bool(eg, "eagle3.norm_before_residual", false) ? 1 : 0;
        es->eps                  = (float)tripi_gguf_get_f64(eg, "eagle3.attention.layer_norm_rms_epsilon", 1e-5);
        es->rope_theta           = (float)tripi_gguf_get_f64(eg, "eagle3.rope.freq_base", 500000.0);
        es->rope_factor          = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.factor", 32.0);
        es->rope_orig_ctx        = (int)tripi_gguf_get_i64(eg, "eagle3.rope.scaling.original_context_length", 4096);
        es->yarn_beta_fast       = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.yarn_beta_fast", 32.0);
        es->yarn_beta_slow       = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.yarn_beta_slow", 1.0);
        es->yarn_attn_factor     = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.attn_factor", 1.0);
        es->yarn_log_mul         = (float)tripi_gguf_get_f64(eg, "eagle3.rope.scaling.yarn_log_multiplier", 0.0);

        const TriPiGgufTensor *ee = tripi_gguf_find_tensor(eg, "token_embd.weight");
        es->tok_embd      = ee ? pin_raw_copy(&eng->keep, ee) : tok_p;
        es->tok_embd_type = ee ? ee->ggml_type : emb->ggml_type;
        es->enc_norm      = keep_f32_tensor(&eng->keep, eg, "enc.output_norm.weight");
        const TriPiGgufTensor *fc = tripi_gguf_find_tensor(eg, "fc.weight");
        const TriPiGgufTensor *q  = tripi_gguf_find_tensor(eg, "blk.0.attn_q.weight");
        const TriPiGgufTensor *k  = tripi_gguf_find_tensor(eg, "blk.0.attn_k.weight");
        const TriPiGgufTensor *v  = tripi_gguf_find_tensor(eg, "blk.0.attn_v.weight");
        const TriPiGgufTensor *o  = tripi_gguf_find_tensor(eg, "blk.0.attn_output.weight");
        const TriPiGgufTensor *fg = tripi_gguf_find_tensor(eg, "blk.0.ffn_gate.weight");
        const TriPiGgufTensor *fu = tripi_gguf_find_tensor(eg, "blk.0.ffn_up.weight");
        const TriPiGgufTensor *fd = tripi_gguf_find_tensor(eg, "blk.0.ffn_down.weight");
        if (fc && q && k && v && o && fg && fu && fd) {
            es->fc_w = pin_raw_copy(&eng->keep, fc); es->t_fc = fc->ggml_type;
            es->attn_norm   = keep_f32_tensor(&eng->keep, eg, "blk.0.attn_norm.weight");
            es->attn_norm_2 = keep_f32_tensor(&eng->keep, eg, "blk.0.attn_norm_2.weight");
            es->wq = pin_raw_copy(&eng->keep, q); es->tq = q->ggml_type;
            es->wk = pin_raw_copy(&eng->keep, k); es->tk = k->ggml_type;
            es->wv = pin_raw_copy(&eng->keep, v); es->tv = v->ggml_type;
            es->wo = pin_raw_copy(&eng->keep, o); es->to = o->ggml_type;
            es->ffn_norm = keep_f32_tensor(&eng->keep, eg, "blk.0.ffn_norm.weight");
            es->wgate = pin_raw_copy(&eng->keep, fg); es->tgate = fg->ggml_type;
            es->wup   = pin_raw_copy(&eng->keep, fu); es->tup   = fu->ggml_type;
            es->wdown = pin_raw_copy(&eng->keep, fd); es->tdown = fd->ggml_type;
            es->output_norm = keep_f32_tensor(&eng->keep, eg, "output_norm.weight");
            const TriPiGgufTensor *eo = tripi_gguf_find_tensor(eg, "output.weight");
            es->output_w = eo ? pin_raw_copy(&eng->keep, eo) : out_p;
            es->t_output = eo ? eo->ggml_type : out->ggml_type;
            if (tripi_v4_eagle3_create(eng->v4_rt, es, &eng->v4_eagle3) == 0) eng->info.has_eagle3 = true;
        }
    }

    if (do_stream) {
        if (init_stream_store(eng, nl, NE, true) != 0) {
            return -1;
        }
        tripi_v4_gptoss_set_stream_store(eng->v4_gptoss, eng->stream_store, eng->cfg.prefetch_mode, 1);
        tripi_gguf_fadvise_dontneed_all(g);
    }

    eng->HC = 1;
    eng->eps = eps;
    eng->info.family = TRIPI_FAMILY_GPTOSS;
    eng->info.nl = nl; eng->info.H = H; eng->info.NH = NH; eng->info.NKV = NKV;
    eng->info.HD = HD; eng->info.NE = NE; eng->info.TOPK = TOPK; eng->info.FF = FF;
    eng->info.vocab = V; eng->info.tmax = eng->cfg.tmax;
    return 0;
}
