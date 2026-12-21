/*
 * tripi_recall_plan.c - Pure-C Cortex-A520 MongrelDB v0.70.4 Recall Manager,
 *                       UTF-8 Coordinate Stitcher, Corpus-IDF Distillation,
 *                       HNSW Embeddings, and ToolOutputArchive.
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_recall_plan.h"
#include "tripi_paths.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_v2.h"

/* MongrelDB v0.70.4 C ABI subset */
#define MDB_OK                   0
#define MDB_COL_PRIMARY_KEY      2
#define MDB_TYPE_INT64           4
#define MDB_TYPE_BYTES          19
#define MDB_TYPE_EMBEDDING      20
#define MDB_INDEX_FM             1
#define MDB_INDEX_ANN            2
#define MDB_INDEX_LEARNED_RANGE  3
#define MDB_INDEX_SPARSE         5

typedef struct {
    const char *const *items;
    size_t len;
} mdb_string_array;

typedef struct {
    uint16_t         id;
    const char      *name;
    int32_t          ty;
    uint32_t         flags;
    uint32_t         embedding_dim;
    uint8_t          decimal_precision;
    int8_t           decimal_scale;
    mdb_string_array enum_variants;
} mdb_column_def;

typedef struct {
    const char *name;
    uint16_t    column_id;
    int32_t     kind;
} mdb_index_def;

/* Exact tripi_recall_result_t from csrc/tripi_recall.c */
typedef struct {
    size_t    count;
    int64_t  *chunk_ids;
    int64_t  *pos_starts;
    int64_t  *pos_ends;
    uint8_t  *text_buf;
    uint64_t *text_offs;
    uint64_t *text_lens;
    uint32_t *tok_buf;
    uint64_t *tok_offs;
    uint64_t *tok_lens;
    size_t    text_total_bytes;
    size_t    tok_total_elems;
} tripi_recall_raw_result_t;

typedef void *(*fn_mdb_create_t)(const char *);
typedef void *(*fn_mdb_open_t)(const char *);
typedef int32_t (*fn_mdb_db_close_t)(void *);
typedef void  (*fn_mdb_db_free_t)(void *);
typedef int32_t (*fn_mdb_set_hist_t)(void *, uint64_t);
typedef void *(*fn_mdb_schema_begin_t)(void);
typedef int32_t (*fn_mdb_schema_add_col_t)(void *, const mdb_column_def *);
typedef int32_t (*fn_mdb_schema_add_idx_t)(void *, const mdb_index_def *);
typedef void *(*fn_mdb_schema_build_t)(void *);
typedef void  (*fn_mdb_schema_builder_free_t)(void *);
typedef int32_t (*fn_mdb_create_table_t)(void *, const char *, void *, uint64_t *);
typedef void *(*fn_mdb_db_table_t)(void *, const char *);
typedef void  (*fn_mdb_table_free_t)(void *);
typedef int32_t (*fn_mdb_table_flush_t)(void *);
typedef int32_t (*fn_mdb_table_count_t)(void *, uint64_t *);
typedef char *(*fn_mdb_build_info_t)(void);
typedef void  (*fn_mdb_free_string_t)(char *);

typedef void *(*fn_tr_init_t)(const char *);
typedef void  (*fn_tr_free_t)(void *);
typedef int32_t (*fn_tr_bulk_load_t)(
    void *, void *, int64_t, size_t,
    const int64_t *, const int64_t *,
    const uint8_t *, size_t, const uint64_t *, const uint64_t *,
    const uint32_t *, size_t, const uint64_t *, const uint64_t *,
    const float *, size_t, size_t, int);
typedef tripi_recall_raw_result_t *(*fn_tr_query_ex_t)(
    void *, void *, int, int,
    const uint8_t *, size_t, const uint8_t *, size_t,
    const float *, size_t, size_t, int64_t,
    double, double, uint32_t, int, int);
typedef void (*fn_tr_res_free_t)(tripi_recall_raw_result_t *);
typedef size_t  (*fn_tr_export_df_t)(void *, uint64_t *, uint32_t *, uint32_t *, size_t);
typedef int32_t (*fn_tr_import_df_t)(void *, uint64_t, const uint32_t *, const uint32_t *, size_t);

/* Per-chunk source coordinate record (indexed by chunk_id) */
typedef struct {
    int64_t chunk_id;
    char    doc_id[128];
    int64_t src_byte_start;
    int64_t src_byte_end;
    int64_t src_char_start;
    int64_t src_char_end;
    int32_t src_line_start;
    int32_t src_line_end;
    uint8_t deleted;
} ChunkMeta;

/* Per-file manifest entry for incremental re-indexing */
typedef struct {
    char    doc_id[128];
    int64_t mtime_sec;
    int64_t file_size;
    char    sha256_hex[TRIPI_SHA256_HEX];
} FileManifestEntry;

/* Open-addressed Corpus Document-Frequency table for real-time IDF distillation */
#define DF_BUCKETS 16384u
typedef struct {
    uint64_t hash;
    uint32_t df;
    uint32_t last_doc_seq;
} DfSlot;

struct TriPiRecallStore {
    void *dl_mdb;
    void *dl_tr;
    void *db;
    void *tbl;
    void *tr_ctx;
    char    db_dir[1024];
    int64_t next_cid;
    int64_t next_pos;
    int     embed_dim;
    bool    meta_dirty;
    bool    table_dirty;

    /* Optional local GGUF embedding model for dense HNSW vectors */
    TriPiGguf             *emb_gguf;
    TriPiTokenizer        *emb_tok;
    const TriPiGgufTensor *emb_tensor;
    int                    emb_H;

    /* Source coordinate table + Corpus-IDF table + incremental manifest */
    ChunkMeta         *metas;
    size_t             n_metas;
    size_t             cap_metas;
    size_t             n_tombstones;
    FileManifestEntry *manifest;
    size_t             n_manifest;
    size_t             cap_manifest;
    DfSlot            *df_tab;
    uint32_t           df_total_chunks;
    uint32_t           df_doc_seq;

    pthread_rwlock_t lock;

    fn_mdb_db_close_t    mdb_db_close;
    fn_mdb_db_free_t     mdb_db_free;
    fn_mdb_table_free_t  mdb_table_free;
    fn_mdb_table_flush_t mdb_table_flush;
    fn_mdb_table_count_t mdb_table_count;
    fn_mdb_build_info_t  mdb_build_info;
    fn_mdb_free_string_t mdb_free_string;

    fn_tr_free_t      tr_free;
    fn_tr_bulk_load_t tr_bulk_load;
    fn_tr_query_ex_t  tr_query_ex;
    fn_tr_res_free_t  tr_res_free;
    fn_tr_export_df_t tr_export_df;
    fn_tr_import_df_t tr_import_df;
};

/* ============================================================================
 * 1. Exact UTF-8 Byte <-> Char <-> Boundary Coordinate Conversion
 * ============================================================================ */
size_t tripi_utf8_byte_to_char(const char *s, size_t byte_len, size_t byte_off) {
    if (!s) return 0;
    if (byte_off > byte_len) byte_off = byte_len;
    size_t chars = 0;
    for (size_t i = 0; i < byte_off; i++) {
        if (((unsigned char)s[i] & 0xC0u) != 0x80u) chars++;
    }
    return chars;
}

size_t tripi_utf8_char_to_byte(const char *s, size_t byte_len, size_t char_off) {
    if (!s || char_off == 0) return 0;
    size_t chars = 0;
    for (size_t i = 0; i < byte_len; i++) {
        if (((unsigned char)s[i] & 0xC0u) != 0x80u) {
            if (chars == char_off) return i;
            chars++;
        }
    }
    return byte_len;
}

size_t tripi_utf8_snap_boundary(const char *s, size_t byte_len, size_t byte_off) {
    if (!s) return 0;
    if (byte_off >= byte_len) return byte_len;
    while (byte_off > 0 && (((unsigned char)s[byte_off] & 0xC0u) == 0x80u)) {
        byte_off--;
    }
    return byte_off;
}

/* ============================================================================
 * 2. Deterministic Hash & Optional Local GGUF Dense Embeddings (HNSW)
 * ============================================================================ */
static uint64_t fnv1a_lower(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)tolower((unsigned char)s[i]);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void embed_hash_add_camel(const char *seg, size_t seg_len, float *out_vec, int dim, float wt) {
    if (seg_len < 4u) return;
    bool has_up = false, has_lo = false;
    for (size_t i = 0; i < seg_len; i++) {
        unsigned char c = (unsigned char)seg[i];
        if (c >= 'A' && c <= 'Z') has_up = true;
        else if (c >= 'a' && c <= 'z') has_lo = true;
    }
    if (!has_up || !has_lo) return;
    size_t ps = 0;
    size_t n_parts = 0;
    size_t starts[32], lens[32];
    for (size_t i = 1; i < seg_len; i++) {
        unsigned char c = (unsigned char)seg[i];
        unsigned char prev = (unsigned char)seg[i - 1];
        bool split = false;
        if (c >= 'A' && c <= 'Z') {
            if ((prev >= 'a' && prev <= 'z') || (prev >= '0' && prev <= '9')) {
                split = true;
            } else if ((prev >= 'A' && prev <= 'Z') && (i + 1u) < seg_len &&
                       (unsigned char)seg[i + 1u] >= 'a' && (unsigned char)seg[i + 1u] <= 'z') {
                split = true;
            }
        }
        if (split) {
            if (n_parts < 32u) { starts[n_parts] = ps; lens[n_parts] = i - ps; n_parts++; }
            ps = i;
        }
    }
    if (n_parts < 32u) { starts[n_parts] = ps; lens[n_parts] = seg_len - ps; n_parts++; }
    if (n_parts < 2u) return;
    for (size_t p = 0; p < n_parts; p++) {
        if (lens[p] >= 2u && lens[p] < seg_len) {
            uint64_t h = fnv1a_lower(seg + starts[p], lens[p]);
            out_vec[h % (uint64_t)dim] += ((h >> 63) == 0) ? wt : -wt;
        }
    }
}

void tripi_recall_embed_hash(const char *text, size_t len, float *out_vec, int dim) {
    if (!out_vec || dim <= 0) return;
    memset(out_vec, 0, (size_t)dim * sizeof(float));
    if (!text || len == 0) { out_vec[0] = 1.0f; return; }

    /* Char trigrams (lowercased) */
    for (size_t i = 0; i + 2u < len; i++) {
        uint32_t c0 = (uint32_t)(unsigned char)tolower((unsigned char)text[i]);
        uint32_t c1 = (uint32_t)(unsigned char)tolower((unsigned char)text[i + 1u]);
        uint32_t c2 = (uint32_t)(unsigned char)tolower((unsigned char)text[i + 2u]);
        uint32_t h  = (c0 * 2654435761u) ^ (c1 * 2246822519u) ^ (c2 * 3266489917u);
        out_vec[h % (uint32_t)dim] += ((h >> 31) == 0) ? 0.35f : -0.35f;
    }
    /* Word hashes + snake_case / CamelCase / <alpha>-<digits> sub-word hashes */
    size_t i = 0;
    while (i < len) {
        while (i < len && !(isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        size_t s = i;
        bool has_under = false;
        bool all_alpha = true;
        while (i < len && (isalnum((unsigned char)text[i]) || text[i] == '_')) {
            if (text[i] == '_') { has_under = true; all_alpha = false; }
            else if (!isalpha((unsigned char)text[i])) { all_alpha = false; }
            i++;
        }
        size_t wlen = i - s;
        if (wlen > 0u) {
            uint64_t h = fnv1a_lower(text + s, wlen);
            out_vec[h % (uint64_t)dim] += ((h >> 63) == 0) ? 1.0f : -1.0f;
            if (has_under) {
                size_t p = s;
                while (p < i) {
                    while (p < i && text[p] == '_') p++;
                    size_t ss = p;
                    while (p < i && text[p] != '_') p++;
                    size_t sl = p - ss;
                    if (sl >= 2u && sl < wlen) {
                        uint64_t sh = fnv1a_lower(text + ss, sl);
                        out_vec[sh % (uint64_t)dim] += ((sh >> 63) == 0) ? 0.5f : -0.5f;
                        embed_hash_add_camel(text + ss, sl, out_vec, dim, 0.5f);
                    }
                }
            } else {
                embed_hash_add_camel(text + s, wlen, out_vec, dim, 0.5f);
                if (all_alpha && wlen >= 2u && wlen <= 6u && (i + 1u) < len && text[i] == '-' &&
                    isdigit((unsigned char)text[i + 1u])) {
                    size_t ds = i + 1u, de = ds;
                    while (de < len && isdigit((unsigned char)text[de])) de++;
                    size_t dlen = de - ds;
                    if (dlen >= 1u && dlen <= 3u &&
                        (de >= len || !(isalnum((unsigned char)text[de]) || text[de] == '_'))) {
                        char joined[12];
                        memcpy(joined, text + s, wlen);
                        memcpy(joined + wlen, text + ds, dlen);
                        uint64_t jh = fnv1a_lower(joined, wlen + dlen);
                        out_vec[jh % (uint64_t)dim] += ((jh >> 63) == 0) ? 0.75f : -0.75f;
                    }
                }
            }
        }
    }
    double ss = 0.0;
    for (int d = 0; d < dim; d++) ss += (double)out_vec[d] * (double)out_vec[d];
    if (ss > 1e-12) {
        float inv = (float)(1.0 / sqrt(ss));
        for (int d = 0; d < dim; d++) out_vec[d] *= inv;
    } else {
        out_vec[0] = 1.0f;
    }
}

static void recall_compute_embed(const TriPiRecallStore *rs, const char *text, size_t len, float *out_vec) {
    if (!rs || rs->embed_dim <= 0 || !out_vec) return;
    if (rs->emb_gguf && rs->emb_tok && rs->emb_tensor && rs->emb_H > 0) {
        int32_t *ids = NULL;
        int32_t nt = tripi_tok_encode(rs->emb_tok, text, len, 0, false, &ids);
        if (nt > 0 && ids) {
            int cap = (nt > 256) ? 256 : nt;
            float *rows = (float *)malloc((size_t)cap * (size_t)rs->emb_H * sizeof(float));
            if (rows) {
                tripi_v2_dequant_rows_f32(rs->emb_tensor->ptr, rs->emb_tensor->ggml_type,
                                          ids, cap, rs->emb_H, rows);
                memset(out_vec, 0, (size_t)rs->embed_dim * sizeof(float));
                for (int r = 0; r < cap; r++) {
                    const float *rv = rows + (size_t)r * (size_t)rs->emb_H;
                    for (int h = 0; h < rs->emb_H; h++) {
                        /* Deterministic random-sign Johnson-Lindenstrauss fold to embed_dim */
                        int d = h % rs->embed_dim;
                        float sgn = (((h / rs->embed_dim) ^ (h * 13)) & 1) ? -1.0f : 1.0f;
                        out_vec[d] += sgn * rv[h];
                    }
                }
                free(rows);
                free(ids);
                double ss = 0.0;
                for (int d = 0; d < rs->embed_dim; d++) ss += (double)out_vec[d] * (double)out_vec[d];
                if (ss > 1e-12) {
                    float inv = (float)(1.0 / sqrt(ss));
                    for (int d = 0; d < rs->embed_dim; d++) out_vec[d] *= inv;
                    return;
                }
            }
        }
        free(ids);
    }
    tripi_recall_embed_hash(text, len, out_vec, rs->embed_dim);
}

/* ============================================================================
 * 3. Corpus-IDF Table Helpers
 * ============================================================================ */
static void df_record_chunk(TriPiRecallStore *rs, const char *text, size_t len) {
    if (!rs || !rs->df_tab || !text || len == 0) return;
    uint32_t seq = ++rs->df_doc_seq;
    rs->df_total_chunks++;
    size_t i = 0;
    while (i < len) {
        while (i < len && !(isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        size_t s = i;
        while (i < len && (isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        if (i - s >= 3u) {
            uint64_t h = fnv1a_lower(text + s, i - s);
            uint32_t idx = (uint32_t)(h & (DF_BUCKETS - 1u));
            for (uint32_t probe = 0; probe < 16u; probe++) {
                DfSlot *sl = &rs->df_tab[(idx + probe) & (DF_BUCKETS - 1u)];
                if (sl->hash == 0) {
                    sl->hash = h;
                    sl->df   = 1u;
                    sl->last_doc_seq = seq;
                    break;
                }
                if (sl->hash == h) {
                    if (sl->last_doc_seq != seq) {
                        sl->df++;
                        sl->last_doc_seq = seq;
                    }
                    break;
                }
            }
        }
    }
}

static uint32_t df_lookup_raw(const TriPiRecallStore *rs, const char *term, size_t len) {
    if (!rs || !rs->df_tab || rs->df_total_chunks < 4u || !term || len < 2u) return 0u;
    uint64_t h = fnv1a_lower(term, len);
    uint32_t idx = (uint32_t)(h & (DF_BUCKETS - 1u));
    for (uint32_t probe = 0; probe < 16u; probe++) {
        const DfSlot *sl = &rs->df_tab[(idx + probe) & (DF_BUCKETS - 1u)];
        if (sl->hash == 0) break;
        if (sl->hash == h) return sl->df;
    }
    return 0u;
}

static double df_term_idf(const TriPiRecallStore *rs, const char *term, size_t len) {
    if (!rs || !rs->df_tab || rs->df_total_chunks == 0 || len < 2u) return 1.0;
    uint64_t h = fnv1a_lower(term, len);
    uint32_t idx = (uint32_t)(h & (DF_BUCKETS - 1u));
    uint32_t df = 0;
    for (uint32_t probe = 0; probe < 16u; probe++) {
        const DfSlot *sl = &rs->df_tab[(idx + probe) & (DF_BUCKETS - 1u)];
        if (sl->hash == 0) break;
        if (sl->hash == h) { df = sl->df; break; }
    }
    return log(((double)rs->df_total_chunks + 1.0) / ((double)df + 1.0)) + 1.0;
}

/* ============================================================================
 * 3b. Atomic Checksummed Metadata & DF Sidecar (<db_dir>/tripi_recall_meta.bin)
 * ============================================================================ */
#define TRIPI_RECALL_META_MAGIC    0x314D5254u /* "TRM1" */
#define TRIPI_RECALL_META_VERSION  2u
#define TRIPI_RECALL_META_MAX_REC  4000000u
#define TRIPI_RECALL_META_MAX_MAN  1000000u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int64_t  next_cid;
    int64_t  next_pos;
    int32_t  embed_dim;
    uint32_t df_total_chunks;
    uint32_t df_doc_seq;
    uint32_t n_metas;
    uint32_t n_plan_df;
    uint32_t n_recall_df;
    uint64_t recall_df_docs;
    uint64_t payload_fnv64;
} TriPiRecallMetaHdr;

typedef struct {
    uint32_t n_manifest;
    uint32_t n_tombstones;
    uint64_t reserved;
} TriPiRecallMetaV2Ext;

typedef struct {
    int64_t chunk_id;
    int64_t src_byte_start;
    int64_t src_byte_end;
    int64_t src_char_start;
    int64_t src_char_end;
    int32_t src_line_start;
    int32_t src_line_end;
    char    doc_id[128];
} ChunkMetaDisk;

typedef struct {
    uint64_t hash;
    uint32_t df;
    uint32_t last_doc_seq;
} PlanDfDisk;

typedef struct {
    uint32_t key;
    uint32_t val;
} RecallDfDisk;

typedef struct {
    int64_t mtime_sec;
    int64_t file_size;
    char    doc_id[128];
    char    sha256_hex[65];
    uint8_t pad[7];
} FileManifestDisk;

_Static_assert(sizeof(TriPiRecallMetaHdr) == 64u, "TriPiRecallMetaHdr must be 64 bytes");
_Static_assert(sizeof(TriPiRecallMetaV2Ext) == 16u, "TriPiRecallMetaV2Ext must be 16 bytes");
_Static_assert(sizeof(ChunkMetaDisk) == 176u, "ChunkMetaDisk must be 176 bytes");
_Static_assert(sizeof(PlanDfDisk) == 16u, "PlanDfDisk must be 16 bytes");
_Static_assert(sizeof(RecallDfDisk) == 8u, "RecallDfDisk must be 8 bytes");
_Static_assert(sizeof(FileManifestDisk) == 216u, "FileManifestDisk must be 216 bytes");

static uint64_t fnv1a_bytes64(const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static int read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = read(fd, p + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int recall_meta_save_locked(TriPiRecallStore *rs) {
    if (!rs || !rs->db_dir[0]) return -1;

    uint32_t n_plan_df = 0;
    if (rs->df_tab) {
        for (uint32_t i = 0; i < DF_BUCKETS; i++) {
            if (rs->df_tab[i].hash != 0) n_plan_df++;
        }
    }

    uint64_t recall_df_docs = 0;
    size_t   n_recall_df = 0;
    uint32_t *rkeys = NULL;
    uint32_t *rvals = NULL;
    if (rs->tr_ctx && rs->tr_export_df) {
        size_t sz = rs->tr_export_df(rs->tr_ctx, &recall_df_docs, NULL, NULL, 0);
        if (sz > 0 && sz <= TRIPI_RECALL_META_MAX_REC) {
            rkeys = (uint32_t *)malloc(sz * sizeof(uint32_t));
            rvals = (uint32_t *)malloc(sz * sizeof(uint32_t));
            if (rkeys && rvals) {
                size_t got = rs->tr_export_df(rs->tr_ctx, &recall_df_docs, rkeys, rvals, sz);
                n_recall_df = (got < sz) ? got : sz;
            } else {
                free(rkeys); free(rvals);
                rkeys = NULL; rvals = NULL;
            }
        }
    }

    size_t n_metas = rs->n_metas;
    if (n_metas > TRIPI_RECALL_META_MAX_REC) n_metas = TRIPI_RECALL_META_MAX_REC;
    size_t n_manifest = rs->n_manifest;
    if (n_manifest > TRIPI_RECALL_META_MAX_MAN) n_manifest = TRIPI_RECALL_META_MAX_MAN;

    size_t n_tombstones = 0;
    for (size_t i = 0; i < n_metas; i++) {
        if (rs->metas[i].deleted) n_tombstones++;
    }

    size_t payload_bytes = sizeof(TriPiRecallMetaV2Ext)
                         + n_metas * sizeof(ChunkMetaDisk)
                         + (size_t)n_plan_df * sizeof(PlanDfDisk)
                         + n_recall_df * sizeof(RecallDfDisk)
                         + n_manifest * sizeof(FileManifestDisk)
                         + n_tombstones * sizeof(int64_t);
    uint8_t *payload = (uint8_t *)calloc(1, payload_bytes);
    if (!payload) {
        free(rkeys); free(rvals);
        return -1;
    }

    size_t off = 0;
    TriPiRecallMetaV2Ext v2ext;
    memset(&v2ext, 0, sizeof(v2ext));
    v2ext.n_manifest   = (uint32_t)n_manifest;
    v2ext.n_tombstones = (uint32_t)n_tombstones;
    memcpy(payload + off, &v2ext, sizeof(v2ext));
    off += sizeof(v2ext);

    for (size_t i = 0; i < n_metas; i++) {
        ChunkMetaDisk dm;
        memset(&dm, 0, sizeof(dm));
        dm.chunk_id       = rs->metas[i].chunk_id;
        dm.src_byte_start = rs->metas[i].src_byte_start;
        dm.src_byte_end   = rs->metas[i].src_byte_end;
        dm.src_char_start = rs->metas[i].src_char_start;
        dm.src_char_end   = rs->metas[i].src_char_end;
        dm.src_line_start = rs->metas[i].src_line_start;
        dm.src_line_end   = rs->metas[i].src_line_end;
        memcpy(dm.doc_id, rs->metas[i].doc_id, sizeof(dm.doc_id));
        dm.doc_id[sizeof(dm.doc_id) - 1u] = '\0';
        memcpy(payload + off, &dm, sizeof(dm));
        off += sizeof(dm);
    }
    if (rs->df_tab) {
        for (uint32_t i = 0; i < DF_BUCKETS; i++) {
            if (rs->df_tab[i].hash == 0) continue;
            PlanDfDisk pd;
            memset(&pd, 0, sizeof(pd));
            pd.hash         = rs->df_tab[i].hash;
            pd.df           = rs->df_tab[i].df;
            pd.last_doc_seq = rs->df_tab[i].last_doc_seq;
            memcpy(payload + off, &pd, sizeof(pd));
            off += sizeof(pd);
        }
    }
    for (size_t i = 0; i < n_recall_df; i++) {
        RecallDfDisk rd;
        rd.key = rkeys[i];
        rd.val = rvals[i];
        memcpy(payload + off, &rd, sizeof(rd));
        off += sizeof(rd);
    }
    free(rkeys);
    free(rvals);

    for (size_t i = 0; i < n_manifest; i++) {
        FileManifestDisk fm;
        memset(&fm, 0, sizeof(fm));
        fm.mtime_sec = rs->manifest[i].mtime_sec;
        fm.file_size = rs->manifest[i].file_size;
        memcpy(fm.doc_id, rs->manifest[i].doc_id, sizeof(fm.doc_id));
        fm.doc_id[sizeof(fm.doc_id) - 1u] = '\0';
        memcpy(fm.sha256_hex, rs->manifest[i].sha256_hex, sizeof(fm.sha256_hex));
        fm.sha256_hex[sizeof(fm.sha256_hex) - 1u] = '\0';
        memcpy(payload + off, &fm, sizeof(fm));
        off += sizeof(fm);
    }
    for (size_t i = 0; i < n_metas; i++) {
        if (rs->metas[i].deleted) {
            int64_t cid = rs->metas[i].chunk_id;
            memcpy(payload + off, &cid, sizeof(cid));
            off += sizeof(cid);
        }
    }

    TriPiRecallMetaHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = TRIPI_RECALL_META_MAGIC;
    hdr.version         = TRIPI_RECALL_META_VERSION;
    hdr.next_cid        = rs->next_cid;
    hdr.next_pos        = rs->next_pos;
    hdr.embed_dim       = (int32_t)rs->embed_dim;
    hdr.df_total_chunks = rs->df_total_chunks;
    hdr.df_doc_seq      = rs->df_doc_seq;
    hdr.n_metas         = (uint32_t)n_metas;
    hdr.n_plan_df       = n_plan_df;
    hdr.n_recall_df     = (uint32_t)n_recall_df;
    hdr.recall_df_docs  = recall_df_docs;
    hdr.payload_fnv64   = fnv1a_bytes64(payload, payload_bytes);

    char meta_path[1100];
    char tmp_path[1152];
    snprintf(meta_path, sizeof(meta_path), "%s/tripi_recall_meta.bin", rs->db_dir);
    snprintf(tmp_path, sizeof(tmp_path), "%s/tripi_recall_meta.bin.tmp.%ld",
             rs->db_dir, (long)getpid());

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        free(payload);
        return -1;
    }
    int rc = write_all_fd(fd, &hdr, sizeof(hdr));
    if (rc == 0 && payload_bytes > 0) {
        rc = write_all_fd(fd, payload, payload_bytes);
    }
    if (rc == 0 && fsync(fd) != 0) rc = -1;
    if (close(fd) != 0) rc = -1;
    free(payload);

    if (rc != 0) {
        unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, meta_path) != 0) {
        unlink(tmp_path);
        return -1;
    }
    return 0;
}

static int recall_meta_load_unlocked(TriPiRecallStore *rs) {
    if (!rs || !rs->db_dir[0]) return 0;
    char meta_path[1100];
    snprintf(meta_path, sizeof(meta_path), "%s/tripi_recall_meta.bin", rs->db_dir);
    int fd = open(meta_path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return 0;
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TriPiRecallMetaHdr)) {
        close(fd);
        fprintf(stderr, "[tripi_recall_plan] ignoring truncated metadata sidecar %s\n", meta_path);
        return -1;
    }
    TriPiRecallMetaHdr hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0) {
        close(fd);
        return -1;
    }
    if (hdr.magic != TRIPI_RECALL_META_MAGIC || (hdr.version != 1u && hdr.version != 2u) ||
        hdr.n_metas > TRIPI_RECALL_META_MAX_REC || hdr.n_plan_df > DF_BUCKETS ||
        hdr.n_recall_df > TRIPI_RECALL_META_MAX_REC || hdr.embed_dim < 0 || hdr.embed_dim > 8192) {
        close(fd);
        fprintf(stderr, "[tripi_recall_plan] ignoring invalid metadata sidecar %s\n", meta_path);
        return -1;
    }

    uint64_t base_payload = (uint64_t)hdr.n_metas * (uint64_t)sizeof(ChunkMetaDisk)
                          + (uint64_t)hdr.n_plan_df * (uint64_t)sizeof(PlanDfDisk)
                          + (uint64_t)hdr.n_recall_df * (uint64_t)sizeof(RecallDfDisk);
    uint64_t payload_bytes_u64 = (uint64_t)st.st_size - (uint64_t)sizeof(hdr);
    if (hdr.version == 1u) {
        if (payload_bytes_u64 != base_payload) {
            close(fd);
            fprintf(stderr, "[tripi_recall_plan] ignoring size-mismatched metadata sidecar %s\n", meta_path);
            return -1;
        }
    } else {
        if (payload_bytes_u64 < sizeof(TriPiRecallMetaV2Ext) + base_payload ||
            payload_bytes_u64 > (uint64_t)512u * 1024u * 1024u) {
            close(fd);
            fprintf(stderr, "[tripi_recall_plan] ignoring size-mismatched v2 metadata sidecar %s\n", meta_path);
            return -1;
        }
    }

    size_t payload_bytes = (size_t)payload_bytes_u64;
    uint8_t *payload = payload_bytes ? (uint8_t *)malloc(payload_bytes) : NULL;
    if (payload_bytes > 0 && !payload) {
        close(fd);
        return -1;
    }
    if (payload_bytes > 0 && read_all_fd(fd, payload, payload_bytes) != 0) {
        free(payload);
        close(fd);
        return -1;
    }
    close(fd);

    if (fnv1a_bytes64(payload, payload_bytes) != hdr.payload_fnv64) {
        free(payload);
        fprintf(stderr, "[tripi_recall_plan] ignoring checksum-failed metadata sidecar %s\n", meta_path);
        return -1;
    }

    size_t off = 0;
    uint32_t n_manifest = 0;
    uint32_t n_tombstones = 0;
    if (hdr.version == 2u) {
        TriPiRecallMetaV2Ext v2ext;
        memcpy(&v2ext, payload + off, sizeof(v2ext));
        off += sizeof(v2ext);
        n_manifest   = v2ext.n_manifest;
        n_tombstones = v2ext.n_tombstones;
        uint64_t exp_v2 = (uint64_t)sizeof(v2ext) + base_payload
                        + (uint64_t)n_manifest * (uint64_t)sizeof(FileManifestDisk)
                        + (uint64_t)n_tombstones * (uint64_t)sizeof(int64_t);
        if (n_manifest > TRIPI_RECALL_META_MAX_MAN || n_tombstones > hdr.n_metas ||
            exp_v2 != payload_bytes_u64) {
            free(payload);
            fprintf(stderr, "[tripi_recall_plan] ignoring malformed v2 metadata sidecar %s\n", meta_path);
            return -1;
        }
    }

    /* Decode ChunkMeta[] */
    if (hdr.n_metas > 0) {
        ChunkMeta *ms = (ChunkMeta *)calloc(hdr.n_metas, sizeof(ChunkMeta));
        if (!ms) { free(payload); return -1; }
        for (uint32_t i = 0; i < hdr.n_metas; i++) {
            ChunkMetaDisk dm;
            memcpy(&dm, payload + off, sizeof(dm));
            off += sizeof(dm);
            ms[i].chunk_id       = dm.chunk_id;
            ms[i].src_byte_start = dm.src_byte_start;
            ms[i].src_byte_end   = dm.src_byte_end;
            ms[i].src_char_start = dm.src_char_start;
            ms[i].src_char_end   = dm.src_char_end;
            ms[i].src_line_start = dm.src_line_start;
            ms[i].src_line_end   = dm.src_line_end;
            ms[i].deleted        = 0u;
            memcpy(ms[i].doc_id, dm.doc_id, sizeof(ms[i].doc_id));
            ms[i].doc_id[sizeof(ms[i].doc_id) - 1u] = '\0';
        }
        free(rs->metas);
        rs->metas        = ms;
        rs->n_metas      = hdr.n_metas;
        rs->cap_metas    = hdr.n_metas;
        rs->n_tombstones = 0;
    }

    /* Decode PlanDfDisk[] */
    if (rs->df_tab && hdr.n_plan_df > 0) {
        memset(rs->df_tab, 0, DF_BUCKETS * sizeof(DfSlot));
        for (uint32_t i = 0; i < hdr.n_plan_df; i++) {
            PlanDfDisk pd;
            memcpy(&pd, payload + off, sizeof(pd));
            off += sizeof(pd);
            if (pd.hash == 0) continue;
            uint32_t idx = (uint32_t)(pd.hash & (DF_BUCKETS - 1u));
            for (uint32_t probe = 0; probe < 16u; probe++) {
                DfSlot *sl = &rs->df_tab[(idx + probe) & (DF_BUCKETS - 1u)];
                if (sl->hash == 0 || sl->hash == pd.hash) {
                    sl->hash         = pd.hash;
                    sl->df           = pd.df;
                    sl->last_doc_seq = pd.last_doc_seq;
                    break;
                }
            }
        }
    } else {
        off += (size_t)hdr.n_plan_df * sizeof(PlanDfDisk);
    }
    rs->df_total_chunks = hdr.df_total_chunks;
    rs->df_doc_seq      = hdr.df_doc_seq;

    /* Decode RecallDfDisk[] into libtripi_recall.so */
    if (hdr.n_recall_df > 0 && rs->tr_ctx && rs->tr_import_df) {
        uint32_t *rkeys = (uint32_t *)malloc(hdr.n_recall_df * sizeof(uint32_t));
        uint32_t *rvals = (uint32_t *)malloc(hdr.n_recall_df * sizeof(uint32_t));
        if (rkeys && rvals) {
            for (uint32_t i = 0; i < hdr.n_recall_df; i++) {
                RecallDfDisk rd;
                memcpy(&rd, payload + off, sizeof(rd));
                off += sizeof(rd);
                rkeys[i] = rd.key;
                rvals[i] = rd.val;
            }
            (void)rs->tr_import_df(rs->tr_ctx, hdr.recall_df_docs, rkeys, rvals, hdr.n_recall_df);
        } else {
            off += (size_t)hdr.n_recall_df * sizeof(RecallDfDisk);
        }
        free(rkeys);
        free(rvals);
    } else {
        off += (size_t)hdr.n_recall_df * sizeof(RecallDfDisk);
    }

    /* Decode v2 FileManifestDisk[] & Tombstones */
    if (n_manifest > 0) {
        FileManifestEntry *fm = (FileManifestEntry *)calloc(n_manifest, sizeof(FileManifestEntry));
        if (fm) {
            for (uint32_t i = 0; i < n_manifest; i++) {
                FileManifestDisk dm;
                memcpy(&dm, payload + off, sizeof(dm));
                off += sizeof(dm);
                fm[i].mtime_sec = dm.mtime_sec;
                fm[i].file_size = dm.file_size;
                memcpy(fm[i].doc_id, dm.doc_id, sizeof(fm[i].doc_id));
                fm[i].doc_id[sizeof(fm[i].doc_id) - 1u] = '\0';
                memcpy(fm[i].sha256_hex, dm.sha256_hex, sizeof(fm[i].sha256_hex));
                fm[i].sha256_hex[sizeof(fm[i].sha256_hex) - 1u] = '\0';
            }
            free(rs->manifest);
            rs->manifest     = fm;
            rs->n_manifest   = n_manifest;
            rs->cap_manifest = n_manifest;
        } else {
            off += (size_t)n_manifest * sizeof(FileManifestDisk);
        }
    }
    for (uint32_t i = 0; i < n_tombstones; i++) {
        int64_t cid = 0;
        memcpy(&cid, payload + off, sizeof(cid));
        off += sizeof(cid);
        if (cid >= 0 && (size_t)cid < rs->n_metas && rs->metas[cid].chunk_id == cid) {
            if (!rs->metas[cid].deleted) {
                rs->metas[cid].deleted = 1u;
                rs->n_tombstones++;
            }
        } else {
            for (size_t j = 0; j < rs->n_metas; j++) {
                if (rs->metas[j].chunk_id == cid && !rs->metas[j].deleted) {
                    rs->metas[j].deleted = 1u;
                    rs->n_tombstones++;
                    break;
                }
            }
        }
    }
    free(payload);

    if (hdr.next_cid > rs->next_cid) rs->next_cid = hdr.next_cid;
    if (hdr.next_pos > rs->next_pos) rs->next_pos = hdr.next_pos;
    if (rs->embed_dim != (int)hdr.embed_dim) {
        if (rs->embed_dim > 0) {
            fprintf(stderr, "[tripi_recall_plan] adopting on-disk embed_dim=%d (requested %d) for %s\n",
                    (int)hdr.embed_dim, rs->embed_dim, rs->db_dir);
        }
        rs->embed_dim = (int)hdr.embed_dim;
    }
    return 0;
}

bool tripi_recall_parse_chunk_header(
    const char *text, size_t text_len,
    char *out_doc_id, size_t doc_cap,
    int32_t *out_line_start, int32_t *out_line_end
) {
    if (!text || text_len < 6u || text[0] != '[') return false;
    size_t scan = (text_len < 256u) ? text_len : 256u;
    const char *nl = (const char *)memchr(text, '\n', scan);
    size_t hdr_end = nl ? (size_t)(nl - text) : text_len;
    if (hdr_end > 0 && text[hdr_end - 1u] == '\r') hdr_end--;
    if (hdr_end < 6u || text[hdr_end - 1u] != ']') return false;

    /* Scan backwards from ']' for ":L<digits>-L<digits>]" so doc_ids containing ':' work cleanly */
    size_t p = hdr_end - 1u; /* points at ']' */
    size_t le_end = p;
    while (p > 1u && isdigit((unsigned char)text[p - 1u])) p--;
    if (p == le_end || p < 3u || text[p - 1u] != 'L' || text[p - 2u] != '-') return false;
    int64_t le = 0;
    for (size_t k = p; k < le_end; k++) {
        le = le * 10 + (text[k] - '0');
        if (le > INT32_MAX) return false;
    }
    p -= 2u; /* points at '-' */
    size_t ls_end = p;
    while (p > 1u && isdigit((unsigned char)text[p - 1u])) p--;
    if (p == ls_end || p < 3u || text[p - 1u] != 'L' || text[p - 2u] != ':') return false;
    int64_t ls = 0;
    for (size_t k = p; k < ls_end; k++) {
        ls = ls * 10 + (text[k] - '0');
        if (ls > INT32_MAX) return false;
    }
    if (ls < 1 || le < ls) return false;

    size_t doc_end = p - 2u; /* points at ':' */
    if (doc_end <= 1u) return false;
    size_t doc_len = doc_end - 1u;

    if (out_doc_id && doc_cap > 0u) {
        size_t cp = (doc_len < doc_cap - 1u) ? doc_len : (doc_cap - 1u);
        memcpy(out_doc_id, text + 1u, cp);
        out_doc_id[cp] = '\0';
    }
    if (out_line_start) *out_line_start = (int32_t)ls;
    if (out_line_end)   *out_line_end   = (int32_t)le;
    return true;
}

static void meta_push(TriPiRecallStore *rs, const ChunkMeta *m) {
    if (rs->n_metas >= rs->cap_metas) {
        size_t nc = rs->cap_metas ? (rs->cap_metas * 2u) : 256u;
        ChunkMeta *nm = (ChunkMeta *)realloc(rs->metas, nc * sizeof(ChunkMeta));
        if (!nm) return;
        rs->metas     = nm;
        rs->cap_metas = nc;
    }
    rs->metas[rs->n_metas++] = *m;
}

static const ChunkMeta *meta_find(const TriPiRecallStore *rs, int64_t cid) {
    if (!rs || !rs->metas || rs->n_metas == 0) return NULL;
    if (cid >= 0 && (size_t)cid < rs->n_metas && rs->metas[cid].chunk_id == cid) return &rs->metas[cid];
    for (size_t i = 0; i < rs->n_metas; i++) {
        if (rs->metas[i].chunk_id == cid) return &rs->metas[i];
    }
    return NULL;
}

/* ============================================================================
 * 4. Store Open / Close / Ingest / Query
 * ============================================================================ */
static bool file_exists(const char *p) {
    struct stat st;
    return (p && p[0] && stat(p, &st) == 0 && S_ISREG(st.st_mode));
}

static bool dir_is_nonempty(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return false;
    struct dirent *e;
    bool any = false;
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) {
            any = true;
            break;
        }
    }
    closedir(d);
    return any;
}

static void rm_rf_dir(const char *path) {
    DIR *d = opendir(path);
    if (!d) return;
    struct dirent *e;
    char child[1024];
    while ((e = readdir(d)) != NULL) {
        if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
        snprintf(child, sizeof(child), "%s/%s", path, e->d_name);
        struct stat st;
        if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) rm_rf_dir(child);
        else unlink(child);
    }
    closedir(d);
    rmdir(path);
}

static int mkdir_p(const char *dir) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    return (mkdir(tmp, 0755) == 0 || errno == EEXIST) ? 0 : -1;
}

static bool resolve_mongrel_path(const char *override_path, char *out, size_t cap) {
    if (file_exists(override_path)) { snprintf(out, cap, "%s", override_path); return true; }
    const char *env = getenv("TRIPI_MONGRELDB_LIB");
    if (file_exists(env)) { snprintf(out, cap, "%s", env); return true; }
    char exe[1024], cand[1280];
    if (tripi_exe_dir(exe, sizeof(exe)) == 0) {
        static const char *EXE_RELS[] = {
            "libmongreldb.so",
            "../lib/libmongreldb.so",
            "../vendor/mongreldb/libmongreldb.so",
            "../vendor/mongreldb/lib/libmongreldb.so",
            "../vendor/mongreldb/mongreldb-native/lib/libmongreldb.so",
        };
        for (size_t i = 0; i < sizeof(EXE_RELS) / sizeof(EXE_RELS[0]); i++) {
            snprintf(cand, sizeof(cand), "%s/%s", exe, EXE_RELS[i]);
            if (file_exists(cand)) { snprintf(out, cap, "%s", cand); return true; }
        }
    }
    static const char *CANDS[] = {
        TRIPI_INSTALL_LIBDIR "/libmongreldb.so",
        "/usr/local/lib/libmongreldb.so",
    };
    for (size_t i = 0; i < sizeof(CANDS) / sizeof(CANDS[0]); i++) {
        if (file_exists(CANDS[i])) {
            return (tripi_copy_str(out, cap, CANDS[i]) == 0);
        }
    }
    return false;
}

TriPiRecallStore *tripi_recall_store_open_ex(
    const char *db_dir,
    const char *lib_dir,
    const char *mongrel_lib_path,
    bool overwrite,
    int embed_dim,
    const char *embed_gguf_path
) {
    if (!db_dir || !db_dir[0]) return NULL;
    char mdb_path[1280];
    mdb_path[0] = '\0';
    bool has_mdb_path = resolve_mongrel_path(mongrel_lib_path, mdb_path, sizeof(mdb_path));
    const char *eff_mdb_path = has_mdb_path ? mdb_path : "libmongreldb.so";

    TriPiRecallStore *rs = (TriPiRecallStore *)calloc(1, sizeof(TriPiRecallStore));
    if (!rs) return NULL;
    pthread_rwlock_init(&rs->lock, NULL);
    rs->embed_dim = (embed_dim > 0) ? embed_dim : 0;
    rs->df_tab    = (DfSlot *)calloc(DF_BUCKETS, sizeof(DfSlot));

    /* Optional external libmongreldb.so remains dynamically loaded; in-tree
     * libtripi_recall.so uses centralized typed binding (R4b). */
    rs->dl_mdb = dlopen(eff_mdb_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    TriPiRecallOps rops;
    char rerr[256] = {0};
    int rbind_rc = tripi_bind_recall_ops(lib_dir, &rops, rerr, sizeof(rerr));
    rs->dl_tr = rops.dl;
    if (!rs->dl_mdb || rbind_rc != 0 || !rs->df_tab) {
        fprintf(stderr, "[tripi_recall_plan] load failed (%s): %s\n",
                eff_mdb_path, rbind_rc != 0 ? rerr : dlerror());
        tripi_recall_store_close(rs);
        return NULL;
    }

    fn_mdb_create_t              mdb_create        = (fn_mdb_create_t)dlsym(rs->dl_mdb, "mongreldb_create");
    fn_mdb_open_t                mdb_open          = (fn_mdb_open_t)dlsym(rs->dl_mdb, "mongreldb_open");
    fn_mdb_set_hist_t            mdb_set_hist      = (fn_mdb_set_hist_t)dlsym(rs->dl_mdb, "mongreldb_database_set_history_retention_epochs");
    fn_mdb_schema_begin_t        mdb_s_begin       = (fn_mdb_schema_begin_t)dlsym(rs->dl_mdb, "mongreldb_schema_begin");
    fn_mdb_schema_add_col_t      mdb_s_add_col     = (fn_mdb_schema_add_col_t)dlsym(rs->dl_mdb, "mongreldb_schema_add_column");
    fn_mdb_schema_add_idx_t      mdb_s_add_idx     = (fn_mdb_schema_add_idx_t)dlsym(rs->dl_mdb, "mongreldb_schema_add_index");
    fn_mdb_schema_build_t        mdb_s_build       = (fn_mdb_schema_build_t)dlsym(rs->dl_mdb, "mongreldb_schema_build");
    fn_mdb_schema_builder_free_t mdb_sb_free       = (fn_mdb_schema_builder_free_t)dlsym(rs->dl_mdb, "mongreldb_schema_builder_free");
    fn_mdb_create_table_t        mdb_create_table  = (fn_mdb_create_table_t)dlsym(rs->dl_mdb, "mongreldb_create_table");
    fn_mdb_db_table_t            mdb_db_table      = (fn_mdb_db_table_t)dlsym(rs->dl_mdb, "mongreldb_database_table");

    rs->mdb_db_close    = (fn_mdb_db_close_t)dlsym(rs->dl_mdb, "mongreldb_database_close");
    rs->mdb_db_free     = (fn_mdb_db_free_t)dlsym(rs->dl_mdb, "mongreldb_database_free");
    rs->mdb_table_free  = (fn_mdb_table_free_t)dlsym(rs->dl_mdb, "mongreldb_table_free");
    rs->mdb_table_flush = (fn_mdb_table_flush_t)dlsym(rs->dl_mdb, "mongreldb_table_flush");
    rs->mdb_table_count = (fn_mdb_table_count_t)dlsym(rs->dl_mdb, "mongreldb_table_count");
    rs->mdb_build_info  = (fn_mdb_build_info_t)dlsym(rs->dl_mdb, "mongreldb_build_info");
    rs->mdb_free_string = (fn_mdb_free_string_t)dlsym(rs->dl_mdb, "mongreldb_free_string");

    fn_tr_init_t tr_init = rops.init;
    rs->tr_free          = rops.free_idx;
    rs->tr_bulk_load     = rops.bulk_load_flat;
    rs->tr_query_ex      = (fn_tr_query_ex_t)(void *)rops.query_flat_ex;
    rs->tr_res_free      = (fn_tr_res_free_t)(void *)rops.result_free;
    rs->tr_export_df     = rops.export_df;
    rs->tr_import_df     = rops.import_df;
    snprintf(rs->db_dir, sizeof(rs->db_dir), "%s", db_dir);

    if (!mdb_create || !mdb_open || !rs->mdb_db_close || !rs->mdb_db_free || !mdb_s_begin || !mdb_s_add_col ||
        !mdb_s_add_idx || !mdb_s_build || !mdb_sb_free || !mdb_create_table || !mdb_db_table ||
        !rs->mdb_table_free || !rs->mdb_table_count || !tr_init || !rs->tr_free ||
        !rs->tr_bulk_load || !rs->tr_query_ex || !rs->tr_res_free) {
        fprintf(stderr, "[tripi_recall_plan] missing symbols in libmongreldb/libtripi_recall\n");
        tripi_recall_store_close(rs);
        return NULL;
    }

    if (embed_gguf_path && embed_gguf_path[0] && file_exists(embed_gguf_path)) {
        rs->emb_gguf = tripi_gguf_open(embed_gguf_path);
        if (rs->emb_gguf) {
            rs->emb_tok    = tripi_tok_from_gguf(rs->emb_gguf);
            rs->emb_tensor = tripi_gguf_find_tensor(rs->emb_gguf, "token_embd.weight");
            if (rs->emb_tensor) rs->emb_H = (int)rs->emb_tensor->dims[0];
            if (rs->embed_dim == 0) rs->embed_dim = 128;
        }
    }

    if (overwrite) rm_rf_dir(db_dir);
    bool is_new = !dir_is_nonempty(db_dir);
    mkdir_p(db_dir);

    if (is_new) {
        rs->db = mdb_create(db_dir);
        if (!rs->db) { tripi_recall_store_close(rs); return NULL; }
        if (mdb_set_hist) mdb_set_hist(rs->db, 1);

        void *b = mdb_s_begin();
        mdb_string_array empty_sa = { NULL, 0 };
        mdb_column_def cols[7] = {
            { 1, "chunk_id",  MDB_TYPE_INT64,     MDB_COL_PRIMARY_KEY, 0, 0, 0, empty_sa },
            { 2, "pos_start", MDB_TYPE_INT64,     0,                   0, 0, 0, empty_sa },
            { 3, "pos_end",   MDB_TYPE_INT64,     0,                   0, 0, 0, empty_sa },
            { 4, "text",      MDB_TYPE_BYTES,     0,                   0, 0, 0, empty_sa },
            { 5, "token_ids", MDB_TYPE_BYTES,     0,                   0, 0, 0, empty_sa },
            { 6, "sparse",    MDB_TYPE_BYTES,     0,                   0, 0, 0, empty_sa },
            { 7, "embedding", MDB_TYPE_EMBEDDING, 0, (uint32_t)rs->embed_dim, 0, 0, empty_sa },
        };
        int n_cols = (rs->embed_dim > 0) ? 7 : 6;
        for (int i = 0; i < n_cols; i++) {
            if (mdb_s_add_col(b, &cols[i]) != MDB_OK) { mdb_sb_free(b); tripi_recall_store_close(rs); return NULL; }
        }
        mdb_index_def idxs[4] = {
            { "pos_range",  2, MDB_INDEX_LEARNED_RANGE },
            { "sparse_idx", 6, MDB_INDEX_SPARSE },
            { "text_fm",    4, MDB_INDEX_FM },
            { "ann_idx",    7, MDB_INDEX_ANN },
        };
        int n_idxs = (rs->embed_dim > 0) ? 4 : 3;
        for (int i = 0; i < n_idxs; i++) {
            if (mdb_s_add_idx(b, &idxs[i]) != MDB_OK) { mdb_sb_free(b); tripi_recall_store_close(rs); return NULL; }
        }
        void *schema = mdb_s_build(b);
        mdb_sb_free(b);
        if (!schema) { tripi_recall_store_close(rs); return NULL; }
        uint64_t tid = 0;
        int32_t rc = mdb_create_table(rs->db, "chunks", schema, &tid);
        if (rc != MDB_OK) { tripi_recall_store_close(rs); return NULL; }
    } else {
        rs->db = mdb_open(db_dir);
        if (!rs->db) { tripi_recall_store_close(rs); return NULL; }
        if (mdb_set_hist) mdb_set_hist(rs->db, 1);
    }

    rs->tbl = mdb_db_table(rs->db, "chunks");
    if (!rs->tbl) { tripi_recall_store_close(rs); return NULL; }
    uint64_t cnt = 0;
    if (rs->mdb_table_count(rs->tbl, &cnt) == MDB_OK) rs->next_cid = (int64_t)cnt;

    rs->tr_ctx = tr_init(eff_mdb_path);
    if (!rs->tr_ctx) { tripi_recall_store_close(rs); return NULL; }
    if (!is_new) {
        (void)recall_meta_load_unlocked(rs);
    }
    return rs;
}

int tripi_recall_store_sync(TriPiRecallStore *rs) {
    if (!rs) return -1;
    pthread_rwlock_wrlock(&rs->lock);
    int rc = 0;
    if (rs->table_dirty && rs->mdb_table_flush) {
        rs->mdb_table_flush(rs->tbl);
        rs->table_dirty = false;
    }
    if (rs->meta_dirty && rs->db_dir[0]) {
        rc = recall_meta_save_locked(rs);
        if (rc == 0) rs->meta_dirty = false;
    }
    pthread_rwlock_unlock(&rs->lock);
    return rc;
}

TriPiRecallStore *tripi_recall_store_open(
    const char *db_dir,
    const char *lib_dir,
    const char *mongrel_lib_path,
    bool overwrite
) {
    return tripi_recall_store_open_ex(db_dir, lib_dir, mongrel_lib_path, overwrite, 0, NULL);
}

void tripi_recall_store_close(TriPiRecallStore *rs) {
    if (!rs) return;
    if ((rs->meta_dirty || rs->table_dirty) && rs->db_dir[0] && rs->tr_ctx) {
        (void)tripi_recall_store_sync(rs);
    }
    if (rs->tr_ctx && rs->tr_free) rs->tr_free(rs->tr_ctx);
    if (rs->tbl && rs->mdb_table_free) rs->mdb_table_free(rs->tbl);
    if (rs->db) {
        if (rs->mdb_db_close) rs->mdb_db_close(rs->db);
        if (rs->mdb_db_free)  rs->mdb_db_free(rs->db);
    }
    if (rs->emb_tok)  tripi_tok_free(rs->emb_tok);
    if (rs->emb_gguf) tripi_gguf_close(rs->emb_gguf);
    free(rs->metas);
    free(rs->manifest);
    free(rs->df_tab);
    if (rs->dl_tr)  dlclose(rs->dl_tr);
    if (rs->dl_mdb) dlclose(rs->dl_mdb);
    pthread_rwlock_destroy(&rs->lock);
    free(rs);
}

uint64_t tripi_recall_store_chunk_count(TriPiRecallStore *rs) {
    if (!rs) return 0;
    pthread_rwlock_rdlock(&rs->lock);
    uint64_t cnt = 0;
    rs->mdb_table_count(rs->tbl, &cnt);
    pthread_rwlock_unlock(&rs->lock);
    return cnt;
}

int tripi_recall_store_embed_dim(const TriPiRecallStore *rs) {
    return rs ? rs->embed_dim : 0;
}

int tripi_recall_store_build_info(TriPiRecallStore *rs, char *out, size_t out_cap) {
    if (!rs || !out || out_cap == 0 || !rs->mdb_build_info) return -1;
    char *s = rs->mdb_build_info();
    if (!s) return -1;
    snprintf(out, out_cap, "%s", s);
    if (rs->mdb_free_string) rs->mdb_free_string(s);
    return 0;
}

static void scan_lines_and_chars(const char *s, size_t from, size_t to,
                                 int32_t *lines_io, size_t *chars_io) {
    int32_t ln = *lines_io;
    size_t ch = *chars_io;
    for (size_t i = from; i < to; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n') ln++;
        if ((c & 0xC0u) != 0x80u) ch++;
    }
    *lines_io = ln;
    *chars_io = ch;
}

static int tripi_recall_store_ingest_impl(
    TriPiRecallStore *rs,
    const char *doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    bool flush_now
) {
    if (!rs || !text || text_len == 0) return -1;
    if (chunk_chars <= 0) chunk_chars = 1200;
    if (overlap_chars < 0 || overlap_chars >= chunk_chars) overlap_chars = chunk_chars / 6;

    int step = chunk_chars - overlap_chars;
    int eff_step = (step > 256) ? (step - 200) : ((step > 1) ? (step / 2) : 1);
    size_t est_chunks = (text_len / (size_t)eff_step) + 8u;

    int64_t  *pos_s = (int64_t *)malloc(est_chunks * sizeof(int64_t));
    int64_t  *pos_e = (int64_t *)malloc(est_chunks * sizeof(int64_t));
    uint64_t *t_off = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    uint64_t *t_len = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    uint64_t *k_off = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    uint64_t *k_len = (uint64_t *)malloc(est_chunks * sizeof(uint64_t));
    ChunkMeta *cmeta = (ChunkMeta *)calloc(est_chunks, sizeof(ChunkMeta));

    size_t tb_cap = text_len + est_chunks * (doc_id ? (strlen(doc_id) + 32u) : 16u) + 64u;
    uint8_t *t_buf = (uint8_t *)malloc(tb_cap);
    size_t tb_len = 0;

    size_t kb_cap = 1024u;
    uint32_t *k_buf = (uint32_t *)malloc(kb_cap * sizeof(uint32_t));
    size_t kb_len = 0;

    float *emb_buf = (rs->embed_dim > 0)
                   ? (float *)malloc(est_chunks * (size_t)rs->embed_dim * sizeof(float)) : NULL;

    if (!pos_s || !pos_e || !t_off || !t_len || !k_off || !k_len || !cmeta || !t_buf || !k_buf ||
        (rs->embed_dim > 0 && !emb_buf)) {
        free(pos_s); free(pos_e); free(t_off); free(t_len); free(k_off); free(k_len);
        free(cmeta); free(t_buf); free(k_buf); free(emb_buf);
        return -1;
    }

    /* Phase 1 (unlocked): O(N) chunking with rolling UTF-8/line counters, embeddings, and tokenization.
     * Readers remain completely unblocked during heavy ingest preparation. */
    size_t n_rows = 0;
    size_t off = 0;
    size_t cur_off = 0;
    int32_t cur_line = 1;
    size_t cur_char = 0;
    int64_t rel_pos = 0;

    while (off < text_len && n_rows < est_chunks) {
        off = tripi_utf8_snap_boundary(text, text_len, off);
        size_t end = off + (size_t)chunk_chars;
        if (end >= text_len) {
            end = text_len;
        } else {
            end = tripi_utf8_snap_boundary(text, text_len, end);
            size_t scan_lo = (end > off + 200u) ? (end - 200u) : off;
            for (size_t p = end; p > scan_lo; p--) {
                if (text[p - 1] == '\n') { end = p; break; }
            }
        }
        if (end <= off) end = (off + (size_t)chunk_chars <= text_len) ? (off + (size_t)chunk_chars) : text_len;
        end = tripi_utf8_snap_boundary(text, text_len, end);
        if (end <= off) end = text_len;

        if (off > cur_off) {
            scan_lines_and_chars(text, cur_off, off, &cur_line, &cur_char);
            cur_off = off;
        }
        int32_t line_start = cur_line;
        int32_t line_end   = cur_line;
        size_t  char_start = cur_char;
        size_t  char_end   = cur_char;
        scan_lines_and_chars(text, off, end, &line_end, &char_end);
        if (end > off && text[end - 1] == '\n' && line_end > line_start) line_end--;

        ChunkMeta *cm = &cmeta[n_rows];
        cm->chunk_id       = (int64_t)n_rows; /* rebased under write lock */
        snprintf(cm->doc_id, sizeof(cm->doc_id), "%s", (doc_id && doc_id[0]) ? doc_id : "session");
        cm->src_byte_start = (int64_t)off;
        cm->src_byte_end   = (int64_t)end;
        cm->src_char_start = (int64_t)char_start;
        cm->src_char_end   = (int64_t)char_end;
        cm->src_line_start = line_start;
        cm->src_line_end   = line_end;

        size_t hdr_len = 0;
        char hdr[256];
        if (doc_id && doc_id[0]) {
            hdr_len = (size_t)snprintf(hdr, sizeof(hdr), "[%s:L%d-L%d]\n", doc_id, line_start, line_end);
        }
        size_t piece_len = end - off;
        size_t need_tb = tb_len + hdr_len + piece_len;
        if (need_tb > tb_cap) {
            tb_cap = need_tb * 2u + 256u;
            uint8_t *ntb = (uint8_t *)realloc(t_buf, tb_cap);
            if (!ntb) break;
            t_buf = ntb;
        }
        t_off[n_rows] = tb_len;
        if (hdr_len > 0) { memcpy(t_buf + tb_len, hdr, hdr_len); tb_len += hdr_len; }
        memcpy(t_buf + tb_len, text + off, piece_len);
        tb_len += piece_len;
        t_len[n_rows] = hdr_len + piece_len;

        if (rs->embed_dim > 0 && emb_buf) {
            recall_compute_embed(rs, (const char *)(t_buf + t_off[n_rows]), (size_t)t_len[n_rows],
                                 emb_buf + n_rows * (size_t)rs->embed_dim);
        }

        k_off[n_rows] = kb_len;
        k_len[n_rows] = 0;
        int32_t tok_cnt = (int32_t)((hdr_len + piece_len) / 4u + 1u);
        if (tok) {
            int32_t *ids = NULL;
            int32_t nt = tripi_tok_encode(tok, (const char *)(t_buf + t_off[n_rows]), (size_t)t_len[n_rows], 0, false, &ids);
            if (nt > 0 && ids) {
                tok_cnt = nt;
                if (kb_len + (size_t)nt > kb_cap) {
                    kb_cap = (kb_len + (size_t)nt) * 2u + 512u;
                    uint32_t *nkb = (uint32_t *)realloc(k_buf, kb_cap * sizeof(uint32_t));
                    if (nkb) k_buf = nkb;
                }
                if (kb_len + (size_t)nt <= kb_cap) {
                    for (int32_t j = 0; j < nt; j++) k_buf[kb_len++] = (uint32_t)ids[j];
                    k_len[n_rows] = (uint64_t)nt;
                }
                if (pld_opt) tripi_pld_add_corpus_block(pld_opt, ids, nt);
                free(ids);
            }
        }
        pos_s[n_rows] = rel_pos;
        pos_e[n_rows] = rel_pos + tok_cnt;
        rel_pos += tok_cnt;
        n_rows++;

        if (end >= text_len) break;
        size_t next_off = (end > (size_t)overlap_chars) ? (end - (size_t)overlap_chars) : end;
        next_off = tripi_utf8_snap_boundary(text, text_len, next_off);
        if (next_off <= off) next_off = end;
        off = next_off;
    }

    /* Phase 2 (locked): rebase IDs/positions, bulk-load into MongrelDB, update DF & chunk metadata. */
    pthread_rwlock_wrlock(&rs->lock);
    int64_t base_cid = rs->next_cid;
    int64_t base_pos = rs->next_pos;
    for (size_t i = 0; i < n_rows; i++) {
        cmeta[i].chunk_id = base_cid + (int64_t)i;
        pos_s[i] += base_pos;
        pos_e[i] += base_pos;
    }

    int32_t rc = rs->tr_bulk_load(
        rs->tr_ctx, rs->tbl, base_cid, n_rows,
        pos_s, pos_e,
        t_buf, tb_len, t_off, t_len,
        k_buf, kb_len, k_off, k_len,
        emb_buf, (rs->embed_dim > 0) ? (n_rows * (size_t)rs->embed_dim) : 0,
        (size_t)rs->embed_dim, 3 /* 3 Cortex-A520 cores (cpu2..4) */
    );
    if (rc == MDB_OK) {
        for (size_t i = 0; i < n_rows; i++) {
            df_record_chunk(rs, (const char *)(t_buf + t_off[i]), (size_t)t_len[i]);
            meta_push(rs, &cmeta[i]);
        }
        if (flush_now) {
            if (rs->mdb_table_flush) rs->mdb_table_flush(rs->tbl);
            rs->table_dirty = false;
        } else {
            rs->table_dirty = true;
        }
        rs->next_cid = base_cid + (int64_t)n_rows;
        rs->next_pos = base_pos + rel_pos;
        rs->meta_dirty = true;
    }
    pthread_rwlock_unlock(&rs->lock);

    free(pos_s); free(pos_e); free(t_off); free(t_len); free(k_off); free(k_len);
    free(cmeta); free(t_buf); free(k_buf); free(emb_buf);
    return (rc == MDB_OK) ? (int)n_rows : -1;
}

int tripi_recall_store_ingest(
    TriPiRecallStore *rs,
    const char *doc_id,
    const char *text,
    size_t text_len,
    const TriPiTokenizer *tok,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars
) {
    return tripi_recall_store_ingest_impl(
        rs, doc_id, text, text_len, tok, pld_opt, chunk_chars, overlap_chars, true);
}

static bool meta_is_deleted(const TriPiRecallStore *rs, int64_t cid) {
    const ChunkMeta *cm = meta_find(rs, cid);
    return (cm && cm->deleted != 0u);
}

int tripi_recall_store_delete_doc(TriPiRecallStore *rs, const char *doc_id) {
    if (!rs || !doc_id || !doc_id[0]) return -1;
    pthread_rwlock_wrlock(&rs->lock);
    int deleted_cnt = 0;
    for (size_t i = 0; i < rs->n_metas; i++) {
        if (!rs->metas[i].deleted && strcmp(rs->metas[i].doc_id, doc_id) == 0) {
            rs->metas[i].deleted = 1u;
            rs->n_tombstones++;
            deleted_cnt++;
        }
    }
    for (size_t i = 0; i < rs->n_manifest; i++) {
        if (strcmp(rs->manifest[i].doc_id, doc_id) == 0) {
            if (i + 1u < rs->n_manifest) {
                rs->manifest[i] = rs->manifest[rs->n_manifest - 1u];
            }
            rs->n_manifest--;
            rs->meta_dirty = true;
            break;
        }
    }
    if (deleted_cnt > 0) rs->meta_dirty = true;
    pthread_rwlock_unlock(&rs->lock);
    return deleted_cnt;
}

static bool idx_dir_should_skip(const char *name) {
    static const char *const SKIP[] = {
        ".", "..", ".git", ".hg", ".svn", ".tripi-recall", "build", "build-san",
        "vendor", "node_modules", "__pycache__", ".venv", "venv", "dist", "target",
        ".cache", ".pytest_cache"
    };
    for (size_t i = 0; i < sizeof(SKIP) / sizeof(SKIP[0]); i++) {
        if (strcmp(name, SKIP[i]) == 0) return true;
    }
    return false;
}

static bool idx_ext_is_binary(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return false;
    static const char *const BIN[] = {
        ".o", ".a", ".so", ".dylib", ".dll", ".exe", ".spv", ".gguf", ".bin",
        ".tnpu", ".tstream", ".ttrans", ".safetensors", ".pt", ".pth", ".onnx",
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".pdf",
        ".mp4", ".mkv", ".mov", ".avi", ".webm", ".ivf", ".h264", ".h265", ".hevc",
        ".mp3", ".wav", ".flac", ".ogg", ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst",
        ".7z", ".wasm", ".pyc", ".class", ".jar", ".sqlite", ".db", ".mdb", ".npz"
    };
    for (size_t i = 0; i < sizeof(BIN) / sizeof(BIN[0]); i++) {
        if (strcasecmp(dot, BIN[i]) == 0) return true;
    }
    return false;
}

static bool idx_buf_looks_binary(const uint8_t *buf, size_t len) {
    size_t check = (len < 4096u) ? len : 4096u;
    size_t ctrl = 0;
    for (size_t i = 0; i < check; i++) {
        uint8_t c = buf[i];
        if (c == 0) return true;
        if (c < 0x09u || (c > 0x0Du && c < 0x20u)) ctrl++;
    }
    return (check > 64u && ctrl * 10u > check);
}

typedef struct {
    TriPiRecallStore      *rs;
    const TriPiTokenizer  *tok;
    TriPiPld              *pld;
    int                    chunk_chars;
    int                    overlap_chars;
    size_t                 max_file_bytes;
    bool                   incremental;
    bool                   verbose;
    TriPiRecallIndexStats *st;
    char                 **seen;
    size_t                 n_seen;
    size_t                 cap_seen;
} RecallIdxWalk;

static void idx_seen_add(RecallIdxWalk *w, const char *doc_id) {
    if (!w || !doc_id || !doc_id[0]) return;
    if (w->n_seen >= w->cap_seen) {
        size_t nc = w->cap_seen ? (w->cap_seen * 2u) : 128u;
        char **ns = (char **)realloc(w->seen, nc * sizeof(char *));
        if (!ns) return;
        w->seen     = ns;
        w->cap_seen = nc;
    }
    char *cp = strdup(doc_id);
    if (cp) w->seen[w->n_seen++] = cp;
}

static bool idx_manifest_lookup_copy(TriPiRecallStore *rs, const char *doc_id, FileManifestEntry *out) {
    bool found = false;
    pthread_rwlock_rdlock(&rs->lock);
    for (size_t i = 0; i < rs->n_manifest; i++) {
        if (strcmp(rs->manifest[i].doc_id, doc_id) == 0) {
            if (out) *out = rs->manifest[i];
            found = true;
            break;
        }
    }
    pthread_rwlock_unlock(&rs->lock);
    return found;
}

static void idx_manifest_upsert(TriPiRecallStore *rs, const char *doc_id,
                                int64_t mtime_sec, int64_t file_size, const char sha[TRIPI_SHA256_HEX]) {
    pthread_rwlock_wrlock(&rs->lock);
    for (size_t i = 0; i < rs->n_manifest; i++) {
        if (strcmp(rs->manifest[i].doc_id, doc_id) == 0) {
            rs->manifest[i].mtime_sec = mtime_sec;
            rs->manifest[i].file_size = file_size;
            memcpy(rs->manifest[i].sha256_hex, sha, TRIPI_SHA256_HEX);
            rs->meta_dirty = true;
            pthread_rwlock_unlock(&rs->lock);
            return;
        }
    }
    if (rs->n_manifest >= rs->cap_manifest) {
        size_t nc = rs->cap_manifest ? (rs->cap_manifest * 2u) : 64u;
        FileManifestEntry *nm = (FileManifestEntry *)realloc(rs->manifest, nc * sizeof(FileManifestEntry));
        if (!nm) { pthread_rwlock_unlock(&rs->lock); return; }
        rs->manifest     = nm;
        rs->cap_manifest = nc;
    }
    FileManifestEntry *e = &rs->manifest[rs->n_manifest++];
    memset(e, 0, sizeof(*e));
    snprintf(e->doc_id, sizeof(e->doc_id), "%s", doc_id);
    e->mtime_sec = mtime_sec;
    e->file_size = file_size;
    memcpy(e->sha256_hex, sha, TRIPI_SHA256_HEX);
    rs->meta_dirty = true;
    pthread_rwlock_unlock(&rs->lock);
}

static void idx_one_file(RecallIdxWalk *w, const char *full_path, const char *rel_path) {
    w->st->files_scanned++;
    if (idx_ext_is_binary(full_path)) { w->st->files_skipped++; return; }

    struct stat st;
    if (stat(full_path, &st) != 0 || !S_ISREG(st.st_mode)) { w->st->files_skipped++; return; }
    if (st.st_size <= 0 || (size_t)st.st_size > w->max_file_bytes) { w->st->files_skipped++; return; }

    char doc_key[128];
    snprintf(doc_key, sizeof(doc_key), "%s", rel_path);
    idx_seen_add(w, doc_key);

    FileManifestEntry prev;
    bool had_prev = idx_manifest_lookup_copy(w->rs, doc_key, &prev);
    if (w->incremental && had_prev &&
        prev.mtime_sec == (int64_t)st.st_mtime && prev.file_size == (int64_t)st.st_size) {
        w->st->files_unchanged++;
        return;
    }

    FILE *fp = fopen(full_path, "rb");
    if (!fp) { w->st->files_skipped++; return; }
    size_t fsz = (size_t)st.st_size;
    char *buf = (char *)malloc(fsz + 1u);
    if (!buf) { fclose(fp); w->st->files_skipped++; return; }
    size_t nr = fread(buf, 1, fsz, fp);
    fclose(fp);
    if (nr == 0) { free(buf); w->st->files_skipped++; return; }
    buf[nr] = '\0';

    if (idx_buf_looks_binary((const uint8_t *)buf, nr)) {
        free(buf);
        w->st->files_skipped++;
        return;
    }

    char sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(buf, nr, sha);
    if (w->incremental && had_prev && strcmp(prev.sha256_hex, sha) == 0) {
        idx_manifest_upsert(w->rs, doc_key, (int64_t)st.st_mtime, (int64_t)st.st_size, sha);
        free(buf);
        w->st->files_unchanged++;
        return;
    }
    if (had_prev) {
        (void)tripi_recall_store_delete_doc(w->rs, doc_key);
    }

    int nc = tripi_recall_store_ingest_impl(
        w->rs, doc_key, buf, nr, w->tok, w->pld, w->chunk_chars, w->overlap_chars, false);
    free(buf);
    if (nc > 0) {
        idx_manifest_upsert(w->rs, doc_key, (int64_t)st.st_mtime, (int64_t)st.st_size, sha);
        w->st->files_indexed++;
        w->st->chunks_indexed += (uint64_t)nc;
        w->st->bytes_indexed  += (uint64_t)nr;
        if (w->verbose) {
            fprintf(stderr, "[tripi-index] %s (%zu bytes -> %d chunks)\n", doc_key, nr, nc);
        }
    } else {
        w->st->files_skipped++;
    }
}

static void idx_walk_dir(RecallIdxWalk *w, const char *root, const char *sub) {
    char dir_path[2048];
    if (sub && sub[0]) snprintf(dir_path, sizeof(dir_path), "%s/%s", root, sub);
    else               snprintf(dir_path, sizeof(dir_path), "%s", root);

    DIR *d = opendir(dir_path);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (idx_dir_should_skip(ent->d_name)) continue;
        char full[2400], rel[1400];
        int fl = snprintf(full, sizeof(full), "%s/%s", dir_path, ent->d_name);
        if (fl <= 0 || (size_t)fl >= sizeof(full)) continue;
        int rl = (sub && sub[0])
               ? snprintf(rel, sizeof(rel), "%s/%s", sub, ent->d_name)
               : snprintf(rel, sizeof(rel), "%s", ent->d_name);
        if (rl <= 0 || (size_t)rl >= sizeof(rel)) continue;

        struct stat st;
        if (lstat(full, &st) != 0 || S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            idx_walk_dir(w, root, rel);
        } else if (S_ISREG(st.st_mode)) {
            idx_one_file(w, full, rel);
        }
    }
    closedir(d);
}

int tripi_recall_store_index_path(
    TriPiRecallStore *rs,
    const char *path,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    int chunk_chars,
    int overlap_chars,
    size_t max_file_bytes,
    bool incremental,
    bool prune_missing,
    bool verbose,
    TriPiRecallIndexStats *out_stats
) {
    if (!rs || !path || !path[0]) return -1;
    struct stat st;
    if (stat(path, &st) != 0) return -1;

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    TriPiRecallIndexStats local_st;
    memset(&local_st, 0, sizeof(local_st));

    RecallIdxWalk w;
    memset(&w, 0, sizeof(w));
    w.rs             = rs;
    w.tok            = tok_opt;
    w.pld            = pld_opt;
    w.chunk_chars    = (chunk_chars > 0) ? chunk_chars : 1200;
    w.overlap_chars  = (overlap_chars >= 0) ? overlap_chars : 200;
    w.max_file_bytes = max_file_bytes ? max_file_bytes : (1024u * 1024u);
    w.incremental    = incremental;
    w.verbose        = verbose;
    w.st             = &local_st;

    bool is_dir = S_ISDIR(st.st_mode);
    if (is_dir) {
        idx_walk_dir(&w, path, "");
    } else if (S_ISREG(st.st_mode)) {
        const char *base = strrchr(path, '/');
        idx_one_file(&w, path, base ? (base + 1) : path);
    } else {
        return -1;
    }

    if (is_dir && incremental && prune_missing) {
        /* Collect missing manifest entries under rdlock, then delete */
        char **to_del = NULL;
        size_t n_del = 0;
        pthread_rwlock_rdlock(&rs->lock);
        if (rs->n_manifest > 0) {
            to_del = (char **)malloc(rs->n_manifest * sizeof(char *));
            if (to_del) {
                for (size_t i = 0; i < rs->n_manifest; i++) {
                    bool found = false;
                    for (size_t j = 0; j < w.n_seen; j++) {
                        if (strcmp(rs->manifest[i].doc_id, w.seen[j]) == 0) { found = true; break; }
                    }
                    if (!found) {
                        char *cp = strdup(rs->manifest[i].doc_id);
                        if (cp) to_del[n_del++] = cp;
                    }
                }
            }
        }
        pthread_rwlock_unlock(&rs->lock);
        for (size_t i = 0; i < n_del; i++) {
            (void)tripi_recall_store_delete_doc(rs, to_del[i]);
            local_st.files_deleted++;
            free(to_del[i]);
        }
        free(to_del);
    }

    for (size_t i = 0; i < w.n_seen; i++) free(w.seen[i]);
    free(w.seen);

    (void)tripi_recall_store_sync(rs);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    local_st.elapsed_ms = ((double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9) * 1e3;
    if (out_stats) *out_stats = local_st;
    return 0;
}

static bool mem_contains_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen);

static bool is_recall_stopword(const char *s, size_t len) {
    static const char *const STOPS[] = {
        "the", "and", "for", "with", "from", "how", "does", "what", "which", "where",
        "when", "that", "this", "into", "are", "was", "were", "can", "not", "its",
        "after", "before", "using", "without", "about", "have", "has", "had", "will",
        "should", "would", "could", "there", "their", "them", "they", "been", "being",
        "only", "also", "than", "then", "each", "some", "such", "all", "any", "but",
        "use", "used", "uses", "check", "find", "show", "give", "tell", "list",
        "summarize", "explain", "describe", "helper", "function", "code", "source",
        "context", "padding", "valid",
        "one", "two", "you", "your", "our", "out", "now", "who", "why",
        "say", "please", "thanks", "thank", "hello", "hey"
    };
    if (len < 2u || len > 12u) return false;
    char low[16];
    for (size_t i = 0; i < len; i++) low[i] = (char)tolower((unsigned char)s[i]);
    low[len] = '\0';
    for (size_t i = 0; i < sizeof(STOPS) / sizeof(STOPS[0]); i++) {
        if (strcmp(low, STOPS[i]) == 0) return true;
    }
    return false;
}

static bool is_filename_tok(const char *p, size_t l) {
    if (!p || l < 4u) return false;
    size_t last_dot = 0;
    bool has_dot = false;
    for (size_t i = 0; i < l; i++) {
        if (p[i] == '.') { last_dot = i; has_dot = true; }
    }
    if (!has_dot || last_dot < 2u || last_dot + 1u >= l) return false;
    size_t ext_len = l - (last_dot + 1u);
    if (ext_len < 1u || ext_len > 5u) return false;
    for (size_t i = last_dot + 1u; i < l; i++) {
        if (!isalpha((unsigned char)p[i])) return false;
    }
    return true;
}

static bool is_ident_like_tok(const char *p, size_t l) {
    if (!p || l < 4u) return false;
    bool has_up = false, has_lo = false;
    for (size_t i = 0; i < l; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c == '_' || c == '-' || isdigit(c)) return true;
        if (c >= 'A' && c <= 'Z') has_up = true;
        else if (c >= 'a' && c <= 'z') has_lo = true;
    }
    return (has_up && has_lo && l >= 6u);
}

static size_t pick_fm_pattern(const TriPiRecallStore *rs, const char *q, size_t qlen, char *out, size_t cap) {
    int      best_tier = -1;
    uint32_t best_df   = UINT32_MAX;
    size_t   best_len  = 0;
    const char *best_p = NULL;

    size_t i = 0;
    while (i < qlen) {
        while (i < qlen && !(isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-' || q[i] == '.')) i++;
        size_t s = i;
        while (i < qlen && (isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-' || q[i] == '.')) i++;
        size_t e = i;
        while (s < e && (q[s] == '.' || q[s] == '-')) s++;
        while (e > s && (q[e - 1u] == '.' || q[e - 1u] == '-')) e--;
        size_t l = e - s;
        if (l < 6u) continue;
        if (is_filename_tok(q + s, l)) continue;

        bool has_under = false, has_hyphen = false, has_digit = false;
        for (size_t k = s; k < e; k++) {
            if (q[k] == '_') has_under = true;
            else if (q[k] == '-') has_hyphen = true;
            else if (isdigit((unsigned char)q[k])) has_digit = true;
        }
        if (!has_under && !has_hyphen && !has_digit) continue;

        uint32_t df = has_hyphen ? 0u : df_lookup_raw(rs, q + s, l);
        int tier = (df > 0u) ? 2 : (has_hyphen ? 1 : 0);

        bool better = false;
        if (tier > best_tier) {
            better = true;
        } else if (tier == best_tier) {
            if (tier == 2) {
                if (df < best_df || (df == best_df && l > best_len)) better = true;
            } else {
                if (l > best_len) better = true;
            }
        }
        if (better) {
            best_tier = tier;
            best_df   = df;
            best_len  = l;
            best_p    = q + s;
        }
    }
    if (!best_p || best_len == 0u) return 0;
    if (best_len >= cap) best_len = cap - 1u;
    memcpy(out, best_p, best_len);
    out[best_len] = '\0';
    return best_len;
}

static bool mem_contains_word_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)ndl[j])) j++;
        if (j == nlen) {
            bool left_ok  = (i == 0u) || !(isalnum((unsigned char)hay[i - 1u]) || hay[i - 1u] == '_');
            bool right_ok = (i + nlen == hlen) || !(isalnum((unsigned char)hay[i + nlen]) || hay[i + nlen] == '_');
            if (left_ok && right_ok) return true;
        }
    }
    return false;
}

static bool mem_contains_subtok_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)ndl[j])) j++;
        if (j == nlen) {
            bool left_ok = (i == 0u) || !isalpha((unsigned char)hay[i - 1u]) ||
                           (islower((unsigned char)hay[i - 1u]) && isupper((unsigned char)hay[i]));
            bool right_ok = (i + nlen == hlen) || !isalpha((unsigned char)hay[i + nlen]) ||
                            (islower((unsigned char)hay[i + nlen - 1u]) && isupper((unsigned char)hay[i + nlen]));
            if (left_ok && right_ok) return true;
        }
    }
    return false;
}

static bool mem_contains_stem_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen < 5u) return false;
    for (size_t i = 0; i < nlen; i++) {
        if (!isalpha((unsigned char)ndl[i])) return false;
    }
    char last = (char)tolower((unsigned char)ndl[nlen - 1u]);
    char prev = (char)tolower((unsigned char)ndl[nlen - 2u]);
    if (last == 's' && prev != 's' && nlen - 1u >= 4u) {
        if (mem_contains_ci(hay, hlen, ndl, nlen - 1u)) return true;
    }
    if (nlen >= 6u && prev == 'e' && last == 'd') {
        if (mem_contains_ci(hay, hlen, ndl, nlen - 1u)) return true;
        if (mem_contains_ci(hay, hlen, ndl, nlen - 2u)) return true;
    }
    if (nlen >= 6u &&
        tolower((unsigned char)ndl[nlen - 3u]) == 'i' &&
        prev == 'n' && last == 'g') {
        size_t base = nlen - 3u;
        if (base >= 4u && mem_contains_ci(hay, hlen, ndl, base)) return true;
        if (base >= 5u && tolower((unsigned char)ndl[base - 1u]) == tolower((unsigned char)ndl[base - 2u])) {
            if (mem_contains_ci(hay, hlen, ndl, base - 1u)) return true;
        }
    }
    return false;
}

typedef struct {
    char   term[64];
    size_t len;
    double idf;
    bool   is_ident;
    bool   is_filename;
} RerankTerm;

static void rerank_add_term(RerankTerm *arr, int *n, int cap, const TriPiRecallStore *rs,
                            const char *s, size_t l, bool is_ident, bool is_filename, double scale) {
    if (!s || l < 2u || *n >= cap) return;
    if (l > 63u) l = 63u;
    if (!is_ident && !is_filename && is_recall_stopword(s, l)) return;
    char low[64];
    for (size_t i = 0; i < l; i++) low[i] = (char)tolower((unsigned char)s[i]);
    low[l] = '\0';
    for (int i = 0; i < *n; i++) {
        if (arr[i].len == l && memcmp(arr[i].term, low, l) == 0) return;
    }
    double idf = (rs && rs->df_total_chunks >= 4u)
               ? df_term_idf(rs, low, l)
               : (is_ident ? 3.5 : 1.5);
    RerankTerm *t = &arr[(*n)++];
    memcpy(t->term, low, l + 1u);
    t->len         = l;
    t->idf         = idf * scale;
    t->is_ident    = is_ident;
    t->is_filename = is_filename;
}

static void rerank_extract_subterms(const TriPiRecallStore *rs, const char *s, size_t l,
                                    RerankTerm *subs, int *n_subs, int cap) {
    bool has_under = false;
    bool has_hyphen = false;
    for (size_t i = 0; i < l; i++) {
        if (s[i] == '_') has_under = true;
        else if (s[i] == '-') has_hyphen = true;
    }
    if (has_under) {
        size_t p = 0;
        while (p < l) {
            while (p < l && s[p] == '_') p++;
            size_t ss = p;
            while (p < l && s[p] != '_') p++;
            size_t sl = p - ss;
            if (sl >= 3u && sl < l) {
                rerank_add_term(subs, n_subs, cap, rs, s + ss, sl, false, false, 0.45);
            }
        }
    } else if (has_hyphen) {
        size_t dash = 0;
        while (dash < l && s[dash] != '-') dash++;
        if (dash >= 2u && dash <= 6u && dash + 1u < l) {
            bool all_a = true, all_d = true;
            for (size_t k = 0; k < dash; k++) if (!isalpha((unsigned char)s[k])) all_a = false;
            for (size_t k = dash + 1u; k < l; k++) if (!isdigit((unsigned char)s[k])) all_d = false;
            size_t dlen = l - (dash + 1u);
            if (all_a && all_d && dlen >= 1u && dlen <= 3u) {
                char joined[12];
                memcpy(joined, s, dash);
                memcpy(joined + dash, s + dash + 1u, dlen);
                rerank_add_term(subs, n_subs, cap, rs, joined, dash + dlen, false, false, 0.75);
            }
        }
    } else if (l >= 4u) {
        bool has_up = false, has_lo = false;
        for (size_t i = 0; i < l; i++) {
            if (isupper((unsigned char)s[i])) has_up = true;
            else if (islower((unsigned char)s[i])) has_lo = true;
        }
        if (has_up && has_lo) {
            size_t ps = 0;
            for (size_t i = 1; i < l; i++) {
                bool split = false;
                if (isupper((unsigned char)s[i])) {
                    if (islower((unsigned char)s[i - 1u]) || isdigit((unsigned char)s[i - 1u])) {
                        split = true;
                    } else if (isupper((unsigned char)s[i - 1u]) && (i + 1u) < l && islower((unsigned char)s[i + 1u])) {
                        split = true;
                    }
                }
                if (split) {
                    if (i - ps >= 3u) rerank_add_term(subs, n_subs, cap, rs, s + ps, i - ps, false, false, 0.45);
                    ps = i;
                }
            }
            if (ps > 0u && l - ps >= 3u) {
                rerank_add_term(subs, n_subs, cap, rs, s + ps, l - ps, false, false, 0.45);
            }
        }
    }
}

typedef struct {
    int     orig_idx;
    int64_t chunk_id;
    double  score;
    int     matched_primary;
    uint8_t in_fm;
    int     sp_rank;
} RerankEntry;

static int cmp_rerank_entry(const void *a, const void *b) {
    const RerankEntry *ra = (const RerankEntry *)a;
    const RerankEntry *rb = (const RerankEntry *)b;
    if (ra->score != rb->score) return (ra->score > rb->score) ? -1 : 1;
    if (ra->matched_primary != rb->matched_primary) return (ra->matched_primary > rb->matched_primary) ? -1 : 1;
    if (ra->in_fm != rb->in_fm) return (ra->in_fm > rb->in_fm) ? -1 : 1;
    int spa = (ra->sp_rank >= 0) ? ra->sp_rank : INT32_MAX;
    int spb = (rb->sp_rank >= 0) ? rb->sp_rank : INT32_MAX;
    if (spa != spb) return (spa < spb) ? -1 : 1;
    if (ra->chunk_id != rb->chunk_id) return (ra->chunk_id < rb->chunk_id) ? -1 : 1;
    return (ra->orig_idx < rb->orig_idx) ? -1 : ((ra->orig_idx > rb->orig_idx) ? 1 : 0);
}

void tripi_recall_rerank_hits(
    const TriPiRecallStore *rs,
    const char *query, size_t query_len,
    TriPiRecallHit *hits,
    const uint8_t *in_fm_opt,
    const int *sp_rank_opt,
    int n_hits
) {
    if (!query || query_len == 0u || !hits || n_hits <= 0) return;

    RerankTerm prim[32];
    RerankTerm subs[32];
    int n_prim = 0;
    int n_subs = 0;

    size_t qi = 0;
    while (qi < query_len) {
        while (qi < query_len && !(isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                   query[qi] == '-' || query[qi] == '.')) qi++;
        size_t s = qi;
        while (qi < query_len && (isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                  query[qi] == '-' || query[qi] == '.')) qi++;
        size_t e = qi;
        while (s < e && (query[s] == '.' || query[s] == '-')) s++;
        while (e > s && (query[e - 1u] == '.' || query[e - 1u] == '-')) e--;
        size_t l = e - s;
        if (l < 2u) continue;
        bool is_fn = is_filename_tok(query + s, l);
        bool is_id = !is_fn && is_ident_like_tok(query + s, l);
        if (is_fn) {
            rerank_add_term(prim, &n_prim, 32, rs, query + s, l, false, true, 1.0);
            const char *dot = (const char *)memrchr(query + s, '.', l);
            if (dot && (size_t)(dot - (query + s)) >= 2u) {
                size_t sl = (size_t)(dot - (query + s));
                rerank_add_term(subs, &n_subs, 32, rs, query + s, sl, false, false, 0.45);
                rerank_extract_subterms(rs, query + s, sl, subs, &n_subs, 32);
            }
        } else {
            if (l >= 3u || is_id) {
                rerank_add_term(prim, &n_prim, 32, rs, query + s, l, is_id, false, 1.0);
            }
            rerank_extract_subterms(rs, query + s, l, subs, &n_subs, 32);
        }
    }

    int n_content_primary = 0;
    for (int t = 0; t < n_prim; t++) {
        if (!prim[t].is_filename) n_content_primary++;
    }

    RerankEntry *entries = (RerankEntry *)malloc((size_t)n_hits * sizeof(RerankEntry));
    TriPiRecallHit *tmp  = (TriPiRecallHit *)malloc((size_t)n_hits * sizeof(TriPiRecallHit));
    if (!entries || !tmp) {
        free(entries);
        free(tmp);
        return;
    }

    for (int i = 0; i < n_hits; i++) {
        const TriPiRecallHit *h = &hits[i];
        const char *body = h->text ? h->text : "";
        size_t body_len  = h->text ? h->text_len : 0u;
        if (body_len > 0u && body[0] == '[') {
            size_t scan = (body_len < 256u) ? body_len : 256u;
            const char *nl = (const char *)memchr(body, '\n', scan);
            if (nl) {
                body_len -= (size_t)(nl + 1 - body);
                body = nl + 1;
            }
        }

        double body_score = 0.0;
        int matched_primary = 0;
        int matched_ident = 0;
        int matched_subs = 0;
        size_t max_matched_prim_len = 0;
        for (int t = 0; t < n_prim; t++) {
            if (prim[t].is_filename) continue;
            if (mem_contains_word_ci(body, body_len, prim[t].term, prim[t].len)) {
                body_score += prim[t].idf * (prim[t].is_ident ? 1.4 : 1.0);
                matched_primary++;
                if (prim[t].is_ident) matched_ident++;
                if (prim[t].len > max_matched_prim_len) max_matched_prim_len = prim[t].len;
            } else if ((prim[t].len >= 5u
                            ? mem_contains_ci(body, body_len, prim[t].term, prim[t].len)
                            : mem_contains_subtok_ci(body, body_len, prim[t].term, prim[t].len)) ||
                       (!prim[t].is_ident && mem_contains_stem_ci(body, body_len, prim[t].term, prim[t].len))) {
                body_score += prim[t].idf * 0.55;
                matched_primary++;
                if (prim[t].is_ident) matched_ident++;
                if (prim[t].len > max_matched_prim_len) max_matched_prim_len = prim[t].len;
            }
        }
        for (int t = 0; t < n_subs; t++) {
            if (mem_contains_ci(body, body_len, subs[t].term, subs[t].len)) {
                body_score += subs[t].idf;
                matched_subs++;
            }
        }
        if (n_content_primary >= 2 && matched_primary >= 2) {
            body_score += 2.5 * ((double)matched_primary / (double)n_content_primary)
                        * log2((double)matched_primary + 1.0);
        }

        /* Body-gated doc_id / basename / sub-token boost */
        double doc_score = 0.0;
        if (h->doc_id[0]) {
            const char *base = strrchr(h->doc_id, '/');
            base = base ? (base + 1) : h->doc_id;
            size_t base_len = strlen(base);
            const char *dot = strrchr(base, '.');
            size_t stem_len = (dot && dot > base) ? (size_t)(dot - base) : base_len;

            bool exact_base = false;
            bool exact_stem = false;
            for (int t = 0; t < n_prim; t++) {
                if (!exact_base && prim[t].len == base_len &&
                    strncasecmp(base, prim[t].term, base_len) == 0) {
                    exact_base = true;
                }
                if (!exact_stem && prim[t].len == stem_len &&
                    strncasecmp(base, prim[t].term, stem_len) == 0) {
                    exact_stem = true;
                }
            }
            if (exact_base) doc_score += 3.0;
            else if (exact_stem) doc_score += 2.2;

            /* Distinct basename sub-token matches (len >= 4, non-stopword) */
            double sub_doc_bonus = 0.0;
            size_t p = 0;
            while (p < stem_len && sub_doc_bonus < 1.8) {
                while (p < stem_len && !(isalnum((unsigned char)base[p]))) p++;
                size_t ss = p;
                while (p < stem_len && isalnum((unsigned char)base[p])) p++;
                size_t sl = p - ss;
                if (sl < 4u || is_recall_stopword(base + ss, sl)) continue;
                bool hit_sub = false;
                for (int t = 0; t < n_prim && !hit_sub; t++) {
                    if (mem_contains_ci(prim[t].term, prim[t].len, base + ss, sl)) hit_sub = true;
                }
                for (int t = 0; t < n_subs && !hit_sub; t++) {
                    if (subs[t].len == sl && strncasecmp(subs[t].term, base + ss, sl) == 0) hit_sub = true;
                }
                if (hit_sub) sub_doc_bonus += 0.45;
            }
            if (sub_doc_bonus > 1.8) sub_doc_bonus = 1.8;
            doc_score += sub_doc_bonus;

            doc_score *= (body_score > 0.0) ? 1.0 : 0.4;
        }

        uint8_t is_fm = (in_fm_opt && in_fm_opt[i]) ? 1u : 0u;
        int spr = sp_rank_opt ? sp_rank_opt[i] : -1;
        double evidence = body_score + doc_score + (is_fm ? 1.5 : 0.0);
        double sp_prior = (spr >= 0) ? (20.0 / (10.0 + (double)spr)) : 0.0;
        double rel_score = evidence;
        if (!is_fm && matched_ident == 0 && doc_score <= 0.0 && matched_subs == 0 &&
            matched_primary <= 1 && (n_content_primary >= 2 || max_matched_prim_len <= 6u)) {
            rel_score *= 0.20;
            if (rel_score > 2.0) rel_score = 2.0;
        }
        hits[i].relevance_score = rel_score;

        entries[i].orig_idx        = i;
        entries[i].chunk_id        = h->chunk_id;
        entries[i].score           = evidence + sp_prior;
        entries[i].matched_primary = matched_primary;
        entries[i].in_fm           = is_fm;
        entries[i].sp_rank         = spr;
    }

    if (n_hits > 1) {
        qsort(entries, (size_t)n_hits, sizeof(RerankEntry), cmp_rerank_entry);
        for (int i = 0; i < n_hits; i++) tmp[i] = hits[entries[i].orig_idx];
        memcpy(hits, tmp, (size_t)n_hits * sizeof(TriPiRecallHit));
    }
    free(entries);
    free(tmp);
}

static void populate_hit_from_raw(
    const TriPiRecallStore *rs,
    const tripi_recall_raw_result_t *res,
    size_t idx,
    TriPiRecallHit *dst
) {
    memset(dst, 0, sizeof(*dst));
    dst->chunk_id  = res->chunk_ids[idx];
    dst->pos_start = res->pos_starts[idx];
    dst->pos_end   = res->pos_ends[idx];

    size_t tl = (size_t)res->text_lens[idx];
    dst->text = (char *)malloc(tl + 1u);
    if (dst->text) {
        if (tl > 0) memcpy(dst->text, res->text_buf + res->text_offs[idx], tl);
        dst->text[tl] = '\0';
        dst->text_len = tl;
    }

    const ChunkMeta *cm = meta_find(rs, dst->chunk_id);
    if (cm) {
        snprintf(dst->doc_id, sizeof(dst->doc_id), "%s", cm->doc_id);
        dst->src_byte_start = cm->src_byte_start;
        dst->src_byte_end   = cm->src_byte_end;
        dst->src_char_start = cm->src_char_start;
        dst->src_char_end   = cm->src_char_end;
        dst->src_line_start = cm->src_line_start;
        dst->src_line_end   = cm->src_line_end;
    } else if (dst->text && dst->text_len > 0u) {
        int32_t ls = 0, le = 0;
        if (tripi_recall_parse_chunk_header(dst->text, dst->text_len,
                                            dst->doc_id, sizeof(dst->doc_id), &ls, &le)) {
            dst->src_line_start = ls;
            dst->src_line_end   = le;
        }
    }

    size_t kl = (size_t)res->tok_lens[idx];
    if (kl > 0 && res->tok_buf) {
        dst->token_ids = (int32_t *)malloc(kl * sizeof(int32_t));
        if (dst->token_ids) {
            for (size_t j = 0; j < kl; j++) {
                dst->token_ids[j] = (int32_t)res->tok_buf[res->tok_offs[idx] + j];
            }
            dst->n_tokens = (int32_t)kl;
        }
    }
}

int tripi_recall_store_query(
    TriPiRecallStore *rs,
    const char *query,
    size_t query_len,
    int top_k,
    bool allow_fm,
    TriPiRecallHit **out_hits,
    int *out_n_hits
) {
    if (!rs || !query || query_len == 0 || !out_hits || !out_n_hits) return -1;
    *out_hits   = NULL;
    *out_n_hits = 0;
    if (top_k <= 0) top_k = 4;

    size_t cand_k = (size_t)top_k * 8u;
    if (cand_k < 32u) cand_k = 32u;
    if (cand_k > 64u) cand_k = 64u;
    if (cand_k < (size_t)top_k) cand_k = (size_t)top_k;

    pthread_rwlock_rdlock(&rs->lock);
    if (rs->n_tombstones > 0u) {
        size_t pad = (rs->n_tombstones < 64u) ? rs->n_tombstones : 64u;
        cand_k += pad;
        if (cand_k > 128u) cand_k = 128u;
    }

    char fm_pat[128];
    fm_pat[0] = '\0';
    size_t fm_len = allow_fm ? pick_fm_pattern(rs, query, query_len, fm_pat, sizeof(fm_pat)) : 0u;

    /* Count extra query signals beyond fm_pat to decide whether to fuse Sparse/Hybrid with FM */
    int other_ident_or_file = 0;
    int other_content_words = 0;
    if (fm_len > 0u) {
        size_t qi = 0;
        while (qi < query_len) {
            while (qi < query_len && !(isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                       query[qi] == '-' || query[qi] == '.')) qi++;
            size_t s = qi;
            while (qi < query_len && (isalnum((unsigned char)query[qi]) || query[qi] == '_' ||
                                      query[qi] == '-' || query[qi] == '.')) qi++;
            size_t e = qi;
            while (s < e && (query[s] == '.' || query[s] == '-')) s++;
            while (e > s && (query[e - 1u] == '.' || query[e - 1u] == '-')) e--;
            size_t l = e - s;
            if (l < 3u) continue;
            if (l == fm_len && strncasecmp(query + s, fm_pat, fm_len) == 0) continue;
            if (is_filename_tok(query + s, l) || is_ident_like_tok(query + s, l)) {
                other_ident_or_file++;
                other_content_words++;
            } else if (!is_recall_stopword(query + s, l)) {
                other_content_words++;
            }
        }
    }

    tripi_recall_raw_result_t *fm_res = NULL;
    tripi_recall_raw_result_t *sp_res = NULL;

    if (fm_len > 0u) {
        fm_res = rs->tr_query_ex(
            rs->tr_ctx, rs->tbl, 1, 0,
            (const uint8_t *)query, query_len,
            (const uint8_t *)fm_pat, fm_len,
            NULL, 0, cand_k, -1,
            1.0, 0.0, 60, 1, 0
        );
    }

    bool need_sparse = (fm_len == 0u) || (!fm_res) || (fm_res->count == 0u) ||
                       (fm_res->count >= cand_k) || (other_ident_or_file >= 1) ||
                       (other_content_words >= 2);
    if (need_sparse) {
        float *qemb = NULL;
        int mode = 0;
        double ann_w = 0.0;
        if (rs->embed_dim > 0) {
            qemb = (float *)malloc((size_t)rs->embed_dim * sizeof(float));
            if (qemb) {
                recall_compute_embed(rs, query, query_len, qemb);
                mode  = 3; /* Hybrid Sparse BM25 + Native Rust HNSW Dense ANN via RRF */
                ann_w = 0.6;
            }
        }
        sp_res = rs->tr_query_ex(
            rs->tr_ctx, rs->tbl, mode, 0,
            (const uint8_t *)query, query_len,
            NULL, 0,
            qemb, qemb ? (size_t)rs->embed_dim : 0, cand_k, -1,
            1.0, ann_w, 60, 1, 0
        );
        free(qemb);
    }

    size_t fm_cnt = fm_res ? fm_res->count : 0u;
    size_t sp_cnt = sp_res ? sp_res->count : 0u;
    if (!fm_res && !sp_res) {
        pthread_rwlock_unlock(&rs->lock);
        return -1;
    }
    if (fm_cnt == 0u && sp_cnt == 0u) {
        if (fm_res) rs->tr_res_free(fm_res);
        if (sp_res) rs->tr_res_free(sp_res);
        pthread_rwlock_unlock(&rs->lock);
        return 0;
    }

    size_t max_cand = fm_cnt + sp_cnt;
    TriPiRecallHit *cands = (TriPiRecallHit *)calloc(max_cand, sizeof(TriPiRecallHit));
    uint8_t *in_fm        = (uint8_t *)calloc(max_cand, sizeof(uint8_t));
    int     *sp_rank      = (int *)malloc(max_cand * sizeof(int));
    if (!cands || !in_fm || !sp_rank) {
        free(cands); free(in_fm); free(sp_rank);
        if (fm_res) rs->tr_res_free(fm_res);
        if (sp_res) rs->tr_res_free(sp_res);
        pthread_rwlock_unlock(&rs->lock);
        return -1;
    }

    size_t n_cand = 0;
    for (size_t i = 0; i < fm_cnt; i++) {
        int64_t cid = fm_res->chunk_ids[i];
        if (meta_is_deleted(rs, cid)) continue;
        bool dup = false;
        for (size_t j = 0; j < n_cand; j++) {
            if (cands[j].chunk_id == cid) { in_fm[j] = 1u; dup = true; break; }
        }
        if (!dup) {
            populate_hit_from_raw(rs, fm_res, i, &cands[n_cand]);
            in_fm[n_cand]   = 1u;
            sp_rank[n_cand] = -1;
            n_cand++;
        }
    }
    for (size_t i = 0; i < sp_cnt; i++) {
        int64_t cid = sp_res->chunk_ids[i];
        if (meta_is_deleted(rs, cid)) continue;
        bool dup = false;
        for (size_t j = 0; j < n_cand; j++) {
            if (cands[j].chunk_id == cid) {
                if (sp_rank[j] < 0) sp_rank[j] = (int)i;
                dup = true;
                break;
            }
        }
        if (!dup) {
            populate_hit_from_raw(rs, sp_res, i, &cands[n_cand]);
            in_fm[n_cand]   = 0u;
            sp_rank[n_cand] = (int)i;
            n_cand++;
        }
    }

    if (n_cand >= 1u) {
        tripi_recall_rerank_hits(rs, query, query_len, cands, in_fm, sp_rank, (int)n_cand);
    }

    pthread_rwlock_unlock(&rs->lock);
    if (fm_res) rs->tr_res_free(fm_res);
    if (sp_res) rs->tr_res_free(sp_res);
    free(in_fm);
    free(sp_rank);

    size_t keep = (n_cand < (size_t)top_k) ? n_cand : (size_t)top_k;
    for (size_t i = keep; i < n_cand; i++) {
        free(cands[i].text);
        free(cands[i].token_ids);
    }

    *out_hits   = cands;
    *out_n_hits = (int)keep;
    return 0;
}

void tripi_recall_hits_free(TriPiRecallHit *hits, int n_hits) {
    if (!hits) return;
    for (int i = 0; i < n_hits; i++) {
        free(hits[i].text);
        free(hits[i].token_ids);
    }
    free(hits);
}

/* ============================================================================
 * 5. Coordinate Stitching & Corpus-IDF Distillation
 * ============================================================================ */
typedef struct {
    const TriPiRecallHit *hit;
    int orig_idx;
} HitRef;

static int cmp_hit_coord(const void *a, const void *b) {
    const HitRef *ra = (const HitRef *)a;
    const HitRef *rb = (const HitRef *)b;
    const TriPiRecallHit *ha = ra->hit;
    const TriPiRecallHit *hb = rb->hit;
    int dc = strcmp(ha->doc_id, hb->doc_id);
    if (dc != 0) return dc;
    if (ha->src_byte_start != hb->src_byte_start) return (ha->src_byte_start < hb->src_byte_start) ? -1 : 1;
    if (ha->pos_start != hb->pos_start) return (ha->pos_start < hb->pos_start) ? -1 : 1;
    return (ra->orig_idx < rb->orig_idx) ? -1 : ((ra->orig_idx > rb->orig_idx) ? 1 : 0);
}

static int cmp_span_rank(const void *a, const void *b) {
    const TriPiRecallSpan *sa = (const TriPiRecallSpan *)a;
    const TriPiRecallSpan *sb = (const TriPiRecallSpan *)b;
    if (sa->best_rank != sb->best_rank) return (sa->best_rank < sb->best_rank) ? -1 : 1;
    if (sa->idf_score != sb->idf_score) return (sa->idf_score > sb->idf_score) ? -1 : 1;
    if (sa->hit_count != sb->hit_count) return (sa->hit_count > sb->hit_count) ? -1 : 1;
    int dc = strcmp(sa->doc_id, sb->doc_id);
    if (dc != 0) return dc;
    if (sa->src_byte_start != sb->src_byte_start) return (sa->src_byte_start < sb->src_byte_start) ? -1 : 1;
    return (sa->pos_start < sb->pos_start) ? -1 : ((sa->pos_start > sb->pos_start) ? 1 : 0);
}

static bool mem_contains_ci(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0 || nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; i++) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)ndl[j])) j++;
        if (j == nlen) return true;
    }
    return false;
}

static double score_text_idf(const TriPiRecallStore *rs, const char *q, size_t qlen,
                             const char *txt, size_t tlen) {
    if (!txt || tlen == 0) return 0.0;
    double score = 0.0;
    size_t i = 0;
    while (i < qlen) {
        while (i < qlen && !(isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-')) i++;
        size_t s = i;
        while (i < qlen && (isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-')) i++;
        size_t wl = i - s;
        if (wl >= 3u) {
            if (wl > 63u) wl = 63u;
            if (mem_contains_ci(txt, tlen, q + s, wl)) {
                score += df_term_idf(rs, q + s, wl);
            }
        }
    }
    return score;
}

int tripi_recall_stitch_and_distill(
    TriPiRecallStore *rs,
    const char *query,
    size_t query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t max_chars,
    TriPiRecallSpan **out_spans,
    int *out_n_spans
) {
    if (!out_spans || !out_n_spans) return -1;
    *out_spans   = NULL;
    *out_n_spans = 0;
    if (!hits || n_hits <= 0) return 0;
    if (max_chars == 0) max_chars = 6000u;

    HitRef *refs = (HitRef *)malloc((size_t)n_hits * sizeof(HitRef));
    if (!refs) return -1;
    for (int i = 0; i < n_hits; i++) { refs[i].hit = &hits[i]; refs[i].orig_idx = i; }
    qsort(refs, (size_t)n_hits, sizeof(HitRef), cmp_hit_coord);

    TriPiRecallSpan *spans = (TriPiRecallSpan *)calloc((size_t)n_hits, sizeof(TriPiRecallSpan));
    if (!spans) { free(refs); return -1; }
    int ns = 0;

    if (rs) pthread_rwlock_rdlock(&rs->lock);
    for (int i = 0; i < n_hits; i++) {
        const TriPiRecallHit *h = refs[i].hit;
        if (!h->text || h->text_len == 0) continue;
        bool merge = false;
        if (ns > 0) {
            TriPiRecallSpan *prev = &spans[ns - 1];
            if (strcmp(prev->doc_id, h->doc_id) == 0 && prev->src_byte_end > 0 && h->src_byte_start > 0 &&
                h->src_byte_start <= prev->src_byte_end + 64) {
                merge = true;
            }
        }
        if (merge) {
            TriPiRecallSpan *prev = &spans[ns - 1];
            /* Strip redundant header line and overlapping byte prefix cleanly on UTF-8 boundary */
            const char *add = h->text;
            size_t add_len  = h->text_len;
            if (add[0] == '[') {
                const char *nl = memchr(add, '\n', add_len);
                if (nl) { add_len -= (size_t)(nl + 1 - add); add = nl + 1; }
            }
            if (h->src_byte_start < prev->src_byte_end) {
                size_t ov = (size_t)(prev->src_byte_end - h->src_byte_start);
                if (ov < add_len) {
                    ov = tripi_utf8_snap_boundary(add, add_len, ov);
                    add += ov;
                    add_len -= ov;
                } else {
                    add_len = 0;
                }
            }
            if (add_len > 0) {
                char *nb = (char *)realloc(prev->text, prev->text_len + add_len + 2u);
                if (nb) {
                    memcpy(nb + prev->text_len, add, add_len);
                    prev->text_len += add_len;
                    nb[prev->text_len] = '\0';
                    prev->text = nb;
                }
            }
            if (h->pos_end > prev->pos_end)               prev->pos_end        = h->pos_end;
            if (h->src_byte_end > prev->src_byte_end)     prev->src_byte_end   = h->src_byte_end;
            if (h->src_char_end > prev->src_char_end)     prev->src_char_end   = h->src_char_end;
            if (h->src_line_end > prev->src_line_end)     prev->src_line_end   = h->src_line_end;
            prev->idf_score += score_text_idf(rs, query, query_len, h->text, h->text_len);
            if (refs[i].orig_idx < prev->best_rank)       prev->best_rank      = refs[i].orig_idx;
            prev->hit_count++;
        } else {
            TriPiRecallSpan *sp = &spans[ns++];
            snprintf(sp->doc_id, sizeof(sp->doc_id), "%s", h->doc_id);
            sp->pos_start      = h->pos_start;
            sp->pos_end        = h->pos_end;
            sp->src_byte_start = h->src_byte_start;
            sp->src_byte_end   = h->src_byte_end;
            sp->src_char_start = h->src_char_start;
            sp->src_char_end   = h->src_char_end;
            sp->src_line_start = h->src_line_start;
            sp->src_line_end   = h->src_line_end;
            sp->text = (char *)malloc(h->text_len + 1u);
            if (sp->text) {
                memcpy(sp->text, h->text, h->text_len);
                sp->text[h->text_len] = '\0';
                sp->text_len = h->text_len;
            }
            sp->idf_score = score_text_idf(rs, query, query_len, h->text, h->text_len);
            sp->best_rank = refs[i].orig_idx;
            sp->hit_count = 1;
        }
    }

    /* Restore retrieval rank + corroboration order after temporary coordinate stitching */
    if (ns > 1) {
        qsort(spans, (size_t)ns, sizeof(TriPiRecallSpan), cmp_span_rank);
    }

    /* Relevance-weighted packing + non-aborting Corpus-IDF distillation (strict <= max_chars) */
    size_t total_chars = 0;
    for (int i = 0; i < ns; i++) total_chars += spans[i].text_len;
    if (total_chars > max_chars && ns > 0) {
        size_t rem = max_chars;
        int kept_ns = 0;
        for (int i = 0; i < ns; i++) {
            TriPiRecallSpan *sp = &spans[i];
            if (!sp->text || sp->text_len == 0 || rem == 0 || (i > 0 && rem < 16u)) {
                free(sp->text);
                sp->text = NULL;
                sp->text_len = 0;
                continue;
            }
            /* Rank-weighted share over the spans that can be meaningfully funded */
            int max_funded = (int)(rem / 64u);
            if (max_funded < 1) max_funded = 1;
            int end_k = (i + max_funded < ns) ? (i + max_funded) : ns;
            double w_self = 1.0 / (double)(i + 1);
            double w_sum  = 0.0;
            for (int k = i; k < end_k; k++) {
                w_sum += 1.0 / (double)(k + 1);
            }
            size_t span_budget = (w_sum > 0.0) ? (size_t)((double)rem * (w_self / w_sum)) : rem;
            if (span_budget == 0) span_budget = 1u;
            if (span_budget > rem) span_budget = rem;

            if (sp->text_len > span_budget) {
                /* Score lines by IDF and retain highest-IDF lines that fit, preserving doc order */
                size_t cap_l = 128, nl = 0;
                const char **ls = (const char **)malloc(cap_l * sizeof(const char *));
                size_t *ll = (size_t *)malloc(cap_l * sizeof(size_t));
                double *sc = (double *)malloc(cap_l * sizeof(double));
                bool oom = (!ls || !ll || !sc);
                if (!oom) {
                    const char *p = sp->text, *end = sp->text + sp->text_len;
                    while (p < end) {
                        const char *e = memchr(p, '\n', (size_t)(end - p));
                        size_t l = e ? (size_t)(e - p + 1) : (size_t)(end - p);
                        if (nl >= cap_l) {
                            size_t ncap = cap_l * 2u;
                            const char **nls = (const char **)realloc(ls, ncap * sizeof(const char *));
                            if (!nls) { oom = true; break; }
                            ls = nls;
                            size_t *nll = (size_t *)realloc(ll, ncap * sizeof(size_t));
                            if (!nll) { oom = true; break; }
                            ll = nll;
                            double *nsc = (double *)realloc(sc, ncap * sizeof(double));
                            if (!nsc) { oom = true; break; }
                            sc = nsc;
                            cap_l = ncap;
                        }
                        ls[nl] = p; ll[nl] = l;
                        sc[nl] = (nl == 0 && p[0] == '[') ? 1e6 : score_text_idf(rs, query, query_len, p, l);
                        nl++;
                        p += l;
                    }
                }
                uint8_t *state = (!oom && nl > 0) ? (uint8_t *)calloc(nl, sizeof(uint8_t)) : NULL;
                if (state) {
                    size_t used = 0;
                    for (;;) {
                        int best = -1; double bv = -1.0;
                        for (size_t j = 0; j < nl; j++) {
                            if (state[j] == 0 && sc[j] > bv) { bv = sc[j]; best = (int)j; }
                        }
                        if (best < 0) break;
                        if (used + ll[best] > span_budget) {
                            state[best] = 2; /* skip oversized line and continue checking smaller lines */
                            continue;
                        }
                        state[best] = 1;
                        used += ll[best];
                    }
                    if (used > 0) {
                        char *dist = (char *)malloc(used + 1u);
                        if (dist) {
                            size_t o = 0;
                            for (size_t j = 0; j < nl; j++) {
                                if (state[j] == 1) { memcpy(dist + o, ls[j], ll[j]); o += ll[j]; }
                            }
                            dist[o] = '\0';
                            free(sp->text);
                            sp->text     = dist;
                            sp->text_len = o;
                        } else {
                            oom = true;
                        }
                    } else {
                        /* No single line fit: UTF-8-snap-truncate the highest-IDF line */
                        size_t best_j = 0;
                        double bv = sc[0];
                        for (size_t j = 1; j < nl; j++) {
                            if (sc[j] > bv) { bv = sc[j]; best_j = j; }
                        }
                        size_t cut = tripi_utf8_snap_boundary(ls[best_j], ll[best_j], span_budget);
                        if (cut > 0) {
                            char *dist = (char *)malloc(cut + 1u);
                            if (dist) {
                                memcpy(dist, ls[best_j], cut);
                                dist[cut] = '\0';
                                free(sp->text);
                                sp->text     = dist;
                                sp->text_len = cut;
                            } else {
                                oom = true;
                            }
                        } else {
                            free(sp->text);
                            sp->text     = NULL;
                            sp->text_len = 0;
                        }
                    }
                    free(state);
                } else {
                    oom = true;
                }
                free(ls); free(ll); free(sc);
                /* Fallback on OOM: enforce span_budget in-place on UTF-8 boundary */
                if (oom && sp->text && sp->text_len > span_budget) {
                    size_t cut = tripi_utf8_snap_boundary(sp->text, sp->text_len, span_budget);
                    sp->text[cut] = '\0';
                    sp->text_len  = cut;
                    if (cut == 0) {
                        free(sp->text);
                        sp->text = NULL;
                    }
                }
            }

            if (sp->text && sp->text_len > 0) {
                if (sp->text_len <= rem) rem -= sp->text_len;
                else rem = 0;
                if (kept_ns != i) {
                    spans[kept_ns] = *sp;
                    memset(sp, 0, sizeof(*sp));
                }
                kept_ns++;
            } else {
                free(sp->text);
                sp->text = NULL;
                sp->text_len = 0;
            }
        }
        ns = kept_ns;
    }
    if (rs) pthread_rwlock_unlock(&rs->lock);
    free(refs);

    *out_spans   = spans;
    *out_n_spans = ns;
    return 0;
}

void tripi_recall_spans_free(TriPiRecallSpan *spans, int n_spans) {
    if (!spans) return;
    for (int i = 0; i < n_spans; i++) free(spans[i].text);
    free(spans);
}

/* ============================================================================
 * 5b. Context/Headroom-Aware Recall Budgeting & Bounded Injection Packer
 * ============================================================================ */
typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    bool   oom;
} RecallStrBuf;

static void rsb_init(RecallStrBuf *b, size_t init_cap) {
    b->cap = init_cap ? init_cap : 512u;
    b->buf = (char *)malloc(b->cap);
    b->len = 0;
    b->oom = (b->buf == NULL);
    if (b->buf) b->buf[0] = '\0';
}

static void rsb_append(RecallStrBuf *b, const char *s, size_t n) {
    if (b->oom || !s || n == 0) return;
    if (b->len + n + 1u > b->cap) {
        size_t ncap = b->cap ? b->cap : 512u;
        while (ncap < b->len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(b->buf, ncap);
        if (!nb) { b->oom = true; return; }
        b->buf = nb;
        b->cap = ncap;
    }
    memcpy(b->buf + b->len, s, n);
    b->len += n;
    b->buf[b->len] = '\0';
}

static void rsb_puts(RecallStrBuf *b, const char *s) {
    if (s) rsb_append(b, s, strlen(s));
}

int32_t tripi_recall_compute_budget(
    int32_t tmax,
    int32_t effective_ctx,
    int32_t base_toks,
    int32_t max_new,
    int32_t *out_max_prompt_toks,
    size_t  *out_max_chars
) {
    if (out_max_prompt_toks) *out_max_prompt_toks = 0;
    if (out_max_chars) *out_max_chars = 0;
    if (tmax <= 1 || base_toks <= 0) return 0;

    int32_t ctx_lim = (effective_ctx > 0 && effective_ctx < tmax) ? effective_ctx : tmax;
    if (ctx_lim <= 1) return 0;

    int32_t gen_headroom = (max_new > 0) ? max_new : 256;
    int32_t max_headroom = ctx_lim / 4;
    if (max_headroom < 64) max_headroom = (ctx_lim > 64) ? 64 : (ctx_lim / 2);
    if (gen_headroom > max_headroom) gen_headroom = max_headroom;
    if (gen_headroom < 1) gen_headroom = 1;

    int32_t max_prompt = ctx_lim - gen_headroom;
    if (max_prompt >= tmax) max_prompt = tmax - 1;
    if (max_prompt <= 0) return 0;

    if (out_max_prompt_toks) *out_max_prompt_toks = max_prompt;

    int32_t avail = max_prompt - base_toks - 16;
    int32_t cap = ctx_lim / 2;
    if (avail > cap) avail = cap;
    if (avail <= 0) return 0;

    size_t mc = (size_t)avail * 3u;
    if (mc > 32768u) mc = 32768u;
    if (out_max_chars) *out_max_chars = mc;
    return avail;
}

static void append_sanitized_csv_item(char *dst, size_t cap, size_t *io_len, const char *item) {
    if (!dst || cap == 0u || !io_len || !item || !item[0]) return;
    size_t cur = *io_len;
    if (cur + 2u >= cap) return;
    if (cur > 0u) dst[cur++] = ',';
    for (const char *p = item; *p && cur + 1u < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '\r' || c == '\n' || c < 0x20u || c == 0x7Fu) continue;
        dst[cur++] = (c == ',') ? '_' : (char)c;
    }
    dst[cur] = '\0';
    *io_len = cur;
}

int tripi_recall_pack_user_turn_ex(
    TriPiRecallStore *rs,
    const char *user_query,
    size_t user_query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t init_max_chars,
    int32_t max_prompt_toks,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    bool force_raw_fallback,
    char **out_merged,
    size_t *out_merged_len,
    char *out_sources_csv,
    size_t sources_cap
) {
    if (!out_merged || !out_merged_len) return -1;
    *out_merged = NULL;
    *out_merged_len = 0;
    if (out_sources_csv && sources_cap > 0u) out_sources_csv[0] = '\0';
    if (!user_query || user_query_len == 0 || !hits || n_hits <= 0 || init_max_chars == 0) {
        return 0;
    }

    size_t cur_max_chars = init_max_chars;
    while (cur_max_chars >= 32u) {
        TriPiRecallSpan *spans = NULL;
        int ns = 0;
        bool used_spans = false;
        if (!force_raw_fallback &&
            tripi_recall_stitch_and_distill(rs, user_query, user_query_len,
                                            hits, n_hits, cur_max_chars, &spans, &ns) == 0 &&
            ns > 0) {
            used_spans = true;
            for (int use_ns = ns; use_ns >= 1; use_ns--) {
                RecallStrBuf rb;
                rsb_init(&rb, cur_max_chars + user_query_len + 256u);
                rsb_puts(&rb, "Relevant retrieved context from local memory:\n");
                for (int si = 0; si < use_ns; si++) {
                    char hdr[200];
                    int hl = snprintf(hdr, sizeof(hdr), "--- %s:L%d-L%d ---\n",
                                      spans[si].doc_id[0] ? spans[si].doc_id : "mem",
                                      spans[si].src_line_start, spans[si].src_line_end);
                    if (hl > 0) rsb_append(&rb, hdr, (size_t)hl < sizeof(hdr) ? (size_t)hl : sizeof(hdr) - 1u);
                    if (spans[si].text && spans[si].text_len > 0) {
                        rsb_append(&rb, spans[si].text, spans[si].text_len);
                    }
                    rsb_puts(&rb, "\n");
                }
                rsb_puts(&rb, "\nUser query:\n");
                rsb_append(&rb, user_query, user_query_len);
                if (!rb.oom && rb.buf) {
                    bool fits = true;
                    if (count_toks_fn && max_prompt_toks > 0) {
                        int32_t nt = count_toks_fn(rb.buf, rb.len, count_ctx);
                        fits = (nt > 0 && nt <= max_prompt_toks);
                    }
                    if (fits) {
                        if (out_sources_csv && sources_cap > 0u) {
                            size_t slen = 0u;
                            out_sources_csv[0] = '\0';
                            for (int si = 0; si < use_ns; si++) {
                                char item[176];
                                snprintf(item, sizeof(item), "%s:L%d-L%d",
                                         spans[si].doc_id[0] ? spans[si].doc_id : "mem",
                                         spans[si].src_line_start, spans[si].src_line_end);
                                append_sanitized_csv_item(out_sources_csv, sources_cap, &slen, item);
                            }
                        }
                        tripi_recall_spans_free(spans, ns);
                        *out_merged = rb.buf;
                        *out_merged_len = rb.len;
                        return 0;
                    }
                }
                free(rb.buf);
            }
            tripi_recall_spans_free(spans, ns);
        }

        if (!used_spans) {
            /* Bounded raw-hits fallback: strictly <= cur_max_chars on UTF-8 boundary */
            RecallStrBuf rb;
            rsb_init(&rb, cur_max_chars + user_query_len + 256u);
            rsb_puts(&rb, "Relevant retrieved context from local memory:\n");
            size_t used_ch = 0;
            int added = 0;
            char raw_src[512];
            size_t raw_slen = 0u;
            raw_src[0] = '\0';
            for (int h = 0; h < n_hits && used_ch < cur_max_chars; h++) {
                if (!hits[h].text || hits[h].text_len == 0) continue;
                size_t rem_ch = cur_max_chars - used_ch;
                size_t take = hits[h].text_len;
                if (take > rem_ch) {
                    take = tripi_utf8_snap_boundary(hits[h].text, hits[h].text_len, rem_ch);
                }
                if (take == 0) break;
                char hdr[96];
                int hl = snprintf(hdr, sizeof(hdr), "--- Chunk %lld ---\n", (long long)hits[h].chunk_id);
                if (hl > 0) rsb_append(&rb, hdr, (size_t)hl < sizeof(hdr) ? (size_t)hl : sizeof(hdr) - 1u);
                rsb_append(&rb, hits[h].text, take);
                rsb_puts(&rb, "\n");
                used_ch += take;
                added++;
                char item[176];
                if (hits[h].doc_id[0]) {
                    snprintf(item, sizeof(item), "%s:L%d-L%d",
                             hits[h].doc_id, hits[h].src_line_start, hits[h].src_line_end);
                } else {
                    snprintf(item, sizeof(item), "chunk_%lld", (long long)hits[h].chunk_id);
                }
                append_sanitized_csv_item(raw_src, sizeof(raw_src), &raw_slen, item);
            }
            if (added == 0) {
                free(rb.buf);
                break;
            }
            rsb_puts(&rb, "\nUser query:\n");
            rsb_append(&rb, user_query, user_query_len);
            if (!rb.oom && rb.buf) {
                bool fits = true;
                if (count_toks_fn && max_prompt_toks > 0) {
                    int32_t nt = count_toks_fn(rb.buf, rb.len, count_ctx);
                    fits = (nt > 0 && nt <= max_prompt_toks);
                }
                if (fits) {
                    if (out_sources_csv && sources_cap > 0u) {
                        snprintf(out_sources_csv, sources_cap, "%s", raw_src);
                    }
                    *out_merged = rb.buf;
                    *out_merged_len = rb.len;
                    return 0;
                }
            }
            free(rb.buf);
        }

        cur_max_chars /= 2u;
    }

    return 0;
}

int tripi_recall_pack_user_turn(
    TriPiRecallStore *rs,
    const char *user_query,
    size_t user_query_len,
    const TriPiRecallHit *hits,
    int n_hits,
    size_t init_max_chars,
    int32_t max_prompt_toks,
    TriPiRecallCountToksFn count_toks_fn,
    void *count_ctx,
    bool force_raw_fallback,
    char **out_merged,
    size_t *out_merged_len
) {
    return tripi_recall_pack_user_turn_ex(
        rs, user_query, user_query_len, hits, n_hits,
        init_max_chars, max_prompt_toks, count_toks_fn, count_ctx,
        force_raw_fallback, out_merged, out_merged_len, NULL, 0u);
}

/* ============================================================================
 * 6. Pure-C ToolOutputArchive (/v1/recall/compress & /v1/recall/range)
 * ============================================================================ */
typedef struct {
    bool      valid;
    char      archive_id[40];
    char      tool_name[64];
    char     *raw;
    size_t    raw_len;
    size_t   *line_offs;     /* [n_lines + 1] byte offsets */
    int32_t   n_lines;
    uint64_t  lru_tick;
} ArchiveEntry;

struct TriPiToolArchive {
    pthread_mutex_t mu;
    ArchiveEntry   *entries;
    size_t          max_entries;
    size_t          max_bytes;
    size_t          cur_bytes;
    size_t          compress_threshold;
    size_t          max_summary_chars;
    uint64_t        clock;
    uint64_t        seq;
};

TriPiToolArchive *tripi_tool_archive_create(size_t max_entries, size_t max_bytes,
                                            size_t compress_threshold_chars, size_t max_summary_chars) {
    TriPiToolArchive *arc = (TriPiToolArchive *)calloc(1, sizeof(TriPiToolArchive));
    if (!arc) return NULL;
    pthread_mutex_init(&arc->mu, NULL);
    arc->max_entries        = max_entries ? max_entries : 256u;
    arc->max_bytes          = max_bytes   ? max_bytes   : (32u * 1024u * 1024u);
    arc->compress_threshold = compress_threshold_chars ? compress_threshold_chars : 2400u;
    arc->max_summary_chars  = max_summary_chars ? max_summary_chars : 1200u;
    arc->entries            = (ArchiveEntry *)calloc(arc->max_entries, sizeof(ArchiveEntry));
    if (!arc->entries) { free(arc); return NULL; }
    return arc;
}

static void archive_entry_clear(TriPiToolArchive *arc, ArchiveEntry *e) {
    if (!e->valid) return;
    if (arc->cur_bytes >= e->raw_len) arc->cur_bytes -= e->raw_len;
    else arc->cur_bytes = 0;
    free(e->raw);
    free(e->line_offs);
    memset(e, 0, sizeof(*e));
}

void tripi_tool_archive_destroy(TriPiToolArchive *arc) {
    if (!arc) return;
    for (size_t i = 0; i < arc->max_entries; i++) archive_entry_clear(arc, &arc->entries[i]);
    free(arc->entries);
    pthread_mutex_destroy(&arc->mu);
    free(arc);
}

static bool line_is_salient(const char *s, size_t len, const char *query_opt) {
    static const char *PATS[] = {
        "ERROR", "FAILED", "FAIL", "FATAL", "CRITICAL", "PANIC", "EXCEPTION", "TRACEBACK",
        "AssertionError", "RuntimeError", "ValueError", "TypeError", "KeyError", "OSError",
        "undefined reference", "segmentation fault", "cannot find", "no such file",
        "permission denied", "diff --git", "@@ -", "exit code", "exited with"
    };
    char buf[512];
    size_t cl = (len < sizeof(buf) - 1u) ? len : (sizeof(buf) - 1u);
    memcpy(buf, s, cl);
    buf[cl] = '\0';
    for (size_t i = 0; i < sizeof(PATS) / sizeof(PATS[0]); i++) {
        if (strcasestr(buf, PATS[i]) != NULL) return true;
    }
    if (strstr(buf, ": error:") != NULL || strstr(buf, ": warning:") != NULL ||
        strstr(buf, "File \"") != NULL) return true;
    if (query_opt && query_opt[0]) {
        const char *q = query_opt;
        while (*q) {
            while (*q && !(isalnum((unsigned char)*q) || *q == '_')) q++;
            const char *qs = q;
            while (*q && (isalnum((unsigned char)*q) || *q == '_')) q++;
            size_t wl = (size_t)(q - qs);
            if (wl >= 4u && wl < 64u) {
                char term[64];
                memcpy(term, qs, wl);
                term[wl] = '\0';
                if (strcasestr(buf, term) != NULL) return true;
            }
        }
    }
    return false;
}

int tripi_tool_archive_compress(
    TriPiToolArchive *arc,
    TriPiRecallStore *recall_opt,
    const TriPiTokenizer *tok_opt,
    TriPiPld *pld_opt,
    const char *tool_name,
    const char *query_opt,
    const char *text,
    size_t text_len,
    TriPiToolCompressResult *out
) {
    if (!arc || !text || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    const char *tname = (tool_name && tool_name[0]) ? tool_name : "tool";
    snprintf(out->tool_name, sizeof(out->tool_name), "%s", tname);

    /* Index exact 1-based line boundaries */
    size_t lcap = 64u;
    size_t *loffs = (size_t *)malloc((lcap + 1u) * sizeof(size_t));
    if (!loffs) return -ENOMEM;
    int32_t nl = 0;
    loffs[0] = 0;
    for (size_t i = 0; i < text_len; i++) {
        if (text[i] == '\n') {
            if ((size_t)(nl + 2) > lcap) {
                lcap *= 2u;
                size_t *nl2 = (size_t *)realloc(loffs, (lcap + 1u) * sizeof(size_t));
                if (!nl2) { free(loffs); return -ENOMEM; }
                loffs = nl2;
            }
            loffs[++nl] = i + 1u;
        }
    }
    if (text_len == 0 || loffs[nl] < text_len) loffs[++nl] = text_len;

    out->original_lines = nl;
    out->original_bytes = text_len;
    out->original_chars = tripi_utf8_byte_to_char(text, text_len, text_len);

    /* Generate deterministic-prefix unique archive_id */
    char sha[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(text, text_len, sha);

    pthread_mutex_lock(&arc->mu);
    uint64_t seq = ++arc->seq;
    snprintf(out->archive_id, sizeof(out->archive_id), "arc_%llu_%.12s", (unsigned long long)seq, sha);

    /* Store raw text in bounded LRU archive */
    while (arc->cur_bytes + text_len > arc->max_bytes) {
        size_t victim = arc->max_entries;
        uint64_t best = UINT64_MAX;
        for (size_t i = 0; i < arc->max_entries; i++) {
            if (arc->entries[i].valid && arc->entries[i].lru_tick < best) {
                best = arc->entries[i].lru_tick; victim = i;
            }
        }
        if (victim == arc->max_entries) break;
        archive_entry_clear(arc, &arc->entries[victim]);
    }
    size_t slot = 0;
    uint64_t best_t = UINT64_MAX;
    for (size_t i = 0; i < arc->max_entries; i++) {
        if (!arc->entries[i].valid) { slot = i; break; }
        if (arc->entries[i].lru_tick < best_t) { best_t = arc->entries[i].lru_tick; slot = i; }
    }
    archive_entry_clear(arc, &arc->entries[slot]);

    char *raw_cp = (char *)malloc(text_len + 1u);
    if (!raw_cp) { pthread_mutex_unlock(&arc->mu); free(loffs); return -ENOMEM; }
    if (text_len > 0) memcpy(raw_cp, text, text_len);
    raw_cp[text_len] = '\0';

    ArchiveEntry *e = &arc->entries[slot];
    e->valid     = true;
    snprintf(e->archive_id, sizeof(e->archive_id), "%s", out->archive_id);
    snprintf(e->tool_name,  sizeof(e->tool_name),  "%s", tname);
    e->raw       = raw_cp;
    e->raw_len   = text_len;
    e->line_offs = loffs;
    e->n_lines   = nl;
    e->lru_tick  = ++arc->clock;
    arc->cur_bytes += text_len;
    pthread_mutex_unlock(&arc->mu);

    /* Optional ingest into Cortex-A520 MongrelDB Recall store */
    if (recall_opt && text_len > 0) {
        char doc_tag[128];
        snprintf(doc_tag, sizeof(doc_tag), "tool:%s:%s", tname, out->archive_id);
        int nc = tripi_recall_store_ingest(recall_opt, doc_tag, text, text_len, tok_opt, pld_opt, 1200, 128);
        if (nc > 0) out->ingested_chunks = nc;
    }

    if (out->original_chars <= arc->compress_threshold) {
        out->was_compressed   = false;
        out->compressed_text  = (char *)malloc(text_len + 1u);
        if (!out->compressed_text) return -ENOMEM;
        memcpy(out->compressed_text, text, text_len);
        out->compressed_text[text_len] = '\0';
        out->compressed_bytes = text_len;
        return 0;
    }

    /* Build salient summary: head(4) + salient failure/error lines (up to 24) + tail(6) + range handle */
    out->was_compressed = true;
    size_t scap = arc->max_summary_chars + 512u;
    char *sum = (char *)malloc(scap);
    if (!sum) return -ENOMEM;
    size_t slen = 0;
    slen += (size_t)snprintf(sum + slen, scap - slen,
        "[tool:%s archive_id=%s lines=%d bytes=%zu | recover via /v1/recall/range]\n",
        tname, out->archive_id, nl, text_len);

    bool *emitted = (bool *)calloc((size_t)nl, sizeof(bool));
    int sal_cnt = 0;
    for (int32_t i = 0; i < nl && slen + 80u < arc->max_summary_chars; i++) {
        size_t s0 = loffs[i], s1 = loffs[i + 1];
        size_t ll = s1 - s0;
        while (ll > 0 && (text[s0 + ll - 1u] == '\n' || text[s0 + ll - 1u] == '\r')) ll--;
        bool want = (i < 4) || (i >= nl - 6);
        if (!want && sal_cnt < 24 && line_is_salient(text + s0, ll, query_opt)) {
            want = true;
            sal_cnt++;
        }
        if (!want || (emitted && emitted[i])) continue;
        if (emitted) emitted[i] = true;
        size_t clip = (ll > 180u) ? tripi_utf8_snap_boundary(text + s0, ll, 180u) : ll;
        if (slen + clip + 24u >= scap) break;
        slen += (size_t)snprintf(sum + slen, scap - slen, "L%d: ", i + 1);
        memcpy(sum + slen, text + s0, clip);
        slen += clip;
        sum[slen++] = '\n';
    }
    free(emitted);
    sum[slen] = '\0';
    out->compressed_text  = sum;
    out->compressed_bytes = slen;
    return 0;
}

void tripi_tool_compress_free(TriPiToolCompressResult *res) {
    if (!res) return;
    free(res->compressed_text);
    memset(res, 0, sizeof(*res));
}

int tripi_tool_archive_range(
    TriPiToolArchive *arc,
    const char *archive_id,
    int32_t start_line,
    int32_t end_line,
    TriPiToolRangeResult *out
) {
    if (!arc || !archive_id || !archive_id[0] || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));

    pthread_mutex_lock(&arc->mu);
    ArchiveEntry *found = NULL;
    for (size_t i = 0; i < arc->max_entries; i++) {
        if (arc->entries[i].valid && strcmp(arc->entries[i].archive_id, archive_id) == 0) {
            found = &arc->entries[i];
            found->lru_tick = ++arc->clock;
            break;
        }
    }
    if (!found) {
        pthread_mutex_unlock(&arc->mu);
        return -ENOENT;
    }
    if (start_line < 1) start_line = 1;
    if (end_line <= 0 || end_line > found->n_lines) end_line = found->n_lines;
    if (start_line > found->n_lines) start_line = found->n_lines;
    if (end_line < start_line) end_line = start_line;

    size_t b0 = found->line_offs[start_line - 1];
    size_t b1 = found->line_offs[end_line];
    size_t n  = (b1 > b0) ? (b1 - b0) : 0u;
    char *cp  = (char *)malloc(n + 1u);
    if (!cp) { pthread_mutex_unlock(&arc->mu); return -ENOMEM; }
    if (n > 0) memcpy(cp, found->raw + b0, n);
    cp[n] = '\0';

    snprintf(out->archive_id, sizeof(out->archive_id), "%s", found->archive_id);
    out->start_line     = start_line;
    out->end_line       = end_line;
    out->total_lines    = found->n_lines;
    out->src_byte_start = b0;
    out->src_byte_end   = b1;
    out->src_char_start = tripi_utf8_byte_to_char(found->raw, found->raw_len, b0);
    out->src_char_end   = tripi_utf8_byte_to_char(found->raw, found->raw_len, b1);
    out->text           = cp;
    out->text_len       = n;
    pthread_mutex_unlock(&arc->mu);
    return 0;
}

void tripi_tool_range_free(TriPiToolRangeResult *res) {
    if (!res) return;
    free(res->text);
    memset(res, 0, sizeof(*res));
}
