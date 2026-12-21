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
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
} ChunkMeta;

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
    int64_t next_cid;
    int64_t next_pos;
    int     embed_dim;

    /* Optional local GGUF embedding model for dense HNSW vectors */
    TriPiGguf             *emb_gguf;
    TriPiTokenizer        *emb_tok;
    const TriPiGgufTensor *emb_tensor;
    int                    emb_H;

    /* Source coordinate table + Corpus-IDF table */
    ChunkMeta *metas;
    size_t     n_metas;
    size_t     cap_metas;
    DfSlot    *df_tab;
    uint32_t   df_total_chunks;
    uint32_t   df_doc_seq;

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
    /* Word hashes */
    size_t i = 0;
    while (i < len) {
        while (i < len && !(isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        size_t s = i;
        while (i < len && (isalnum((unsigned char)text[i]) || text[i] == '_')) i++;
        if (i > s) {
            uint64_t h = fnv1a_lower(text + s, i - s);
            out_vec[h % (uint64_t)dim] += ((h >> 63) == 0) ? 1.0f : -1.0f;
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
    return rs;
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
    if (rs->tr_ctx && rs->tr_free) rs->tr_free(rs->tr_ctx);
    if (rs->tbl && rs->mdb_table_free) rs->mdb_table_free(rs->tbl);
    if (rs->db) {
        if (rs->mdb_db_close) rs->mdb_db_close(rs->db);
        if (rs->mdb_db_free)  rs->mdb_db_free(rs->db);
    }
    if (rs->emb_tok)  tripi_tok_free(rs->emb_tok);
    if (rs->emb_gguf) tripi_gguf_close(rs->emb_gguf);
    free(rs->metas);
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
        if (rs->mdb_table_flush) rs->mdb_table_flush(rs->tbl);
        rs->next_cid = base_cid + (int64_t)n_rows;
        rs->next_pos = base_pos + rel_pos;
    }
    pthread_rwlock_unlock(&rs->lock);

    free(pos_s); free(pos_e); free(t_off); free(t_len); free(k_off); free(k_len);
    free(cmeta); free(t_buf); free(k_buf); free(emb_buf);
    return (rc == MDB_OK) ? (int)n_rows : -1;
}

static size_t pick_fm_pattern(const char *q, size_t qlen, char *out, size_t cap) {
    size_t best_len = 0;
    const char *best_p = NULL;
    size_t i = 0;
    while (i < qlen) {
        while (i < qlen && !(isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-' || q[i] == '.')) i++;
        size_t s = i;
        bool has_special = false;
        while (i < qlen && (isalnum((unsigned char)q[i]) || q[i] == '_' || q[i] == '-' || q[i] == '.')) {
            if (isdigit((unsigned char)q[i]) || q[i] == '_' || q[i] == '-') has_special = true;
            i++;
        }
        size_t l = i - s;
        if (has_special && l >= 6 && l > best_len) {
            best_len = l;
            best_p   = q + s;
        }
    }
    if (!best_p || best_len == 0) return 0;
    if (best_len >= cap) best_len = cap - 1;
    memcpy(out, best_p, best_len);
    out[best_len] = '\0';
    return best_len;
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

    char fm_pat[128];
    size_t fm_len = allow_fm ? pick_fm_pattern(query, query_len, fm_pat, sizeof(fm_pat)) : 0;

    float *qemb = NULL;
    int mode = 0;
    double ann_w = 0.0;
    if (fm_len > 0) {
        mode = 1; /* FM exact with automatic sparse fallback */
    } else if (rs->embed_dim > 0) {
        qemb = (float *)malloc((size_t)rs->embed_dim * sizeof(float));
        if (qemb) {
            recall_compute_embed(rs, query, query_len, qemb);
            mode  = 3; /* Hybrid Sparse BM25 + Native Rust HNSW Dense ANN via RRF */
            ann_w = 0.6;
        }
    }

    pthread_rwlock_rdlock(&rs->lock);
    tripi_recall_raw_result_t *res = rs->tr_query_ex(
        rs->tr_ctx, rs->tbl, mode, 1,
        (const uint8_t *)query, query_len,
        fm_len ? (const uint8_t *)fm_pat : NULL, fm_len,
        qemb, qemb ? (size_t)rs->embed_dim : 0, (size_t)top_k, -1,
        1.0, ann_w, 60, 1, 0
    );
    free(qemb);

    if (!res) { pthread_rwlock_unlock(&rs->lock); return -1; }
    if (res->count == 0) {
        rs->tr_res_free(res);
        pthread_rwlock_unlock(&rs->lock);
        return 0;
    }

    TriPiRecallHit *hits = (TriPiRecallHit *)calloc(res->count, sizeof(TriPiRecallHit));
    if (!hits) { rs->tr_res_free(res); pthread_rwlock_unlock(&rs->lock); return -1; }

    for (size_t i = 0; i < res->count; i++) {
        hits[i].chunk_id  = res->chunk_ids[i];
        hits[i].pos_start = res->pos_starts[i];
        hits[i].pos_end   = res->pos_ends[i];
        const ChunkMeta *cm = meta_find(rs, hits[i].chunk_id);
        if (cm) {
            snprintf(hits[i].doc_id, sizeof(hits[i].doc_id), "%s", cm->doc_id);
            hits[i].src_byte_start = cm->src_byte_start;
            hits[i].src_byte_end   = cm->src_byte_end;
            hits[i].src_char_start = cm->src_char_start;
            hits[i].src_char_end   = cm->src_char_end;
            hits[i].src_line_start = cm->src_line_start;
            hits[i].src_line_end   = cm->src_line_end;
        }
        size_t tl = (size_t)res->text_lens[i];
        hits[i].text = (char *)malloc(tl + 1u);
        if (hits[i].text) {
            if (tl > 0) memcpy(hits[i].text, res->text_buf + res->text_offs[i], tl);
            hits[i].text[tl] = '\0';
            hits[i].text_len = tl;
        }
        size_t kl = (size_t)res->tok_lens[i];
        if (kl > 0 && res->tok_buf) {
            hits[i].token_ids = (int32_t *)malloc(kl * sizeof(int32_t));
            if (hits[i].token_ids) {
                for (size_t j = 0; j < kl; j++) {
                    hits[i].token_ids[j] = (int32_t)res->tok_buf[res->tok_offs[i] + j];
                }
                hits[i].n_tokens = (int32_t)kl;
            }
        }
    }
    pthread_rwlock_unlock(&rs->lock);

    *out_hits   = hits;
    *out_n_hits = (int)res->count;
    rs->tr_res_free(res);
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
    if (!out_merged || !out_merged_len) return -1;
    *out_merged = NULL;
    *out_merged_len = 0;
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
