/*
 * tripi_index.c - Pure-C Repository & Document Indexer for Cortex-A520 MongrelDB Recall.
 *
 * Recursively indexes text/code files into a MongrelDB v0.70.4 recall store with
 * exact [relpath:Lstart-Lend] provenance headers, UTF-8 byte/char/line coordinates,
 * optional tokenizer token_ids (for exact L2 Repo-PLD), and optional HNSW embeddings.
 */
#define _GNU_SOURCE

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_recall_migrate.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"
#include "tripi_v4.h"
#include "tripi_version.h"

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --out <db_dir> [options] <path> [<path2> ...]\n"
        "  --out <db_dir>            Output MongrelDB v0.70.4 recall store directory (required)\n"
        "  --dir <path>              Directory or file to index (repeatable or positional)\n"
        "  --overwrite               Clear output directory before indexing\n"
        "  --update                  Incremental update (skip unchanged files, tombstone modified/deleted)\n"
        "  --chunk-chars <n>         Chunk size in bytes/chars (default: 1200)\n"
        "  --overlap-chars <n>       Chunk overlap (default: 200)\n"
        "  --max-file-kb <n>         Skip files larger than this KiB limit (default: 1024)\n"
        "  --embed-dim <n>           Enable HNSW dense embedding column (e.g. 128; default: 0)\n"
        "  --embed-gguf <path>       Optional local GGUF embedding model for HNSW vectors\n"
        "  --model <path>            Optional GGUF model to tokenize chunks for Repo-PLD\n"
        "  --lib-dir <dir>           Directory containing libtripi_recall.so (default: auto via $ORIGIN)\n"
        "  --migrate-vectors         Run V5 versioned vector-index atomic side-by-side migration\n"
        "  --inspect-vectors         Inspect V5 store kind & active vector identity without modifying disk\n"
        "  --rollback                With --migrate-vectors, atomically roll back to previous generation\n"
        "  --provider <kind>         Vector provider (legacy_hash|static_table; neural via tripi-server)\n"
        "  --pooling <rule>          Vector pooling rule (hash|mean|cls|last|max)\n"
        "  --norm <mode>             Vector normalization (l2|none; default: l2)\n"
        "  --instruction <text>      Optional instruction prefix hashed into vector identity\n"
        "  --model-id <label>        Optional informational model ID stored in vector identity\n"
        "  --batch-size <n>          Encoder batch size for --migrate-vectors (default: 32)\n"
        "  --json                    Print JSON summary to stdout\n"
        "  -v, --verbose             Log each indexed file to stderr\n"
        "  -V, --version             Print version and exit\n",
        prog);
}

typedef struct {
    TriPiRecallVecProviderKind provider;
    const TriPiTokenizer      *tok;
    const TriPiGgufTensor     *emb_tensor;
} IndexMigEncoderCtx;

static int index_migrate_encoder_fn(
    void *vctx,
    const char *const *texts,
    const size_t *text_lens,
    size_t n_texts,
    uint32_t expected_dim,
    float *out_vectors,
    char *err_buf,
    size_t err_cap
) {
    const IndexMigEncoderCtx *ctx = (const IndexMigEncoderCtx *)vctx;
    if (!ctx || !texts || !text_lens || !out_vectors || expected_dim == 0u) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "invalid migration encoder args");
        return -1;
    }
    for (size_t i = 0u; i < n_texts; i++) {
        float *dst = out_vectors + i * (size_t)expected_dim;
        if (ctx->provider == TRIPI_RECALL_VEC_PROV_STATIC_TABLE) {
            if (!ctx->tok || !ctx->emb_tensor) {
                if (err_buf && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "static_table provider requires --embed-gguf");
                }
                return -1;
            }
            int rc = tripi_recall_embed_from_table_checked(
                ctx->tok, ctx->emb_tensor, texts[i], text_lens[i], dst, (int)expected_dim);
            if (rc != 0) {
                if (err_buf && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "static-table embed failed on doc %zu (rc=%d)", i, rc);
                }
                return -1;
            }
        } else if (ctx->provider == TRIPI_RECALL_VEC_PROV_LEGACY_HASH) {
            tripi_recall_embed_hash(texts[i], text_lens[i], dst, (int)expected_dim);
        } else {
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap,
                         "provider '%s' is not available offline in tripi-index",
                         tripi_recall_vec_provider_name(ctx->provider));
            }
            return -1;
        }
    }
    return 0;
}

typedef struct {
    TriPiRecallMigrateDoc *docs;
    char                 **owned_doc_ids;
    char                 **owned_texts;
    size_t                 count;
    size_t                 cap;
    int64_t                next_chunk_id;
    size_t                 max_file_bytes;
    int                    chunk_chars;
    int                    overlap_chars;
    bool                   verbose;
} IndexMigDocCollector;

static void mig_collector_free(IndexMigDocCollector *c) {
    if (!c) return;
    for (size_t i = 0u; i < c->count; i++) {
        free(c->owned_doc_ids[i]);
        free(c->owned_texts[i]);
    }
    free(c->docs);
    free(c->owned_doc_ids);
    free(c->owned_texts);
    memset(c, 0, sizeof(*c));
}

static int mig_collector_push_chunk(IndexMigDocCollector *c, const char *doc_id,
                                    const char *chunk, size_t chunk_len) {
    if (c->count >= c->cap) {
        size_t ncap = c->cap ? (c->cap * 2u) : 64u;
        TriPiRecallMigrateDoc *nd = (TriPiRecallMigrateDoc *)realloc(c->docs, ncap * sizeof(*nd));
        if (!nd) return -ENOMEM;
        c->docs = nd;
        char **ni = (char **)realloc(c->owned_doc_ids, ncap * sizeof(*ni));
        if (!ni) return -ENOMEM;
        c->owned_doc_ids = ni;
        char **nt = (char **)realloc(c->owned_texts, ncap * sizeof(*nt));
        if (!nt) return -ENOMEM;
        c->owned_texts = nt;
        c->cap = ncap;
    }
    char *did_cp = strdup(doc_id);
    char *txt_cp = (char *)malloc(chunk_len + 1u);
    if (!did_cp || !txt_cp) {
        free(did_cp);
        free(txt_cp);
        return -ENOMEM;
    }
    memcpy(txt_cp, chunk, chunk_len);
    txt_cp[chunk_len] = '\0';

    TriPiRecallMigrateDoc *d = &c->docs[c->count];
    memset(d, 0, sizeof(*d));
    d->scope       = tripi_recall_scope_repo();
    d->doc_id      = did_cp;
    d->chunk_id    = ++c->next_chunk_id;
    d->text        = txt_cp;
    d->text_len    = chunk_len;
    d->is_episodic = false;

    c->owned_doc_ids[c->count] = did_cp;
    c->owned_texts[c->count]   = txt_cp;
    c->count++;
    return 0;
}

static int mig_collect_file(IndexMigDocCollector *c, const char *path, const char *doc_id) {
    if (tripi_recall_doc_id_has_reserved_ep(doc_id)) return 0;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    if (st.st_size <= 0 || (size_t)st.st_size > c->max_file_bytes) return 0;

    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    size_t sz = (size_t)st.st_size;
    char *buf = (char *)malloc(sz + 1u);
    if (!buf) { fclose(f); return -ENOMEM; }
    size_t got = fread(buf, 1u, sz, f);
    fclose(f);
    buf[got] = '\0';
    if (got == 0u || memchr(buf, '\0', got) != NULL) {
        free(buf);
        return 0; /* skip empty or binary file */
    }

    size_t csz = (c->chunk_chars > 64) ? (size_t)c->chunk_chars : 1200u;
    size_t ovl = (c->overlap_chars >= 0 && (size_t)c->overlap_chars < csz / 2u)
               ? (size_t)c->overlap_chars : 128u;
    size_t pos = 0u;
    while (pos < got) {
        size_t end = (pos + csz < got) ? (pos + csz) : got;
        if (end < got) end = tripi_utf8_snap_boundary(buf, got, end);
        if (end <= pos) end = got;
        int rc = mig_collector_push_chunk(c, doc_id, buf + pos, end - pos);
        if (rc != 0) { free(buf); return rc; }
        if (end >= got) break;
        size_t next = (end > ovl) ? (end - ovl) : end;
        next = tripi_utf8_snap_boundary(buf, got, next);
        pos = (next > pos) ? next : end;
    }
    if (c->verbose) fprintf(stderr, "[tripi-index] staged %s (%zu bytes)\n", doc_id, got);
    free(buf);
    return 0;
}

static int mig_collect_path(IndexMigDocCollector *c, const char *root, const char *rel) {
    char full[1024];
    if (rel && rel[0]) snprintf(full, sizeof(full), "%s/%s", root, rel);
    else snprintf(full, sizeof(full), "%s", root);

    struct stat st;
    if (lstat(full, &st) != 0) return -errno;
    if (S_ISREG(st.st_mode)) {
        const char *did = (rel && rel[0]) ? rel : root;
        return mig_collect_file(c, full, did);
    }
    if (!S_ISDIR(st.st_mode)) return 0;

    DIR *d = opendir(full);
    if (!d) return -errno;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        if (tripi_recall_doc_id_has_reserved_ep(de->d_name)) continue;
        char child_rel[1024];
        if (rel && rel[0]) snprintf(child_rel, sizeof(child_rel), "%s/%s", rel, de->d_name);
        else snprintf(child_rel, sizeof(child_rel), "%s", de->d_name);
        int rc = mig_collect_path(c, root, child_rel);
        if (rc == -ENOMEM) { closedir(d); return rc; }
    }
    closedir(d);
    return 0;
}

static int run_vector_migration_cli(
    const char *out_dir,
    const char *const *inputs,
    int n_inputs,
    bool do_inspect,
    bool do_rollback,
    const char *provider_str,
    const char *pooling_str,
    const char *norm_str,
    const char *instruction_str,
    const char *model_id_str,
    const char *embed_gguf,
    int embed_dim,
    int batch_size,
    int chunk_chars,
    int overlap_chars,
    size_t max_file_bytes,
    bool json_out,
    bool verbose
) {
    char err[256] = {0};

    if (do_inspect && !do_rollback && n_inputs == 0 && !provider_str) {
        TriPiRecallStoreInspect insp;
        TriPiRecallMigrateStatus st = tripi_recall_detect_store_kind(out_dir, &insp, err, sizeof(err));
        if (st != TRIPI_RECALL_MIG_OK && st != TRIPI_RECALL_MIG_ERR_CORRUPT) {
            fprintf(stderr, "[tripi-index] inspect error (%s): %s\n",
                    tripi_recall_migrate_status_name(st), err);
            return 1;
        }
        if (json_out) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 512);
            tripi_jb_puts(&jb, "{\"status\":\"ok\",\"store_kind\":");
            tripi_jb_cstr(&jb, tripi_recall_store_kind_name(insp.kind));
            tripi_jb_printf(&jb,
                ",\"requires_explicit_rebuild\":%s,\"active_generation\":%llu"
                ",\"has_previous_generation\":%s,\"previous_generation\":%llu",
                insp.requires_explicit_rebuild ? "true" : "false",
                (unsigned long long)insp.active_generation,
                insp.has_previous_generation ? "true" : "false",
                (unsigned long long)insp.previous_generation);
            if (insp.has_active_identity) {
                tripi_jb_puts(&jb, ",\"provider\":");
                tripi_jb_cstr(&jb, tripi_recall_vec_provider_name(insp.active_identity.provider_kind));
                tripi_jb_printf(&jb, ",\"vector_dim\":%u,\"pooling\":", insp.active_identity.vector_dim);
                tripi_jb_cstr(&jb, tripi_recall_vec_pooling_name(insp.active_identity.pooling_rule));
                tripi_jb_puts(&jb, ",\"normalization\":");
                tripi_jb_cstr(&jb, tripi_recall_vec_norm_name(insp.active_identity.normalization_mode));
            }
            tripi_jb_puts(&jb, "}\n");
            fputs(jb.buf, stdout);
            tripi_jb_free(&jb);
        } else {
            printf("tripi-index: vector store %s kind=%s gen=%llu rebuild_required=%s\n",
                   out_dir, tripi_recall_store_kind_name(insp.kind),
                   (unsigned long long)insp.active_generation,
                   insp.requires_explicit_rebuild ? "yes" : "no");
        }
        return (insp.kind == TRIPI_RECALL_STORE_CORRUPT) ? 1 : 0;
    }

    if (do_rollback) {
        uint64_t restored_gen = 0u;
        tripi_recall_vec_identity_t restored_id;
        TriPiRecallMigrateStatus st = tripi_recall_migrate_rollback(
            out_dir, &restored_gen, &restored_id, err, sizeof(err));
        if (st != TRIPI_RECALL_MIG_OK) {
            fprintf(stderr, "[tripi-index] rollback failed (%s): %s\n",
                    tripi_recall_migrate_status_name(st), err);
            return 1;
        }
        if (json_out) {
            TriPiJsonBuf jb;
            tripi_jb_init(&jb, 256);
            tripi_jb_printf(&jb, "{\"status\":\"ok\",\"action\":\"rollback\",\"restored_generation\":%llu,\"provider\":",
                            (unsigned long long)restored_gen);
            tripi_jb_cstr(&jb, tripi_recall_vec_provider_name(restored_id.provider_kind));
            tripi_jb_printf(&jb, ",\"vector_dim\":%u}\n", restored_id.vector_dim);
            fputs(jb.buf, stdout);
            tripi_jb_free(&jb);
        } else {
            printf("tripi-index: rolled back %s -> generation %llu (provider=%s dim=%u)\n",
                   out_dir, (unsigned long long)restored_gen,
                   tripi_recall_vec_provider_name(restored_id.provider_kind),
                   restored_id.vector_dim);
        }
        return 0;
    }

    /* Build verified 7-field target vector identity */
    tripi_recall_vec_identity_t tid;
    tripi_recall_vec_identity_init(&tid);
    tid.provider_kind = (embed_gguf && embed_gguf[0])
                      ? TRIPI_RECALL_VEC_PROV_STATIC_TABLE
                      : TRIPI_RECALL_VEC_PROV_LEGACY_HASH;
    if (provider_str && provider_str[0]) {
        if (tripi_recall_vec_provider_parse(provider_str, &tid.provider_kind) != 0) {
            fprintf(stderr, "[tripi-index] error: invalid --provider '%s'\n", provider_str);
            return 2;
        }
    }
    if (tid.provider_kind == TRIPI_RECALL_VEC_PROV_CONTEXTUAL_DECODER ||
        tid.provider_kind == TRIPI_RECALL_VEC_PROV_BERT_ENCODER) {
        fprintf(stderr,
                "[tripi-index] error: --provider %s requires neural inference; run via tripi-server /v1/admin/recall/migrate\n",
                tripi_recall_vec_provider_name(tid.provider_kind));
        return 2;
    }
    if (tid.provider_kind == TRIPI_RECALL_VEC_PROV_STATIC_TABLE && (!embed_gguf || !embed_gguf[0])) {
        fprintf(stderr, "[tripi-index] error: --provider static_table requires --embed-gguf <path>\n");
        return 2;
    }
    if (tid.provider_kind == TRIPI_RECALL_VEC_PROV_LEGACY_HASH && embed_gguf && embed_gguf[0]) {
        fprintf(stderr, "[tripi-index] error: --provider legacy_hash cannot be combined with --embed-gguf\n");
        return 2;
    }
    if (pooling_str && pooling_str[0]) {
        if (tripi_recall_vec_pooling_parse(pooling_str, &tid.pooling_rule) != 0) {
            fprintf(stderr, "[tripi-index] error: invalid --pooling '%s'\n", pooling_str);
            return 2;
        }
    } else {
        tid.pooling_rule = (tid.provider_kind == TRIPI_RECALL_VEC_PROV_LEGACY_HASH)
                         ? TRIPI_RECALL_VEC_POOL_HASH
                         : TRIPI_RECALL_VEC_POOL_MEAN;
    }
    if (norm_str && norm_str[0]) {
        if (tripi_recall_vec_norm_parse(norm_str, &tid.normalization_mode) != 0) {
            fprintf(stderr, "[tripi-index] error: invalid --norm '%s'\n", norm_str);
            return 2;
        }
    } else {
        tid.normalization_mode = TRIPI_RECALL_VEC_NORM_L2;
    }
    if (tid.normalization_mode != TRIPI_RECALL_VEC_NORM_L2) {
        fprintf(stderr, "[tripi-index] error: offline encoders emit L2-normalized vectors (--norm must be l2)\n");
        return 2;
    }
    tid.vector_dim = (embed_dim > 0) ? (uint32_t)embed_dim : 128u;
    if (instruction_str && instruction_str[0]) {
        tripi_recall_vec_identity_set_instruction(&tid, instruction_str, strlen(instruction_str));
    }
    snprintf(tid.model_id, sizeof(tid.model_id), "%s",
             (model_id_str && model_id_str[0]) ? model_id_str
                                               : tripi_recall_vec_provider_name(tid.provider_kind));

    TriPiGguf *eg = NULL;
    TriPiTokenizer *etok = NULL;
    const TriPiGgufTensor *etens = NULL;
    if (embed_gguf && embed_gguf[0]) {
        if (tripi_sha256_file_fast(embed_gguf, tid.model_weights_sha256) != 0) {
            fprintf(stderr, "[tripi-index] error: cannot hash --embed-gguf %s\n", embed_gguf);
            return 1;
        }
        eg = tripi_gguf_open(embed_gguf);
        if (!eg) {
            fprintf(stderr, "[tripi-index] error: failed to open --embed-gguf %s\n", embed_gguf);
            return 1;
        }
        etok  = tripi_tok_from_gguf(eg);
        etens = tripi_gguf_find_tensor(eg, "token_embd.weight");
        if (!etok || !etens) {
            fprintf(stderr, "[tripi-index] error: --embed-gguf missing tokenizer or token_embd.weight\n");
            tripi_tok_free(etok);
            tripi_gguf_close(eg);
            return 1;
        }
        if (embed_dim <= 0 && etens->ndims >= 2u && etens->dims[0] > 0u) {
            tid.vector_dim = (uint32_t)etens->dims[0];
        }
        char tok_tag[256];
        snprintf(tok_tag, sizeof(tok_tag), "gguf-tok:%s:%d",
                 tripi_gguf_arch(eg), tripi_tok_vocab_size(etok));
        tripi_sha256_bytes_hex(tok_tag, strlen(tok_tag), tid.tokenizer_sha256);
    } else {
        const char *ptag = tripi_recall_vec_provider_name(tid.provider_kind);
        tripi_sha256_bytes_hex(ptag, strlen(ptag), tid.model_weights_sha256);
        tripi_sha256_bytes_hex("tripi:hash-tok:v1", 17u, tid.tokenizer_sha256);
    }

    TriPiRecallMigrateStatus vst = tripi_recall_vec_identity_validate(&tid, err, sizeof(err));
    if (vst != TRIPI_RECALL_MIG_OK) {
        fprintf(stderr, "[tripi-index] error: invalid target vector identity (%s): %s\n",
                tripi_recall_migrate_status_name(vst), err);
        tripi_tok_free(etok);
        tripi_gguf_close(eg);
        return 2;
    }

    TriPiRecallStoreInspect insp;
    memset(&insp, 0, sizeof(insp));
    (void)tripi_recall_detect_store_kind(out_dir, &insp, err, sizeof(err));

    IndexMigDocCollector coll;
    memset(&coll, 0, sizeof(coll));
    coll.max_file_bytes = max_file_bytes;
    coll.chunk_chars    = chunk_chars;
    coll.overlap_chars  = overlap_chars;
    coll.verbose        = verbose;

    if (n_inputs > 0) {
        for (int i = 0; i < n_inputs; i++) {
            int crc = mig_collect_path(&coll, inputs[i], "");
            if (crc == -ENOMEM) {
                fprintf(stderr, "[tripi-index] error: OOM collecting documents for vector migration\n");
                mig_collector_free(&coll);
                tripi_tok_free(etok);
                tripi_gguf_close(eg);
                return 1;
            }
        }
    } else if (insp.kind != TRIPI_RECALL_STORE_VERSIONED) {
        fprintf(stderr,
                "[tripi-index] error: --migrate-vectors requires input path(s) when %s is not an active versioned store (kind=%s)\n",
                out_dir, tripi_recall_store_kind_name(insp.kind));
        mig_collector_free(&coll);
        tripi_tok_free(etok);
        tripi_gguf_close(eg);
        return 2;
    }

    IndexMigEncoderCtx ectx = { tid.provider_kind, etok, etens };
    TriPiRecallMigrateRequest mreq;
    tripi_recall_migrate_request_init(&mreq);
    mreq.index_root           = out_dir;
    mreq.target_identity      = tid;
    mreq.docs                 = (n_inputs > 0) ? coll.docs : NULL;
    mreq.n_docs               = (n_inputs > 0) ? coll.count : 0u;
    mreq.read_from_active_gen = (n_inputs == 0);
    mreq.encoder_fn           = index_migrate_encoder_fn;
    mreq.encoder_ctx          = &ectx;
    mreq.encode_batch_size    = (batch_size > 0) ? (size_t)batch_size : TRIPI_RECALL_MIG_DEFAULT_BATCH_SIZE;
    mreq.auto_self_sanity     = true;

    double t0 = mono_sec();
    TriPiRecallMigrateReport rep;
    memset(&rep, 0, sizeof(rep));
    TriPiRecallMigrateStatus mst = tripi_recall_migrate_run(&mreq, &rep, err, sizeof(err));
    double dt_ms = (mono_sec() - t0) * 1e3;

    mig_collector_free(&coll);
    tripi_tok_free(etok);
    tripi_gguf_close(eg);

    if (mst != TRIPI_RECALL_MIG_OK) {
        fprintf(stderr, "[tripi-index] vector migration failed (%s): %s\n",
                tripi_recall_migrate_status_name(mst), err);
        return 1;
    }

    uint32_t mm_bits = 0u;
    TriPiRecallMigrateStatus cst = tripi_recall_vec_check_compatible(
        out_dir, &tid, &mm_bits, NULL, err, sizeof(err));
    if (cst != TRIPI_RECALL_MIG_OK) {
        fprintf(stderr, "[tripi-index] post-migration identity verification failed (%s, bits=0x%x): %s\n",
                tripi_recall_migrate_status_name(cst), mm_bits, err);
        return 1;
    }

    if (json_out) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        tripi_jb_puts(&jb, "{\"status\":\"ok\",\"action\":\"migrate_vectors\",\"out_dir\":");
        tripi_jb_cstr(&jb, out_dir);
        tripi_jb_printf(&jb,
            ",\"new_generation\":%llu,\"previous_generation\":%llu,\"had_previous_generation\":%s"
            ",\"total_docs_migrated\":%zu,\"total_scopes_migrated\":%zu"
            ",\"sanity_probes_passed\":%zu,\"swapped_atomically\":%s"
            ",\"vector_dim\":%u,\"elapsed_ms\":%.2f}\n",
            (unsigned long long)rep.new_generation,
            (unsigned long long)rep.previous_generation,
            rep.had_previous_generation ? "true" : "false",
            rep.total_docs_migrated,
            rep.total_scopes_migrated,
            rep.sanity_probes_passed,
            rep.swapped_atomically ? "true" : "false",
            tid.vector_dim, dt_ms);
        fputs(jb.buf, stdout);
        tripi_jb_free(&jb);
    } else {
        printf("tripi-index: migrated %zu docs across %zu scopes -> gen-%llu (provider=%s dim=%u, sanity=%zu) in %.2f ms\n",
               rep.total_docs_migrated, rep.total_scopes_migrated,
               (unsigned long long)rep.new_generation,
               tripi_recall_vec_provider_name(tid.provider_kind),
               tid.vector_dim, rep.sanity_probes_passed, dt_ms);
    }
    return 0;
}

int main(int argc, char **argv) {
    {
        uint32_t abi_got = tripi_v4_abi_version();
        if (abi_got != TRIPI_V4_ABI_VERSION) {
            fprintf(stderr, "tripi-index: libtripi_v4 ABI mismatch: runtime=0x%08x expected=0x%08x\n",
                    abi_got, (uint32_t)TRIPI_V4_ABI_VERSION);
            return 1;
        }
    }
    const char *out_dir     = NULL;
    const char *lib_dir     = NULL;
    const char *model_path  = NULL;
    const char *embed_gguf  = NULL;
    const char *mig_prov    = NULL;
    const char *mig_pool    = NULL;
    const char *mig_norm    = NULL;
    const char *mig_instr   = NULL;
    const char *mig_mid     = NULL;
    bool        overwrite   = false;
    bool        incremental = false;
    bool        migrate_vec = false;
    bool        inspect_vec = false;
    bool        do_rollback = false;
    bool        json_out    = false;
    bool        verbose     = false;
    int         chunk_chars = 1200;
    int         overlap     = 200;
    int         max_kb      = 1024;
    int         embed_dim   = 0;
    int         batch_size  = (int)TRIPI_RECALL_MIG_DEFAULT_BATCH_SIZE;

    const char *inputs[256];
    int n_inputs = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if ((strcmp(a, "--out") == 0 || strcmp(a, "-o") == 0) && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(a, "--dir") == 0 && i + 1 < argc) { if (n_inputs < 256) inputs[n_inputs++] = argv[++i]; }
        else if (strcmp(a, "--lib-dir") == 0 && i + 1 < argc) lib_dir = argv[++i];
        else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(a, "--embed-gguf") == 0 && i + 1 < argc) embed_gguf = argv[++i];
        else if (strcmp(a, "--embed-dim") == 0 && i + 1 < argc) embed_dim = atoi(argv[++i]);
        else if (strcmp(a, "--chunk-chars") == 0 && i + 1 < argc) chunk_chars = atoi(argv[++i]);
        else if (strcmp(a, "--overlap-chars") == 0 && i + 1 < argc) overlap = atoi(argv[++i]);
        else if (strcmp(a, "--max-file-kb") == 0 && i + 1 < argc) max_kb = atoi(argv[++i]);
        else if (strcmp(a, "--provider") == 0 && i + 1 < argc) mig_prov = argv[++i];
        else if (strcmp(a, "--pooling") == 0 && i + 1 < argc) mig_pool = argv[++i];
        else if (strcmp(a, "--norm") == 0 && i + 1 < argc) mig_norm = argv[++i];
        else if (strcmp(a, "--instruction") == 0 && i + 1 < argc) mig_instr = argv[++i];
        else if (strcmp(a, "--model-id") == 0 && i + 1 < argc) mig_mid = argv[++i];
        else if (strcmp(a, "--batch-size") == 0 && i + 1 < argc) batch_size = atoi(argv[++i]);
        else if (strcmp(a, "--migrate-vectors") == 0) migrate_vec = true;
        else if (strcmp(a, "--inspect-vectors") == 0) inspect_vec = true;
        else if (strcmp(a, "--rollback") == 0) { do_rollback = true; migrate_vec = true; }
        else if (strcmp(a, "--overwrite") == 0) overwrite = true;
        else if (strcmp(a, "--update") == 0) incremental = true;
        else if (strcmp(a, "--json") == 0) json_out = true;
        else if (strcmp(a, "-v") == 0 || strcmp(a, "--verbose") == 0) verbose = true;
        else if (strcmp(a, "-V") == 0 || strcmp(a, "--version") == 0) {
            printf("tripi-index %s (Pure-C11, MongrelDB %s ABI)\n", TRIPI_VERSION, TRIPI_MONGRELDB_VERSION);
            return 0;
        }
        else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (a[0] != '-') { if (n_inputs < 256) inputs[n_inputs++] = a; }
        else { fprintf(stderr, "error: unknown option %s\n", a); print_usage(argv[0]); return 2; }
    }

    if (migrate_vec || inspect_vec) {
        if (!out_dir || !out_dir[0]) {
            fprintf(stderr, "error: --out <db_dir> is required for --migrate-vectors / --inspect-vectors\n");
            print_usage(argv[0]);
            return 2;
        }
        size_t max_bytes = (size_t)(max_kb > 0 ? max_kb : 1024) * 1024u;
        return run_vector_migration_cli(
            out_dir, inputs, n_inputs, inspect_vec, do_rollback,
            mig_prov, mig_pool, mig_norm, mig_instr, mig_mid, embed_gguf,
            embed_dim, batch_size, chunk_chars, overlap, max_bytes, json_out, verbose);
    }

    if (!out_dir || !out_dir[0] || n_inputs == 0) {
        fprintf(stderr, "error: --out <db_dir> and at least one input path are required\n");
        print_usage(argv[0]);
        return 2;
    }

    TriPiGguf *gguf = NULL;
    TriPiTokenizer *tok = NULL;
    if (model_path && model_path[0]) {
        gguf = tripi_gguf_open(model_path);
        if (gguf) tok = tripi_tok_from_gguf(gguf);
        if (!tok) fprintf(stderr, "[tripi-index] warning: failed to load tokenizer from %s\n", model_path);
    }

    TriPiRecallStore *store = tripi_recall_store_open_ex(out_dir, lib_dir, NULL, overwrite, embed_dim, embed_gguf);
    if (!store) {
        fprintf(stderr, "[tripi-index] error: failed to open recall store at %s\n", out_dir);
        tripi_tok_free(tok);
        tripi_gguf_close(gguf);
        return 1;
    }

    TriPiRecallIndexStats tot;
    memset(&tot, 0, sizeof(tot));
    size_t max_bytes = (size_t)(max_kb > 0 ? max_kb : 1024) * 1024u;
    bool prune = incremental && (n_inputs == 1);

    double t0 = mono_sec();
    for (int i = 0; i < n_inputs; i++) {
        TriPiRecallIndexStats st_one;
        if (tripi_recall_store_index_path(store, inputs[i], tok, NULL,
                                          chunk_chars, overlap, max_bytes,
                                          incremental && !overwrite, prune, verbose, &st_one) != 0) {
            fprintf(stderr, "[tripi-index] warning: cannot index %s: %s\n", inputs[i], strerror(errno));
            continue;
        }
        tot.files_scanned   += st_one.files_scanned;
        tot.files_indexed   += st_one.files_indexed;
        tot.files_unchanged += st_one.files_unchanged;
        tot.files_deleted   += st_one.files_deleted;
        tot.files_skipped   += st_one.files_skipped;
        tot.chunks_indexed  += st_one.chunks_indexed;
        tot.bytes_indexed   += st_one.bytes_indexed;
    }
    double dt_ms = (mono_sec() - t0) * 1e3;
    uint64_t total_chunks = tripi_recall_store_chunk_count(store);
    int active_edim = tripi_recall_store_embed_dim(store);

    if (json_out) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        tripi_jb_puts(&jb, "{\"status\":\"ok\",\"out_dir\":");
        tripi_jb_cstr(&jb, out_dir);
        tripi_jb_printf(&jb,
            ",\"files_scanned\":%llu,\"files_indexed\":%llu,\"files_unchanged\":%llu"
            ",\"files_deleted\":%llu,\"files_skipped\":%llu"
            ",\"bytes_indexed\":%llu,\"chunks_indexed\":%llu,\"total_chunks\":%llu"
            ",\"embed_dim\":%d,\"elapsed_ms\":%.2f}\n",
            (unsigned long long)tot.files_scanned,
            (unsigned long long)tot.files_indexed,
            (unsigned long long)tot.files_unchanged,
            (unsigned long long)tot.files_deleted,
            (unsigned long long)tot.files_skipped,
            (unsigned long long)tot.bytes_indexed,
            (unsigned long long)tot.chunks_indexed,
            (unsigned long long)total_chunks,
            active_edim, dt_ms);
        fputs(jb.buf, stdout);
        tripi_jb_free(&jb);
    } else {
        printf("tripi-index: indexed %llu files, unchanged %llu, deleted %llu (%llu bytes -> %llu chunks, total=%llu, embed_dim=%d) in %.2f ms\n",
               (unsigned long long)tot.files_indexed,
               (unsigned long long)tot.files_unchanged,
               (unsigned long long)tot.files_deleted,
               (unsigned long long)tot.bytes_indexed,
               (unsigned long long)tot.chunks_indexed,
               (unsigned long long)total_chunks,
               active_edim, dt_ms);
    }

    tripi_recall_store_close(store);
    tripi_tok_free(tok);
    tripi_gguf_close(gguf);
    return 0;
}
