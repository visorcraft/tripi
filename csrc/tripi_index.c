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
#include "tripi_json.h"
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
        "  --json                    Print JSON summary to stdout\n"
        "  -v, --verbose             Log each indexed file to stderr\n"
        "  -V, --version             Print version and exit\n",
        prog);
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
    bool        overwrite   = false;
    bool        incremental = false;
    bool        json_out    = false;
    bool        verbose     = false;
    int         chunk_chars = 1200;
    int         overlap     = 200;
    int         max_kb      = 1024;
    int         embed_dim   = 0;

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
