/*
 * tripi_index.c - Pure-C Repository & Document Indexer for Cortex-A520 MongrelDB Recall.
 *
 * Recursively indexes text/code files into a MongrelDB v0.70.2 recall store with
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
#include "tripi_v2.h"
#include "tripi_version.h"

typedef struct {
    TriPiRecallStore     *store;
    const TriPiTokenizer *tok;
    int                   chunk_chars;
    int                   overlap_chars;
    size_t                max_file_bytes;
    uint64_t              files_scanned;
    uint64_t              files_indexed;
    uint64_t              files_skipped;
    uint64_t              chunks_indexed;
    uint64_t              bytes_indexed;
    bool                  verbose;
} IndexCtx;

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool dir_should_skip(const char *name) {
    static const char *SKIP[] = {
        ".", "..", ".git", ".hg", ".svn", "build", "vendor", "node_modules",
        "__pycache__", ".venv", "venv", "dist", "target", ".cache", ".pytest_cache"
    };
    for (size_t i = 0; i < sizeof(SKIP) / sizeof(SKIP[0]); i++) {
        if (strcmp(name, SKIP[i]) == 0) return true;
    }
    return false;
}

static bool ext_is_binary(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return false;
    static const char *BIN[] = {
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

static bool buf_looks_binary(const uint8_t *buf, size_t len) {
    size_t check = (len < 4096u) ? len : 4096u;
    size_t ctrl = 0;
    for (size_t i = 0; i < check; i++) {
        uint8_t c = buf[i];
        if (c == 0) return true;
        if (c < 0x09u || (c > 0x0Du && c < 0x20u)) ctrl++;
    }
    return (check > 64u && ctrl * 10u > check);
}

static void index_one_file(IndexCtx *ctx, const char *full_path, const char *rel_path) {
    ctx->files_scanned++;
    if (ext_is_binary(full_path)) { ctx->files_skipped++; return; }

    struct stat st;
    if (stat(full_path, &st) != 0 || !S_ISREG(st.st_mode)) { ctx->files_skipped++; return; }
    if (st.st_size <= 0 || (size_t)st.st_size > ctx->max_file_bytes) { ctx->files_skipped++; return; }

    FILE *fp = fopen(full_path, "rb");
    if (!fp) { ctx->files_skipped++; return; }
    size_t fsz = (size_t)st.st_size;
    char *buf = (char *)malloc(fsz + 1u);
    if (!buf) { fclose(fp); ctx->files_skipped++; return; }
    size_t nr = fread(buf, 1, fsz, fp);
    fclose(fp);
    if (nr == 0) { free(buf); ctx->files_skipped++; return; }
    buf[nr] = '\0';

    if (buf_looks_binary((const uint8_t *)buf, nr)) {
        free(buf);
        ctx->files_skipped++;
        return;
    }

    int nc = tripi_recall_store_ingest(
        ctx->store, rel_path, buf, nr, ctx->tok, NULL,
        ctx->chunk_chars, ctx->overlap_chars);
    free(buf);
    if (nc > 0) {
        ctx->files_indexed++;
        ctx->chunks_indexed += (uint64_t)nc;
        ctx->bytes_indexed  += (uint64_t)nr;
        if (ctx->verbose) {
            fprintf(stderr, "[tripi-index] %s (%zu bytes -> %d chunks)\n", rel_path, nr, nc);
        }
    } else {
        ctx->files_skipped++;
    }
}

static void walk_dir(IndexCtx *ctx, const char *root, const char *sub) {
    char dir_path[2048];
    if (sub && sub[0]) snprintf(dir_path, sizeof(dir_path), "%s/%s", root, sub);
    else               snprintf(dir_path, sizeof(dir_path), "%s", root);

    DIR *d = opendir(dir_path);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (dir_should_skip(ent->d_name)) continue;
        char full[2400], rel[1400];
        int fl = snprintf(full, sizeof(full), "%s/%s", dir_path, ent->d_name);
        if (fl <= 0 || (size_t)fl >= sizeof(full)) continue;
        int rl = (sub && sub[0])
               ? snprintf(rel, sizeof(rel), "%s/%s", sub, ent->d_name)
               : snprintf(rel, sizeof(rel), "%s", ent->d_name);
        if (rl <= 0 || (size_t)rl >= sizeof(rel)) continue;

        struct stat st;
        if (lstat(full, &st) != 0) continue;
        if (S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_dir(ctx, root, rel);
        } else if (S_ISREG(st.st_mode)) {
            index_one_file(ctx, full, rel);
        }
    }
    closedir(d);
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --out <db_dir> [options] <path> [<path2> ...]\n"
        "  --out <db_dir>            Output MongrelDB v0.70.2 recall store directory (required)\n"
        "  --dir <path>              Directory or file to index (repeatable or positional)\n"
        "  --overwrite               Clear output directory before indexing\n"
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
        uint32_t abi_got = 0, abi_exp = 0;
        if (tripi_v2_check_abi(&abi_got, &abi_exp) != 0) {
            fprintf(stderr, "tripi-index: libtripi_v2 ABI mismatch: runtime=0x%08x expected=0x%08x\n", abi_got, abi_exp);
            return 1;
        }
    }
    const char *out_dir     = NULL;
    const char *lib_dir     = NULL;
    const char *model_path  = NULL;
    const char *embed_gguf  = NULL;
    bool        overwrite   = false;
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

    IndexCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.store          = store;
    ctx.tok            = tok;
    ctx.chunk_chars    = chunk_chars;
    ctx.overlap_chars  = overlap;
    ctx.max_file_bytes = (size_t)(max_kb > 0 ? max_kb : 1024) * 1024u;
    ctx.verbose        = verbose;

    double t0 = mono_sec();
    for (int i = 0; i < n_inputs; i++) {
        struct stat st;
        if (stat(inputs[i], &st) != 0) {
            fprintf(stderr, "[tripi-index] warning: cannot stat %s: %s\n", inputs[i], strerror(errno));
            continue;
        }
        if (S_ISDIR(st.st_mode)) {
            walk_dir(&ctx, inputs[i], "");
        } else if (S_ISREG(st.st_mode)) {
            const char *base = strrchr(inputs[i], '/');
            index_one_file(&ctx, inputs[i], base ? base + 1 : inputs[i]);
        }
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
            ",\"files_scanned\":%llu,\"files_indexed\":%llu,\"files_skipped\":%llu"
            ",\"bytes_indexed\":%llu,\"chunks_indexed\":%llu,\"total_chunks\":%llu"
            ",\"embed_dim\":%d,\"elapsed_ms\":%.2f}\n",
            (unsigned long long)ctx.files_scanned,
            (unsigned long long)ctx.files_indexed,
            (unsigned long long)ctx.files_skipped,
            (unsigned long long)ctx.bytes_indexed,
            (unsigned long long)ctx.chunks_indexed,
            (unsigned long long)total_chunks,
            active_edim, dt_ms);
        fputs(jb.buf, stdout);
        tripi_jb_free(&jb);
    } else {
        printf("tripi-index: indexed %llu files (%llu bytes -> %llu chunks, total=%llu, embed_dim=%d) in %.2f ms\n",
               (unsigned long long)ctx.files_indexed,
               (unsigned long long)ctx.bytes_indexed,
               (unsigned long long)ctx.chunks_indexed,
               (unsigned long long)total_chunks,
               active_edim, dt_ms);
    }

    tripi_recall_store_close(store);
    tripi_tok_free(tok);
    tripi_gguf_close(gguf);
    return 0;
}
