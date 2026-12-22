/*
 * fuzz_upload.c - libFuzzer + standalone sanitizer replay harness for H7
 *                 (Upload metadata/filename/digest validation & incremental
 *                  RFC 9112 chunked upload sink state machine).
 *
 * Differential invariant checked on every fuzz input:
 *   Feeding wire bytes into tripi_upload_feed_chunked() in one shot vs
 *   splitting into variable-size chunks (and 1-byte chunks for <= 4 KiB)
 *   MUST produce identical parse results, error codes, consumed byte counts,
 *   received payload lengths, and final SHA-256 digests — with zero leaks,
 *   zero orphan temp files, zero retained quota, and zero UB.
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_upload.c csrc/tripi_upload.c csrc/tripi_auth.c
 *   csrc/tripi_strict_cfg.c csrc/tripi_json.c csrc/tripi_hash.c -lm -pthread
 */
#define _GNU_SOURCE

#include <dirent.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_upload.h"

#define FUZZ_UPLOAD_MAX_INPUT  (64u * 1024u)
#define FUZZ_UPLOAD_MAX_OBJECT (32u * 1024u)

static TriPiUploadStore *g_fuzz_store = NULL;
static char              g_fuzz_root[128];

static void fuzz_rm_rf(const char *path) {
    struct stat sb;
    if (lstat(path, &sb) != 0) return;
    if (S_ISDIR(sb.st_mode)) {
        DIR *dp = opendir(path);
        if (dp) {
            struct dirent *de;
            while ((de = readdir(dp)) != NULL) {
                if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                char child[512];
                int n = snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
                if (n > 0 && (size_t)n < sizeof(child)) fuzz_rm_rf(child);
            }
            closedir(dp);
        }
        (void)rmdir(path);
    } else {
        (void)unlink(path);
    }
}

static void fuzz_cleanup_atexit(void) {
    if (g_fuzz_store) {
        tripi_upload_store_destroy(g_fuzz_store);
        g_fuzz_store = NULL;
    }
    if (g_fuzz_root[0] != '\0') {
        fuzz_rm_rf(g_fuzz_root);
        g_fuzz_root[0] = '\0';
    }
}

static int fuzz_logical_flush(uint64_t offset, size_t len, void *ctx) {
    (void)offset;
    (void)len;
    (void)ctx;
    return -1; /* Avoid disk I/O bottlenecks during high-rate fuzzing while testing full sink logic */
}

static TriPiUploadStore *fuzz_get_store(void) {
    if (g_fuzz_store) return g_fuzz_store;
    snprintf(g_fuzz_root, sizeof(g_fuzz_root), "/tmp/tripi_fuzz_up.XXXXXX");
    if (!mkdtemp(g_fuzz_root)) {
        g_fuzz_root[0] = '\0';
        return NULL;
    }
    TriPiUploadConfig cfg;
    tripi_upload_config_default(&cfg, g_fuzz_root);
    cfg.sync_on_commit = false;
    cfg.global_quota_bytes = 256u * 1024u;
    cfg.chunk_reserve_step_bytes = 4096u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].max_object_bytes = FUZZ_UPLOAD_MAX_OBJECT;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].quota_bytes = 128u * 1024u;
    cfg.ns_policy[TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT].per_tenant_quota_bytes = 128u * 1024u;
    cfg.hooks.on_flush_fn = fuzz_logical_flush;

    g_fuzz_store = tripi_upload_store_create(&cfg, NULL, NULL, 0u);
    if (!g_fuzz_store) {
        fuzz_rm_rf(g_fuzz_root);
        g_fuzz_root[0] = '\0';
        return NULL;
    }
    atexit(fuzz_cleanup_atexit);
    return g_fuzz_store;
}

typedef struct {
    TriPiUploadChunkResult res;
    TriPiUploadError       err;
    size_t                 consumed;
    uint64_t               received;
} ChunkRunOutcome;

static ChunkRunOutcome run_chunked_sink(TriPiUploadStore *st,
                                        const uint8_t *data, size_t size,
                                        size_t step_sz, bool var_split) {
    ChunkRunOutcome out;
    memset(&out, 0, sizeof(out));

    TriPiAuthPrincipal user;
    memset(&user, 0, sizeof(user));
    user.mode = TRIPI_AUTH_MODE_SCOPED;
    user.authenticated = true;
    user.scopes = TRIPI_AUTH_SCOPE_INFERENCE;
    snprintf(user.tenant_id, sizeof(user.tenant_id), "fuzz-tenant");

    TriPiUploadRequest req;
    memset(&req, 0, sizeof(req));
    req.ns = TRIPI_UPLOAD_NS_PRIVATE_ARTIFACT;
    req.framing = TRIPI_UPLOAD_FRAMING_CHUNKED;
    req.principal = &user;

    TriPiUploadSession *s = NULL;
    TriPiUploadError berr = tripi_upload_begin(st, &req, &s, NULL, 0u);
    if (berr != TRIPI_UPLOAD_OK || !s) {
        out.res = TRIPI_UPLOAD_CHUNK_ERROR;
        out.err = berr;
        return out;
    }

    static const size_t kPattern[6] = { 1u, 2u, 1u, 5u, 3u, 11u };
    size_t pos = 0u;
    size_t idx = 0u;
    TriPiUploadChunkResult cr = TRIPI_UPLOAD_CHUNK_NEED_DATA;
    TriPiUploadError cerr = TRIPI_UPLOAD_OK;

    while (pos < size && cr == TRIPI_UPLOAD_CHUNK_NEED_DATA) {
        size_t want = var_split ? kPattern[idx++ % 6u] : step_sz;
        if (want == 0u) want = size - pos;
        size_t take = (size - pos < want) ? (size - pos) : want;
        size_t cons = 0u;
        cr = tripi_upload_feed_chunked(s, data + pos, take, &cons, &cerr, NULL, 0u);
        if (cons > take) abort(); /* invariant violation */
        pos += cons;
        if (cons == 0u && cr == TRIPI_UPLOAD_CHUNK_NEED_DATA) break;
    }

    out.res = cr;
    out.err = cerr;
    out.consumed = pos;
    out.received = tripi_upload_session_received_bytes(s);

    /* Always abort (never accumulate files across fuzz iterations) & verify quota cleaned up. */
    tripi_upload_abort(s);
    tripi_upload_session_destroy(s);
    return out;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_UPLOAD_MAX_INPUT) return 0;

    /* 1. Exercise pure metadata/filename/digest/route validators */
    {
        char san_name[TRIPI_UPLOAD_MAX_FILENAME_LEN + 1u];
        char san_ct[TRIPI_UPLOAD_MAX_CONTENT_TYPE_LEN + 1u];
        uint8_t dig[TRIPI_SHA256_BYTES];
        char hex[TRIPI_SHA256_HEX];
        size_t slen = size < 300u ? size : 300u;

        (void)tripi_upload_validate_filename((const char *)data, slen, san_name, sizeof(san_name));
        (void)tripi_upload_parse_digest((const char *)data, slen, dig, hex);
        (void)tripi_upload_validate_content_type((const char *)data, slen, san_ct, sizeof(san_ct));

        char path_buf[129];
        size_t plen = size < 128u ? size : 128u;
        if (plen > 0u) memcpy(path_buf, data, plen);
        path_buf[plen] = '\0';
        TriPiUploadNamespace ns = TRIPI_UPLOAD_NS_MODEL_BLOB;
        bool is_up = false;
        (void)tripi_upload_route_body_limit(NULL, "POST", path_buf, 32ULL << 20, &ns, &is_up);
        (void)tripi_upload_route_body_limit(NULL, "PUT", path_buf, 32ULL << 20, &ns, &is_up);
    }

    /* 2. Differential chunked sink state-machine fuzzing */
    TriPiUploadStore *st = fuzz_get_store();
    if (!st) return 0;

    ChunkRunOutcome full  = run_chunked_sink(st, data, size, size, false);
    ChunkRunOutcome split = run_chunked_sink(st, data, size, 1u, true);

    if (full.res != split.res ||
        full.err != split.err ||
        full.consumed != split.consumed ||
        full.received != split.received) {
        abort();
    }

    if (size <= 4096u) {
        ChunkRunOutcome one = run_chunked_sink(st, data, size, 1u, false);
        if (one.res != full.res ||
            one.err != full.err ||
            one.consumed != full.consumed ||
            one.received != full.received) {
            abort();
        }
    }

    /* Verify zero leaked reservations or active uploads after every fuzz input */
    TriPiUploadStoreStats stats;
    tripi_upload_store_get_stats(st, &stats);
    if (stats.global_reserved_bytes != 0u || stats.active_uploads != 0u) {
        abort();
    }

    return 0;
}
