/*
 * test_pld_tok.c - PLD, GGUF/tokenizer, SHA-256, and ABI/path visibility tests.
 */
#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_paths.h"
#include "tripi_pld.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"
#include "tripi_v4.h"
#include "test_harness.h"

/* ============================================================================
 * 2. Two-Level L1+L2 Prompt Lookup Drafter (PLD) Tests
 * ============================================================================ */
int test_pld(void) {
    TriPiPld *pld = tripi_pld_create(3, 8, 2);
    EXPECT(pld != NULL, "pld create");

    int32_t blk1[] = { 10, 20, 30, 40, 50, 60 };
    int32_t blk2[] = { 70, 80, 90, 100 };
    tripi_pld_add_corpus_block(pld, blk1, 6);
    tripi_pld_add_corpus_block(pld, blk2, 4);

    /* Prompt ends with [10, 20] -> proposing with cur=30 must hit L2 -> [40, 50, 60] and STOP before sentinel -1! */
    int32_t prompt[] = { 999, 10, 20 };
    tripi_pld_prefill(pld, prompt, 3, 0);
    int32_t out[8] = { 0 };
    int src = 0;
    int got = tripi_pld_propose(pld, 30, 6, out, &src);
    EXPECT(src == 2 && got == 3, "expected L2 hit of 3 tokens (got=%d src=%d)", got, src);
    EXPECT(out[0] == 40 && out[1] == 50 && out[2] == 60, "exact L2 match without crossing sentinel");

    /* L1 prompt match takes priority over L2 */
    int32_t prompt2[] = { 10, 20, 30, 777, 888, 10, 20 };
    tripi_pld_prefill(pld, prompt2, 7, 0);
    got = tripi_pld_propose(pld, 30, 6, out, &src);
    EXPECT(src == 1 && got >= 2 && out[0] == 777 && out[1] == 888, "L1 priority over L2");

    tripi_pld_destroy(pld);
    return 0;
}

/* ============================================================================
 * 5. GGUF & Tokenizer Roundtrip + Streaming UTF-8 + Chat Templates
 * ============================================================================ */
int test_gguf_and_tokenizer(void) {
    /* Synthetic TQ1_0 (GGML type 34) block geometry & exact dequantization unit check */
    {
        const char *tnm = NULL;
        uint32_t be = 0, bb = 0;
        EXPECT(tripi_ggml_type_info(34, &tnm, &be, &bb) == 0 && tnm &&
               strcmp(tnm, "TQ1_0") == 0 && be == 256u && bb == 54u,
               "TQ1_0 type info mismatch");
        uint8_t blk[54];
        memset(blk, 0x00, 48);      /* qs all -1 */
        memset(blk + 48, 0xFF, 4);  /* qh all +1 */
        blk[52] = 0x00; blk[53] = 0x38; /* fp16 0.5 */
        blk[0] = 187u; /* trits (+1, -1, 0, +1, -1) at r=0,32,64,96,128 */
        TriPiGgufTensor t;
        memset(&t, 0, sizeof(t));
        t.ndims = 1; t.dims[0] = 256; t.ggml_type = 34; t.nbytes = 54; t.ptr = blk;
        float out[256];
        EXPECT(tripi_gguf_dequant_f32(&t, out) == 0, "TQ1_0 dequant_f32 failed");
        EXPECT(fabsf(out[0]   -  0.5f) < 1e-6f &&
               fabsf(out[32]  - -0.5f) < 1e-6f &&
               fabsf(out[64]  -  0.0f) < 1e-6f &&
               fabsf(out[96]  -  0.5f) < 1e-6f &&
               fabsf(out[128] - -0.5f) < 1e-6f &&
               fabsf(out[1]   - -0.5f) < 1e-6f &&
               fabsf(out[239] - -0.5f) < 1e-6f &&
               fabsf(out[240] -  0.5f) < 1e-6f &&
               fabsf(out[255] -  0.5f) < 1e-6f,
               "TQ1_0 dequant values mismatch");
        memset(blk, 0x80, 52); /* all 0 */
        EXPECT(tripi_gguf_dequant_f32(&t, out) == 0, "TQ1_0 all-zero dequant failed");
        for (int i = 0; i < 256; i++) {
            EXPECT(fabsf(out[i]) < 1e-6f, "TQ1_0 zero elem %d != 0", i);
        }
    }
    /* Synthetic F16 (GGML type 1) matvec (M=1) and GEMM (M=6) kernel exactness check */
    {
        const int N = 6, K = 16, M = 6;
        uint16_t wf16[6 * 16];
        float wf32[6 * 16];
        float x[6 * 16];
        float y1[6], ym[6 * 6];
        /* Exact representable FP16 values: +/-0.25, +/-0.5, +/-1.0, +/-1.5, +/-2.0 */
        static const uint16_t k_f16[8] = {
            0x3400, 0x3800, 0x3c00, 0x3e00, 0xb400, 0xb800, 0xbc00, 0xc000
        };
        static const float k_f32[8] = {
            0.25f, 0.5f, 1.0f, 1.5f, -0.25f, -0.5f, -1.0f, -2.0f
        };
        for (int r = 0; r < N; r++) {
            for (int k = 0; k < K; k++) {
                int idx = (r * 5 + k * 3) & 7;
                wf16[r * K + k] = k_f16[idx];
                wf32[r * K + k] = k_f32[idx];
            }
        }
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < K; k++) x[m * K + k] = (float)((m + 1) * (k - 7)) * 0.125f;
        }
        TriPiRuntimeConfig rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.abi_version  = TRIPI_V4_ABI_VERSION;
        rcfg.struct_size  = sizeof(rcfg);
        rcfg.worker_count = 4;
        for (int i = 0; i < TRIPI_V4_MAX_THREADS; i++) rcfg.cpu_ids[i] = -1;
        TriPiRuntime *rt = NULL;
        EXPECT(tripi_runtime_create(&rcfg, &rt) == TRIPI_OK && rt != NULL, "tripi_runtime_create for F16 test");
        (void)tripi_v4_test_matvec(rt, (const uint8_t *)wf16, 1, N, K, x, y1, 1);
        (void)tripi_v4_test_matmul(rt, (const uint8_t *)wf16, 1, N, K, M, x, ym, 1);
        tripi_runtime_destroy(rt);
        for (int r = 0; r < N; r++) {
            float ref = 0.0f;
            for (int k = 0; k < K; k++) ref += wf32[r * K + k] * x[k];
            EXPECT(fabsf(y1[r] - ref) < 1e-5f, "F16 matvec row %d mismatch: got %g ref %g", r, y1[r], ref);
        }
        for (int m = 0; m < M; m++) {
            for (int r = 0; r < N; r++) {
                float ref = 0.0f;
                for (int k = 0; k < K; k++) ref += wf32[r * K + k] * x[m * K + k];
                EXPECT(fabsf(ym[m * N + r] - ref) < 1e-5f, "F16 gemm [%d,%d] mismatch: got %g ref %g", m, r, ym[m * N + r], ref);
            }
        }
    }

    char root[512], path[1024];
    resolve_models_root(root, sizeof(root));
    const char *rel_models[] = {
        "bench_models/ernie-4.5-0.3b/ERNIE-4.5-0.3B-PT-Q8_0.gguf",
        "bench_models/lfm2-8b-a1b/LFM2-8B-A1B-Q4_K_M.gguf",
        "bench_models/qwen3.5-35b-a3b/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf",
        "bench_models/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
    };
    const char *samples[] = {
        "Hello, ARM64 NEON! Don't drop 12345 bytes.\n  int add(int a, int b) { return a + b; }\n",
        "Unicode & multi-byte UTF-8: caf\xC3\xA9, \xE6\xA9\x99\xE6\xB4\xBE 6 Plus, \xF0\x9F\x9A\x80!",
    };

    int tested = 0;
    for (size_t m = 0; m < sizeof(rel_models) / sizeof(rel_models[0]); m++) {
        snprintf(path, sizeof(path), "%s/%s", root, rel_models[m]);
        if (!path_is_file(path)) continue;
        TriPiGguf *g = tripi_gguf_open(path);
        EXPECT(g != NULL, "open %s", path);
        if (m == 3) EXPECT(tripi_gguf_num_shards(g) == 2, "qwen4 split must have 2 shards");
        TriPiTokenizer *tok = tripi_tok_from_gguf(g);
        EXPECT(tok != NULL && tripi_tok_vocab_size(tok) > 10000, "tokenizer %s", path);

        for (size_t s = 0; s < sizeof(samples) / sizeof(samples[0]); s++) {
            int32_t *ids = NULL;
            int32_t n = tripi_tok_encode(tok, samples[s], strlen(samples[s]), 0, false, &ids);
            EXPECT(n > 4 && ids != NULL, "encode produced %d tokens", n);

            size_t dlen = 0;
            char *dec = tripi_tok_decode(tok, ids, n, false, &dlen);
            EXPECT(dec != NULL && dlen == strlen(samples[s]) && memcmp(dec, samples[s], dlen) == 0,
                   "exact roundtrip mismatch on %s sample %zu", rel_models[m], s);

            /* Verify streaming UTF-8 decoder matches bulk decode byte-for-byte */
            TriPiStreamDecoder sdec;
            tripi_sdec_init(&sdec, tok, false);
            TriPiJsonBuf acc;
            tripi_jb_init(&acc, dlen + 32);
            char piece[512];
            for (int32_t i = 0; i < n; i++) {
                size_t pl = tripi_sdec_push(&sdec, ids[i], piece, sizeof(piece));
                if (pl > 0) tripi_jb_raw(&acc, piece, pl);
            }
            size_t fl = tripi_sdec_finish(&sdec, piece, sizeof(piece));
            if (fl > 0) tripi_jb_raw(&acc, piece, fl);
            EXPECT(acc.len == dlen && memcmp(acc.buf, dec, dlen) == 0, "streaming UTF-8 decoder parity");
            tripi_jb_free(&acc);
            free(dec);
            free(ids);
        }

        /* Chat template smoke */
        TriPiChatMessage msgs[2] = { { "system", "Be concise." }, { "user", "Hi" } };
        size_t rlen = 0;
        char *rend = tripi_chat_render(tripi_gguf_arch(g), NULL, msgs, 2, false, &rlen);
        EXPECT(rend != NULL && rlen > 10, "chat template render");
        free(rend);

        tripi_tok_free(tok);
        tripi_gguf_close(g);
        tested++;
    }
    if (tested == 0) { g_skip++; return 0; }
    return 0;
}

/* ============================================================================
 * 10. Milestone 0A: PLD Concurrent Ref-Counted Snapshots + Engine Safety Gates
 * ============================================================================ */
typedef struct {
    TriPiPld   *pld;
    atomic_int  stop;
    int         added;
} PldWriterArg;

static void *pld_writer_thread(void *arg) {
    PldWriterArg *w = (PldWriterArg *)arg;
    int32_t blk[8] = { 900, 901, 902, 903, 904, 905, 906, 907 };
    for (int i = 0; i < 64 && !atomic_load(&w->stop); i++) {
        blk[0] = 1000 + i;
        blk[1] = 2000 + i;
        blk[2] = 3000 + i;
        w->added += tripi_pld_add_corpus_block(w->pld, blk, 8);
    }
    return NULL;
}

int test_pld_concurrent_snapshots(void) {
    TriPiPld *pld = tripi_pld_create(3, 8, 2);
    EXPECT(pld != NULL, "create PLD");
    int32_t init_blk[] = { 10, 20, 30, 40, 50, 60 };
    EXPECT(tripi_pld_add_corpus_block(pld, init_blk, 6) == 6, "seed initial L2 corpus");

    int32_t prompt[] = { 10, 20 };
    tripi_pld_begin_request(pld);
    tripi_pld_prefill(pld, prompt, 2, 0);

    PldWriterArg wa;
    wa.pld = pld;
    atomic_init(&wa.stop, 0);
    wa.added = 0;
    pthread_t th;
    EXPECT(pthread_create(&th, NULL, pld_writer_thread, &wa) == 0, "spawn writer thread");

    /* Repeatedly probe pinned snapshot while writer rotates published snapshots concurrently */
    for (int iter = 0; iter < 500; iter++) {
        int32_t draft[8];
        int src = 0;
        int n = tripi_pld_propose(pld, 30, 4, draft, &src);
        EXPECT(n == 3 && src == 2 && draft[0] == 40 && draft[1] == 50 && draft[2] == 60,
               "pinned L2 snapshot must stay immutable during concurrent ingest");
    }
    atomic_store(&wa.stop, 1);
    pthread_join(th, NULL);
    tripi_pld_end_request(pld);

    /* Next request boundary sees newly published snapshots cleanly */
    tripi_pld_begin_request(pld);
    TriPiPldStats st;
    tripi_pld_get_stats(pld, &st);
    EXPECT(st.corpus_tokens >= 6, "corpus tokens tracked cleanly after concurrent ingest");
    tripi_pld_end_request(pld);
    tripi_pld_destroy(pld);
    return 0;
}


int test_phase7_sha256_hw(void) {
    /* Standard NIST FIPS 180-4 SHA-256 test vectors */
    char hex[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex("", 0, hex);
    EXPECT(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
           "SHA-256 empty mismatch: %s", hex);
    tripi_sha256_bytes_hex("abc", 3, hex);
    EXPECT(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
           "SHA-256 abc mismatch: %s", hex);
    const char *v2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    tripi_sha256_bytes_hex(v2, strlen(v2), hex);
    EXPECT(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0,
           "SHA-256 448-bit mismatch: %s", hex);

    /* Non-uniform 1024-byte multi-block vector + boundary lengths (55,56,63,64,65,119,120,128) */
    uint8_t nu[1024];
    for (size_t i = 0; i < sizeof(nu); i++) nu[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    tripi_sha256_bytes_hex(nu, sizeof(nu), hex);
    EXPECT(strcmp(hex, "15c7be47d93f2f2786bda2b188de3c42c35432ce7ce48b15a8b3d56beacdf896") == 0,
           "SHA-256 1024B non-uniform mismatch: %s", hex);
    struct { size_t n; const char *pfx; } bvecs[] = {
        {  55, "bf914f015cb740a4" }, {  56, "00d0a20468c67ad0" },
        {  63, "3c1b4a8e85b28e59" }, {  64, "b3789bd66f7c5909" },
        {  65, "a003c517e5f4e35f" }, { 119, "9b094733fd1cfbe3" },
        { 120, "8ede23dd142b7217" }, { 128, "88d13d4dadf6d93e" },
    };
    for (size_t bi = 0; bi < sizeof(bvecs) / sizeof(bvecs[0]); bi++) {
        tripi_sha256_bytes_hex(nu, bvecs[bi].n, hex);
        EXPECT(strncmp(hex, bvecs[bi].pfx, 16) == 0,
               "SHA-256 boundary len=%zu mismatch: %s", bvecs[bi].n, hex);
    }

    /* UBSan regression: partial update followed by (NULL, 0) update */
    {
        TriPiSha256 sh0;
        uint8_t d0[TRIPI_SHA256_BYTES];
        tripi_sha256_init(&sh0);
        tripi_sha256_update(&sh0, "ab", 2);
        tripi_sha256_update(&sh0, NULL, 0);
        tripi_sha256_update(&sh0, "c", 1);
        tripi_sha256_update(&sh0, NULL, 0);
        tripi_sha256_final(&sh0, d0);
        tripi_sha256_hex(d0, hex);
        EXPECT(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
               "SHA-256 NULL/0 partial update mismatch: %s", hex);
    }

    /* 1,000,000 x 'a' standard NIST vector + unaligned multi-chunk streaming split parity */
    const size_t N = 1000000u;
    uint8_t *buf = (uint8_t *)malloc(N);
    EXPECT(buf != NULL, "sha256 alloc 1M");
    memset(buf, 'a', N);
    tripi_sha256_bytes_hex(buf, N, hex);
    EXPECT(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0,
           "SHA-256 1M 'a' mismatch: %s", hex);

    /* Stream in irregular unaligned chunks spanning 1..513 bytes with interleaved (NULL, 0) */
    TriPiSha256 sh;
    tripi_sha256_init(&sh);
    const size_t steps[] = { 1, 3, 63, 64, 65, 127, 128, 193, 7, 15, 31, 513 };
    size_t pos = 0, si = 0;
    while (pos < N) {
        size_t chunk = steps[si % (sizeof(steps) / sizeof(steps[0]))];
        if (chunk > N - pos) chunk = N - pos;
        tripi_sha256_update(&sh, buf + pos, chunk);
        if ((si & 3u) == 0) tripi_sha256_update(&sh, NULL, 0);
        pos += chunk;
        si++;
    }
    uint8_t dig[TRIPI_SHA256_BYTES];
    char hex2[TRIPI_SHA256_HEX];
    tripi_sha256_final(&sh, dig);
    tripi_sha256_hex(dig, hex2);
    EXPECT(strcmp(hex, hex2) == 0, "SHA-256 split-chunk mismatch: %s vs %s", hex, hex2);

    /* Non-aligned pointer offset (+3) parity on 8 KiB non-uniform buffer */
    uint8_t raw[8200];
    for (size_t i = 0; i < sizeof(raw); i++) raw[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
    char h0[TRIPI_SHA256_HEX], h1[TRIPI_SHA256_HEX];
    tripi_sha256_bytes_hex(raw, 8192, h0);
    memmove(raw + 3, raw, 8192);
    tripi_sha256_bytes_hex(raw + 3, 8192, h1);
    EXPECT(strcmp(h0, h1) == 0, "SHA-256 unaligned +3 pointer mismatch: %s vs %s", h0, h1);

    free(buf);
    return 0;
}

/* Phase 10 F29b: ABI version check, symbol visibility (no tripi_sha256 leak in libtripi_npu),
 * and $ORIGIN/exe-dir deploy path resolution when running from /tmp (outside repo dir). */
int test_f29_abi_visibility_paths(void) {
    /* F29.3: v4 ABI positive + mismatch rejection */
    uint32_t got = tripi_v4_abi_version();
    EXPECT(got == TRIPI_V4_ABI_VERSION,
           "F29.3 v4 ABI check failed (got=0x%08x exp=0x%08x)", got, (uint32_t)TRIPI_V4_ABI_VERSION);
    EXPECT(got != (TRIPI_V4_ABI_VERSION ^ 1u),
           "F29.3 v4 ABI mismatch check failed (got=0x%08x)", got);

    /* F29.2: libtripi_npu.so must export tripi_npu_* but NOT tripi_sha256_* (zero symbol preemption!) */
    void *dl_npu = tripi_dlopen_lib(NULL, "libtripi_npu.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    EXPECT(dl_npu != NULL, "F29.2 dlopen libtripi_npu.so (%s)", dlerror());
    EXPECT(dlsym(dl_npu, "tripi_npu_graph_abi_fingerprint") != NULL, "F29.2 tripi_npu public symbol missing");
    EXPECT(dlsym(dl_npu, "tripi_sha256_init") == NULL,
           "F29.2 symbol preemption leak: libtripi_npu.so still exports tripi_sha256_init");
    EXPECT(dlsym(dl_npu, "tripi_sha256_update") == NULL,
           "F29.2 symbol preemption leak: libtripi_npu.so still exports tripi_sha256_update");
    EXPECT(dlsym(dl_npu, "tripi_sha256_final") == NULL,
           "F29.2 symbol preemption leak: libtripi_npu.so still exports tripi_sha256_final");

    /* H1 regression guard: libtripi_v4.so must export all tripi_kv_* public functions */
    void *dl_v4 = tripi_dlopen_lib(NULL, "libtripi_v4.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    EXPECT(dl_v4 != NULL, "F29.2 dlopen libtripi_v4.so (%s)", dlerror());
    EXPECT(dlsym(dl_v4, "tripi_kv_head_bytes") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_init") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_free") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_reset") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_copy_prefix") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_write_row") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_read_row") != NULL &&
           dlsym(dl_v4, "tripi_kv_cache_compact_rows") != NULL,
           "F29.2 libtripi_v4.so missing public tripi_kv_* exports");

    /* M4 regression guard: path truncation must fail cleanly (return NULL and clear buffer) */
    char tiny[8];
    EXPECT(tripi_resolve_spv_dir("/some/very/long/shader/path", tiny, sizeof(tiny)) == NULL && tiny[0] == '\0',
           "F29.9 truncated spv override must return NULL");
    EXPECT(tripi_resolve_lib_dir("/some/very/long/library/path", tiny, sizeof(tiny)) == NULL && tiny[0] == '\0',
           "F29.9 truncated lib override must return NULL");

    /* Override precedence: explicit > env > $ORIGIN */
    char ov_buf[1024];
    const char *old_spv_env = getenv("TRIPI_SPV_DIR");
    char saved_spv[1024];
    bool had_spv = (old_spv_env != NULL);
    if (had_spv) snprintf(saved_spv, sizeof(saved_spv), "%s", old_spv_env);
    setenv("TRIPI_SPV_DIR", "/env/spv/dir", 1);
    EXPECT(tripi_resolve_spv_dir("/explicit/spv", ov_buf, sizeof(ov_buf)) != NULL &&
           strcmp(ov_buf, "/explicit/spv") == 0, "F29.9 explicit override must beat env");
    EXPECT(tripi_resolve_spv_dir(NULL, ov_buf, sizeof(ov_buf)) != NULL &&
           strcmp(ov_buf, "/env/spv/dir") == 0, "F29.9 TRIPI_SPV_DIR env override failed");
    if (had_spv) setenv("TRIPI_SPV_DIR", saved_spv, 1); else unsetenv("TRIPI_SPV_DIR");

    /* F29.9: Out-of-tree CWD (/tmp) must still resolve lib & spv dirs via /proc/self/exe (never CWD "build") */
    char old_cwd[1024];
    EXPECT(getcwd(old_cwd, sizeof(old_cwd)) != NULL, "F29.9 getcwd");
    EXPECT(chdir("/tmp") == 0, "F29.9 chdir /tmp");
    char lib_dir[1024], spv_dir[1024];
    const char *lr = tripi_resolve_lib_dir(NULL, lib_dir, sizeof(lib_dir));
    const char *sr = tripi_resolve_spv_dir(NULL, spv_dir, sizeof(spv_dir));
    void *dl_cix = tripi_dlopen_lib(NULL, "libtripi_cix.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    int has_spv = sr && (tripi_dir_has_file(sr, "valhall_head_reduce.spv") ||
                         tripi_dir_has_file(sr, "valhall_vis_bf16.spv"));
    (void)chdir(old_cwd);
    EXPECT(lr != NULL && strcmp(lr, "build") != 0 && dl_cix != NULL,
           "F29.9 out-of-tree lib_dir resolution failed (lib_dir=%s)", lr ? lr : "(null)");
    EXPECT(sr != NULL && strcmp(sr, "build") != 0 && has_spv,
           "F29.9 out-of-tree spv_dir resolution failed (spv_dir=%s)", sr ? sr : "(null)");
    return 0;
}
