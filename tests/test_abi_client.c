/*
 * test_abi_client.c - External C client smoke test for libtripi_engine (R4a / A3).
 *
 * Compiled and linked strictly against installed public headers only
 * (-I<staged>/include/tripi -L<staged>/lib -ltripi_engine).
 *
 * Optional hardware/board mode: set TRIPI_ABI_TEST_MODEL=/path/to/model.gguf
 * to also exercise create -> info -> generate_ids -> generate_ids_ex -> stats
 * parity against a real model through the installed DSO.
 */
#include <tripi_engine_abi.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "ABI client FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

static int guard_eq(const uint8_t *p, size_t n, uint8_t v) {
    for (size_t i = 0; i < n; i++) {
        if (p[i] != v) return 0;
    }
    return 1;
}

typedef struct {
    int count;
    int saw_valid_entry;
} ClientLogprobCtx;

static int client_logprob_cb(const TriPiAbiTokenLogprob *entry, void *user) {
    ClientLogprobCtx *ctx = (ClientLogprobCtx *)user;
    if (!ctx || !entry) return 1;
    ctx->count++;
    if (entry->struct_size == (uint32_t)sizeof(TriPiAbiTokenLogprob) &&
        entry->reserved == 0u &&
        entry->draw_prob >= 0.0f && entry->draw_prob <= 1.0001f) {
        ctx->saw_valid_entry = 1;
    }
    return 0;
}

int main(void) {
    /* 0. Frozen ABI v1.3 struct size invariants */
    CHECK(sizeof(TriPiAbiGenOptions) == TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE,
          "TriPiAbiGenOptions size == 128");
    CHECK(sizeof(TriPiAbiLogitBias) == 8u, "TriPiAbiLogitBias size == 8");
#if defined(__LP64__)
    CHECK(sizeof(TriPiAbiLogprobAlt) == 24u, "TriPiAbiLogprobAlt LP64 size == 24");
    CHECK(sizeof(TriPiAbiTokenLogprob) == 48u, "TriPiAbiTokenLogprob LP64 size == 48");
#endif

    /* 1. ABI version check + v1.0/v1.1/v1.2/v1.3 negotiation + mismatch rejection */
    uint32_t actual = 0;
    CHECK(tripi_engine_abi_version() == TRIPI_ENGINE_ABI_VERSION, "abi version constant");
    CHECK(TRIPI_ENGINE_ABI_VERSION == TRIPI_ENGINE_ABI_V1_3, "abi version is v1.3");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_V1_0, &actual) == 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check v1.0 compat must pass");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_V1_1, &actual) == 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check v1.1 compat must pass");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_V1_2, &actual) == 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check v1.2 compat must pass");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION, &actual) == 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check exact v1.3 match");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION + (1u << 16), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check major mismatch must fail");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION + 1u, &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check newer minor mismatch must fail");

    const char *ver = tripi_engine_version_string();
    CHECK(ver != NULL && strcmp(ver, TRIPI_VERSION) == 0, "version string matches header");

    /* 2. Legacy defaults + v1.1 capacity-checked sized defaults with guard bytes */
    TriPiAbiEngineConfig cfg;
    tripi_abi_config_default(&cfg);
    CHECK(cfg.struct_size == sizeof(cfg), "config struct_size");
    CHECK(cfg.tmax == 4096 && cfg.kv_type == -1, "config defaults");

    TriPiAbiGenParams gp;
    tripi_abi_gen_params_default(&gp);
    CHECK(gp.struct_size == sizeof(gp), "gen_params struct_size");
    CHECK(gp.max_new == 128 && gp.top_k == 40, "gen_params defaults");

    {
        uint8_t buf[192];
        memset(buf, 0xA5, sizeof(buf));
        CHECK(tripi_abi_config_default_sized((TriPiAbiEngineConfig *)buf, sizeof(cfg) - 1u) != 0,
              "short config capacity rejected");
        CHECK(guard_eq(buf, sizeof(buf), 0xA5), "short config capacity wrote 0 bytes");
        CHECK(tripi_abi_config_default_sized((TriPiAbiEngineConfig *)buf, sizeof(buf)) == 0,
              "oversized config capacity accepted");
        CHECK(memcmp(buf, &cfg, sizeof(cfg)) == 0, "sized config matches legacy default");
        CHECK(guard_eq(buf + sizeof(cfg), sizeof(buf) - sizeof(cfg), 0xA5),
              "sized config preserved trailing guard bytes");

        memset(buf, 0xA5, sizeof(buf));
        CHECK(tripi_abi_gen_params_default_sized((TriPiAbiGenParams *)buf, sizeof(gp) - 1u) != 0,
              "short gen_params capacity rejected");
        CHECK(guard_eq(buf, sizeof(buf), 0xA5), "short gen_params capacity wrote 0 bytes");
        CHECK(tripi_abi_gen_params_default_sized((TriPiAbiGenParams *)buf, sizeof(buf)) == 0,
              "oversized gen_params capacity accepted");
        CHECK(memcmp(buf, &gp, sizeof(gp)) == 0, "sized gen_params matches legacy default");
        CHECK(guard_eq(buf + sizeof(gp), sizeof(buf) - sizeof(gp), 0xA5),
              "sized gen_params preserved trailing guard bytes");

        memset(buf, 0xA5, sizeof(buf));
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)buf, 15u) != 0 &&
              tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)buf, 24u) != 0 &&
              tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)buf, 96u) != 0,
              "bad gen_options capacities rejected");
        CHECK(guard_eq(buf, sizeof(buf), 0xA5), "bad gen_options capacity wrote 0 bytes");
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)buf,
                                                  TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE) == 0,
              "16B header gen_options capacity accepted");
        CHECK(guard_eq(buf + TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE,
                       sizeof(buf) - TRIPI_ABI_GEN_OPTIONS_HEADER_SIZE, 0xA5),
              "16B header gen_options preserved trailing guard bytes");

        memset(buf, 0xA5, sizeof(buf));
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)buf,
                                                  TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE) == 0,
              "64B v1.1 gen_options capacity accepted");
        CHECK(guard_eq(buf + TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE,
                       sizeof(buf) - TRIPI_ABI_GEN_OPTIONS_V1_1_SIZE, 0xA5),
              "64B v1.1 gen_options preserved trailing guard bytes");

        memset(buf, 0xA5, sizeof(buf));
        CHECK(tripi_abi_gen_options_default_sized((TriPiAbiGenOptions *)buf, sizeof(buf)) == 0,
              "oversized 192B gen_options capacity accepted");
        CHECK(guard_eq(buf + TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE,
                       sizeof(buf) - TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE, 0xA5),
              "128B v1.3 gen_options preserved trailing guard bytes");

        TriPiAbiGenOptions opts;
        CHECK(tripi_abi_gen_options_default_sized(&opts, sizeof(opts)) == 0,
              "full 128B gen_options initialized");
        CHECK(opts.struct_size == TRIPI_ABI_GEN_OPTIONS_V1_3_SIZE &&
              opts.abi_version == TRIPI_ENGINE_ABI_VERSION &&
              opts.flags == TRIPI_ABI_GEN_OPT_FLAG_NONE &&
              opts.min_p == 0.0f && opts.typical_p == 1.0f &&
              opts.logprobs == 0u && opts.reserved_v1_3 == 0ULL,
              "full v1.3 gen_options defaults");
    }

    /* 3. Invalid create/info/generate_ids_ex inputs fail cleanly */
    CHECK(tripi_abi_engine_create(NULL) == NULL, "null config rejected");
    CHECK(tripi_abi_engine_create(&cfg) == NULL, "null gguf_path rejected");

    TriPiAbiEngineConfig bad_cfg = cfg;
    bad_cfg.struct_size = 4;
    bad_cfg.gguf_path = "/nonexistent/model.gguf";
    CHECK(tripi_abi_engine_create(&bad_cfg) == NULL, "bad struct_size rejected");

    cfg.gguf_path = "/nonexistent/tripi_abi_smoke_missing.gguf";
    CHECK(tripi_abi_engine_create(&cfg) == NULL, "missing gguf rejected cleanly");

    TriPiAbiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info);
    CHECK(tripi_abi_engine_info(NULL, &info) != 0, "null engine info rejected");

    const int32_t dummy_prompt[2] = { 1, 2 };
    TriPiAbiGenOptions opts;
    CHECK(tripi_abi_gen_options_default_sized(&opts, sizeof(opts)) == 0, "opts default");
    CHECK(tripi_abi_engine_generate_ids_ex(NULL, dummy_prompt, 2, &gp, &opts,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "null engine generate_ids_ex rejected");
    opts.flags = 1ULL;
    CHECK(tripi_abi_engine_generate_ids_ex(NULL, dummy_prompt, 2, &gp, &opts,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "unknown flags generate_ids_ex rejected");
    opts.flags = 0ULL;
    opts.reserved_v1_3 = 1ULL;
    CHECK(tripi_abi_engine_generate_ids_ex(NULL, dummy_prompt, 2, &gp, &opts,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "non-zero reserved_v1_3 generate_ids_ex rejected");
    opts.reserved_v1_3 = 0ULL;
    opts.logprobs = 0u;
    opts.logprob_cb = client_logprob_cb;
    CHECK(tripi_abi_engine_generate_ids_ex(NULL, dummy_prompt, 2, &gp, &opts,
                                           NULL, NULL, NULL, NULL, NULL) != 0,
          "logprob_cb without logprobs=1 rejected");

    /* 3b. ABI v1.2 tokenizer wrappers: NULL / invalid-argument safety */
    {
        int32_t n_ids = 99;
        size_t out_len = 99u;
        CHECK(tripi_abi_engine_vocab_size(NULL) == -1, "null engine vocab_size returns -1");
        CHECK(tripi_abi_engine_encode(NULL, "hi", 2u, false, false, NULL, 0, &n_ids) ==
              TRIPI_ABI_ERR_INVALID_ARG && n_ids == 0,
              "null engine encode rejected");
        CHECK(tripi_abi_engine_encode(NULL, "hi", 2u, false, false, NULL, 0, NULL) ==
              TRIPI_ABI_ERR_INVALID_ARG,
              "null out_n_ids encode rejected");
        CHECK(tripi_abi_engine_decode(NULL, dummy_prompt, 2, true, NULL, 0u, &out_len) ==
              TRIPI_ABI_ERR_INVALID_ARG && out_len == 0u,
              "null engine decode rejected");
        CHECK(tripi_abi_engine_decode(NULL, dummy_prompt, 2, true, NULL, 0u, NULL) ==
              TRIPI_ABI_ERR_INVALID_ARG,
              "null out_len decode rejected");
        CHECK(tripi_abi_engine_decode_piece(NULL, 0, NULL, 0u, &out_len) ==
              TRIPI_ABI_ERR_INVALID_ARG && out_len == 0u,
              "null engine decode_piece rejected");
        CHECK(tripi_abi_engine_decode_piece(NULL, 0, NULL, 0u, NULL) ==
              TRIPI_ABI_ERR_INVALID_ARG,
              "null out_len decode_piece rejected");
    }

    /* 4. Registry introspection & resolved config JSON fallback */
    size_t n_reg = tripi_abi_registry_count();
    CHECK(n_reg >= 7, "built-in registry count >= 7");
    bool saw_dense = false, saw_moe = false, saw_qwen4 = false;
    for (size_t i = 0; i < n_reg; i++) {
        const char *name = tripi_abi_registry_name(i);
        CHECK(name != NULL && name[0] != '\0', "registry entry name non-empty");
        if (strcmp(name, "dense") == 0)    saw_dense = true;
        if (strcmp(name, "moe") == 0)      saw_moe = true;
        if (strcmp(name, "qwen4exp") == 0) saw_qwen4 = true;
    }
    CHECK(saw_dense && saw_moe && saw_qwen4, "expected built-in descriptors present");
    CHECK(tripi_abi_registry_name(n_reg + 10) == NULL, "out-of-range registry index returns NULL");

    char jbuf[128];
    size_t jlen = tripi_abi_engine_resolved_config_json(NULL, jbuf, sizeof(jbuf));
    CHECK(jlen == 2 && strcmp(jbuf, "{}") == 0, "null engine config json fallback");

    /* 5. Optional real-model board smoke path (TRIPI_ABI_TEST_MODEL) */
    const char *model_path = getenv("TRIPI_ABI_TEST_MODEL");
    if (model_path && model_path[0]) {
        TriPiAbiEngineConfig mcfg;
        CHECK(tripi_abi_config_default_sized(&mcfg, sizeof(mcfg)) == 0, "model cfg default");
        mcfg.gguf_path = model_path;
        mcfg.tmax      = 256;
        TriPiEngine *eng = tripi_abi_engine_create(&mcfg);
        CHECK(eng != NULL, "real model create");

        TriPiAbiEngineInfo minfo;
        memset(&minfo, 0, sizeof(minfo));
        minfo.struct_size = (uint32_t)sizeof(minfo);
        CHECK(tripi_abi_engine_info(eng, &minfo) == 0 && minfo.vocab > 0, "real model info");

        int32_t v_sz = tripi_abi_engine_vocab_size(eng);
        CHECK(v_sz > 0, "real model vocab_size");

        /* Exercise v1.2 tokenizer encode -> decode -> decode_piece on live model */
        const char *sample_txt = "Hello TriPi";
        int32_t req_toks = 0;
        CHECK(tripi_abi_engine_encode(eng, sample_txt, strlen(sample_txt), false, false,
                                      NULL, 0, &req_toks) == TRIPI_ABI_OK && req_toks > 0,
              "real model encode capacity query");
        int32_t *enc_buf = (int32_t *)malloc((size_t)req_toks * sizeof(int32_t));
        CHECK(enc_buf != NULL, "alloc enc_buf");
        if (req_toks > 1) {
            int32_t need_retry = 0;
            CHECK(tripi_abi_engine_encode(eng, sample_txt, strlen(sample_txt), false, false,
                                          enc_buf, req_toks - 1, &need_retry) ==
                  TRIPI_ABI_ERR_BUFFER_TOO_SMALL && need_retry == req_toks,
                  "real model encode truncation error");
        }
        int32_t got_toks = 0;
        CHECK(tripi_abi_engine_encode(eng, sample_txt, strlen(sample_txt), false, false,
                                      enc_buf, req_toks, &got_toks) == TRIPI_ABI_OK &&
              got_toks == req_toks, "real model encode exact");

        size_t dec_need = 0u;
        CHECK(tripi_abi_engine_decode(eng, enc_buf, got_toks, true, NULL, 0u, &dec_need) ==
              TRIPI_ABI_OK && dec_need > 0u, "real model decode capacity query");
        char *dec_buf = (char *)malloc(dec_need + 1u);
        CHECK(dec_buf != NULL, "alloc dec_buf");
        size_t dec_got = 0u;
        CHECK(tripi_abi_engine_decode(eng, enc_buf, got_toks, true, dec_buf, dec_need + 1u,
                                      &dec_got) == TRIPI_ABI_OK &&
              dec_got == dec_need && dec_buf[dec_got] == '\0', "real model decode exact");

        size_t piece_need = 0u;
        CHECK(tripi_abi_engine_decode_piece(eng, enc_buf[0], NULL, 0u, &piece_need) ==
              TRIPI_ABI_OK, "real model decode_piece capacity query");
        CHECK(tripi_abi_engine_decode_piece(eng, -1, NULL, 0u, &piece_need) ==
              TRIPI_ABI_ERR_INVALID_TOKEN_ID, "real model decode_piece invalid id");
        CHECK(tripi_abi_engine_decode_piece(eng, v_sz, NULL, 0u, &piece_need) ==
              TRIPI_ABI_ERR_INVALID_TOKEN_ID, "real model decode_piece oob id");
        free(dec_buf);
        free(enc_buf);

        TriPiAbiGenParams mgp;
        CHECK(tripi_abi_gen_params_default_sized(&mgp, sizeof(mgp)) == 0, "model gp default");
        mgp.max_new     = 4;
        mgp.temperature = 0.0f;
        mgp.seed        = 42ULL;

        TriPiAbiGenStats st0, st1;
        memset(&st0, 0, sizeof(st0));
        memset(&st1, 0, sizeof(st1));
        st0.struct_size = (uint32_t)sizeof(st0);
        st1.struct_size = (uint32_t)sizeof(st1);

        int32_t *ids0 = NULL, *ids1 = NULL;
        int n0 = 0, n1 = 0;
        const int32_t p[2] = { 1, 2 };
        CHECK(tripi_abi_engine_generate_ids(eng, p, 2, &mgp, NULL, NULL, &ids0, &n0, &st0) == 0,
              "real model generate_ids");
        tripi_abi_engine_reset(eng);

        TriPiAbiGenOptions mopts;
        CHECK(tripi_abi_gen_options_default_sized(&mopts, sizeof(mopts)) == 0, "model opts default");
        CHECK(tripi_abi_engine_generate_ids_ex(eng, p, 2, &mgp, &mopts, NULL, NULL,
                                               &ids1, &n1, &st1) == 0,
              "real model generate_ids_ex");
        CHECK(n0 == n1 && (n0 == 0 || memcmp(ids0, ids1, (size_t)n0 * sizeof(int32_t)) == 0),
              "real model generate_ids vs generate_ids_ex parity");

        /* Exercise v1.3 sampler & logprob callback through installed libtripi_engine.so.1 */
        tripi_abi_engine_reset(eng);
        ClientLogprobCtx lp_ctx = { 0, 0 };
        mopts.min_p        = 0.05f;
        mopts.typical_p    = 0.95f;
        mopts.logprobs     = 1u;
        mopts.top_logprobs = 3;
        mopts.logprob_cb   = client_logprob_cb;
        mopts.logprob_user = &lp_ctx;
        int32_t *ids2 = NULL;
        int n2 = 0;
        CHECK(tripi_abi_engine_generate_ids_ex(eng, p, 2, &mgp, &mopts, NULL, NULL,
                                               &ids2, &n2, NULL) == 0,
              "real model generate_ids_ex v1.3 logprobs");
        CHECK(n2 == 0 || (lp_ctx.count == n2 && lp_ctx.saw_valid_entry),
              "real model v1.3 logprob callback invoked for each generated token");
        tripi_abi_free(ids2);
        tripi_abi_free(ids0);
        tripi_abi_free(ids1);
        tripi_abi_engine_destroy(eng);
    }

    /* 6. NULL-safe last_error/destroy/reset/free */
    CHECK(tripi_abi_engine_last_error(NULL) == -1, "null engine last_error");
    tripi_abi_engine_reset(NULL);
    tripi_abi_engine_destroy(NULL);
    tripi_abi_free(NULL);

    printf("test_abi_client: PASS (ABI=0x%08x version=%s registry=%zu)\n",
           actual, ver, n_reg);
    return 0;
}
