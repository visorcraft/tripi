/*
 * test_abi_client.c - External C client smoke test for libtripi_engine (R4a).
 *
 * Compiled and linked strictly against installed public headers only
 * (-I<staged>/include/tripi -L<staged>/lib -ltripi_engine).
 */
#include <tripi_engine_abi.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "ABI client FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

int main(void) {
    /* 1. ABI version check + mismatch rejection */
    uint32_t actual = 0;
    CHECK(tripi_engine_abi_version() == TRIPI_ENGINE_ABI_VERSION, "abi version constant");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION, &actual) == 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check exact match");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION + (1u << 16), &actual) != 0 &&
          actual == TRIPI_ENGINE_ABI_VERSION, "abi check major mismatch must fail");
    CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION + 1u, &actual) != 0,
          "abi check newer minor mismatch must fail");

    const char *ver = tripi_engine_version_string();
    CHECK(ver != NULL && strcmp(ver, TRIPI_VERSION) == 0, "version string matches header");

    /* 2. Config / GenParams defaults + struct_size validation */
    TriPiAbiEngineConfig cfg;
    tripi_abi_config_default(&cfg);
    CHECK(cfg.struct_size == sizeof(cfg), "config struct_size");
    CHECK(cfg.tmax == 4096 && cfg.kv_type == -1, "config defaults");

    TriPiAbiGenParams gp;
    tripi_abi_gen_params_default(&gp);
    CHECK(gp.struct_size == sizeof(gp), "gen_params struct_size");
    CHECK(gp.max_new == 128 && gp.top_k == 40, "gen_params defaults");

    /* 3. Invalid create inputs fail cleanly (NULL path, bad struct_size, missing model) */
    CHECK(tripi_abi_engine_create(NULL) == NULL, "null config rejected");
    CHECK(tripi_abi_engine_create(&cfg) == NULL, "null gguf_path rejected");

    TriPiAbiEngineConfig bad_cfg = cfg;
    bad_cfg.struct_size = 4;
    bad_cfg.gguf_path = "/nonexistent/model.gguf";
    CHECK(tripi_abi_engine_create(&bad_cfg) == NULL, "bad struct_size rejected");

    cfg.gguf_path = "/nonexistent/tripi_abi_smoke_missing.gguf";
    CHECK(tripi_abi_engine_create(&cfg) == NULL, "missing gguf rejected cleanly");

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

    /* 5. NULL-safe destroy/reset/free */
    tripi_abi_engine_reset(NULL);
    tripi_abi_engine_destroy(NULL);
    tripi_abi_free(NULL);

    printf("test_abi_client: PASS (ABI=0x%08x version=%s registry=%zu)\n",
           actual, ver, n_reg);
    return 0;
}
