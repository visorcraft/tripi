/*
 * packaging/example_consumer/main.c
 *
 * External C11 consumer verifying TriPi's installed public narrow ABI via both
 * CMake (TriPi::engine) and pkg-config (tripi.pc), using installed headers only.
 */
#include <tripi_engine_abi.h>
#include <tripi_version.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CONSUMER_CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "tripi_example_consumer FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

int main(int argc, char **argv) {
    uint32_t actual_abi = 0;
    CONSUMER_CHECK(tripi_engine_check_abi(TRIPI_ENGINE_ABI_VERSION, &actual_abi) == 0,
                   "ABI version negotiation failed");
    CONSUMER_CHECK(actual_abi == tripi_engine_abi_version(),
                   "ABI version mismatch between check_abi and abi_version");

    const char *ver = tripi_engine_version_string();
    CONSUMER_CHECK(ver != NULL && strcmp(ver, TRIPI_VERSION) == 0,
                   "runtime version string does not match tripi_version.h");

    TriPiAbiEngineConfig cfg;
    CONSUMER_CHECK(tripi_abi_config_default_sized(&cfg, sizeof(cfg)) == 0,
                   "tripi_abi_config_default_sized failed");
    CONSUMER_CHECK(cfg.struct_size == (uint32_t)sizeof(cfg),
                   "unexpected TriPiAbiEngineConfig struct_size");

    TriPiAbiGenParams gp;
    CONSUMER_CHECK(tripi_abi_gen_params_default_sized(&gp, sizeof(gp)) == 0,
                   "tripi_abi_gen_params_default_sized failed");
    CONSUMER_CHECK(gp.struct_size == (uint32_t)sizeof(gp),
                   "unexpected TriPiAbiGenParams struct_size");

    TriPiAbiGenOptions opts;
    CONSUMER_CHECK(tripi_abi_gen_options_default_sized(&opts, sizeof(opts)) == 0,
                   "tripi_abi_gen_options_default_sized failed");
    CONSUMER_CHECK(opts.struct_size == (uint32_t)sizeof(opts),
                   "unexpected TriPiAbiGenOptions struct_size");

    size_t n_reg = tripi_abi_registry_count();
    CONSUMER_CHECK(n_reg >= 7, "expected at least 7 built-in architecture descriptors");
    CONSUMER_CHECK(tripi_abi_registry_name(0) != NULL, "first registry descriptor name is NULL");

    char jbuf[64];
    size_t jlen = tripi_abi_engine_resolved_config_json(NULL, jbuf, sizeof(jbuf));
    CONSUMER_CHECK(jlen == 2u && strcmp(jbuf, "{}") == 0,
                   "NULL engine resolved config fallback mismatch");
    CONSUMER_CHECK(tripi_abi_engine_vocab_size(NULL) == -1,
                   "NULL engine vocab_size did not return -1");

    /* Optional real-model smoke check when invoked with a GGUF path on CIX P1. */
    const char *model_path = (argc > 1 && argv[1][0]) ? argv[1] : getenv("TRIPI_EXAMPLE_MODEL");
    if (model_path && model_path[0]) {
        cfg.gguf_path = model_path;
        TriPiEngine *eng = tripi_abi_engine_create(&cfg);
        CONSUMER_CHECK(eng != NULL, "tripi_abi_engine_create failed for model");

        TriPiAbiEngineInfo info;
        memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        CONSUMER_CHECK(tripi_abi_engine_info(eng, &info) == 0 && info.vocab > 0,
                       "tripi_abi_engine_info failed");
        printf("tripi_example_consumer: model arch=%s vocab=%d tmax=%d\n",
               info.arch, info.vocab, info.tmax);
        tripi_abi_engine_destroy(eng);
    }

    printf("tripi_example_consumer: OK version=%s abi=0x%08x registry=%zu\n",
           ver, actual_abi, n_reg);
    return 0;
}
