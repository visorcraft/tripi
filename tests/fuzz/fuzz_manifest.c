/*
 * fuzz_manifest.c - libFuzzer + standalone sanitizer replay harness for S8
 *                   Ollama Modelfile parser, strict JSON manifest parser,
 *                   digest/blob-path/model-name validators, and remote URL/SSRF
 *                   validator (csrc/tripi_ollama_hub.{h,c}).
 *
 * Explicit sources:
 *   tests/fuzz/fuzz_manifest.c csrc/tripi_ollama_hub.c csrc/tripi_upload.c
 *   csrc/tripi_model_manager.c csrc/tripi_lora_registry.c csrc/tripi_req_opts.c
 *   csrc/tripi_auth.c csrc/tripi_strict_cfg.c csrc/tripi_server_http.c
 *   csrc/tripi_json.c csrc/tripi_hash.c csrc/tripi_tools.c -lm -pthread
 */
#define _GNU_SOURCE

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_ollama_hub.h"

#define FUZZ_MANIFEST_MAX_BYTES (160u * 1024u)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size > FUZZ_MANIFEST_MAX_BYTES) return 0;

    /* Copy into an exact-sized heap buffer so ASan detects 1-byte over-reads
     * AND detects any borrowed pointer if accessed after free(copy). */
    char *copy = (char *)malloc(size ? size : 1u);
    if (!copy) return 0;
    if (size > 0u) memcpy(copy, data, size);
    else copy[0] = '\0';

    char err[192] = {0};

    /* 1. Exercise strict digest, blob path, model name, and URL/SSRF validators */
    {
        uint8_t dig_bytes[TRIPI_SHA256_BYTES];
        char dig_hex[TRIPI_SHA256_HEX];
        char canon[TRIPI_HUB_MAX_MODEL_NAME_LEN + 1u];

        (void)tripi_ollama_hub_validate_digest(copy, size, dig_bytes, dig_hex);
        (void)tripi_ollama_hub_validate_model_name(copy, size, canon, sizeof(canon), err, sizeof(err));

        char cstr[512];
        size_t clen = size < (sizeof(cstr) - 1u) ? size : (sizeof(cstr) - 1u);
        if (clen > 0u) memcpy(cstr, copy, clen);
        cstr[clen] = '\0';

        char out_dig[TRIPI_HUB_DIGEST_BUF];
        (void)tripi_ollama_hub_validate_blob_path(cstr, out_dig, dig_hex, err, sizeof(err));
        (void)tripi_ollama_hub_is_ssrf_ip(cstr);

        TriPiHubRemoteConfig rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.require_https = true;
        rcfg.require_tls_verify = true;
        snprintf(rcfg.allowed_hosts[0], sizeof(rcfg.allowed_hosts[0]), "registry.trusted.example");
        rcfg.n_allowed_hosts = 1u;
        char host[TRIPI_HUB_MAX_HOST_LEN + 1u];
        uint16_t port = 0u;
        (void)tripi_ollama_hub_validate_remote_url(&rcfg, cstr, host, sizeof(host), &port, err, sizeof(err));
    }

    /* 2. Exercise bounded Modelfile parser + verify owned string lifetime after freeing input */
    {
        TriPiHubParsedModelfile mf;
        TriPiHubError rc = tripi_ollama_hub_parse_modelfile(copy, size, &mf, err, sizeof(err));
        if (rc == TRIPI_HUB_OK) {
            /* Touch all owned fields */
            (void)strlen(mf.from_ref);
            if (mf.tmpl)          (void)strlen(mf.tmpl);
            if (mf.system_prompt) (void)strlen(mf.system_prompt);
            if (mf.license_text)  (void)strlen(mf.license_text);
            for (size_t i = 0u; i < mf.n_adapters; i++) {
                (void)strlen(mf.adapters[i].id);
                (void)strlen(mf.adapters[i].digest);
            }
        }
        tripi_ollama_hub_parsed_modelfile_free(&mf);
    }

    /* 3. Exercise strict JSON manifest parser + verify owned string lifetime after freeing copy */
    TriPiHubManifest manifest;
    TriPiHubError mrc = tripi_ollama_hub_parse_manifest_json(copy, size, &manifest, err, sizeof(err));
    free(copy);

    if (mrc == TRIPI_HUB_OK) {
        /* Every string must be owned independently of the freed input buffer */
        (void)strlen(manifest.model);
        (void)strlen(manifest.base_from);
        (void)strlen(manifest.model_digest);
        (void)strlen(manifest.manifest_digest);
        if (manifest.tmpl)          (void)strlen(manifest.tmpl);
        if (manifest.system_prompt) (void)strlen(manifest.system_prompt);
        if (manifest.license_text)  (void)strlen(manifest.license_text);
        for (size_t i = 0u; i < manifest.n_files; i++) {
            (void)strlen(manifest.files[i].name);
            (void)strlen(manifest.files[i].digest);
        }
        for (size_t i = 0u; i < manifest.n_adapters; i++) {
            (void)strlen(manifest.adapters[i].id);
            (void)strlen(manifest.adapters[i].digest);
        }
    }
    tripi_ollama_hub_manifest_free(&manifest);

    return 0;
}
