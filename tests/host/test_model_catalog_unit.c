/*
 * test_model_catalog_unit.c - Host-native ASan+UBSan+LSan unit suite for S3 owned
 *                             model catalog parser & legacy synthesis (tripi_model_manager).
 */
#define _GNU_SOURCE

#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_model_manager.h"

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

static void expect_parse_fail(const char *label, const char *json, size_t len) {
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    int rc = tripi_model_catalog_parse_json(json, len, &cat, err, sizeof(err));
    CHECK(rc != 0, "%s: expected parse failure, but succeeded", label);
    CHECK(err[0] != '\0', "%s: expected non-empty diagnostic on failure", label);
    CHECK(cat.n_models == 0 && cat.models == NULL, "%s: output catalog must remain empty on failure", label);
    tripi_model_catalog_free(&cat);
}

static void expect_parse_fail_cstr(const char *label, const char *json) {
    expect_parse_fail(label, json, strlen(json));
}

static void test_valid_two_model_catalog_and_file_io(void) {
    const char *json =
        "{\n"
        "  \"ram_budget_bytes\": 18446744073709551615,\n"
        "  \"models\": [\n"
        "    {\n"
        "      \"id\": \"google/gemma-4-e2b:q4\",\n"
        "      \"aliases\": [\"gemma4\", \"gemma-4:latest\"],\n"
        "      \"model_path\": \"/opt/models/gemma-4-e2b.gguf\",\n"
        "      \"drafter_path\": \"/opt/models/gemma-4-dspark.gguf\",\n"
        "      \"lora_path\": \"/opt/loras/coding-v1.safetensors\",\n"
        "      \"stream_path\": \"/nvme/streams/gemma4.tstream\",\n"
        "      \"checkpoint_dir\": \"/var/lib/tripi/ckpts/gemma4\",\n"
        "      \"mmproj_path\": \"/opt/models/gemma-4-mmproj.gguf\",\n"
        "      \"tnpu_path\": \"/opt/npu/gemma-4.tnpu\",\n"
        "      \"npu_cache_dir\": \"/var/cache/tripi/npu/gemma4\",\n"
        "      \"spv_dir\": \"/usr/local/share/tripi/shaders\",\n"
        "      \"role\": \"vision\",\n"
        "      \"template\": \"gemma4\",\n"
        "      \"resident_bytes\": 9007199254740993,\n"
        "      \"preload\": true,\n"
        "      \"pinned\": true,\n"
        "      \"device_policy\": \"accel\",\n"
        "      \"n_threads\": 7,\n"
        "      \"tmax\": 32768,\n"
        "      \"kv_type\": \"q8_0\",\n"
        "      \"kv_window\": 8192,\n"
        "      \"kv_sinks\": 64,\n"
        "      \"gpu_head_frac\": 0.35,\n"
        "      \"max_batch\": 8,\n"
        "      \"max_queued\": 128,\n"
        "      \"max_queued_per_tenant\": 32,\n"
        "      \"queue_timeout_ms\": 15000,\n"
        "      \"default_max_tokens\": 1024,\n"
        "      \"default_temperature\": 0.7,\n"
        "      \"default_top_k\": 64,\n"
        "      \"default_top_p\": 0.9,\n"
        "      \"default_repeat_penalty\": 1.1,\n"
        "      \"npu_policy\": \"on\",\n"
        "      \"gpu_head_policy\": \"on\",\n"
        "      \"bounded_kv_policy\": \"bounded\"\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"qwen3.5-35b-a3b\",\n"
        "      \"gguf_path\": \"/opt/models/qwen3.5-35b-a3b.gguf\",\n"
        "      \"resident_bytes\": 21474836480,\n"
        "      \"drafter_path\": null,\n"
        "      \"template\": null,\n"
        "      \"aliases\": null\n"
        "    }\n"
        "  ]\n"
        "}\n";

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    int rc = tripi_model_catalog_parse_json(json, strlen(json), &cat, err, sizeof(err));
    CHECK(rc == 0, "valid 2-model catalog should parse: %s", err);
    CHECK(cat.ram_budget_bytes == UINT64_MAX, "ram_budget_bytes exact UINT64_MAX");
    CHECK(!cat.is_legacy_single, "catalog is not legacy single");
    CHECK(cat.n_models == 2, "2 models parsed");

    if (rc == 0 && cat.n_models == 2) {
        const TriPiCatalogModelSpec *m0 = &cat.models[0];
        CHECK(strcmp(m0->id, "google/gemma-4-e2b:q4") == 0, "m0 id");
        CHECK(m0->n_aliases == 2, "m0 alias count");
        CHECK(strcmp(m0->aliases[0], "gemma4") == 0, "m0 alias 0");
        CHECK(strcmp(m0->aliases[1], "gemma-4:latest") == 0, "m0 alias 1");
        CHECK(strcmp(m0->model_path, "/opt/models/gemma-4-e2b.gguf") == 0, "m0 model_path");
        CHECK(strcmp(m0->drafter_path, "/opt/models/gemma-4-dspark.gguf") == 0, "m0 drafter_path");
        CHECK(strcmp(m0->lora_path, "/opt/loras/coding-v1.safetensors") == 0, "m0 lora_path");
        CHECK(strcmp(m0->stream_path, "/nvme/streams/gemma4.tstream") == 0, "m0 stream_path");
        CHECK(strcmp(m0->checkpoint_dir, "/var/lib/tripi/ckpts/gemma4") == 0, "m0 checkpoint_dir");
        CHECK(strcmp(m0->mmproj_path, "/opt/models/gemma-4-mmproj.gguf") == 0, "m0 mmproj_path");
        CHECK(strcmp(m0->tnpu_path, "/opt/npu/gemma-4.tnpu") == 0, "m0 tnpu_path");
        CHECK(strcmp(m0->npu_cache_dir, "/var/cache/tripi/npu/gemma4") == 0, "m0 npu_cache_dir");
        CHECK(strcmp(m0->spv_dir, "/usr/local/share/tripi/shaders") == 0, "m0 spv_dir");
        CHECK(m0->role == TRIPI_MODEL_ROLE_VISION, "m0 role");
        CHECK(strcmp(m0->template_name, "gemma4") == 0, "m0 template");
        CHECK(m0->resident_bytes == 9007199254740993ULL, "m0 exact >2^53 resident_bytes");
        CHECK(m0->preload == true, "m0 preload");
        CHECK(m0->pinned == true, "m0 pinned");
        CHECK(m0->ttl_seconds == -1LL, "m0 pinned implies ttl_seconds=-1");
        CHECK(m0->device_policy == TRIPI_DEV_POLICY_ACCEL, "m0 device_policy");
        CHECK(m0->n_threads == 7, "m0 n_threads");
        CHECK(m0->tmax == 32768, "m0 tmax");
        CHECK(m0->kv_type == 1, "m0 kv_type q8_0");
        CHECK(m0->kv_window == 8192 && m0->kv_sinks == 64, "m0 kv window/sinks");
        CHECK(fabsf(m0->gpu_head_frac - 0.35f) < 1e-6f, "m0 gpu_head_frac");
        CHECK(m0->max_batch == 8, "m0 max_batch");
        CHECK(m0->max_queued == 128 && m0->max_queued_per_tenant == 32, "m0 queue limits");
        CHECK(m0->queue_timeout_ms == 15000, "m0 queue_timeout_ms");
        CHECK(m0->default_max_tokens == 1024, "m0 default_max_tokens");
        CHECK(fabsf(m0->default_temperature - 0.7f) < 1e-6f, "m0 default_temperature");
        CHECK(m0->default_top_k == 64, "m0 default_top_k");
        CHECK(fabsf(m0->default_top_p - 0.9f) < 1e-6f, "m0 default_top_p");
        CHECK(fabsf(m0->default_repeat_penalty - 1.1f) < 1e-6f, "m0 default_repeat_penalty");
        CHECK(m0->npu_policy == TRIPI_POLICY_ON, "m0 npu_policy");
        CHECK(m0->gpu_head_policy == TRIPI_POLICY_ON, "m0 gpu_head_policy");
        CHECK(m0->bounded_kv_policy == TRIPI_POLICY_ON, "m0 bounded_kv_policy");

        /* Check m1 defaults & gguf_path alias */
        const TriPiCatalogModelSpec *m1 = &cat.models[1];
        CHECK(strcmp(m1->id, "qwen3.5-35b-a3b") == 0, "m1 id");
        CHECK(m1->n_aliases == 0 && m1->aliases == NULL, "m1 null aliases");
        CHECK(strcmp(m1->model_path, "/opt/models/qwen3.5-35b-a3b.gguf") == 0, "m1 gguf_path mapped to model_path");
        CHECK(m1->drafter_path == NULL && m1->lora_path == NULL && m1->template_name == NULL, "m1 optional nulls");
        CHECK(m1->role == TRIPI_MODEL_ROLE_CHAT, "m1 default role");
        CHECK(m1->resident_bytes == 21474836480ULL, "m1 resident_bytes");
        CHECK(m1->preload == false && m1->pinned == false && m1->ttl_seconds == 300LL, "m1 default residency");
        CHECK(m1->device_policy == TRIPI_DEV_POLICY_AUTO, "m1 default device_policy");
        CHECK(m1->n_threads == 0 && m1->tmax == 4096 && m1->kv_type == -1, "m1 default engine params");
        CHECK(m1->max_batch == 4 && m1->max_queued == 64 && m1->max_queued_per_tenant == 16 &&
              m1->queue_timeout_ms == 0, "m1 default scheduler params");
        CHECK(m1->default_max_tokens == 512 && m1->default_temperature == 0.0f &&
              m1->default_top_k == 40 && fabsf(m1->default_top_p - 0.95f) < 1e-6f &&
              fabsf(m1->default_repeat_penalty - 1.0f) < 1e-6f, "m1 default gen params");
        CHECK(m1->npu_policy == TRIPI_POLICY_AUTO && m1->gpu_head_policy == TRIPI_POLICY_OFF &&
              m1->bounded_kv_policy == TRIPI_POLICY_OFF, "m1 default policies");

        /* Lookup by canonical ID and aliases */
        CHECK(tripi_model_catalog_find_by_id(&cat, "google/gemma-4-e2b:q4") == m0, "find m0 by id");
        CHECK(tripi_model_catalog_find_by_id(&cat, "gemma4") == m0, "find m0 by alias 0");
        CHECK(tripi_model_catalog_find_by_id(&cat, "gemma-4:latest") == m0, "find m0 by alias 1");
        CHECK(tripi_model_catalog_find_by_id(&cat, "qwen3.5-35b-a3b") == m1, "find m1 by id");
        CHECK(tripi_model_catalog_find_by_id(&cat, "nonexistent") == NULL, "find unknown returns NULL");
        CHECK(tripi_model_catalog_find_by_id(&cat, "") == NULL, "find empty returns NULL");
        CHECK(tripi_model_catalog_find_by_id(&cat, NULL) == NULL, "find NULL returns NULL");
        size_t idx = 999;
        CHECK(tripi_model_catalog_find_index(&cat, "gemma4", &idx) == 0 && idx == 0, "find_index m0");
        CHECK(tripi_model_catalog_find_index(&cat, "qwen3.5-35b-a3b", &idx) == 0 && idx == 1, "find_index m1");
    }

    /* Also verify parse_file via temp file */
    char tmpl[] = "/tmp/tripi_catalog_test_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp");
    if (fd >= 0) {
        ssize_t nw = write(fd, json, strlen(json));
        close(fd);
        CHECK(nw == (ssize_t)strlen(json), "write temp catalog");

        TriPiModelCatalog fcat;
        tripi_model_catalog_init(&fcat);
        CHECK(tripi_model_catalog_parse_file(tmpl, &fcat, err, sizeof(err)) == 0,
              "parse_file valid catalog: %s", err);
        CHECK(fcat.n_models == 2 && tripi_model_catalog_find_by_id(&fcat, "gemma4") != NULL,
              "parse_file loaded 2 models");
        tripi_model_catalog_free(&fcat);
        unlink(tmpl);
    }

    /* Non-regular file & missing file rejected */
    TriPiModelCatalog badf;
    tripi_model_catalog_init(&badf);
    CHECK(tripi_model_catalog_parse_file("/tmp", &badf, err, sizeof(err)) != 0, "directory rejected");
    CHECK(tripi_model_catalog_parse_file("/tmp/tripi_nonexistent_catalog_99999.json", &badf, err, sizeof(err)) != 0,
          "missing file rejected");
    tripi_model_catalog_free(&badf);

    tripi_model_catalog_free(&cat);
    /* Double-free and NULL-free are safe no-ops */
    tripi_model_catalog_free(&cat);
    tripi_model_catalog_free(NULL);

    printf("ok (1) valid 2-model catalog, all fields, exact 64-bit ints, aliases, and parse_file\n");
}

static void test_all_enums_states_and_residency_rules(void) {
    /* Verify all 8 roles, all 5 device policies, and all 6 S4 lifecycle states */
    const char *roles[] = {
        "chat", "completion", "embed_static", "embed", "rerank", "vision", "image", "detect"
    };
    for (size_t i = 0; i < sizeof(roles) / sizeof(roles[0]); i++) {
        TriPiModelRole r = TRIPI_MODEL_ROLE_CHAT;
        CHECK(tripi_model_role_parse(roles[i], &r) == 0, "parse role %s", roles[i]);
        CHECK((size_t)r == i, "role enum ordinal %s", roles[i]);
        CHECK(strcmp(tripi_model_role_name(r), roles[i]) == 0, "role name round-trip %s", roles[i]);
    }
    CHECK(tripi_model_role_parse("audio", NULL) != 0, "unknown role rejected");

    const char *dpols[] = { "auto", "cpu", "npu", "gpu", "accel" };
    for (size_t i = 0; i < sizeof(dpols) / sizeof(dpols[0]); i++) {
        TriPiDevicePolicy p = TRIPI_DEV_POLICY_AUTO;
        CHECK(tripi_device_policy_parse(dpols[i], &p) == 0, "parse dev policy %s", dpols[i]);
        CHECK((size_t)p == i, "dev policy ordinal %s", dpols[i]);
        CHECK(strcmp(tripi_device_policy_name(p), dpols[i]) == 0, "dev policy name round-trip %s", dpols[i]);
    }
    CHECK(tripi_device_policy_parse("tpu", NULL) != 0, "unknown device_policy rejected");

    CHECK(strcmp(tripi_model_state_name(TRIPI_MODEL_STATE_EMPTY),     "EMPTY") == 0,     "state EMPTY");
    CHECK(strcmp(tripi_model_state_name(TRIPI_MODEL_STATE_LOADING),   "LOADING") == 0,   "state LOADING");
    CHECK(strcmp(tripi_model_state_name(TRIPI_MODEL_STATE_READY),     "READY") == 0,     "state READY");
    CHECK(strcmp(tripi_model_state_name(TRIPI_MODEL_STATE_DRAINING),  "DRAINING") == 0,  "state DRAINING");
    CHECK(strcmp(tripi_model_state_name(TRIPI_MODEL_STATE_RELOADING), "RELOADING") == 0, "state RELOADING");
    CHECK(strcmp(tripi_model_state_name(TRIPI_MODEL_STATE_FAULTED),   "FAULTED") == 0,   "state FAULTED");

    /* Catalog with all 8 roles, ttl=-1 (auto-pinned), ttl=0 (immediate unload), cpu/npu/gpu policies,
     * and max_queued < 16 clamping omitted max_queued_per_tenant */
    const char *json =
        "{"
        "  \"ram_budget_bytes\": 68719476736,"
        "  \"models\": ["
        "    {\"id\":\"m_chat\",\"model_path\":\"/m/1.gguf\",\"resident_bytes\":100,\"role\":\"chat\",\"device_policy\":\"cpu\",\"ttl_seconds\":0,\"max_queued\":8},"
        "    {\"id\":\"m_comp\",\"model_path\":\"/m/2.gguf\",\"resident_bytes\":100,\"role\":\"completion\",\"device_policy\":\"npu\",\"ttl_seconds\":-1},"
        "    {\"id\":\"m_es\",  \"model_path\":\"/m/3.gguf\",\"resident_bytes\":100,\"role\":\"embed_static\",\"device_policy\":\"gpu\",\"kv_type\":\"f16\"},"
        "    {\"id\":\"m_emb\", \"model_path\":\"/m/4.gguf\",\"resident_bytes\":100,\"role\":\"embed\",\"kv_type\":\"auto\"},"
        "    {\"id\":\"m_rr\",  \"model_path\":\"/m/5.gguf\",\"resident_bytes\":100,\"role\":\"rerank\",\"kv_window\":1024,\"kv_sinks\":16},"
        "    {\"id\":\"m_vis\", \"model_path\":\"/m/6.gguf\",\"resident_bytes\":100,\"role\":\"vision\",\"bounded_kv_policy\":\"exact\"},"
        "    {\"id\":\"m_img\", \"model_path\":\"/m/7.gguf\",\"resident_bytes\":100,\"role\":\"image\"},"
        "    {\"id\":\"m_det\", \"model_path\":\"/m/8.gguf\",\"resident_bytes\":100,\"role\":\"detect\"}"
        "  ]"
        "}";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    CHECK(tripi_model_catalog_parse_json(json, strlen(json), &cat, err, sizeof(err)) == 0,
          "all-roles catalog should parse: %s", err);
    if (cat.n_models == 8) {
        CHECK(cat.models[0].device_policy == TRIPI_DEV_POLICY_CPU &&
              cat.models[0].npu_policy == TRIPI_POLICY_OFF &&
              cat.models[0].gpu_head_policy == TRIPI_POLICY_OFF &&
              cat.models[0].ttl_seconds == 0 && !cat.models[0].pinned &&
              cat.models[0].max_queued == 8 && cat.models[0].max_queued_per_tenant == 8,
              "cpu defaults, ttl=0, and max_queued_per_tenant clamping");
        CHECK(cat.models[1].device_policy == TRIPI_DEV_POLICY_NPU &&
              cat.models[1].npu_policy == TRIPI_POLICY_ON &&
              cat.models[1].gpu_head_policy == TRIPI_POLICY_OFF &&
              cat.models[1].pinned == true && cat.models[1].ttl_seconds == -1,
              "npu defaults and ttl=-1 auto-pins");
        CHECK(cat.models[2].device_policy == TRIPI_DEV_POLICY_GPU &&
              cat.models[2].npu_policy == TRIPI_POLICY_OFF &&
              cat.models[2].gpu_head_policy == TRIPI_POLICY_AUTO &&
              cat.models[2].kv_type == 0,
              "gpu defaults and kv_type=f16");
        CHECK(cat.models[4].bounded_kv_policy == TRIPI_POLICY_ON,
              "kv_window > 0 auto-enables bounded_kv_policy");
        CHECK(cat.models[5].bounded_kv_policy == TRIPI_POLICY_OFF,
              "bounded_kv_policy='exact' maps to OFF");
    }
    tripi_model_catalog_free(&cat);
    printf("ok (2) all 8 roles, 5 device policies, 6 lifecycle states, and residency semantics\n");
}

static void test_legacy_synthesis_and_cli_conflict(void) {
    char err[256] = {0};

    /* Mutually conflicting CLI flags */
    CHECK(tripi_model_catalog_validate_cli_flags("/etc/tripi/models.json", "/models/a.gguf", err, sizeof(err)) != 0,
          "--models + -m conflict rejected");
    CHECK(strstr(err, "conflicting") != NULL, "conflict message mentions conflicting: %s", err);

    CHECK(tripi_model_catalog_validate_cli_flags(NULL, NULL, err, sizeof(err)) != 0, "both NULL rejected");
    CHECK(tripi_model_catalog_validate_cli_flags("", "", err, sizeof(err)) != 0, "both empty rejected");
    CHECK(tripi_model_catalog_validate_cli_flags("/etc/tripi/models.json", NULL, err, sizeof(err)) == 0,
          "--models only accepted");
    CHECK(tripi_model_catalog_validate_cli_flags(NULL, "/models/a.gguf", err, sizeof(err)) == 0,
          "-m only accepted");

    /* Full legacy synthesis with heap-allocated inputs that we immediately poison & free */
    char *hp_model  = strdup("/opt/models/qwen3.5-35b-a3b-q4.gguf");
    char *hp_alias  = strdup("default");
    char *hp_tmpl   = strdup("qwen35");
    char *hp_draft  = strdup("/opt/models/dspark.gguf");
    char *hp_lora   = strdup("/opt/loras/adapter.safetensors");
    char *hp_stream = strdup("/nvme/qwen.tstream");
    char *hp_ckpt   = strdup("/var/lib/tripi/ckpt");
    char *hp_mmproj = strdup("/opt/models/mmproj.gguf");
    char *hp_tnpu   = strdup("/opt/npu/qwen.tnpu");
    char *hp_ncache = strdup("/var/cache/tripi/npu");
    char *hp_spv    = strdup("/usr/share/tripi/spv");

    TriPiLegacyModelOpts opts;
    tripi_legacy_model_opts_default(&opts);
    opts.model_path     = hp_model;
    opts.alias          = hp_alias;
    opts.template_name  = hp_tmpl;
    opts.drafter_path   = hp_draft;
    opts.lora_path      = hp_lora;
    opts.stream_path    = hp_stream;
    opts.checkpoint_dir = hp_ckpt;
    opts.mmproj_path    = hp_mmproj;
    opts.tnpu_path      = hp_tnpu;
    opts.npu_cache_dir  = hp_ncache;
    opts.spv_dir        = hp_spv;
    opts.npu_policy     = TRIPI_POLICY_OFF; /* e.g. --no-npu */
    opts.gpu_head_frac  = 0.25f;            /* e.g. --gpu-head-frac 0.25 */

    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    CHECK(tripi_model_catalog_synth_legacy(&opts, &cat, err, sizeof(err)) == 0,
          "legacy synthesis succeeds: %s", err);

    /* Poison & free ALL source buffers immediately */
    memset(hp_model,  0xDD, strlen(hp_model));  free(hp_model);
    memset(hp_alias,  0xDD, strlen(hp_alias));  free(hp_alias);
    memset(hp_tmpl,   0xDD, strlen(hp_tmpl));   free(hp_tmpl);
    memset(hp_draft,  0xDD, strlen(hp_draft));  free(hp_draft);
    memset(hp_lora,   0xDD, strlen(hp_lora));   free(hp_lora);
    memset(hp_stream, 0xDD, strlen(hp_stream)); free(hp_stream);
    memset(hp_ckpt,   0xDD, strlen(hp_ckpt));   free(hp_ckpt);
    memset(hp_mmproj, 0xDD, strlen(hp_mmproj)); free(hp_mmproj);
    memset(hp_tnpu,   0xDD, strlen(hp_tnpu));   free(hp_tnpu);
    memset(hp_ncache, 0xDD, strlen(hp_ncache)); free(hp_ncache);
    memset(hp_spv,    0xDD, strlen(hp_spv));    free(hp_spv);

    CHECK(cat.is_legacy_single == true && cat.n_models == 1, "legacy single-entry catalog");
    const TriPiCatalogModelSpec *sp = tripi_model_catalog_find_by_id(&cat, "default");
    CHECK(sp != NULL, "legacy entry found by alias 'default'");
    if (sp) {
        CHECK(sp->preload == true && sp->pinned == true && sp->ttl_seconds == -1LL,
              "legacy entry is preloaded, pinned, ttl=-1");
        CHECK(sp->resident_bytes == TRIPI_CATALOG_LEGACY_FALLBACK_BYTES,
              "nonexistent legacy path uses safe positive fallback resident_bytes");
        CHECK(cat.ram_budget_bytes == sp->resident_bytes, "legacy ram_budget_bytes >= resident_bytes");
        CHECK(sp->npu_policy == TRIPI_POLICY_OFF, "legacy --no-npu preserved");
        CHECK(sp->gpu_head_policy == TRIPI_POLICY_ON && fabsf(sp->gpu_head_frac - 0.25f) < 1e-6f,
              "legacy --gpu-head-frac promotes gpu_head_policy=ON");
        CHECK(sp->tmax == 4096 && sp->max_batch == 4 && sp->default_max_tokens == 512 &&
              sp->default_top_k == 40 && fabsf(sp->default_top_p - 0.95f) < 1e-6f,
              "legacy server defaults parity");
        CHECK(strcmp(sp->model_path, "/opt/models/qwen3.5-35b-a3b-q4.gguf") == 0, "owned model_path");
        CHECK(strcmp(sp->drafter_path, "/opt/models/dspark.gguf") == 0, "owned drafter_path");
        CHECK(strcmp(sp->lora_path, "/opt/loras/adapter.safetensors") == 0, "owned lora_path");
        CHECK(strcmp(sp->stream_path, "/nvme/qwen.tstream") == 0, "owned stream_path");
        CHECK(strcmp(sp->checkpoint_dir, "/var/lib/tripi/ckpt") == 0, "owned checkpoint_dir");
        CHECK(strcmp(sp->mmproj_path, "/opt/models/mmproj.gguf") == 0, "owned mmproj_path");
        CHECK(strcmp(sp->tnpu_path, "/opt/npu/qwen.tnpu") == 0, "owned tnpu_path");
        CHECK(strcmp(sp->npu_cache_dir, "/var/cache/tripi/npu") == 0, "owned npu_cache_dir");
        CHECK(strcmp(sp->spv_dir, "/usr/share/tripi/spv") == 0, "owned spv_dir");
        CHECK(strcmp(sp->template_name, "qwen35") == 0, "owned template_name");
    }
    tripi_model_catalog_free(&cat);

    /* Legacy basename derivation (file path & trailing-slash dir) + real stat() file size */
    char tmpl[] = "/tmp/tripi_legacy_stat_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0, "mkstemp legacy");
    if (fd >= 0) {
        char payload[4096];
        memset(payload, 'A', sizeof(payload));
        ssize_t nw = write(fd, payload, sizeof(payload));
        close(fd);
        CHECK(nw == (ssize_t)sizeof(payload), "write legacy dummy file");

        TriPiLegacyModelOpts o2;
        tripi_legacy_model_opts_default(&o2);
        o2.model_path = tmpl;
        CHECK(tripi_model_catalog_synth_legacy(&o2, &cat, err, sizeof(err)) == 0,
              "legacy basename derivation: %s", err);
        CHECK(cat.n_models == 1 && cat.models[0].resident_bytes == 4096ULL,
              "legacy stat() picked up exact 4096-byte file size");
        const char *slash = strrchr(tmpl, '/');
        CHECK(strcmp(cat.models[0].id, slash + 1) == 0, "derived basename matches");
        tripi_model_catalog_free(&cat);
        unlink(tmpl);
    }

    /* Trailing-slash directory basename derivation */
    TriPiLegacyModelOpts o3;
    tripi_legacy_model_opts_default(&o3);
    o3.model_path = "/opt/models/anima-gem-2.9b/";
    CHECK(tripi_model_catalog_synth_legacy(&o3, &cat, err, sizeof(err)) == 0, "dir trailing slash: %s", err);
    CHECK(cat.n_models == 1 && strcmp(cat.models[0].id, "anima-gem-2.9b") == 0, "dir basename stripped slash");
    tripi_model_catalog_free(&cat);

    /* Legacy rejection cases */
    TriPiLegacyModelOpts bad;
    tripi_legacy_model_opts_default(&bad);
    bad.model_path = "relative/model.gguf";
    CHECK(tripi_model_catalog_synth_legacy(&bad, &cat, err, sizeof(err)) != 0, "legacy relative path rejected");

    tripi_legacy_model_opts_default(&bad);
    bad.model_path = "/opt/m.gguf";
    bad.alias = "../bad";
    CHECK(tripi_model_catalog_synth_legacy(&bad, &cat, err, sizeof(err)) != 0, "legacy bad alias rejected");

    tripi_legacy_model_opts_default(&bad);
    bad.model_path = "/opt/m.gguf";
    bad.device_policy = TRIPI_DEV_POLICY_CPU;
    bad.gpu_head_frac = 0.25f;
    CHECK(tripi_model_catalog_synth_legacy(&bad, &cat, err, sizeof(err)) != 0, "legacy cpu+gpu conflict rejected");

    tripi_legacy_model_opts_default(&bad);
    bad.model_path = "/opt/m.gguf";
    bad.drafter_path = "";
    CHECK(tripi_model_catalog_synth_legacy(&bad, &cat, err, sizeof(err)) != 0, "legacy empty drafter_path rejected");

    tripi_legacy_model_opts_default(&bad);
    bad.model_path = "/opt/m.gguf";
    bad.default_top_p = NAN;
    CHECK(tripi_model_catalog_synth_legacy(&bad, &cat, err, sizeof(err)) != 0, "legacy NaN top_p rejected");

    /* Zero-initialized TriPiLegacyModelOpts with only model_path succeeds safely */
    TriPiLegacyModelOpts zopt;
    memset(&zopt, 0, sizeof(zopt));
    zopt.model_path = "/opt/models/zero-init.gguf";
    CHECK(tripi_model_catalog_synth_legacy(&zopt, &cat, err, sizeof(err)) == 0,
          "zero-initialized legacy opts succeeds: %s", err);
    CHECK(cat.n_models == 1 && cat.models[0].tmax == 4096 && cat.models[0].preload && cat.models[0].pinned,
          "zero-initialized legacy opts populated safe defaults");
    tripi_model_catalog_free(&cat);

    printf("ok (3) legacy single-model synthesis parity & CLI flag conflict checks\n");
}

static char *build_n_model_catalog(size_t n_models, size_t n_aliases_on_first) {
    size_t cap = 4096u + n_models * 256u + n_aliases_on_first * 32u;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t pos = 0;
    pos += (size_t)snprintf(buf + pos, cap - pos, "{\"ram_budget_bytes\":1099511627776,\"models\":[");
    for (size_t i = 0; i < n_models; i++) {
        if (i > 0) pos += (size_t)snprintf(buf + pos, cap - pos, ",");
        pos += (size_t)snprintf(buf + pos, cap - pos,
                                "{\"id\":\"model-%02zu\",\"model_path\":\"/models/m%02zu.gguf\",\"resident_bytes\":%zu",
                                i, i, (i + 1u) * 1024u);
        if (i == 0 && n_aliases_on_first > 0) {
            pos += (size_t)snprintf(buf + pos, cap - pos, ",\"aliases\":[");
            for (size_t a = 0; a < n_aliases_on_first; a++) {
                if (a > 0) pos += (size_t)snprintf(buf + pos, cap - pos, ",");
                pos += (size_t)snprintf(buf + pos, cap - pos, "\"alias-%02zu\"", a);
            }
            pos += (size_t)snprintf(buf + pos, cap - pos, "]");
        }
        pos += (size_t)snprintf(buf + pos, cap - pos, "}");
    }
    pos += (size_t)snprintf(buf + pos, cap - pos, "]}");
    return buf;
}

static void test_capacity_and_size_bounds(void) {
    char err[256] = {0};

    /* 32 models + 32 aliases on model 0 -> exact max capacity accepted */
    char *j32 = build_n_model_catalog(32u, 32u);
    CHECK(j32 != NULL, "alloc 32-model json");
    if (j32) {
        TriPiModelCatalog cat;
        tripi_model_catalog_init(&cat);
        CHECK(tripi_model_catalog_parse_json(j32, strlen(j32), &cat, err, sizeof(err)) == 0,
              "32-model catalog accepted: %s", err);
        CHECK(cat.n_models == 32u, "32 entries stored");
        CHECK(tripi_model_catalog_find_by_id(&cat, "model-31") == &cat.models[31], "find 32nd model");
        CHECK(tripi_model_catalog_find_by_id(&cat, "alias-31") == &cat.models[0], "find 32nd alias");
        tripi_model_catalog_free(&cat);
        free(j32);
    }

    /* 33 models -> rejected */
    char *j33 = build_n_model_catalog(33u, 0u);
    if (j33) {
        expect_parse_fail_cstr("33 models rejected", j33);
        free(j33);
    }

    /* 33 aliases -> rejected */
    char *ja33 = build_n_model_catalog(1u, 33u);
    if (ja33) {
        expect_parse_fail_cstr("33 aliases rejected", ja33);
        free(ja33);
    }

    /* Empty catalog -> rejected */
    expect_parse_fail_cstr("empty models array", "{\"ram_budget_bytes\":1024,\"models\":[]}");

    /* Oversized > 1 MiB catalog buffer and file rejected */
    size_t over_sz = TRIPI_CATALOG_MAX_BYTES + 64u;
    char *over = (char *)malloc(over_sz);
    if (over) {
        memset(over, ' ', over_sz);
        memcpy(over, "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}", 81);
        expect_parse_fail("oversized >1 MiB buffer", over, over_sz);

        char otmpl[] = "/tmp/tripi_catalog_over_XXXXXX";
        int ofd = mkstemp(otmpl);
        CHECK(ofd >= 0, "mkstemp oversized");
        if (ofd >= 0) {
            ssize_t nw = write(ofd, over, over_sz);
            close(ofd);
            CHECK(nw == (ssize_t)over_sz, "write oversized file");
            TriPiModelCatalog ocat;
            tripi_model_catalog_init(&ocat);
            CHECK(tripi_model_catalog_parse_file(otmpl, &ocat, err, sizeof(err)) != 0,
                  "oversized >1 MiB file rejected");
            tripi_model_catalog_free(&ocat);
            unlink(otmpl);
        }
        free(over);
    }

    /* NULL / empty defensive inputs (including err_buf == NULL) */
    {
        TriPiModelCatalog ncat;
        tripi_model_catalog_init(&ncat);
        CHECK(tripi_model_catalog_parse_json(NULL, 0, &ncat, NULL, 0) != 0, "NULL src rejected safely");
        CHECK(tripi_model_catalog_parse_json("", 0, &ncat, NULL, 0) != 0, "empty src rejected safely");
        CHECK(tripi_model_catalog_parse_json("{}", 2, NULL, NULL, 0) != 0, "NULL out rejected safely");
        CHECK(tripi_model_catalog_parse_file(NULL, &ncat, NULL, 0) != 0, "NULL path rejected safely");
        CHECK(tripi_model_catalog_find_by_id(NULL, "a") == NULL, "find_by_id(NULL) returns NULL");
        CHECK(tripi_model_catalog_find_by_id(&ncat, "a") == NULL, "find_by_id(empty) returns NULL");
        tripi_model_catalog_free(&ncat);
    }

    /* Oversized ID (129 chars), oversized path (4097 chars), oversized template (64 chars) */
    char long_id[130];
    memset(long_id, 'a', 129);
    long_id[129] = '\0';
    char jbuf[8192];
    snprintf(jbuf, sizeof(jbuf),
             "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"%s\",\"model_path\":\"/a\",\"resident_bytes\":1}]}",
             long_id);
    expect_parse_fail_cstr("129-byte ID rejected", jbuf);

    /* Exact 128-byte ID accepted */
    long_id[128] = '\0';
    snprintf(jbuf, sizeof(jbuf),
             "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"%s\",\"model_path\":\"/a\",\"resident_bytes\":1}]}",
             long_id);
    {
        TriPiModelCatalog cat;
        tripi_model_catalog_init(&cat);
        CHECK(tripi_model_catalog_parse_json(jbuf, strlen(jbuf), &cat, err, sizeof(err)) == 0,
              "exact 128-byte ID accepted: %s", err);
        tripi_model_catalog_free(&cat);
    }

    /* 4097-byte model_path rejected */
    char long_path[4098];
    long_path[0] = '/';
    memset(long_path + 1, 'x', 4096);
    long_path[4097] = '\0';
    snprintf(jbuf, sizeof(jbuf),
             "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"%s\",\"resident_bytes\":1}]}",
             long_path);
    expect_parse_fail_cstr("4097-byte path rejected", jbuf);

    /* 64-byte template rejected */
    char long_tmpl[65];
    memset(long_tmpl, 't', 64);
    long_tmpl[64] = '\0';
    snprintf(jbuf, sizeof(jbuf),
             "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"template\":\"%s\"}]}",
             long_tmpl);
    expect_parse_fail_cstr("64-byte template rejected", jbuf);

    printf("ok (4) capacity (32/33 models, 32/33 aliases, empty, >1 MiB, max string lengths)\n");
}

static void test_strict_rejections_and_collisions(void) {
    /* Duplicate keys (top & nested), unknown keys, trailing data, embedded NUL */
    expect_parse_fail_cstr("dup top key",
        "{\"ram_budget_bytes\":1,\"ram_budget_bytes\":2,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("dup model key",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"id\":\"b\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("unknown top key",
        "{\"ram_budget_bytes\":1,\"extra\":true,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("unknown model key",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"mystery\":42}]}");
    expect_parse_fail_cstr("trailing data",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]} trailing");
    expect_parse_fail_cstr("second object trailing",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}{\"x\":1}");
    expect_parse_fail_cstr("embedded NUL key",
        "{\"ram_budget_bytes\":1,\"models\":[{\"i\\u0000d\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("embedded NUL string value",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\\u0000b\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("embedded NUL alias",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"aliases\":[\"x\\u0000y\"],\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    const char raw_nul[] = "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\0b\",\"resident_bytes\":1}]}";
    expect_parse_fail("raw NUL byte in buffer", raw_nul, sizeof(raw_nul) - 1u);
    expect_parse_fail_cstr("non-object root", "[]");

    /* Missing required fields & conflicting model_path + gguf_path */
    expect_parse_fail_cstr("missing ram_budget_bytes",
        "{\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("missing models",
        "{\"ram_budget_bytes\":1}");
    expect_parse_fail_cstr("missing id",
        "{\"ram_budget_bytes\":1,\"models\":[{\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("missing model_path & gguf_path",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("both model_path and gguf_path",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"gguf_path\":\"/b\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("missing resident_bytes",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\"}]}");
    expect_parse_fail_cstr("null required id",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":null,\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("null model_path",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":null,\"resident_bytes\":1}]}");

    /* Fractional, scientific, negative, zero, leading-zero, overflowing integers & bad floats/bools */
    expect_parse_fail_cstr("zero ram_budget_bytes",
        "{\"ram_budget_bytes\":0,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("neg ram_budget_bytes",
        "{\"ram_budget_bytes\":-1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("frac ram_budget_bytes",
        "{\"ram_budget_bytes\":1024.0,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("sci ram_budget_bytes",
        "{\"ram_budget_bytes\":1e9,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("overflow ram_budget_bytes",
        "{\"ram_budget_bytes\":18446744073709551616,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("zero resident_bytes",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":0}]}");
    expect_parse_fail_cstr("neg resident_bytes",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":-5}]}");
    expect_parse_fail_cstr("neg-zero resident_bytes",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":-0}]}");
    expect_parse_fail_cstr("frac resident_bytes",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":12.5}]}");
    expect_parse_fail_cstr("sci resident_bytes",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1e6}]}");
    expect_parse_fail_cstr("overflow resident_bytes",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":18446744073709551616}]}");
    expect_parse_fail_cstr("leading-zero int",
        "{\"ram_budget_bytes\":01,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("ttl < -1",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"ttl_seconds\":-2}]}");
    expect_parse_fail_cstr("ttl fractional",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"ttl_seconds\":300.0}]}");
    expect_parse_fail_cstr("ttl overflow",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"ttl_seconds\":9223372036854775808}]}");
    expect_parse_fail_cstr("bool coercion rejected",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"preload\":1}]}");
    expect_parse_fail_cstr("top_p zero",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"default_top_p\":0.0}]}");
    expect_parse_fail_cstr("top_p float underflow",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"default_top_p\":1e-300}]}");
    expect_parse_fail_cstr("top_p > 1",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"default_top_p\":1.01}]}");
    expect_parse_fail_cstr("repeat_penalty < 1",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"default_repeat_penalty\":0.9}]}");
    expect_parse_fail_cstr("gpu_head_frac > 1",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"gpu_head_frac\":1.5}]}");
    expect_parse_fail_cstr("max_queued_per_tenant > max_queued",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"max_queued\":4,\"max_queued_per_tenant\":8}]}");

    /* Relative paths, root path, traversal, control chars across primary and auxiliary paths */
    expect_parse_fail_cstr("relative model_path",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"models/a.gguf\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("dot-relative model_path",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"./a.gguf\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("bare root path",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("path traversal segment",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/models/../etc/passwd\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("control char in path",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/models/a\\nb.gguf\",\"resident_bytes\":1}]}");
    const char *aux_keys[] = {
        "drafter_path", "lora_path", "stream_path", "checkpoint_dir",
        "mmproj_path", "tnpu_path", "npu_cache_dir", "spv_dir"
    };
    for (size_t i = 0; i < sizeof(aux_keys) / sizeof(aux_keys[0]); i++) {
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"%s\":\"rel/path\"}]}",
                 aux_keys[i]);
        expect_parse_fail_cstr("relative aux path", buf);
        snprintf(buf, sizeof(buf),
                 "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"%s\":\"\"}]}",
                 aux_keys[i]);
        expect_parse_fail_cstr("empty aux path", buf);
    }

    /* Invalid IDs & aliases */
    const char *bad_ids[] = {
        "", "has space", "bad\tid", "../escape", "a/../b", ".", "..", "/lead", "trail/",
        "a//b", "a/./b", "bad$id", "bad?id", "a\\b"
    };
    for (size_t i = 0; i < sizeof(bad_ids) / sizeof(bad_ids[0]); i++) {
        char err[128] = {0};
        CHECK(tripi_model_id_validate(bad_ids[i], strlen(bad_ids[i]), err, sizeof(err)) != 0,
              "bad ID #%zu must be rejected", i);
    }
    expect_parse_fail_cstr("whitespace ID in json",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"bad id\",\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("traversal alias in json",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"ok\",\"aliases\":[\"../evil\"],\"model_path\":\"/a\",\"resident_bytes\":1}]}");

    /* Duplicate IDs and all alias collision combinations */
    expect_parse_fail_cstr("duplicate model IDs",
        "{\"ram_budget_bytes\":1,\"models\":["
        "{\"id\":\"dup\",\"model_path\":\"/a\",\"resident_bytes\":1},"
        "{\"id\":\"dup\",\"model_path\":\"/b\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("alias collides with own ID",
        "{\"ram_budget_bytes\":1,\"models\":["
        "{\"id\":\"self\",\"aliases\":[\"self\"],\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("duplicate alias in same model",
        "{\"ram_budget_bytes\":1,\"models\":["
        "{\"id\":\"m1\",\"aliases\":[\"x\",\"x\"],\"model_path\":\"/a\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("m2 alias collides with m1 ID",
        "{\"ram_budget_bytes\":1,\"models\":["
        "{\"id\":\"m1\",\"model_path\":\"/a\",\"resident_bytes\":1},"
        "{\"id\":\"m2\",\"aliases\":[\"m1\"],\"model_path\":\"/b\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("m2 ID collides with m1 alias",
        "{\"ram_budget_bytes\":1,\"models\":["
        "{\"id\":\"m1\",\"aliases\":[\"shared\"],\"model_path\":\"/a\",\"resident_bytes\":1},"
        "{\"id\":\"shared\",\"model_path\":\"/b\",\"resident_bytes\":1}]}");
    expect_parse_fail_cstr("m2 alias collides with m1 alias",
        "{\"ram_budget_bytes\":1,\"models\":["
        "{\"id\":\"m1\",\"aliases\":[\"shared\"],\"model_path\":\"/a\",\"resident_bytes\":1},"
        "{\"id\":\"m2\",\"aliases\":[\"shared\"],\"model_path\":\"/b\",\"resident_bytes\":1}]}");

    /* Cross-field policy contradictions & invalid enums */
    expect_parse_fail_cstr("pinned=true + ttl=60",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"pinned\":true,\"ttl_seconds\":60}]}");
    expect_parse_fail_cstr("pinned=false + ttl=-1",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"pinned\":false,\"ttl_seconds\":-1}]}");
    expect_parse_fail_cstr("cpu + npu_policy=on",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"device_policy\":\"cpu\",\"npu_policy\":\"on\"}]}");
    expect_parse_fail_cstr("cpu + npu_policy=auto",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"device_policy\":\"cpu\",\"npu_policy\":\"auto\"}]}");
    expect_parse_fail_cstr("cpu + gpu_head_frac=0.2",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"device_policy\":\"cpu\",\"gpu_head_frac\":0.2}]}");
    expect_parse_fail_cstr("npu + npu_policy=off",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"device_policy\":\"npu\",\"npu_policy\":\"off\"}]}");
    expect_parse_fail_cstr("gpu + gpu_head_policy=off",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"device_policy\":\"gpu\",\"gpu_head_policy\":\"off\"}]}");
    expect_parse_fail_cstr("gpu_head_policy=off + frac>0",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"gpu_head_policy\":\"off\",\"gpu_head_frac\":0.25}]}");
    expect_parse_fail_cstr("bounded_kv_policy=off + kv_window>0",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"bounded_kv_policy\":\"off\",\"kv_window\":1024}]}");
    expect_parse_fail_cstr("kv_sinks>0 without kv_window",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"kv_sinks\":64}]}");
    expect_parse_fail_cstr("kv_sinks >= kv_window",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"kv_window\":64,\"kv_sinks\":64}]}");
    expect_parse_fail_cstr("unknown role",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"role\":\"audio\"}]}");
    expect_parse_fail_cstr("unknown kv_type",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"kv_type\":\"q4\"}]}");
    expect_parse_fail_cstr("invalid template chars",
        "{\"ram_budget_bytes\":1,\"models\":[{\"id\":\"a\",\"model_path\":\"/a\",\"resident_bytes\":1,\"template\":\"bad/tmpl\"}]}");

    printf("ok (5) strict schema, numeric, path, ID, alias-collision, and policy-conflict rejections\n");
}

static void assert_all_paths_valid(const TriPiModelCatalog *cat, const char *stage) {
    CHECK(cat->n_models == 1, "%s: n_models == 1", stage);
    if (cat->n_models != 1) return;
    const TriPiCatalogModelSpec *sp = &cat->models[0];
    CHECK(strcmp(sp->id, "move-test:v1") == 0, "%s: id", stage);
    CHECK(sp->n_aliases == 2 && strcmp(sp->aliases[0], "mt-a") == 0 && strcmp(sp->aliases[1], "mt-b") == 0,
          "%s: aliases", stage);
    CHECK(strcmp(sp->model_path, "/opt/models/main.gguf") == 0, "%s: model_path", stage);
    CHECK(strcmp(sp->drafter_path, "/opt/models/draft.gguf") == 0, "%s: drafter_path", stage);
    CHECK(strcmp(sp->lora_path, "/opt/loras/l.safetensors") == 0, "%s: lora_path", stage);
    CHECK(strcmp(sp->stream_path, "/nvme/m.tstream") == 0, "%s: stream_path", stage);
    CHECK(strcmp(sp->checkpoint_dir, "/var/ckpt/m") == 0, "%s: checkpoint_dir", stage);
    CHECK(strcmp(sp->mmproj_path, "/opt/models/mm.gguf") == 0, "%s: mmproj_path", stage);
    CHECK(strcmp(sp->tnpu_path, "/opt/npu/m.tnpu") == 0, "%s: tnpu_path", stage);
    CHECK(strcmp(sp->npu_cache_dir, "/var/cache/npu") == 0, "%s: npu_cache_dir", stage);
    CHECK(strcmp(sp->spv_dir, "/usr/share/tripi/spv") == 0, "%s: spv_dir", stage);
    CHECK(strcmp(sp->template_name, "qwen4") == 0, "%s: template_name", stage);
    CHECK(tripi_model_catalog_find_by_id(cat, "mt-b") == sp, "%s: find_by_id alias", stage);
}

static void test_ownership_free_json_and_move_safety(void) {
    const char *src_lit =
        "{"
        "  \"ram_budget_bytes\": 34359738368,"
        "  \"models\": ["
        "    {"
        "      \"id\": \"move-test:v1\","
        "      \"aliases\": [\"mt-a\", \"mt-b\"],"
        "      \"model_path\": \"/opt/models/main.gguf\","
        "      \"drafter_path\": \"/opt/models/draft.gguf\","
        "      \"lora_path\": \"/opt/loras/l.safetensors\","
        "      \"stream_path\": \"/nvme/m.tstream\","
        "      \"checkpoint_dir\": \"/var/ckpt/m\","
        "      \"mmproj_path\": \"/opt/models/mm.gguf\","
        "      \"tnpu_path\": \"/opt/npu/m.tnpu\","
        "      \"npu_cache_dir\": \"/var/cache/npu\","
        "      \"spv_dir\": \"/usr/share/tripi/spv\","
        "      \"template\": \"qwen4\","
        "      \"resident_bytes\": 4294967296"
        "    }"
        "  ]"
        "}";

    /* 1. Parse from heap-allocated JSON, then immediately poison & free source JSON */
    size_t src_len = strlen(src_lit);
    char *heap_json = (char *)malloc(src_len + 1u);
    CHECK(heap_json != NULL, "alloc heap_json");
    memcpy(heap_json, src_lit, src_len + 1u);

    TriPiModelCatalog *c1 = (TriPiModelCatalog *)malloc(sizeof(TriPiModelCatalog));
    CHECK(c1 != NULL, "alloc c1");
    tripi_model_catalog_init(c1);

    char err[256] = {0};
    CHECK(tripi_model_catalog_parse_json(heap_json, src_len, c1, err, sizeof(err)) == 0,
          "parse from heap json: %s", err);

    memset(heap_json, 0xDE, src_len);
    free(heap_json);
    assert_all_paths_valid(c1, "after freeing source JSON");

    /* 2. Failed re-parse into populated c1 preserves existing contents atomically */
    CHECK(tripi_model_catalog_parse_json("{\"bad\":1}", 9, c1, err, sizeof(err)) != 0,
          "bad re-parse fails");
    assert_all_paths_valid(c1, "after failed re-parse");

    /* 3. tripi_model_catalog_move c1 -> c2, poison & free c1 */
    TriPiModelCatalog *c2 = (TriPiModelCatalog *)malloc(sizeof(TriPiModelCatalog));
    CHECK(c2 != NULL, "alloc c2");
    tripi_model_catalog_init(c2);
    tripi_model_catalog_move(c2, c1);
    CHECK(c1->n_models == 0 && c1->models == NULL, "c1 emptied after move");
    memset(c1, 0xAA, sizeof(*c1));
    free(c1);
    assert_all_paths_valid(c2, "after tripi_model_catalog_move + free(src)");

    /* Self-move is safe no-op */
    tripi_model_catalog_move(c2, c2);
    assert_all_paths_valid(c2, "after self-move");

    /* 4. Raw memmove of TriPiModelCatalog struct + poison/free old container (zero interior pointers!) */
    TriPiModelCatalog c3;
    memmove(&c3, c2, sizeof(TriPiModelCatalog));
    memset(c2, 0xBB, sizeof(*c2));
    free(c2);
    assert_all_paths_valid(&c3, "after raw memmove + poison/free old container");

    /* 5. Deep clone c3 -> c4, free c3, verify c4 has independent owned storage */
    TriPiModelCatalog c4;
    tripi_model_catalog_init(&c4);
    CHECK(tripi_model_catalog_clone(&c4, &c3, err, sizeof(err)) == 0, "clone catalog: %s", err);
    CHECK(c4.models != c3.models && c4.models[0].model_path != c3.models[0].model_path &&
          c4.models[0].drafter_path != c3.models[0].drafter_path &&
          c4.models[0].aliases[0] != c3.models[0].aliases[0],
          "cloned strings live at distinct heap addresses");
    tripi_model_catalog_free(&c3);
    assert_all_paths_valid(&c4, "after freeing original of clone");

    /* 6. Per-spec move */
    TriPiCatalogModelSpec s_moved;
    tripi_catalog_spec_init(&s_moved);
    tripi_catalog_spec_move(&s_moved, &c4.models[0]);
    tripi_model_catalog_free(&c4);
    CHECK(strcmp(s_moved.drafter_path, "/opt/models/draft.gguf") == 0 &&
          strcmp(s_moved.checkpoint_dir, "/var/ckpt/m") == 0 &&
          strcmp(s_moved.aliases[1], "mt-b") == 0,
          "spec survives tripi_catalog_spec_move after catalog free");
    tripi_catalog_spec_free(&s_moved);

    printf("ok (6) heap ownership, freeing source JSON, tripi_model_catalog_move, raw memmove, and clone\n");
}

static void test_phase_threads_catalog_and_legacy(void) {
    /* 1. Valid per-phase overrides with explicit n_threads and planner-auto n_threads */
    const char *ok_json =
        "{\n"
        "  \"ram_budget_bytes\": 68719476736,\n"
        "  \"models\": [\n"
        "    {\n"
        "      \"id\": \"qwen35-split\",\n"
        "      \"model_path\": \"/opt/models/qwen35.gguf\",\n"
        "      \"resident_bytes\": 10737418240,\n"
        "      \"n_threads\": 8,\n"
        "      \"prefill_threads\": 8,\n"
        "      \"decode_threads\": 4\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"qwen4-auto-nt\",\n"
        "      \"model_path\": \"/opt/models/qwen4.gguf\",\n"
        "      \"resident_bytes\": 10737418240,\n"
        "      \"decode_threads\": 4\n"
        "    }\n"
        "  ]\n"
        "}\n";
    TriPiModelCatalog cat;
    tripi_model_catalog_init(&cat);
    char err[256] = {0};
    CHECK(tripi_model_catalog_parse_json(ok_json, strlen(ok_json), &cat, err, sizeof(err)) == 0,
          "valid phase threads catalog should parse: %s", err);
    if (cat.n_models == 2) {
        CHECK(cat.models[0].n_threads == 8 &&
              cat.models[0].prefill_threads == 8 &&
              cat.models[0].decode_threads == 4,
              "m0 explicit 8/8/4 phase threads");
        CHECK((cat.models[0].explicit_mask & TRIPI_SPEC_EXP_PREFILL_THREADS) != 0u &&
              (cat.models[0].explicit_mask & TRIPI_SPEC_EXP_DECODE_THREADS) != 0u,
              "m0 explicit_mask tracks prefill/decode threads");
        CHECK(cat.models[1].n_threads == 0 &&
              cat.models[1].prefill_threads == 0 &&
              cat.models[1].decode_threads == 4,
              "m1 auto n_threads with decode_threads=4");
        CHECK((cat.models[1].explicit_mask & TRIPI_SPEC_EXP_PREFILL_THREADS) == 0u &&
              (cat.models[1].explicit_mask & TRIPI_SPEC_EXP_DECODE_THREADS) != 0u,
              "m1 explicit_mask only marks decode_threads");

        TriPiModelCatalog cloned;
        tripi_model_catalog_init(&cloned);
        CHECK(tripi_model_catalog_clone(&cloned, &cat, err, sizeof(err)) == 0 &&
              cloned.n_models == 2 &&
              cloned.models[0].prefill_threads == 8 &&
              cloned.models[0].decode_threads == 4 &&
              cloned.models[1].decode_threads == 4,
              "clone preserves prefill_threads and decode_threads");
        tripi_model_catalog_free(&cloned);
    }
    tripi_model_catalog_free(&cat);

    /* 2. Strict fail-closed rejections on invalid JSON values & cross-field > n_threads */
    expect_parse_fail_cstr("decode_threads=0 rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"decode_threads\":0}]}");
    expect_parse_fail_cstr("prefill_threads=0 rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"prefill_threads\":0}]}");
    expect_parse_fail_cstr("decode_threads negative rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"decode_threads\":-2}]}");
    expect_parse_fail_cstr("prefill_threads > 256 rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"prefill_threads\":257}]}");
    expect_parse_fail_cstr("decode_threads string rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"decode_threads\":\"4\"}]}");
    expect_parse_fail_cstr("decode_threads float rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"decode_threads\":4.5}]}");
    expect_parse_fail_cstr("decode_threads null rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"decode_threads\":null}]}");
    expect_parse_fail_cstr("decode_threads > n_threads rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"n_threads\":4,\"decode_threads\":8}]}");
    expect_parse_fail_cstr("prefill_threads > n_threads rejected",
        "{\"ram_budget_bytes\":1024,\"models\":[{\"id\":\"m\",\"model_path\":\"/opt/m.gguf\","
        "\"resident_bytes\":512,\"n_threads\":4,\"prefill_threads\":6}]}");

    /* 3. Legacy single-model synthesis propagates & validates phase threads */
    TriPiLegacyModelOpts lo;
    tripi_legacy_model_opts_default(&lo);
    lo.model_path      = "/opt/models/qwen35.gguf";
    lo.n_threads       = 8;
    lo.prefill_threads = 8;
    lo.decode_threads  = 4;
    tripi_model_catalog_init(&cat);
    CHECK(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) == 0 &&
          cat.n_models == 1 &&
          cat.models[0].n_threads == 8 &&
          cat.models[0].prefill_threads == 8 &&
          cat.models[0].decode_threads == 4,
          "legacy synth propagates 8/8/4 phase threads: %s", err);
    tripi_model_catalog_free(&cat);

    lo.n_threads      = 4;
    lo.decode_threads = 8;
    tripi_model_catalog_init(&cat);
    CHECK(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) != 0,
          "legacy synth rejects decode_threads > n_threads");
    tripi_model_catalog_free(&cat);

    lo.n_threads       = 0;
    lo.prefill_threads = -1;
    lo.decode_threads  = 0;
    tripi_model_catalog_init(&cat);
    CHECK(tripi_model_catalog_synth_legacy(&lo, &cat, err, sizeof(err)) != 0,
          "legacy synth rejects negative prefill_threads");
    tripi_model_catalog_free(&cat);

    printf("ok (7) per-phase prefill_threads / decode_threads catalog & legacy validation\n");
}

int main(void) {
    test_valid_two_model_catalog_and_file_io();
    test_all_enums_states_and_residency_rules();
    test_legacy_synthesis_and_cli_conflict();
    test_capacity_and_size_bounds();
    test_strict_rejections_and_collisions();
    test_ownership_free_json_and_move_safety();
    test_phase_threads_catalog_and_legacy();

    if (g_failures != 0) {
        fprintf(stderr, "test_model_catalog_unit: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    printf("test_model_catalog_unit: ALL PASS\n");
    return 0;
}
