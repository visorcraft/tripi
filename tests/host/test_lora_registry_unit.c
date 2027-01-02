/*
 * test_lora_registry_unit.c - Host-native ASan+UBSan+LSan & TSan verification suite for S7:
 *   Safe request-selected LoRA adapter registry, post-auth resolution, canonical
 *   digests & E2 v2 ctx_key/prefix_key invalidation, automatic MKKV disable,
 *   unsupported family rejection (Gemma-4, PixelLM, Nemotron-H, dense-27B NPU),
 *   unload-during-active-lease deferred cleanup (zero UAF), failed attach cleanup,
 *   batching compatibility, LRU budget eviction, and multi-threaded churn under TSan.
 */
#define _GNU_SOURCE

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "tripi_auth.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_lora_registry.h"
#include "tripi_req_opts.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        exit(1); \
    } \
} while (0)

#define CHECKF(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__); \
        exit(1); \
    } \
} while (0)

/* ============================================================================
 * Mock Weight Loader & Backend Attach Harness (Real Heap Allocation for ASan!)
 * ============================================================================ */

#define MOCK_WEIGHT_MAGIC 0x545249504C4F5241ULL

typedef struct {
    uint64_t magic;
    char     adapter_id[64];
    char     sha256_hex[65];
    uint64_t payload[16];
} MockAdapterWeights;

typedef struct {
    pthread_mutex_t mu;
    int             load_calls;
    int             unload_calls;
    int             attach_calls;
    int             detach_calls;
    int             live_allocs;
    bool            fail_next_load;
    bool            fail_next_attach;
    char            fail_attach_id[64];
    char            currently_attached_digest[65];
    size_t          currently_attached_count;
} MockLoaderState;

static int mock_load_adapter(
    const TriPiLoraRegSpec *spec,
    void **out_handle,
    uint64_t *out_bytes,
    char *err_buf,
    size_t err_cap,
    void *user
) {
    MockLoaderState *st = (MockLoaderState *)user;
    pthread_mutex_lock(&st->mu);
    st->load_calls++;
    if (st->fail_next_load) {
        st->fail_next_load = false;
        pthread_mutex_unlock(&st->mu);
        snprintf(err_buf, err_cap, "injected mock load failure for %s", spec->id);
        return -1;
    }
    pthread_mutex_unlock(&st->mu);

    MockAdapterWeights *w = (MockAdapterWeights *)calloc(1u, sizeof(*w));
    if (!w) return -1;
    w->magic = MOCK_WEIGHT_MAGIC;
    snprintf(w->adapter_id, sizeof(w->adapter_id), "%s", spec->id);
    snprintf(w->sha256_hex, sizeof(w->sha256_hex), "%s", spec->sha256_hex);
    for (size_t i = 0u; i < 16u; i++) w->payload[i] = 0xA5000000ULL + i;

    pthread_mutex_lock(&st->mu);
    st->live_allocs++;
    pthread_mutex_unlock(&st->mu);

    *out_handle = w;
    *out_bytes  = spec->ram_bytes;
    return 0;
}

static void mock_unload_adapter(
    const TriPiLoraRegSpec *spec,
    void *handle,
    void *user
) {
    (void)spec;
    MockLoaderState *st = (MockLoaderState *)user;
    MockAdapterWeights *w = (MockAdapterWeights *)handle;
    CHECK(w != NULL && w->magic == MOCK_WEIGHT_MAGIC, "unload valid live MockAdapterWeights (no double-free)");
    /* Poison before free so any use-after-free is immediately detected even without ASan */
    w->magic = 0xDEADDEADDEADDEADULL;
    memset(w->payload, 0xCC, sizeof(w->payload));
    free(w);

    pthread_mutex_lock(&st->mu);
    st->unload_calls++;
    st->live_allocs--;
    pthread_mutex_unlock(&st->mu);
}

static int mock_attach_selection(
    void *exec_ctx,
    const TriPiLoraSelection *sel,
    void *const *handles,
    size_t n_handles,
    char *err_buf,
    size_t err_cap,
    void *user
) {
    (void)exec_ctx;
    MockLoaderState *st = (MockLoaderState *)user;
    /* Touch every leased weight handle to prove zero UAF during attach */
    for (size_t i = 0u; i < n_handles; i++) {
        const MockAdapterWeights *w = (const MockAdapterWeights *)handles[i];
        CHECK(w != NULL && w->magic == MOCK_WEIGHT_MAGIC, "attach handle live");
        CHECK(strcmp(w->adapter_id, sel->items[i].id) == 0, "attach handle order matches selection");
    }

    pthread_mutex_lock(&st->mu);
    st->attach_calls++;
    bool fail = st->fail_next_attach;
    if (fail) st->fail_next_attach = false;
    if (!fail && st->fail_attach_id[0]) {
        for (size_t i = 0u; i < sel->n_items; i++) {
            if (strcmp(sel->items[i].id, st->fail_attach_id) == 0) {
                fail = true;
                break;
            }
        }
    }
    if (fail) {
        pthread_mutex_unlock(&st->mu);
        snprintf(err_buf, err_cap, "injected backend attach failure");
        return -1;
    }
    snprintf(st->currently_attached_digest, sizeof(st->currently_attached_digest),
             "%s", sel->adapter_scale_digest);
    st->currently_attached_count = sel->n_items;
    pthread_mutex_unlock(&st->mu);
    return 0;
}

static void mock_detach_selection(void *exec_ctx, void *user) {
    (void)exec_ctx;
    MockLoaderState *st = (MockLoaderState *)user;
    pthread_mutex_lock(&st->mu);
    st->detach_calls++;
    st->currently_attached_digest[0] = '\0';
    st->currently_attached_count     = 0u;
    pthread_mutex_unlock(&st->mu);
}

static void mock_state_init(MockLoaderState *st, TriPiLoraLoaderOps *ops) {
    memset(st, 0, sizeof(*st));
    CHECK(pthread_mutex_init(&st->mu, NULL) == 0, "mutex init");
    memset(ops, 0, sizeof(*ops));
    ops->load_adapter     = mock_load_adapter;
    ops->unload_adapter   = mock_unload_adapter;
    ops->attach_selection = mock_attach_selection;
    ops->detach_selection = mock_detach_selection;
    ops->user             = st;
}

static void mock_state_destroy(MockLoaderState *st) {
    CHECKF(st->live_allocs == 0, "all mock adapter weights freed (leaked=%d)", st->live_allocs);
    pthread_mutex_destroy(&st->mu);
}

static TriPiLoraRegSpec make_spec(
    const char *id,
    const char *base_model,
    const char *seed_str,
    float default_scale,
    uint64_t ram_bytes,
    const char *tenant1,
    const char *tenant2,
    bool allow_all
) {
    TriPiLoraRegSpec sp;
    memset(&sp, 0, sizeof(sp));
    snprintf(sp.id, sizeof(sp.id), "%s", id);
    if (base_model) snprintf(sp.base_model_id, sizeof(sp.base_model_id), "%s", base_model);
    snprintf(sp.path, sizeof(sp.path), "/var/lib/tripi/loras/%s.safetensors", id);
    tripi_sha256_bytes_hex(seed_str, strlen(seed_str), sp.sha256_hex);
    sp.default_scale     = default_scale;
    sp.ram_bytes         = ram_bytes;
    sp.required_scopes   = TRIPI_AUTH_SCOPE_INFERENCE;
    sp.allow_all_tenants = allow_all;
    if (tenant1 && tenant1[0]) {
        snprintf(sp.authorized_tenants[sp.n_authorized_tenants++],
                 TRIPI_AUTH_TENANT_MAX_LEN + 1u, "%s", tenant1);
    }
    if (tenant2 && tenant2[0]) {
        snprintf(sp.authorized_tenants[sp.n_authorized_tenants++],
                 TRIPI_AUTH_TENANT_MAX_LEN + 1u, "%s", tenant2);
    }
    return sp;
}

static TriPiAuthPrincipal make_principal(const char *tenant, TriPiAuthScopes scopes, bool authed) {
    TriPiAuthPrincipal p;
    memset(&p, 0, sizeof(p));
    p.mode          = TRIPI_AUTH_MODE_SCOPED;
    p.authenticated = authed;
    p.scopes        = scopes;
    if (tenant) snprintf(p.tenant_id, sizeof(p.tenant_id), "%s", tenant);
    return p;
}

static TriPiLoraBackendTarget make_target(TriPiModelFamily fam, const char *arch,
                                          const char *base_id, bool dense27b_npu) {
    TriPiLoraBackendTarget t;
    memset(&t, 0, sizeof(t));
    t.family             = fam;
    t.is_dense27b_npu    = dense27b_npu;
    t.has_npu            = dense27b_npu || (fam == TRIPI_FAMILY_GEMMA4);
    t.has_fused_npu_proj = dense27b_npu || (fam == TRIPI_FAMILY_GEMMA4);
    t.nl                 = 32;
    t.H                  = 4096;
    t.FF                 = 11008;
    snprintf(t.arch, sizeof(t.arch), "%s", arch);
    snprintf(t.base_model_id, sizeof(t.base_model_id), "%s", base_id);
    return t;
}

static TriPiJson *parse_json_lit(const char *s) {
    TriPiJson *j = tripi_json_parse_ex(s, strlen(s), TRIPI_JSON_PARSE_STRICT, NULL, 0u);
    CHECKF(j != NULL, "failed to parse test JSON literal: %s", s);
    return j;
}

static bool mock_known_model_cb(const char *name, void *user) {
    (void)user;
    return (strcmp(name, "qwen3+ambiguous") == 0);
}

/* ============================================================================
 * Test 1: Registration Bounds, Validation & Real File SHA-256 Digest Check
 * ============================================================================ */

static void test_registration_and_file_digest(void) {
    MockLoaderState mst;
    TriPiLoraRegistryConfig cfg;
    tripi_lora_registry_config_default(&cfg);
    mock_state_init(&mst, &cfg.ops);

    TriPiLoraRegistry *reg = tripi_lora_registry_create(&cfg);
    CHECK(reg != NULL, "registry create");

    char err[256] = {0};
    /* Bad inputs rejected */
    TriPiLoraRegSpec bad = make_spec("good-id", "qwen3", "w0", 1.0f, 1024ULL, "t1", NULL, false);
    snprintf(bad.id, sizeof(bad.id), "bad+plus");
    CHECK(tripi_lora_registry_register(reg, &bad, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID, "reject '+' in id");

    bad = make_spec("good-id", "qwen3", "w0", 1.0f, 1024ULL, "t1", NULL, false);
    snprintf(bad.path, sizeof(bad.path), "relative/path.safetensors");
    CHECK(tripi_lora_registry_register(reg, &bad, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID, "reject relative path");

    bad = make_spec("good-id", "qwen3", "w0", 1.0f, 1024ULL, "t1", NULL, false);
    snprintf(bad.path, sizeof(bad.path), "/var/lib/../etc/passwd");
    CHECK(tripi_lora_registry_register(reg, &bad, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID, "reject '..' traversal");

    bad = make_spec("good-id", "qwen3", "w0", 1.0f, 1024ULL, "t1", NULL, false);
    snprintf(bad.sha256_hex, sizeof(bad.sha256_hex), "not-a-sha256");
    CHECK(tripi_lora_registry_register(reg, &bad, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID, "reject bad sha256");

    bad = make_spec("good-id", "qwen3", "w0", -1.0f, 1024ULL, "t1", NULL, false);
    CHECK(tripi_lora_registry_register(reg, &bad, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID, "reject negative scale");

    bad = make_spec("good-id", "qwen3", "w0", 1.0f, 0ULL, "t1", NULL, false);
    CHECK(tripi_lora_registry_register(reg, &bad, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID, "reject 0 ram_bytes");

    /* Fill all 64 slots, reject duplicate & 65th */
    for (size_t i = 0u; i < TRIPI_LORA_REG_MAX_ADAPTERS; i++) {
        char id[32];
        snprintf(id, sizeof(id), "ad-%02zu", i);
        TriPiLoraRegSpec sp = make_spec(id, "qwen3", id, 1.0f, 1024ULL, "t1", NULL, false);
        CHECK(tripi_lora_registry_register(reg, &sp, err, sizeof(err)) == TRIPI_LORA_REG_OK, "register up to 64");
    }
    TriPiLoraRegSpec dup = make_spec("ad-00", "qwen3", "x", 1.0f, 1024ULL, "t1", NULL, false);
    CHECK(tripi_lora_registry_register(reg, &dup, err, sizeof(err)) == TRIPI_LORA_REG_ERR_DUPLICATE_ID, "reject dup id");
    TriPiLoraRegSpec over = make_spec("ad-64", "qwen3", "x", 1.0f, 1024ULL, "t1", NULL, false);
    CHECK(tripi_lora_registry_register(reg, &over, err, sizeof(err)) == TRIPI_LORA_REG_ERR_CAPACITY, "reject 65th adapter");

    tripi_lora_registry_destroy(reg);

    /* Real on-disk SHA-256 verification on load */
    char fpath[160];
    snprintf(fpath, sizeof(fpath), "/tmp/tripi_lora_reg_test_%d.bin", (int)getpid());
    FILE *f = fopen(fpath, "wb");
    CHECK(f != NULL, "create temp adapter file");
    const char *payload = "synthetic-lora-weight-bytes-v1";
    CHECK(fwrite(payload, 1u, strlen(payload), f) == strlen(payload), "write payload");
    fclose(f);

    char true_hex[TRIPI_SHA256_HEX];
    CHECK(tripi_sha256_file_full(fpath, true_hex) == 0, "hash file");

    cfg.verify_file_on_register = true;
    cfg.verify_digest_on_load   = true;
    reg = tripi_lora_registry_create(&cfg);
    CHECK(reg != NULL, "reg2 create");

    TriPiLoraRegSpec good_file = make_spec("real-a", "qwen3", "ignored", 1.0f, 4096ULL, "t1", NULL, false);
    snprintf(good_file.path, sizeof(good_file.path), "%s", fpath);
    snprintf(good_file.sha256_hex, sizeof(good_file.sha256_hex), "%s", true_hex);
    CHECK(tripi_lora_registry_register(reg, &good_file, err, sizeof(err)) == TRIPI_LORA_REG_OK, "register real file");

    TriPiAuthPrincipal p1 = make_principal("t1", TRIPI_AUTH_SCOPE_INFERENCE, true);
    TriPiLoraBackendTarget tgt = make_target(TRIPI_FAMILY_DENSE, "qwen3", "qwen3", false);
    TriPiLoraSelection sel;
    int http = 0;
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &p1, "qwen3+real-a", NULL, &tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "resolve real-a");
    TriPiLoraLease lease;
    CHECK(tripi_lora_registry_acquire(reg, &sel, &lease, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "load verified file");
    tripi_lora_registry_release(&lease);
    CHECK(tripi_lora_registry_unload(reg, "real-a", err, sizeof(err)) == TRIPI_LORA_REG_OK, "unload real-a");

    /* Tamper with file on disk -> reload MUST fail with DIGEST_MISMATCH! */
    f = fopen(fpath, "wb");
    CHECK(f != NULL, "tamper file");
    const char *tampered = "TAMPERED-WEIGHTS";
    CHECK(fwrite(tampered, 1u, strlen(tampered), f) == strlen(tampered), "write tampered");
    fclose(f);
    int loads_before = mst.load_calls;
    CHECK(tripi_lora_registry_acquire(reg, &sel, &lease, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_DIGEST_MISMATCH,
          "tampered file rejected with DIGEST_MISMATCH");
    CHECK(http == 500 && mst.load_calls == loads_before, "digest mismatch -> 500, loader not invoked");

    /* Unlink file before reload -> MUST fail CLOSED with DIGEST_MISMATCH (never fail-open)! */
    unlink(fpath);
    CHECK(tripi_lora_registry_acquire(reg, &sel, &lease, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_DIGEST_MISMATCH,
          "deleted file fails closed with DIGEST_MISMATCH");
    CHECK(http == 500 && mst.load_calls == loads_before, "deleted file -> 500, loader not invoked");

    tripi_lora_registry_destroy(reg);
    mock_state_destroy(&mst);
    printf("[PASS] test_registration_and_file_digest\n");
}

/* ============================================================================
 * Test 2: Post-Auth Resolution (401/403/404/400), Ambiguity & Unsupported Families
 * ============================================================================ */

static void test_auth_resolution_and_families(void) {
    MockLoaderState mst;
    TriPiLoraRegistryConfig cfg;
    tripi_lora_registry_config_default(&cfg);
    mock_state_init(&mst, &cfg.ops);

    TriPiLoraRegistry *reg = tripi_lora_registry_create(&cfg);
    char err[256] = {0};
    int http = 0;

    TriPiLoraRegSpec spA = make_spec("sql-v1", "qwen3", "weights-sql", 0.8f, 100000ULL, "tenant-a", NULL, false);
    TriPiLoraRegSpec spB = make_spec("code-v2", "qwen3", "weights-code", 1.2f, 100000ULL, "tenant-a", "tenant-b", false);
    CHECK(tripi_lora_registry_register(reg, &spA, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg sql-v1");
    CHECK(tripi_lora_registry_register(reg, &spB, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg code-v2");

    TriPiLoraBackendTarget cpu_tgt = make_target(TRIPI_FAMILY_DENSE, "qwen3", "qwen3", false);
    TriPiAuthPrincipal anon   = make_principal("", TRIPI_AUTH_SCOPE_NONE, false);
    TriPiAuthPrincipal t_a    = make_principal("tenant-a", TRIPI_AUTH_SCOPE_INFERENCE, true);
    TriPiAuthPrincipal t_b    = make_principal("tenant-b", TRIPI_AUTH_SCOPE_INFERENCE, true);
    TriPiAuthPrincipal t_met  = make_principal("tenant-a", TRIPI_AUTH_SCOPE_METRICS, true);
    TriPiLoraSelection sel;

    /* 401 unauthenticated */
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &anon, "qwen3+sql-v1", NULL, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_UNAUTHENTICATED &&
          http == 401, "unauth -> 401");

    /* 403 wrong tenant */
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_b, "qwen3+sql-v1", NULL, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_FORBIDDEN &&
          http == 403, "wrong tenant -> 403");

    /* 403 missing inference scope */
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_met, "qwen3+sql-v1", NULL, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_FORBIDDEN &&
          http == 403, "wrong scope -> 403");

    /* 404 unknown adapter */
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+nonexistent", NULL, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_NOT_FOUND &&
          http == 404, "unknown adapter -> 404");

    /* 400 ambiguous model name matching catalog entry containing '+' */
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+ambiguous", NULL, &cpu_tgt,
                                      mock_known_model_cb, NULL, &sel, &http, err, sizeof(err)) ==
          TRIPI_LORA_REG_ERR_AMBIGUOUS && http == 400, "ambiguous model name -> 400");

    /* 400 dual selection (base+adapter AND adapters array) */
    TriPiJson *jarr = parse_json_lit("[{\"id\":\"sql-v1\"}]");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+sql-v1", jarr, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_AMBIGUOUS &&
          http == 400, "dual selector -> 400");
    tripi_json_free(jarr);

    /* 400 duplicate adapter, invalid scale, base mismatch */
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+sql-v1+sql-v1", NULL, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID &&
          http == 400, "duplicate adapter -> 400");

    TriPiJson *jbad_sc = parse_json_lit("[{\"id\":\"sql-v1\",\"scale\":0.0}]");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3", jbad_sc, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID &&
          http == 400, "zero scale -> 400");
    tripi_json_free(jbad_sc);

    TriPiJson *jhuge_sc = parse_json_lit("[{\"id\":\"sql-v1\",\"scale\":99.0}]");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3", jhuge_sc, &cpu_tgt,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID &&
          http == 400, "oversized scale -> 400");
    tripi_json_free(jhuge_sc);

    TriPiLoraBackendTarget wrong_base = make_target(TRIPI_FAMILY_DENSE, "llama", "llama3", false);
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "llama3+sql-v1", NULL, &wrong_base,
                                      NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_INVALID &&
          http == 400, "base mismatch -> 400");

    /* Unsupported families rejected cleanly BEFORE attach (Gemma-4, PixelLM, Nemotron-H, dense-27B NPU) */
    TriPiLoraRegSpec any_base = make_spec("universal", "", "w-uni", 1.0f, 10000ULL, "tenant-a", NULL, false);
    CHECK(tripi_lora_registry_register(reg, &any_base, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg universal");

    TriPiLoraBackendTarget unsupported_targets[] = {
        make_target(TRIPI_FAMILY_GEMMA4,     "gemma4",     "gemma4-e2b",  false),
        make_target(TRIPI_FAMILY_PIXELLM,    "pixellm",    "pixellm-10m", false),
        make_target(TRIPI_FAMILY_NEMOTRON_H, "nemotron_h", "nemotron-h",  false),
        make_target(TRIPI_FAMILY_DENSE,      "qwen35",     "qwen35-27b",  true),  /* dense-27B NPU */
        make_target(TRIPI_FAMILY_MOE,        "qwen35",     "qwen35-27b",  true),  /* dense-27B NPU */
    };
    for (size_t i = 0u; i < sizeof(unsupported_targets) / sizeof(unsupported_targets[0]); i++) {
        char mname[160];
        snprintf(mname, sizeof(mname), "%s+universal", unsupported_targets[i].base_model_id);
        CHECKF(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, mname, NULL,
                                           &unsupported_targets[i], NULL, NULL, &sel, &http, err, sizeof(err)) ==
               TRIPI_LORA_REG_ERR_UNSUPPORTED_FAMILY && http == 400,
               "unsupported target #%zu (%s) rejected 400 before attach", i, unsupported_targets[i].arch);

        /* Pure base model (zero adapters) IS allowed on those families */
        CHECKF(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a,
                                           unsupported_targets[i].base_model_id, NULL,
                                           &unsupported_targets[i], NULL, NULL, &sel, &http, err, sizeof(err)) ==
               TRIPI_LORA_REG_OK && sel.n_items == 0u,
               "pure base allowed on target #%zu", i);
    }
    CHECK(mst.attach_calls == 0 && mst.load_calls == 0, "zero loads/attaches for unsupported families");

    tripi_lora_registry_destroy(reg);
    mock_state_destroy(&mst);
    printf("[PASS] test_auth_resolution_and_families\n");
}

/* ============================================================================
 * Test 3: Digests, E2 v2 ctx_key/prefix_key Invalidation, Batching & MKKV Flag
 * ============================================================================ */

static void compute_e2_keys(
    const TriPiEngineInfo *info,
    const TriPiLoraSelection *sel,
    char out_ctx[TRIPI_SHA256_HEX],
    char out_pfx[TRIPI_SHA256_HEX]
) {
    TriPiKeyIdentity id;
    memset(&id, 0, sizeof(id));
    id.template_id     = "qwen35";
    id.tenant_id       = "tenant-a";
    id.conversation_id = "conv-1";
    id.recall_digest   = "";

    TriPiReqOptions opts;
    tripi_req_opts_init_default(&opts);
    CHECK(tripi_lora_selection_apply_req_opts(sel, &opts) == 0, "apply_req_opts");

    int32_t toks[4] = { 10, 20, 30, 40 };
    CHECK(tripi_req_opts_hash_ctx_key_v2(info, &id, &opts, out_ctx) == 0, "hash ctx_key v2");
    CHECK(tripi_req_opts_hash_prefix_key_v2(info, &id, &opts, toks, 4, out_pfx) == 0, "hash prefix_key v2");
    tripi_req_opts_destroy(&opts);
}

static void test_digests_e2_keys_batching_mkkv(void) {
    MockLoaderState mst;
    TriPiLoraRegistryConfig cfg;
    tripi_lora_registry_config_default(&cfg);
    mock_state_init(&mst, &cfg.ops);

    TriPiLoraRegistry *reg = tripi_lora_registry_create(&cfg);
    char err[256] = {0};
    int http = 0;

    TriPiLoraRegSpec spA = make_spec("ad-a", "qwen3", "weights-alpha-v1", 1.0f, 1024ULL, "tenant-a", NULL, false);
    TriPiLoraRegSpec spB = make_spec("ad-b", "qwen3", "weights-beta-v1",  0.75f, 1024ULL, "tenant-a", NULL, false);
    CHECK(tripi_lora_registry_register(reg, &spA, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg A");
    CHECK(tripi_lora_registry_register(reg, &spB, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg B");

    TriPiAuthPrincipal t_a = make_principal("tenant-a", TRIPI_AUTH_SCOPE_INFERENCE, true);
    TriPiLoraBackendTarget tgt = make_target(TRIPI_FAMILY_DENSE, "qwen3", "qwen3", false);

    TriPiLoraSelection s_base, s_a, s_a_half, s_b, s_ab, s_ba;
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3", NULL, &tgt,
                                      NULL, NULL, &s_base, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "base");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+ad-a", NULL, &tgt,
                                      NULL, NULL, &s_a, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "A");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+ad-b", NULL, &tgt,
                                      NULL, NULL, &s_b, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "B");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+ad-a+ad-b", NULL, &tgt,
                                      NULL, NULL, &s_ab, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "A+B");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3+ad-b+ad-a", NULL, &tgt,
                                      NULL, NULL, &s_ba, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "B+A");
    TriPiJson *j_ahalf = parse_json_lit("[{\"id\":\"ad-a\",\"scale\":0.5}]");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t_a, "qwen3", j_ahalf, &tgt,
                                      NULL, NULL, &s_a_half, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "A@0.5");
    CHECK(s_a_half.n_items == 1u && fabsf(s_a_half.items[0].scale - 0.5f) < 1e-6f, "A@0.5 parsed scale");
    tripi_json_free(j_ahalf);

    /* Base matches empty legacy E2 TriPiReqOptions byte-for-byte */
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    snprintf(info.model_fp, sizeof(info.model_fp), "model_fp_abc");
    snprintf(info.tok_fp, sizeof(info.tok_fp), "tok_fp_xyz");
    info.tmax = 4096;

    TriPiKeyIdentity kid = { "qwen35", false, "", "tenant-a", "conv-1", "", 0 };
    char legacy_ctx[TRIPI_SHA256_HEX], legacy_pfx[TRIPI_SHA256_HEX];
    int32_t toks[4] = { 10, 20, 30, 40 };
    CHECK(tripi_req_opts_hash_ctx_key_v2(&info, &kid, NULL, legacy_ctx) == 0, "legacy ctx");
    CHECK(tripi_req_opts_hash_prefix_key_v2(&info, &kid, NULL, toks, 4, legacy_pfx) == 0, "legacy pfx");

    const TriPiLoraSelection *sels[6] = { &s_base, &s_a, &s_a_half, &s_b, &s_ab, &s_ba };
    char ctx_keys[6][TRIPI_SHA256_HEX];
    char pfx_keys[6][TRIPI_SHA256_HEX];
    for (int i = 0; i < 6; i++) compute_e2_keys(&info, sels[i], ctx_keys[i], pfx_keys[i]);

    CHECK(strcmp(ctx_keys[0], legacy_ctx) == 0 && strcmp(pfx_keys[0], legacy_pfx) == 0,
          "base selection matches legacy E2 keys exactly");

    /* Every pair among {base, A@1.0, A@0.5, B@0.75, A+B, B+A} MUST have distinct E2 ctx & prefix keys! */
    for (int i = 0; i < 6; i++) {
        for (int j = i + 1; j < 6; j++) {
            CHECKF(strcmp(ctx_keys[i], ctx_keys[j]) != 0, "ctx_key collision between %d and %d", i, j);
            CHECKF(strcmp(pfx_keys[i], pfx_keys[j]) != 0, "prefix_key collision between %d and %d", i, j);
        }
    }

    /* A@1.0 and A@0.5 share adapter_digest (same weights) but differ in adapter_scale_digest! */
    CHECK(strcmp(s_a.adapter_digest, s_a_half.adapter_digest) == 0, "same weights -> same adapter_digest");
    CHECK(strcmp(s_a.adapter_scale_digest, s_a_half.adapter_scale_digest) != 0, "diff scale -> diff scale digest");

    /* A+B and B+A differ in ordered adapter_scale_digest but share canonical_sorted_digest! */
    CHECK(strcmp(s_ab.adapter_scale_digest, s_ba.adapter_scale_digest) != 0, "order sensitive scale digest");
    CHECK(strcmp(s_ab.canonical_sorted_digest, s_ba.canonical_sorted_digest) == 0, "sorted digest matches");

    /* Batching compatibility rule: ONLY byte-identical sets batch together! */
    CHECK(tripi_lora_can_batch_together(&s_base, &s_base) == true, "base + base");
    CHECK(tripi_lora_can_batch_together(&s_a, &s_a) == true, "A + A");
    CHECK(tripi_lora_can_batch_together(&s_ab, &s_ab) == true, "A+B + A+B");
    CHECK(tripi_lora_can_batch_together(&s_base, &s_a) == false, "base != A");
    CHECK(tripi_lora_can_batch_together(&s_a, &s_b) == false, "A != B");
    CHECK(tripi_lora_can_batch_together(&s_a, &s_a_half) == false, "A@1.0 != A@0.5");
    CHECK(tripi_lora_can_batch_together(&s_ab, &s_ba) == false, "A+B != B+A");

    /* Automatic MKKV disable flag whenever any adapter is active */
    CHECK(s_base.disable_mkkv_reuse == false, "base allows MKKV");
    CHECK(tripi_lora_selection_compatible_with_mkkv(&s_base, NULL) == true, "base + base page ok");
    CHECK(tripi_lora_selection_compatible_with_mkkv(&s_base, s_a.adapter_scale_digest) == false, "base + lora page rejected");
    for (int i = 1; i < 6; i++) {
        CHECKF(sels[i]->disable_mkkv_reuse == true, "selection %d disables MKKV", i);
        CHECKF(tripi_lora_selection_compatible_with_mkkv(sels[i], NULL) == false, "selection %d rejects base MKKV", i);
        CHECKF(tripi_lora_selection_compatible_with_mkkv(sels[i], sels[i]->adapter_scale_digest) == false,
               "selection %d disables MKKV reuse", i);
    }

    tripi_lora_registry_destroy(reg);
    mock_state_destroy(&mst);
    printf("[PASS] test_digests_e2_keys_batching_mkkv\n");
}

/* ============================================================================
 * Test 4: Unload-During-Active-Lease Deferred Cleanup, LRU Budget & Owner Switch
 * ============================================================================ */

static void test_deferred_unload_lru_and_owner(void) {
    MockLoaderState mst;
    TriPiLoraRegistryConfig cfg;
    tripi_lora_registry_config_default(&cfg);
    cfg.ram_budget_bytes = 200ULL * 1024ULL * 1024ULL; /* fits 2 x 100 MiB adapters */
    mock_state_init(&mst, &cfg.ops);

    TriPiLoraRegistry *reg = tripi_lora_registry_create(&cfg);
    char err[256] = {0};
    int http = 0;

    TriPiLoraRegSpec spA = make_spec("ad-a", "qwen3", "w-a", 1.0f, 100ULL * 1024ULL * 1024ULL, "t1", NULL, false);
    TriPiLoraRegSpec spB = make_spec("ad-b", "qwen3", "w-b", 1.0f, 100ULL * 1024ULL * 1024ULL, "t1", NULL, false);
    TriPiLoraRegSpec spC = make_spec("ad-c", "qwen3", "w-c", 100ULL * 1024ULL * 1024ULL, 100ULL * 1024ULL * 1024ULL, "t1", NULL, false);
    spC.default_scale = 1.0f;
    CHECK(tripi_lora_registry_register(reg, &spA, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg A");
    CHECK(tripi_lora_registry_register(reg, &spB, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg B");
    CHECK(tripi_lora_registry_register(reg, &spC, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg C");

    TriPiAuthPrincipal t1 = make_principal("t1", TRIPI_AUTH_SCOPE_INFERENCE, true);
    TriPiLoraBackendTarget tgt = make_target(TRIPI_FAMILY_DENSE, "qwen3", "qwen3", false);
    TriPiLoraSelection s_base, s_a, s_b, s_c;
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t1, "qwen3", NULL, &tgt, NULL, NULL, &s_base, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "res base");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t1, "qwen3+ad-a", NULL, &tgt, NULL, NULL, &s_a, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "res A");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t1, "qwen3+ad-b", NULL, &tgt, NULL, NULL, &s_b, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "res B");
    CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t1, "qwen3+ad-c", NULL, &tgt, NULL, NULL, &s_c, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "res C");

    /* 4a. Unload-during-active-lease deferred cleanup (zero UAF!) */
    TriPiLoraLease la1, la2;
    CHECK(tripi_lora_registry_acquire(reg, &s_a, &la1, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "acq la1");
    CHECK(tripi_lora_registry_acquire(reg, &s_a, &la2, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "acq la2");
    CHECK(tripi_lora_can_batch_leases(&la1, &la2) == true, "same generation leases batchable");

    CHECK(tripi_lora_registry_unload(reg, "ad-a", err, sizeof(err)) == TRIPI_LORA_REG_DEFERRED,
          "unload while refcount==2 is DEFERRED");
    /* Weights MUST still be valid & live under both leases! */
    CHECK(((const MockAdapterWeights *)la1.handles[0])->magic == MOCK_WEIGHT_MAGIC, "la1 live after deferred unload");
    CHECK(((const MockAdapterWeights *)la2.handles[0])->magic == MOCK_WEIGHT_MAGIC, "la2 live after deferred unload");

    /* New acquire while UNLOAD_PENDING rejected with 409 */
    TriPiLoraLease la3;
    CHECK(tripi_lora_registry_acquire(reg, &s_a, &la3, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_UNLOADING &&
          http == 409, "acquire during unload_pending -> 409");

    /* Release la1: refcount drops 2->1 -> STILL live! */
    tripi_lora_registry_release(&la1);
    CHECK(((const MockAdapterWeights *)la2.handles[0])->magic == MOCK_WEIGHT_MAGIC, "la2 still live at ref=1");
    CHECK(mst.unload_calls == 0, "no premature unload");

    /* Release la2: refcount drops 1->0 -> deferred teardown runs cleanly ONCE! */
    tripi_lora_registry_release(&la2);
    CHECK(mst.unload_calls == 1 && mst.live_allocs == 0, "deferred unload executed on ref->0");

    /* 4b. LRU RAM budget eviction & pinned-budget exhaustion (400) */
    TriPiLoraLease ltmp;
    CHECK(tripi_lora_registry_acquire(reg, &s_a, &ltmp, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "load A");
    tripi_lora_registry_release(&ltmp); /* A idle, tick oldest */
    CHECK(tripi_lora_registry_acquire(reg, &s_b, &ltmp, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "load B");
    tripi_lora_registry_release(&ltmp); /* B idle, tick newer */

    TriPiLoraLease lc;
    CHECK(tripi_lora_registry_acquire(reg, &s_c, &lc, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "load C evicts A");
    TriPiLoraEntrySnapshot snapA, snapB, snapC;
    CHECK(tripi_lora_registry_get_snapshot(reg, "ad-a", &snapA) == TRIPI_LORA_REG_OK && snapA.state == TRIPI_LORA_STATE_UNLOADED,
          "LRU evicted oldest idle A");
    CHECK(tripi_lora_registry_get_snapshot(reg, "ad-b", &snapB) == TRIPI_LORA_REG_OK && snapB.state == TRIPI_LORA_STATE_LOADED,
          "newer idle B remained loaded");
    CHECK(tripi_lora_registry_get_snapshot(reg, "ad-c", &snapC) == TRIPI_LORA_REG_OK && snapC.state == TRIPI_LORA_STATE_LOADED,
          "C loaded");

    /* Pin B as well so 200/200 MiB is active (refcount > 0) -> loading A hits budget (400) */
    TriPiLoraLease lb;
    CHECK(tripi_lora_registry_acquire(reg, &s_b, &lb, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "pin B");
    CHECK(tripi_lora_registry_acquire(reg, &s_a, &ltmp, &http, err, sizeof(err)) == TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED &&
          http == 400, "budget exceeded -> 400");

    /* 4c. Quiescent owner switching & failed attach cleanup */
    TriPiLoraOwnerCtx owner;
    CHECK(tripi_lora_owner_init(&owner, (void *)0x1234, &tgt, &cfg.ops) == 0, "owner init");
    bool inv = false;
    CHECK(tripi_lora_owner_switch_quiescent(&owner, &lb, &inv, err, sizeof(err)) == TRIPI_LORA_REG_OK && inv,
          "switch base -> B invalidates caches");
    /* Identical switch B -> B preserves caches */
    CHECK(tripi_lora_owner_switch_quiescent(&owner, &lb, &inv, err, sizeof(err)) == TRIPI_LORA_REG_OK && !inv,
          "identical switch preserves caches");

    /* Begin two in-flight compatible requests on B */
    CHECK(tripi_lora_owner_begin_request(&owner, &lb, err, sizeof(err)) == TRIPI_LORA_REG_OK, "begin req 1 on B");
    CHECK(tripi_lora_owner_begin_request(&owner, &lb, err, sizeof(err)) == TRIPI_LORA_REG_OK, "begin req 2 on B");
    /* Incompatible request C cannot enter batch while B active */
    CHECK(tripi_lora_owner_begin_request(&owner, &lc, err, sizeof(err)) == TRIPI_LORA_REG_ERR_NOT_QUIESCENT,
          "incompatible C blocked from active batch");
    /* Cannot switch mid-flight */
    CHECK(tripi_lora_owner_switch_quiescent(&owner, &lc, &inv, err, sizeof(err)) == TRIPI_LORA_REG_ERR_NOT_QUIESCENT,
          "switch blocked while in_flight > 0");
    tripi_lora_owner_end_request(&owner);
    tripi_lora_owner_end_request(&owner);

    /* Quiescent now -> inject attach failure on C, verify clean fallback to base state! */
    mst.fail_next_attach = true;
    CHECK(tripi_lora_owner_switch_quiescent(&owner, &lc, &inv, err, sizeof(err)) == TRIPI_LORA_REG_ERR_ATTACH_FAILED &&
          inv == true, "failed attach returns ATTACH_FAILED and invalidates caches");
    CHECK(mst.currently_attached_count == 0u, "failed attach cleaned up back to base");

    /* Pure base lease now enters cleanly without dangling adapter state */
    TriPiLoraLease lbase;
    CHECK(tripi_lora_registry_acquire(reg, &s_base, &lbase, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "acq base");
    CHECK(tripi_lora_owner_begin_request(&owner, &lbase, err, sizeof(err)) == TRIPI_LORA_REG_OK, "base runs cleanly");
    tripi_lora_owner_end_request(&owner);
    tripi_lora_registry_release(&lbase);

    /* Unregister during active lease defers slot removal until release */
    CHECK(tripi_lora_registry_unregister(reg, "ad-c", err, sizeof(err)) == TRIPI_LORA_REG_DEFERRED,
          "unregister during use deferred");
    CHECK(((const MockAdapterWeights *)lc.handles[0])->magic == MOCK_WEIGHT_MAGIC, "lc still live before release");
    tripi_lora_registry_release(&lc);
    CHECK(tripi_lora_registry_get_snapshot(reg, "ad-c", &snapC) == TRIPI_LORA_REG_ERR_NOT_FOUND,
          "ad-c removed cleanly once refcount hit 0");

    tripi_lora_owner_destroy(&owner);
    tripi_lora_registry_release(&lb);
    tripi_lora_registry_destroy(reg);
    mock_state_destroy(&mst);
    printf("[PASS] test_deferred_unload_lru_and_owner\n");
}

/* ============================================================================
 * Test 5: Concurrent Multi-Threaded Churn (3+ Adapters + Unload/Reload under TSan)
 * ============================================================================ */

typedef struct {
    TriPiLoraRegistry            *reg;
    const TriPiLoraBackendTarget *tgt;
    const TriPiEngineInfo        *info;
    char                          ref_ctx[4][TRIPI_SHA256_HEX];
    char                          ref_pfx[4][TRIPI_SHA256_HEX];
    char                          ref_scale_dig[4][TRIPI_SHA256_HEX];
    int                           tid;
} ChurnArg;

static void *churn_worker(void *arg) {
    const ChurnArg *a = (const ChurnArg *)arg;
    TriPiAuthPrincipal t1 = make_principal("tenant-a", TRIPI_AUTH_SCOPE_INFERENCE, true);
    const char *models[4] = {
        "qwen3",
        "qwen3+ad-a",
        "qwen3+ad-b",
        "qwen3+ad-a+ad-b",
    };

    for (int iter = 0; iter < 150; iter++) {
        int cfg_idx = (a->tid + iter) % 4;
        TriPiLoraSelection sel;
        int http = 0;
        char err[128] = {0};

        TriPiLoraRegStatus rst = tripi_lora_registry_resolve(
            a->reg, TRIPI_AUTH_MODE_SCOPED, &t1, models[cfg_idx], NULL, a->tgt,
            NULL, NULL, &sel, &http, err, sizeof(err)
        );
        CHECK(rst == TRIPI_LORA_REG_OK, "churn resolve ok");
        CHECK(strcmp(sel.adapter_scale_digest, a->ref_scale_dig[cfg_idx]) == 0,
              "concurrent digest matches isolated reference");

        char ck[TRIPI_SHA256_HEX], pk[TRIPI_SHA256_HEX];
        compute_e2_keys(a->info, &sel, ck, pk);
        CHECK(strcmp(ck, a->ref_ctx[cfg_idx]) == 0 && strcmp(pk, a->ref_pfx[cfg_idx]) == 0,
              "concurrent E2 cache keys match isolated reference");

        TriPiLoraLease lease;
        TriPiLoraRegStatus ast = tripi_lora_registry_acquire(a->reg, &sel, &lease, &http, err, sizeof(err));
        if (ast == TRIPI_LORA_REG_OK) {
            /* Dereference leased weights while concurrent threads unload/evict -> proves zero UAF! */
            for (size_t k = 0u; k < lease.n_entries; k++) {
                const MockAdapterWeights *w = (const MockAdapterWeights *)lease.handles[k];
                CHECK(w != NULL && w->magic == MOCK_WEIGHT_MAGIC, "churn lease weight live");
                CHECK(strcmp(w->adapter_id, sel.items[k].id) == 0, "churn lease id match");
            }
            tripi_lora_registry_release(&lease);
        } else {
            CHECK(ast == TRIPI_LORA_REG_ERR_UNLOADING || ast == TRIPI_LORA_REG_ERR_BUDGET_EXCEEDED,
                  "only expected contention statuses during unload churn");
        }

        /* Periodically trigger concurrent unload attempts on A or B */
        if (a->tid == 0 && (iter % 11 == 0)) {
            const char *uid = (iter % 22 == 0) ? "ad-a" : "ad-b";
            TriPiLoraRegStatus ust = tripi_lora_registry_unload(a->reg, uid, err, sizeof(err));
            CHECK(ust == TRIPI_LORA_REG_OK || ust == TRIPI_LORA_REG_DEFERRED, "concurrent unload ok/deferred");
        }
    }
    return NULL;
}

static void test_multithreaded_churn_tsan(void) {
    MockLoaderState mst;
    TriPiLoraRegistryConfig cfg;
    tripi_lora_registry_config_default(&cfg);
    cfg.ram_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    mock_state_init(&mst, &cfg.ops);

    TriPiLoraRegistry *reg = tripi_lora_registry_create(&cfg);
    char err[256] = {0};

    TriPiLoraRegSpec spA = make_spec("ad-a", "qwen3", "churn-a", 1.0f, 96ULL * 1024ULL * 1024ULL, "tenant-a", NULL, false);
    TriPiLoraRegSpec spB = make_spec("ad-b", "qwen3", "churn-b", 0.75f, 96ULL * 1024ULL * 1024ULL, "tenant-a", NULL, false);
    CHECK(tripi_lora_registry_register(reg, &spA, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg A");
    CHECK(tripi_lora_registry_register(reg, &spB, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg B");

    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    snprintf(info.model_fp, sizeof(info.model_fp), "churn_model_fp");
    snprintf(info.tok_fp, sizeof(info.tok_fp), "churn_tok_fp");
    info.tmax = 4096;

    TriPiLoraBackendTarget tgt = make_target(TRIPI_FAMILY_MOE, "qwen3moe", "qwen3", false);
    TriPiAuthPrincipal t1 = make_principal("tenant-a", TRIPI_AUTH_SCOPE_INFERENCE, true);

    const char *models[4] = { "qwen3", "qwen3+ad-a", "qwen3+ad-b", "qwen3+ad-a+ad-b" };
    ChurnArg base_arg;
    memset(&base_arg, 0, sizeof(base_arg));
    base_arg.reg  = reg;
    base_arg.tgt  = &tgt;
    base_arg.info = &info;
    for (int i = 0; i < 4; i++) {
        TriPiLoraSelection ref;
        int http = 0;
        CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t1, models[i], NULL, &tgt,
                                          NULL, NULL, &ref, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK, "ref resolve");
        snprintf(base_arg.ref_scale_dig[i], sizeof(base_arg.ref_scale_dig[i]), "%s", ref.adapter_scale_digest);
        compute_e2_keys(&info, &ref, base_arg.ref_ctx[i], base_arg.ref_pfx[i]);
    }

    pthread_t th[8];
    ChurnArg args[8];
    for (int i = 0; i < 8; i++) {
        args[i]     = base_arg;
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, churn_worker, &args[i]) == 0, "pthread_create churn");
    }
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);

    TriPiLoraRegistryStats st;
    tripi_lora_registry_stats(reg, &st);
    CHECK(st.total_acquires > 0ULL && st.total_acquires == st.total_releases,
          "every acquire balanced by release after churn");

    tripi_lora_registry_destroy(reg);
    mock_state_destroy(&mst);
    printf("[PASS] test_multithreaded_churn_tsan (acquires=%llu, deferred_unloads=%llu)\n",
           (unsigned long long)st.total_acquires, (unsigned long long)st.total_deferred_unloads);
}

/* ============================================================================
 * Test 6: Slot-Reuse & Post-Load Shutdown Race Regression Tests (ASan + TSan)
 * ============================================================================ */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool            entered_load;
    bool            release_load;
    bool            fail_ad_old;
    int             live_allocs;
    int             unloads;
} GatedLoaderCtx;

static int gated_load_cb(
    const TriPiLoraRegSpec *spec,
    void **out_handle,
    uint64_t *out_bytes,
    char *err_buf,
    size_t err_cap,
    void *user
) {
    GatedLoaderCtx *g = (GatedLoaderCtx *)user;
    pthread_mutex_lock(&g->mu);
    if (strcmp(spec->id, "ad-old") == 0 || strcmp(spec->id, "ad-shut") == 0) {
        g->entered_load = true;
        pthread_cond_broadcast(&g->cv);
        while (!g->release_load) {
            pthread_cond_wait(&g->cv, &g->mu);
        }
    }
    bool should_fail = (g->fail_ad_old && strcmp(spec->id, "ad-old") == 0);
    pthread_mutex_unlock(&g->mu);

    if (should_fail) {
        snprintf(err_buf, err_cap, "intentional load fail for %s", spec->id);
        return -1;
    }

    MockAdapterWeights *w = (MockAdapterWeights *)calloc(1u, sizeof(*w));
    CHECK(w != NULL, "oom gated weights");
    w->magic = MOCK_WEIGHT_MAGIC;
    snprintf(w->adapter_id, sizeof(w->adapter_id), "%s", spec->id);

    pthread_mutex_lock(&g->mu);
    g->live_allocs++;
    pthread_mutex_unlock(&g->mu);

    *out_handle = w;
    *out_bytes  = spec->ram_bytes;
    return 0;
}

static void gated_unload_cb(const TriPiLoraRegSpec *spec, void *handle, void *user) {
    (void)spec;
    GatedLoaderCtx *g = (GatedLoaderCtx *)user;
    MockAdapterWeights *w = (MockAdapterWeights *)handle;
    CHECK(w != NULL && w->magic == MOCK_WEIGHT_MAGIC, "gated unload valid handle");
    w->magic = 0xDEADDEADDEADDEADULL;
    free(w);
    pthread_mutex_lock(&g->mu);
    g->live_allocs--;
    g->unloads++;
    pthread_mutex_unlock(&g->mu);
}

typedef struct {
    TriPiLoraRegistry        *reg;
    const TriPiLoraSelection *sel;
    TriPiLoraRegStatus        rc;
    int                       http;
    TriPiLoraLease            lease;
} AcqThreadArg;

static void *acq_thread_fn(void *arg) {
    AcqThreadArg *a = (AcqThreadArg *)arg;
    char err[128] = {0};
    a->rc = tripi_lora_registry_acquire(a->reg, a->sel, &a->lease, &a->http, err, sizeof(err));
    return NULL;
}

static void *destroy_thread_fn(void *arg) {
    TriPiLoraRegistry *reg = (TriPiLoraRegistry *)arg;
    tripi_lora_registry_destroy(reg);
    return NULL;
}

static void test_slot_reuse_and_shutdown_during_load(void) {
    char err[256] = {0};
    int http = 0;

    /* Part A: Slot-reuse identity check after waking from LOADING wait */
    {
        GatedLoaderCtx g;
        memset(&g, 0, sizeof(g));
        CHECK(pthread_mutex_init(&g.mu, NULL) == 0, "g.mu");
        CHECK(pthread_cond_init(&g.cv, NULL) == 0, "g.cv");
        g.fail_ad_old = true;

        TriPiLoraRegistryConfig cfg;
        tripi_lora_registry_config_default(&cfg);
        cfg.ops.load_adapter   = gated_load_cb;
        cfg.ops.unload_adapter = gated_unload_cb;
        cfg.ops.user           = &g;

        TriPiLoraRegistry *reg = tripi_lora_registry_create(&cfg);
        TriPiLoraRegSpec sp_old = make_spec("ad-old", "qwen3", "seed-old", 1.0f, 4096ULL, "t1", NULL, false);
        CHECK(tripi_lora_registry_register(reg, &sp_old, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg ad-old");

        TriPiAuthPrincipal t1 = make_principal("t1", TRIPI_AUTH_SCOPE_INFERENCE, true);
        TriPiLoraBackendTarget tgt = make_target(TRIPI_FAMILY_DENSE, "qwen3", "qwen3", false);
        TriPiLoraSelection sel_old;
        CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t1, "qwen3+ad-old", NULL, &tgt,
                                          NULL, NULL, &sel_old, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK,
              "resolve ad-old");

        AcqThreadArg a1 = { reg, &sel_old, TRIPI_LORA_REG_OK, 0, {0} };
        AcqThreadArg a2 = { reg, &sel_old, TRIPI_LORA_REG_OK, 0, {0} };
        pthread_t th1, th2;
        CHECK(pthread_create(&th1, NULL, acq_thread_fn, &a1) == 0, "spawn loader");

        pthread_mutex_lock(&g.mu);
        while (!g.entered_load) pthread_cond_wait(&g.cv, &g.mu);
        pthread_mutex_unlock(&g.mu);

        /* Spawn second acquirer that blocks on LOADING for slot 0 */
        CHECK(pthread_create(&th2, NULL, acq_thread_fn, &a2) == 0, "spawn waiter");
        /* Let th1 fail load, then immediately replace slot 0 with a completely different adapter */
        struct timespec ts = { 0, 5000000L }; /* 5 ms so th2 parks on LOADING */
        nanosleep(&ts, NULL);

        pthread_mutex_lock(&g.mu);
        g.release_load = true;
        pthread_cond_broadcast(&g.cv);
        pthread_mutex_unlock(&g.mu);

        pthread_join(th1, NULL);
        CHECK(a1.rc == TRIPI_LORA_REG_ERR_LOAD_FAILED, "loader failed as injected");

        /* Swap slot 0 from ad-old to ad-new (may race cleanly with th2's re-check) */
        if (tripi_lora_registry_unregister(reg, "ad-old", err, sizeof(err)) == TRIPI_LORA_REG_OK) {
            TriPiLoraRegSpec sp_new = make_spec("ad-new", "qwen3", "seed-new", 1.0f, 4096ULL, "t1", NULL, false);
            CHECK(tripi_lora_registry_register(reg, &sp_new, err, sizeof(err)) == TRIPI_LORA_REG_OK,
                  "register ad-new into reused slot 0");
        }
        pthread_join(th2, NULL);
        /* Waiter MUST NEVER succeed with ad-new's weights! */
        CHECK(a2.rc == TRIPI_LORA_REG_ERR_NOT_FOUND || a2.rc == TRIPI_LORA_REG_ERR_LOAD_FAILED,
              "waiter rejected on slot reuse / load fail (never acquired ad-new)");
        CHECK(!a2.lease.active, "no wrong lease acquired");

        tripi_lora_registry_destroy(reg);
        CHECK(g.live_allocs == 0, "part A zero leaks");
        pthread_cond_destroy(&g.cv);
        pthread_mutex_destroy(&g.mu);
    }

    /* Part B: Post-load shutdown race discards freshly loaded handle cleanly (zero leaks!) */
    {
        GatedLoaderCtx g;
        memset(&g, 0, sizeof(g));
        CHECK(pthread_mutex_init(&g.mu, NULL) == 0, "g.mu");
        CHECK(pthread_cond_init(&g.cv, NULL) == 0, "g.cv");
        g.fail_ad_old = false;

        TriPiLoraRegistryConfig cfg;
        tripi_lora_registry_config_default(&cfg);
        cfg.ops.load_adapter   = gated_load_cb;
        cfg.ops.unload_adapter = gated_unload_cb;
        cfg.ops.user           = &g;

        TriPiLoraRegistry *reg = tripi_lora_registry_create(&cfg);
        TriPiLoraRegSpec sp = make_spec("ad-shut", "qwen3", "seed-shut", 1.0f, 4096ULL, "t1", NULL, false);
        CHECK(tripi_lora_registry_register(reg, &sp, err, sizeof(err)) == TRIPI_LORA_REG_OK, "reg ad-shut");

        TriPiAuthPrincipal t1 = make_principal("t1", TRIPI_AUTH_SCOPE_INFERENCE, true);
        TriPiLoraBackendTarget tgt = make_target(TRIPI_FAMILY_DENSE, "qwen3", "qwen3", false);
        TriPiLoraSelection sel;
        CHECK(tripi_lora_registry_resolve(reg, TRIPI_AUTH_MODE_SCOPED, &t1, "qwen3+ad-shut", NULL, &tgt,
                                          NULL, NULL, &sel, &http, err, sizeof(err)) == TRIPI_LORA_REG_OK,
              "resolve ad-shut");

        AcqThreadArg a1 = { reg, &sel, TRIPI_LORA_REG_OK, 0, {0} };
        pthread_t th_acq, th_dest;
        CHECK(pthread_create(&th_acq, NULL, acq_thread_fn, &a1) == 0, "spawn acq");

        pthread_mutex_lock(&g.mu);
        while (!g.entered_load) pthread_cond_wait(&g.cv, &g.mu);
        pthread_mutex_unlock(&g.mu);

        /* Trigger registry destruction while load_adapter is in flight */
        CHECK(pthread_create(&th_dest, NULL, destroy_thread_fn, reg) == 0, "spawn destroy");
        struct timespec ts = { 0, 5000000L }; /* 5 ms so destroy sets shutting_down & waits */
        nanosleep(&ts, NULL);

        pthread_mutex_lock(&g.mu);
        g.release_load = true;
        pthread_cond_broadcast(&g.cv);
        pthread_mutex_unlock(&g.mu);

        pthread_join(th_acq, NULL);
        pthread_join(th_dest, NULL);

        CHECK(a1.rc == TRIPI_LORA_REG_ERR_SHUTDOWN && a1.http == 503 && !a1.lease.active,
              "acquire aborted cleanly on concurrent shutdown (503)");
        CHECK(g.live_allocs == 0 && g.unloads == 1,
              "freshly loaded handle discarded cleanly outside lock (zero leak)");
        pthread_cond_destroy(&g.cv);
        pthread_mutex_destroy(&g.mu);
    }

    printf("[PASS] test_slot_reuse_and_shutdown_during_load\n");
}

int main(void) {
    test_registration_and_file_digest();
    test_auth_resolution_and_families();
    test_digests_e2_keys_batching_mkkv();
    test_deferred_unload_lru_and_owner();
    test_multithreaded_churn_tsan();
    test_slot_reuse_and_shutdown_during_load();
    printf("ALL test_lora_registry_unit PASSED\n");
    return 0;
}
