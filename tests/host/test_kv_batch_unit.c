/*
 * test_kv_batch_unit.c - Host sanitizer suite (ASan+UBSan+LSan AND TSan) for:
 *   - X3: Request-selectable KV precision profiles, fixed-graph rejection,
 *         preallocated profile dispatch, heterogeneous per-slot allocator,
 *         layout-aware batching, checkpoint layout identity, boundaries & rollback.
 *   - X4: Per-backend continuous batching coordinators (B=2,4,8) for NVMe-MoE,
 *         LoopRes, FLUNG, Multimodal prefill, capability/eligibility predicates
 *         (MKKV & literal-hint restrictions), and opt-in routing-history prefetch.
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_batch_backends.h"
#include "tripi_kv_profile.h"
#include "tripi_stream.h"
#include "tripi_stream_policy.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(TriPiStreamStats) == 312u, "TriPiStreamStats ABI size must remain 312 bytes");

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __func__, __LINE__, ##__VA_ARGS__); \
        g_tests_failed++; \
        return; \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    int before = g_tests_failed; \
    g_tests_run++; \
    fn(); \
    if (g_tests_failed == before) { \
        printf("  PASS %s\n", #fn); \
    } \
} while (0)

/* ============================================================================
 * X3 Helper Constructors
 * ============================================================================ */

static TriPiKvAllocConfig make_dynamic_alloc(void) {
    TriPiKvAllocConfig a;
    memset(&a, 0, sizeof(a));
    snprintf(a.model_id, sizeof(a.model_id), "qwen35-moe-35b");
    a.n_layers              = 16u;
    a.n_swa_layers          = 8u;
    a.kv_heads              = 4u;
    a.head_dim              = 128u;
    a.swa_kv_heads          = 4u;
    a.swa_head_dim          = 128u;
    a.supported_codec_mask  = TRIPI_KV_CODEC_BIT_ALL;
    a.max_tmax              = 131072u;
    a.recurrent_state_bytes = 4096u;
    a.fixed_graph_restricted = false;
    a.fixed_graph_flags     = TRIPI_KV_FIXED_GRAPH_NONE;
    a.allow_mixed_tmax_batch = false;
    return a;
}

static TriPiKvAllocConfig make_gemma4_fixed_alloc(void) {
    TriPiKvAllocConfig a;
    memset(&a, 0, sizeof(a));
    snprintf(a.model_id, sizeof(a.model_id), "gemma4-e2b-tnpu");
    a.n_layers              = 24u;
    a.n_swa_layers          = 20u;
    a.kv_heads              = 4u;
    a.head_dim              = 256u;
    a.supported_codec_mask  = TRIPI_KV_CODEC_BIT_F16;
    a.max_tmax              = 8192u;
    a.fixed_graph_restricted = true;
    a.fixed_graph_flags     = TRIPI_KV_FIXED_GRAPH_RING;
    snprintf(a.fixed_profile.name, sizeof(a.fixed_profile.name), "gemma4-tnpu-ring-8k");
    a.fixed_profile.codec          = TRIPI_KV_CODEC_F16;
    a.fixed_profile.tmax           = 8192u;
    a.fixed_profile.swa_window     = 1024u;
    a.fixed_profile.sink_tokens    = 4u;
    a.fixed_profile.recent_bf16_cap = 0u;
    a.fixed_profile.layout_flags   = TRIPI_KV_LAYOUT_FLAG_FIXED_RING;
    a.fixed_profile.layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;
    return a;
}

/* ============================================================================
 * X3 Tests
 * ============================================================================ */

static void test_x3_inventory_and_mixed_precision_sizing(void) {
    size_t n_inv = 0u;
    const TriPiKvParamInventoryEntry *inv = tripi_kv_profile_param_inventory(&n_inv);
    CHECK(inv != NULL && n_inv >= 10u, "expected >=10 inventory entries, got %zu", n_inv);

    bool saw_alloc = false, saw_fixed_lock = false, saw_per_slot = false;
    for (size_t i = 0u; i < n_inv; i++) {
        CHECK(inv[i].name != NULL && inv[i].description != NULL, "inventory entry %zu NULL", i);
        if (inv[i].scope == TRIPI_KV_SCOPE_ALLOC_TIME) saw_alloc = true;
        if (inv[i].scope == TRIPI_KV_SCOPE_FIXED_GRAPH_LOCKED) saw_fixed_lock = true;
        if (inv[i].scope == TRIPI_KV_SCOPE_PER_SLOT) saw_per_slot = true;
    }
    CHECK(saw_alloc && saw_fixed_lock && saw_per_slot, "missing scope coverage in inventory");

    /* Codec parse & format mapping round-trips */
    const char *names[5] = { "f16", "q8_0", "k8v4_had", "had4", "had3" };
    TriPiKvCodec codecs[5] = {
        TRIPI_KV_CODEC_F16, TRIPI_KV_CODEC_Q8_0, TRIPI_KV_CODEC_K8V4_HAD,
        TRIPI_KV_CODEC_HAD4, TRIPI_KV_CODEC_HAD3
    };
    for (int i = 0; i < 5; i++) {
        TriPiKvCodec parsed = TRIPI_KV_CODEC_F16;
        CHECK(tripi_kv_codec_parse(names[i], &parsed) == TRIPI_KV_OK, "parse %s failed", names[i]);
        CHECK(parsed == codecs[i], "codec mismatch for %s", names[i]);
        CHECK(strcmp(tripi_kv_codec_name(parsed), names[i]) == 0, "name mismatch %s", names[i]);
        TriPiKvFormat kf = TRIPI_KV_F16, vf = TRIPI_KV_F16;
        CHECK(tripi_kv_codec_to_format(parsed, &kf, &vf) == TRIPI_KV_OK, "to_format %s", names[i]);
        if (parsed == TRIPI_KV_CODEC_K8V4_HAD) {
            CHECK(kf == TRIPI_KV_Q8_0 && vf == TRIPI_KV_HAD4, "K8V4_HAD format split mismatch");
        }
    }
    TriPiKvCodec bad_c = TRIPI_KV_CODEC_F16;
    CHECK(tripi_kv_codec_parse("fp4_magic", &bad_c) == TRIPI_KV_ERR_UNSUPPORTED,
          "unknown codec must fail");

    /* Verify strictly monotonic memory compression: F16 > Q8_0 > K8V4_HAD > HAD4 > HAD3 */
    TriPiKvAllocConfig alloc = make_dynamic_alloc();
    size_t sz[5] = {0};
    for (int i = 0; i < 5; i++) {
        TriPiKvSlotProfile p = {0};
        p.codec = codecs[i];
        p.tmax  = 4096u;
        CHECK(tripi_kv_profile_slot_bytes(&alloc, &p, &sz[i]) == TRIPI_KV_OK,
              "slot_bytes failed for %s", names[i]);
        CHECK(sz[i] > alloc.recurrent_state_bytes, "slot bytes too small for %s", names[i]);
    }
    CHECK(sz[0] > sz[1] && sz[1] > sz[2] && sz[2] > sz[3] && sz[3] > sz[4],
          "expected F16(%zu) > Q8_0(%zu) > K8V4_HAD(%zu) > HAD4(%zu) > HAD3(%zu)",
          sz[0], sz[1], sz[2], sz[3], sz[4]);

    /* Verify non-pow2 head_dim rejects Hadamard codecs while allowing F16/Q8_0 */
    TriPiKvAllocConfig nonpow2 = alloc;
    nonpow2.head_dim = 96u;
    nonpow2.swa_head_dim = 96u;
    TriPiKvSlotProfile p_q8   = { .codec = TRIPI_KV_CODEC_Q8_0, .tmax = 1024u };
    TriPiKvSlotProfile p_had4 = { .codec = TRIPI_KV_CODEC_HAD4, .tmax = 1024u };
    TriPiKvSlotProfile p_k8v4 = { .codec = TRIPI_KV_CODEC_K8V4_HAD, .tmax = 1024u };
    CHECK(tripi_kv_profile_validate(&nonpow2, &p_q8, NULL, 0u) == TRIPI_KV_OK,
          "Q8_0 should allow head_dim=96");
    CHECK(tripi_kv_profile_validate(&nonpow2, &p_had4, NULL, 0u) == TRIPI_KV_ERR_UNSUPPORTED,
          "HAD4 must reject non-pow2 head_dim=96");
    CHECK(tripi_kv_profile_validate(&nonpow2, &p_k8v4, NULL, 0u) == TRIPI_KV_ERR_UNSUPPORTED,
          "K8V4_HAD must reject non-pow2 head_dim=96");

    /* Verify overflow detection in checked byte calculation */
    TriPiKvAllocConfig huge = alloc;
    huge.n_layers = UINT32_MAX;
    huge.kv_heads = UINT32_MAX;
    huge.head_dim = 1024u;
    huge.max_tmax = UINT32_MAX;
    TriPiKvSlotProfile p_huge = { .codec = TRIPI_KV_CODEC_F16, .tmax = UINT32_MAX };
    size_t ov_bytes = 0u;
    CHECK(tripi_kv_profile_slot_bytes(&huge, &p_huge, &ov_bytes) == TRIPI_KV_ERR_OVERFLOW,
          "extreme geometry must return TRIPI_KV_ERR_OVERFLOW");
}

static void test_x3_fixed_graph_rejection(void) {
    TriPiKvAllocConfig g4 = make_gemma4_fixed_alloc();
    char err[256] = {0};

    /* Exact match succeeds */
    CHECK(tripi_kv_profile_validate(&g4, &g4.fixed_profile, err, sizeof(err)) == TRIPI_KV_OK,
          "exact fixed profile should validate: %s", err);

    /* Varying tmax rejected */
    TriPiKvSlotProfile bad_tmax = g4.fixed_profile;
    bad_tmax.tmax = 4096u;
    CHECK(tripi_kv_profile_validate(&g4, &bad_tmax, err, sizeof(err)) == TRIPI_KV_ERR_FIXED_GRAPH,
          "fixed graph must reject different tmax");

    /* Varying SWA window rejected */
    TriPiKvSlotProfile bad_swa = g4.fixed_profile;
    bad_swa.swa_window = 512u;
    CHECK(tripi_kv_profile_validate(&g4, &bad_swa, err, sizeof(err)) == TRIPI_KV_ERR_FIXED_GRAPH,
          "fixed graph must reject different swa_window");

    /* Varying sink_tokens rejected */
    TriPiKvSlotProfile bad_sink = g4.fixed_profile;
    bad_sink.sink_tokens = 8u;
    CHECK(tripi_kv_profile_validate(&g4, &bad_sink, err, sizeof(err)) == TRIPI_KV_ERR_FIXED_GRAPH,
          "fixed graph must reject different sink_tokens");

    /* Varying codec rejected (even when supported_codec_mask allows Q8_0) */
    TriPiKvAllocConfig g4_multi_mask = g4;
    g4_multi_mask.supported_codec_mask = TRIPI_KV_CODEC_BIT_F16 | TRIPI_KV_CODEC_BIT_Q8_0;
    TriPiKvSlotProfile bad_codec = g4.fixed_profile;
    bad_codec.codec = TRIPI_KV_CODEC_Q8_0;
    CHECK(tripi_kv_profile_validate(&g4_multi_mask, &bad_codec, err, sizeof(err)) ==
          TRIPI_KV_ERR_FIXED_GRAPH, "fixed graph must reject different codec");

    /* Prealloc dispatcher rejects strict mismatch on fixed graph */
    TriPiKvProfileRequest req = {
        .required_tmax   = 4096u,
        .preferred_codec = TRIPI_KV_CODEC_Q8_0,
        .strict_codec    = true,
    };
    size_t idx = 0u;
    CHECK(tripi_kv_profile_select_prealloc(&g4_multi_mask, &g4.fixed_profile, 1u, &req,
                                           &idx, NULL, err, sizeof(err)) == TRIPI_KV_ERR_FIXED_GRAPH,
          "prealloc select must fail with FIXED_GRAPH on strict codec override");

    /* Pool allocation also counts fixed_graph_rejections */
    TriPiKvSlotPoolConfig pcfg = { .max_slots = 4u, .budget_bytes = 512u * 1024u * 1024u };
    TriPiKvSlotPool *pool = tripi_kv_slot_pool_create(&g4_multi_mask, &pcfg, err, sizeof(err));
    CHECK(pool != NULL, "fixed pool create failed: %s", err);
    TriPiKvSlotHandle h = {0};
    CHECK(tripi_kv_slot_pool_alloc(pool, &bad_tmax, &h, err, sizeof(err)) ==
          TRIPI_KV_ERR_FIXED_GRAPH, "pool alloc must reject non-fixed tmax");
    TriPiKvSlotPoolStats st;
    tripi_kv_slot_pool_stats(pool, &st);
    CHECK(st.fixed_graph_rejections == 1u && st.active_slots == 0u && st.reserved_bytes == 0u,
          "expected 1 fixed_graph rejection and 0 reserved bytes");
    tripi_kv_slot_pool_destroy(pool);
}

static void test_x3_prealloc_dispatch_and_layout_batching(void) {
    TriPiKvAllocConfig alloc = make_dynamic_alloc();
    TriPiKvSlotProfile profiles[5] = {
        { .name = "f16-4k",    .codec = TRIPI_KV_CODEC_F16,      .tmax = 4096u,  .swa_window = 0u,    .sink_tokens = 0u },
        { .name = "q8-16k",    .codec = TRIPI_KV_CODEC_Q8_0,     .tmax = 16384u, .swa_window = 0u,    .sink_tokens = 0u },
        { .name = "k8v4-32k",  .codec = TRIPI_KV_CODEC_K8V4_HAD, .tmax = 32768u, .swa_window = 0u,    .sink_tokens = 4u, .recent_bf16_cap = 512u },
        { .name = "had4-64k",  .codec = TRIPI_KV_CODEC_HAD4,     .tmax = 65536u, .swa_window = 2048u, .sink_tokens = 4u },
        { .name = "had3-128k", .codec = TRIPI_KV_CODEC_HAD3,     .tmax = 131072u,.swa_window = 2048u, .sink_tokens = 8u },
    };

    size_t idx = 99u, bytes = 0u;
    TriPiKvProfileRequest req1 = {
        .required_tmax   = 12000u,
        .preferred_codec = TRIPI_KV_CODEC_Q8_0,
        .strict_codec    = true,
    };
    CHECK(tripi_kv_profile_select_prealloc(&alloc, profiles, 5u, &req1, &idx, &bytes, NULL, 0u) ==
          TRIPI_KV_OK && idx == 1u && bytes > 0u,
          "expected q8-16k (idx=1), got idx=%zu", idx);

    /* Non-strict preferred F16 for 24K with exact (swa=0, sinks=4) selects k8v4-32k (idx=2);
     * exact (swa=0, sinks=0) rejects k8v4-32k and returns NO_MATCH. */
    TriPiKvProfileRequest req2 = {
        .required_tmax        = 24000u,
        .preferred_codec      = TRIPI_KV_CODEC_F16,
        .strict_codec         = false,
        .required_swa_window  = 0u,
        .required_sink_tokens = 4u,
        .require_exact_window = true,
    };
    int rc2 = tripi_kv_profile_select_prealloc(&alloc, profiles, 5u, &req2, &idx, &bytes, NULL, 0u);
    CHECK(rc2 == TRIPI_KV_OK && idx == 2u,
          "expected full-attn k8v4-32k (idx=2), got rc=%d idx=%zu", rc2, idx);

    TriPiKvProfileRequest req2_miss = req2;
    req2_miss.required_sink_tokens = 0u;
    CHECK(tripi_kv_profile_select_prealloc(&alloc, profiles, 5u, &req2_miss, &idx, NULL, NULL, 0u) ==
          TRIPI_KV_ERR_NO_MATCH, "exact sinks=0 at 24K must return NO_MATCH");

    /* Tight byte budget forces NO_MATCH when impossible */
    TriPiKvProfileRequest req3 = {
        .required_tmax    = 4096u,
        .preferred_codec  = TRIPI_KV_CODEC_F16,
        .strict_codec     = true,
        .max_bytes_budget = 1024u,
    };
    CHECK(tripi_kv_profile_select_prealloc(&alloc, profiles, 5u, &req3, &idx, NULL, NULL, 0u) ==
          TRIPI_KV_ERR_NO_MATCH, "impossible byte budget must return NO_MATCH");

    /* Layout-aware batch compatibility predicate */
    TriPiKvSlotProfile q8_a = profiles[1];
    TriPiKvSlotProfile q8_b = profiles[1];
    snprintf(q8_b.name, sizeof(q8_b.name), "q8-16k-alias");
    CHECK(tripi_kv_profiles_batch_compatible(&alloc, &q8_a, &q8_b),
          "identical layout with different name must co-batch");

    /* Different codecs cannot co-batch */
    CHECK(!tripi_kv_profiles_batch_compatible(&alloc, &profiles[0], &profiles[1]),
          "F16 and Q8_0 must not co-batch");
    CHECK(!tripi_kv_profiles_batch_compatible(&alloc, &profiles[2], &profiles[3]),
          "K8V4_HAD and HAD4 must not co-batch");

    /* Different SWA window or sink tokens cannot co-batch */
    TriPiKvSlotProfile q8_swa = q8_a;
    q8_swa.swa_window = 1024u;
    CHECK(!tripi_kv_profiles_batch_compatible(&alloc, &q8_a, &q8_swa),
          "full attn and SWA must not co-batch");

    TriPiKvSlotProfile q8_sink = q8_a;
    q8_sink.sink_tokens = 4u;
    CHECK(!tripi_kv_profiles_batch_compatible(&alloc, &q8_a, &q8_sink),
          "different sink_tokens must not co-batch");

    /* Different tmax rejected by default, allowed only when allow_mixed_tmax_batch=true */
    TriPiKvSlotProfile q8_8k = q8_a;
    q8_8k.tmax = 8192u;
    CHECK(!tripi_kv_profiles_batch_compatible(&alloc, &q8_a, &q8_8k),
          "different tmax must be rejected when allow_mixed_tmax_batch=false");
    alloc.allow_mixed_tmax_batch = true;
    CHECK(tripi_kv_profiles_batch_compatible(&alloc, &q8_a, &q8_8k),
          "different tmax allowed when allow_mixed_tmax_batch=true and codec/window/sinks match");
}

static void test_x3_checkpoint_layout_identity_rejection(void) {
    TriPiKvAllocConfig alloc = make_dynamic_alloc();
    TriPiKvSlotProfile base = {
        .name            = "k8v4-16k-a",
        .codec           = TRIPI_KV_CODEC_K8V4_HAD,
        .tmax            = 16384u,
        .swa_window      = 2048u,
        .sink_tokens     = 4u,
        .recent_bf16_cap = 256u,
    };
    TriPiKvSlotProfile same_diff_name = base;
    snprintf(same_diff_name.name, sizeof(same_diff_name.name), "k8v4-16k-b");

    char h1[TRIPI_SHA256_HEX], h2[TRIPI_SHA256_HEX];
    CHECK(tripi_kv_profile_identity_hash(&alloc, &base, h1) == TRIPI_KV_OK, "hash1 failed");
    CHECK(tripi_kv_profile_identity_hash(&alloc, &same_diff_name, h2) == TRIPI_KV_OK, "hash2 failed");
    CHECK(strlen(h1) == 64u && strcmp(h1, h2) == 0,
          "structurally identical profiles must share identical SHA-256 digest");

    TriPiKvCheckpointHeader ckpt;
    CHECK(tripi_kv_profile_make_ckpt_header(&alloc, &base, 512u, &ckpt) == TRIPI_KV_OK,
          "make_ckpt_header failed");

    char err[256] = {0};
    CHECK(tripi_kv_profile_ckpt_compatible(&alloc, &same_diff_name, &ckpt, err, sizeof(err)),
          "matching layout restore should succeed: %s", err);

    /* Reject EVERY cross-layout variation */
    TriPiKvSlotProfile diff_codec = base;
    diff_codec.codec = TRIPI_KV_CODEC_HAD4;
    CHECK(!tripi_kv_profile_ckpt_compatible(&alloc, &diff_codec, &ckpt, err, sizeof(err)),
          "cross-codec restore must be rejected");

    TriPiKvSlotProfile diff_tmax = base;
    diff_tmax.tmax = 8192u;
    CHECK(!tripi_kv_profile_ckpt_compatible(&alloc, &diff_tmax, &ckpt, err, sizeof(err)),
          "cross-tmax restore must be rejected");

    TriPiKvSlotProfile diff_swa = base;
    diff_swa.swa_window = 1024u;
    CHECK(!tripi_kv_profile_ckpt_compatible(&alloc, &diff_swa, &ckpt, err, sizeof(err)),
          "cross-SWA restore must be rejected");

    TriPiKvSlotProfile diff_sink = base;
    diff_sink.sink_tokens = 8u;
    CHECK(!tripi_kv_profile_ckpt_compatible(&alloc, &diff_sink, &ckpt, err, sizeof(err)),
          "cross-sink restore must be rejected");

    TriPiKvSlotProfile diff_recent = base;
    diff_recent.recent_bf16_cap = 512u;
    CHECK(!tripi_kv_profile_ckpt_compatible(&alloc, &diff_recent, &ckpt, err, sizeof(err)),
          "cross-recent_bf16_cap restore must be rejected");

    TriPiKvAllocConfig diff_model = alloc;
    snprintf(diff_model.model_id, sizeof(diff_model.model_id), "other-model");
    CHECK(!tripi_kv_profile_ckpt_compatible(&diff_model, &base, &ckpt, err, sizeof(err)),
          "cross-model restore must be rejected via digest mismatch");

    /* Tampered digest must be rejected */
    TriPiKvCheckpointHeader tampered = ckpt;
    tampered.layout_digest[0] = (tampered.layout_digest[0] == 'a') ? 'b' : 'a';
    CHECK(!tripi_kv_profile_ckpt_compatible(&alloc, &base, &tampered, err, sizeof(err)),
          "tampered digest must be rejected");
}

typedef struct {
    int fail_after;
    int calls;
} FailingAllocCtx;

static void *test_failing_alloc(size_t n, void *user) {
    FailingAllocCtx *ctx = (FailingAllocCtx *)user;
    if (ctx->calls++ >= ctx->fail_after) return NULL;
    return calloc(1u, n);
}

static void test_failing_free(void *ptr, void *user) {
    (void)user;
    free(ptr);
}

static void test_x3_heterogeneous_slot_pool_oom_bounds_rollback(void) {
    TriPiKvAllocConfig alloc = make_dynamic_alloc();
    alloc.n_layers = 4u;
    alloc.n_swa_layers = 2u;
    alloc.kv_heads = 2u;
    alloc.head_dim = 64u;
    alloc.swa_kv_heads = 2u;
    alloc.swa_head_dim = 64u;
    alloc.recurrent_state_bytes = 256u;

    TriPiKvSlotProfile p_f16  = { .name = "f16",  .codec = TRIPI_KV_CODEC_F16,      .tmax = 128u };
    TriPiKvSlotProfile p_q8   = { .name = "q8",   .codec = TRIPI_KV_CODEC_Q8_0,     .tmax = 256u };
    TriPiKvSlotProfile p_k8v4 = { .name = "k8v4", .codec = TRIPI_KV_CODEC_K8V4_HAD, .tmax = 256u, .swa_window = 64u, .sink_tokens = 4u };
    TriPiKvSlotProfile p_had3 = { .name = "had3", .codec = TRIPI_KV_CODEC_HAD3,     .tmax = 512u };

    size_t b_f16 = 0u, b_q8 = 0u, b_k8v4 = 0u, b_had3 = 0u;
    CHECK(tripi_kv_profile_slot_bytes(&alloc, &p_f16,  &b_f16)  == TRIPI_KV_OK, "sz f16");
    CHECK(tripi_kv_profile_slot_bytes(&alloc, &p_q8,   &b_q8)   == TRIPI_KV_OK, "sz q8");
    CHECK(tripi_kv_profile_slot_bytes(&alloc, &p_k8v4, &b_k8v4) == TRIPI_KV_OK, "sz k8v4");
    CHECK(tripi_kv_profile_slot_bytes(&alloc, &p_had3, &b_had3) == TRIPI_KV_OK, "sz had3");

    /* Exact budget fits f16 + q8 + k8v4, but NOT + had3 */
    size_t budget = b_f16 + b_q8 + b_k8v4 + b_had3 - 64u;
    TriPiKvSlotPoolConfig pcfg = {
        .max_slots        = 4u,
        .budget_bytes     = budget,
        .allocate_backing = true,
    };
    TriPiKvSlotPool *pool = tripi_kv_slot_pool_create(&alloc, &pcfg, NULL, 0u);
    CHECK(pool != NULL, "pool create failed");

    TriPiKvSlotHandle h0, h1, h2, h3;
    CHECK(tripi_kv_slot_pool_alloc(pool, &p_f16,  &h0, NULL, 0u) == TRIPI_KV_OK, "alloc f16");
    CHECK(tripi_kv_slot_pool_alloc(pool, &p_q8,   &h1, NULL, 0u) == TRIPI_KV_OK, "alloc q8");
    CHECK(tripi_kv_slot_pool_alloc(pool, &p_k8v4, &h2, NULL, 0u) == TRIPI_KV_OK, "alloc k8v4");

    /* Write sentinel byte into h0 to prove OOM never corrupts live slots */
    CHECK(tripi_kv_slot_pool_write_byte(pool, h0, 17u, 0xA5u) == TRIPI_KV_OK, "write byte");

    /* Budget OOM must reject cleanly without half-allocating */
    CHECK(tripi_kv_slot_pool_alloc(pool, &p_had3, &h3, NULL, 0u) == TRIPI_KV_ERR_OOM,
          "expected budget OOM on 4th slot");
    TriPiKvSlotPoolStats st;
    tripi_kv_slot_pool_stats(pool, &st);
    CHECK(st.active_slots == 3u && st.reserved_bytes == b_f16 + b_q8 + b_k8v4 &&
          st.oom_rejections == 1u, "OOM must leave active slots and reserved_bytes exact");

    uint8_t rb = 0u;
    CHECK(tripi_kv_slot_pool_read_byte(pool, h0, 17u, &rb) == TRIPI_KV_OK && rb == 0xA5u,
          "live slot corrupted after OOM");

    /* Boundary-position validation on h0 (tmax=128) */
    CHECK(tripi_kv_slot_pool_advance(pool, h0, 128u, true) == TRIPI_KV_OK, "exact tmax advance");
    CHECK(tripi_kv_slot_pool_advance(pool, h0, 1u, false) == TRIPI_KV_ERR_BOUNDS,
          "advance past tmax must fail");
    TriPiKvSlotInfo info;
    CHECK(tripi_kv_slot_pool_inspect(pool, h0, &info) == TRIPI_KV_OK && info.cur_pos == 128u,
          "cur_pos must remain 128 after failed overflow advance");
    CHECK(tripi_kv_slot_pool_rollback(pool, h0, 129u) == TRIPI_KV_ERR_BOUNDS,
          "rollback past cur_pos must fail");
    CHECK(tripi_kv_slot_pool_rollback(pool, h0, 64u) == TRIPI_KV_OK, "valid rollback to 64");
    CHECK(tripi_kv_slot_pool_inspect(pool, h0, &info) == TRIPI_KV_OK &&
          info.cur_pos == 64u && info.committed_pos == 64u, "rollback state mismatch");

    /* SWA eviction floor on h2 (swa_window=64, sink_tokens=4): advance to 100 -> floor=36 */
    CHECK(tripi_kv_slot_pool_advance(pool, h2, 100u, true) == TRIPI_KV_OK, "advance h2 to 100");
    CHECK(tripi_kv_slot_pool_rollback(pool, h2, 20u) == TRIPI_KV_ERR_EVICTED,
          "rollback into evicted SWA range (4 < 20 < 36) must return TRIPI_KV_ERR_EVICTED");
    CHECK(tripi_kv_slot_pool_rollback(pool, h2, 36u) == TRIPI_KV_OK,
          "rollback to exact SWA floor 36 should succeed");
    CHECK(tripi_kv_slot_pool_rollback(pool, h2, 4u) == TRIPI_KV_OK,
          "rollback to pinned sink boundary 4 should succeed");
    CHECK(tripi_kv_slot_pool_reset_slot(pool, h2) == TRIPI_KV_OK, "reset h2");
    CHECK(tripi_kv_slot_pool_inspect(pool, h2, &info) == TRIPI_KV_OK && info.cur_pos == 0u,
          "reset must clear cur_pos");
    /* Verify lazy anonymous mmap backing + MADV_DONTNEED reset zero-fills touched pages cleanly */
    CHECK(tripi_kv_slot_pool_write_byte(pool, h2, 4096u, 0x7Eu) == TRIPI_KV_OK, "write h2 page1");
    CHECK(tripi_kv_slot_pool_read_byte(pool, h2, 4096u, &rb) == TRIPI_KV_OK && rb == 0x7Eu,
          "read h2 page1=0x7E");
    CHECK(tripi_kv_slot_pool_reset_slot(pool, h2) == TRIPI_KV_OK, "reset h2 after touch");
    CHECK(tripi_kv_slot_pool_read_byte(pool, h2, 4096u, &rb) == TRIPI_KV_OK && rb == 0x00u,
          "h2 page1 zeroed after MADV_DONTNEED reset");

    /* Free h1 -> frees bytes -> now h3 (had3) fits cleanly; stale h1 rejected */
    CHECK(tripi_kv_slot_pool_free(pool, h1) == TRIPI_KV_OK, "free h1");
    CHECK(tripi_kv_slot_pool_free(pool, h1) == TRIPI_KV_ERR_STALE, "double free must fail STALE");
    CHECK(tripi_kv_slot_pool_advance(pool, h1, 1u, false) == TRIPI_KV_ERR_STALE,
          "stale handle advance must fail");
    CHECK(tripi_kv_slot_pool_alloc(pool, &p_had3, &h3, NULL, 0u) == TRIPI_KV_OK,
          "alloc had3 after freeing h1 should succeed");
    CHECK(h3.slot_id == h1.slot_id && h3.generation != h1.generation,
          "reused slot must carry a strictly newer generation");
    tripi_kv_slot_pool_destroy(pool);

    /* Injected backing allocator OOM must never half-allocate */
    FailingAllocCtx fctx = { .fail_after = 1, .calls = 0 };
    TriPiKvSlotPoolConfig fpcfg = {
        .max_slots        = 4u,
        .budget_bytes     = 16u * 1024u * 1024u,
        .allocate_backing = true,
        .custom_alloc     = test_failing_alloc,
        .custom_free      = test_failing_free,
        .alloc_user       = &fctx,
    };
    TriPiKvSlotPool *fpool = tripi_kv_slot_pool_create(&alloc, &fpcfg, NULL, 0u);
    CHECK(fpool != NULL, "fpool create failed");
    CHECK(tripi_kv_slot_pool_alloc(fpool, &p_f16, &h0, NULL, 0u) == TRIPI_KV_OK, "1st backing alloc");
    CHECK(tripi_kv_slot_pool_alloc(fpool, &p_q8,  &h1, NULL, 0u) == TRIPI_KV_ERR_OOM,
          "2nd injected backing OOM must fail cleanly");
    tripi_kv_slot_pool_stats(fpool, &st);
    CHECK(st.active_slots == 1u && st.reserved_bytes == b_f16 && st.oom_rejections == 1u,
          "backing OOM must not leak reservation or slot");
    tripi_kv_slot_pool_destroy(fpool);
}

typedef struct {
    TriPiKvSlotPool   *pool;
    TriPiKvSlotProfile prof;
    int                iters;
    int                errors;
} PoolThreadArg;

static void *pool_stress_worker(void *arg) {
    PoolThreadArg *a = (PoolThreadArg *)arg;
    for (int i = 0; i < a->iters; i++) {
        TriPiKvSlotHandle h = {0};
        int rc = tripi_kv_slot_pool_alloc(a->pool, &a->prof, &h, NULL, 0u);
        if (rc == TRIPI_KV_OK) {
            if (tripi_kv_slot_pool_advance(a->pool, h, 16u, true) != TRIPI_KV_OK) a->errors++;
            if (tripi_kv_slot_pool_rollback(a->pool, h, 8u) != TRIPI_KV_OK) a->errors++;
            if (tripi_kv_slot_pool_free(a->pool, h) != TRIPI_KV_OK) a->errors++;
        } else if (rc != TRIPI_KV_ERR_OOM) {
            a->errors++;
        }
    }
    return NULL;
}

static void test_x3_slot_pool_tsan_concurrency(void) {
    TriPiKvAllocConfig alloc = make_dynamic_alloc();
    alloc.n_layers = 2u;
    alloc.n_swa_layers = 0u;
    alloc.kv_heads = 2u;
    alloc.head_dim = 64u;
    alloc.recurrent_state_bytes = 64u;

    TriPiKvSlotPoolConfig pcfg = {
        .max_slots        = 6u,
        .budget_bytes     = 4u * 1024u * 1024u,
        .allocate_backing = true,
    };
    TriPiKvSlotPool *pool = tripi_kv_slot_pool_create(&alloc, &pcfg, NULL, 0u);
    CHECK(pool != NULL, "tsan pool create failed");

    pthread_t th[4];
    PoolThreadArg args[4];
    TriPiKvCodec cs[4] = {
        TRIPI_KV_CODEC_F16, TRIPI_KV_CODEC_Q8_0, TRIPI_KV_CODEC_K8V4_HAD, TRIPI_KV_CODEC_HAD3
    };
    for (int t = 0; t < 4; t++) {
        memset(&args[t], 0, sizeof(args[t]));
        args[t].pool = pool;
        args[t].prof.codec = cs[t];
        args[t].prof.tmax = 128u;
        args[t].iters = 100;
        CHECK(pthread_create(&th[t], NULL, pool_stress_worker, &args[t]) == 0, "pthread_create");
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].errors == 0, "worker %d reported %d errors", t, args[t].errors);
    }

    TriPiKvSlotPoolStats st;
    tripi_kv_slot_pool_stats(pool, &st);
    CHECK(st.active_slots == 0u && st.reserved_bytes == 0u && st.total_allocs == st.total_frees,
          "expected 0 leaked slots/bytes after concurrent stress");
    tripi_kv_slot_pool_destroy(pool);
}

/* ============================================================================
 * X4 Tests: Eligibility Predicates
 * ============================================================================ */

static void test_x4_eligibility_predicates(void) {
    TriPiBatchRejectReason reason = TRIPI_BATCH_ELIGIBLE;
    char err[128] = {0};

    /* Valid B=2,4,8 across all 4 backends */
    int32_t bs[3] = { 2, 4, 8 };
    for (int bi = 0; bi < 3; bi++) {
        TriPiBatchEligibilityQuery q_moe = {
            .backend = TRIPI_BATCH_BACKEND_NVME_MOE,
            .requested_batch = bs[bi], .backend_max_batch = 8, .max_slots = 16,
            .hidden_dim = 2048, .n_layers = 40, .n_experts = 64, .top_k = 4,
        };
        CHECK(tripi_batch_backend_eligible(&q_moe, &reason, err, sizeof(err)) &&
              reason == TRIPI_BATCH_ELIGIBLE, "NVMe-MoE B=%d should be eligible: %s", bs[bi], err);

        TriPiBatchEligibilityQuery q_lr = {
            .backend = TRIPI_BATCH_BACKEND_LOOPRES,
            .requested_batch = bs[bi], .backend_max_batch = 8, .max_slots = 16,
            .hidden_dim = 2048, .n_layers = 32, .num_loops = 2,
        };
        CHECK(tripi_batch_backend_eligible(&q_lr, &reason, err, sizeof(err)),
              "LoopRes B=%d should be eligible", bs[bi]);

        TriPiBatchEligibilityQuery q_fl = {
            .backend = TRIPI_BATCH_BACKEND_FLUNG,
            .requested_batch = bs[bi], .backend_max_batch = 8, .max_slots = 16,
            .hidden_dim = 3584, .n_layers = 34, .block_size = 128, .flow_steps = 64,
        };
        CHECK(tripi_batch_backend_eligible(&q_fl, &reason, err, sizeof(err)),
              "FLUNG B=%d should be eligible", bs[bi]);

        TriPiBatchEligibilityQuery q_mm = {
            .backend = TRIPI_BATCH_BACKEND_MM_PREFILL,
            .requested_batch = bs[bi], .backend_max_batch = 8, .max_slots = 16,
            .proj_dim = 2048, .patch_step = 32,
        };
        CHECK(tripi_batch_backend_eligible(&q_mm, &reason, err, sizeof(err)),
              "MM prefill B=%d should be eligible", bs[bi]);
    }

    /* MKKV and literal-hint MUST reject B > 1 on every backend */
    TriPiBatchEligibilityQuery q_mkkv = {
        .backend = TRIPI_BATCH_BACKEND_NVME_MOE,
        .requested_batch = 2, .backend_max_batch = 8, .max_slots = 8,
        .has_mkkv = true,
        .hidden_dim = 1024, .n_layers = 16, .n_experts = 16, .top_k = 2,
    };
    CHECK(!tripi_batch_backend_eligible(&q_mkkv, &reason, err, sizeof(err)) &&
          reason == TRIPI_BATCH_REJECT_MKKV_ACTIVE, "MKKV must reject B=2");

    TriPiBatchEligibilityQuery q_hint = q_mkkv;
    q_hint.has_mkkv = false;
    q_hint.has_literal_hints = true;
    CHECK(!tripi_batch_backend_eligible(&q_hint, &reason, err, sizeof(err)) &&
          reason == TRIPI_BATCH_REJECT_LITERAL_HINT, "literal hints must reject B=2");

    /* Mixed KV layout, unproven fixed-graph, unproven spec verify, invalid geometries */
    TriPiBatchEligibilityQuery q_mix = q_mkkv;
    q_mix.has_mkkv = false;
    q_mix.has_mixed_kv_layout = true;
    CHECK(!tripi_batch_backend_eligible(&q_mix, &reason, NULL, 0u) &&
          reason == TRIPI_BATCH_REJECT_MIXED_KV_LAYOUT, "mixed KV must reject");

    TriPiBatchEligibilityQuery q_bad_lr = {
        .backend = TRIPI_BATCH_BACKEND_LOOPRES,
        .requested_batch = 2, .backend_max_batch = 4, .max_slots = 8,
        .hidden_dim = 1024, .n_layers = 16, .num_loops = 1,
    };
    CHECK(!tripi_batch_backend_eligible(&q_bad_lr, &reason, NULL, 0u) &&
          reason == TRIPI_BATCH_REJECT_UNSUPPORTED_GEOMETRY, "LoopRes num_loops=1 must reject");

    TriPiBatchEligibilityQuery q_cap = q_mkkv;
    q_cap.has_mkkv = false;
    q_cap.requested_batch = 8;
    q_cap.backend_max_batch = 4;
    CHECK(!tripi_batch_backend_eligible(&q_cap, &reason, NULL, 0u) &&
          reason == TRIPI_BATCH_REJECT_BATCH_SIZE, "B=8 > cap=4 must reject");
}

/* ============================================================================
 * X4 Tests: NVMe-Streamed MoE Coordinator & Routing-History Prefetcher
 * ============================================================================ */

static int det_moe_expert_kernel(
    int32_t layer,
    int32_t expert_id,
    const float *in_act,
    float *out_partial,
    int32_t hidden_dim,
    void *user
) {
    (void)user;
    float scale = 0.03125f * (float)(expert_id + 1) + 0.0078125f * (float)(layer + 1);
    float bias  = 0.125f * (float)((expert_id * 7 + layer * 3) % 11) - 0.5f;
    for (int32_t d = 0; d < hidden_dim; d++) {
        /* Intentionally non-uniform magnitudes so FP32 addition order matters! */
        float v = in_act[d] * scale + bias * (float)((d % 5) - 2);
        out_partial[d] = v * (1.0f + 0.01f * (float)(expert_id & 7));
    }
    return 0;
}

static void test_x4_moe_pin_refcounts_no_early_eviction(void) {
    TriPiMoeBatchConfig cfg = {
        .max_slots = 4, .max_batch = 4, .n_layers = 4,
        .n_experts = 16, .top_k = 2, .hidden_dim = 16,
        .cache_capacity = 3, /* Tight cache to force eviction pressure! */
    };
    TriPiMoeBatchCoord *c = tripi_moe_batch_create(&cfg);
    CHECK(c != NULL, "moe batch create failed");

    int32_t sa = -1, sb = -1, sc = -1;
    CHECK(tripi_moe_batch_alloc_slot(c, 100u, &sa) == TRIPI_BATCH_OK, "alloc sa");
    CHECK(tripi_moe_batch_alloc_slot(c, 101u, &sb) == TRIPI_BATCH_OK, "alloc sb");
    CHECK(tripi_moe_batch_alloc_slot(c, 102u, &sc) == TRIPI_BATCH_OK, "alloc sc");

    /* Verify strict pointer isolation of activation buffers across all slots */
    float *in_a = NULL, *out_a = NULL, *in_b = NULL, *out_b = NULL;
    CHECK(tripi_moe_batch_slot_buffers(c, sa, &in_a, &out_a, NULL) == TRIPI_BATCH_OK, "bufs a");
    CHECK(tripi_moe_batch_slot_buffers(c, sb, &in_b, &out_b, NULL) == TRIPI_BATCH_OK, "bufs b");
    CHECK(in_a != in_b && out_a != out_b && in_a != out_a && in_b != out_b,
          "activation buffers must never alias across slots");

    /* Slot A pins {1, 2}; Slot B pins {2, 3} -> cache full (3/3), expert 2 has pin_count == 2! */
    int32_t ra[2] = { 1, 2 }, rb[2] = { 2, 3 }, rc_ids[2] = { 4, 5 };
    float w[2] = { 0.6f, 0.4f };
    CHECK(tripi_moe_batch_set_route(c, sa, 0, ra, w, 2) == TRIPI_BATCH_OK, "route A");
    CHECK(tripi_moe_batch_set_route(c, sb, 0, rb, w, 2) == TRIPI_BATCH_OK, "route B");
    CHECK(tripi_moe_batch_set_route(c, sc, 0, rc_ids, w, 2) == TRIPI_BATCH_OK, "route C");

    CHECK(tripi_moe_batch_pin_slot(c, sa) == TRIPI_BATCH_OK, "pin A");
    CHECK(tripi_moe_batch_pin_slot(c, sb) == TRIPI_BATCH_OK, "pin B");

    bool res2 = false;
    CHECK(tripi_moe_batch_expert_pin_count(c, 0, 2, &res2) == 2 && res2,
          "shared expert 2 must have pin_count == 2");

    /* Slot C tries to pin {4, 5} while all 3 cache slots are pinned -> MUST fail cleanly! */
    CHECK(tripi_moe_batch_pin_slot(c, sc) == TRIPI_BATCH_ERR_PIN_PRESSURE,
          "must reject under full pin pressure without evicting pinned experts");
    CHECK(tripi_moe_batch_expert_pin_count(c, 0, 1, &res2) == 1 && res2, "expert 1 still pinned");
    CHECK(tripi_moe_batch_expert_pin_count(c, 0, 2, &res2) == 2 && res2, "expert 2 still pinned");

    /* Slot A unpins: expert 1 -> pin_count=0 (evictable), expert 2 -> pin_count=1 (STILL pinned by B!) */
    CHECK(tripi_moe_batch_unpin_slot(c, sa) == TRIPI_BATCH_OK, "unpin A");
    CHECK(tripi_moe_batch_expert_pin_count(c, 0, 1, &res2) == 0 && res2, "expert 1 unpinned");
    CHECK(tripi_moe_batch_expert_pin_count(c, 0, 2, &res2) == 1 && res2, "expert 2 pinned by B");

    /* Now Slot C needs 1 uncached expert {4, 2}: evicts unpinned expert 1, NEVER evicts pinned expert 2 or 3! */
    int32_t rc2[2] = { 4, 2 };
    CHECK(tripi_moe_batch_set_route(c, sc, 0, rc2, w, 2) == TRIPI_BATCH_OK, "route C2");
    CHECK(tripi_moe_batch_pin_slot(c, sc) == TRIPI_BATCH_OK, "pin C2 should evict only expert 1");

    bool res1 = false, res3 = false, res4 = false;
    tripi_moe_batch_expert_pin_count(c, 0, 1, &res1);
    int pc2 = tripi_moe_batch_expert_pin_count(c, 0, 2, &res2);
    int pc3 = tripi_moe_batch_expert_pin_count(c, 0, 3, &res3);
    int pc4 = tripi_moe_batch_expert_pin_count(c, 0, 4, &res4);
    CHECK(!res1 && res2 && pc2 == 2 && res3 && pc3 == 1 && res4 && pc4 == 1,
          "slot A unpin must never allow eviction of expert 2/3 still pinned by slot B");

    tripi_moe_batch_unpin_slot(c, sb);
    tripi_moe_batch_unpin_slot(c, sc);
    TriPiMoeBatchStats st;
    tripi_moe_batch_stats(c, &st);
    CHECK(st.pinned_entries == 0 && st.evictions >= 1u && st.evictions_blocked_by_pin >= 1u,
          "unexpected stats: pinned=%d evict=%llu blocked=%llu",
          st.pinned_entries, (unsigned long long)st.evictions,
          (unsigned long long)st.evictions_blocked_by_pin);
    tripi_moe_batch_destroy(c);
}

static void test_x4_moe_dedup_and_b1_reduction_parity(void) {
    /* Test B = 2, 4, 8 with overlapping experts AND reversed completion orders vs B=1 reference! */
    const int32_t H = 32;
    const int32_t K = 4;
    int32_t test_bs[3] = { 2, 4, 8 };

    for (int bi = 0; bi < 3; bi++) {
        int32_t B = test_bs[bi];
        TriPiMoeBatchConfig cfg_b = {
            .max_slots = 16, .max_batch = B, .n_layers = 4,
            .n_experts = 32, .top_k = K, .hidden_dim = H, .cache_capacity = 64,
        };
        TriPiMoeBatchConfig cfg_ref = cfg_b;
        cfg_ref.max_batch = 1;

        TriPiMoeBatchCoord *cb   = tripi_moe_batch_create(&cfg_b);
        TriPiMoeBatchCoord *cref = tripi_moe_batch_create(&cfg_ref);
        CHECK(cb != NULL && cref != NULL, "create moe coords for B=%d", B);

        int32_t slots[8];
        int32_t routes[8][4];
        float   wts[8][4];
        float   inputs[8][32];
        float   ref_out[8][32];

        for (int32_t s = 0; s < B; s++) {
            CHECK(tripi_moe_batch_alloc_slot(cb, (uint32_t)(s + 1), &slots[s]) == TRIPI_BATCH_OK,
                  "alloc batch slot");
            /* Heavy overlap across slots: experts drawn from {2, 5, 7, 11, 13, 17} */
            int32_t pool_e[6] = { 17, 2, 11, 5, 13, 7 };
            for (int32_t k = 0; k < K; k++) {
                routes[s][k] = pool_e[(s + k) % 6];
                wts[s][k]    = 0.1f * (float)(k + 1) + 0.03f * (float)s;
            }
            float *in_b = NULL;
            tripi_moe_batch_slot_buffers(cb, slots[s], &in_b, NULL, NULL);
            for (int32_t d = 0; d < H; d++) {
                inputs[s][d] = ((float)((s * 13 + d * 5) % 19) - 9.0f) * 0.37f;
                in_b[d] = inputs[s][d];
            }
            CHECK(tripi_moe_batch_set_route(cb, slots[s], 1, routes[s], wts[s], K) == TRIPI_BATCH_OK,
                  "set batch route");

            /* Run isolated B=1 reference for slot s */
            int32_t rs = -1;
            CHECK(tripi_moe_batch_alloc_slot(cref, (uint32_t)(s + 1), &rs) == TRIPI_BATCH_OK,
                  "alloc ref slot");
            float *in_r = NULL, *out_r = NULL;
            tripi_moe_batch_slot_buffers(cref, rs, &in_r, &out_r, NULL);
            memcpy(in_r, inputs[s], (size_t)H * sizeof(float));
            CHECK(tripi_moe_batch_set_route(cref, rs, 1, routes[s], wts[s], K) == TRIPI_BATCH_OK,
                  "set ref route");
            CHECK(tripi_moe_batch_execute_layer(cref, 1, &rs, 1, NULL, 0,
                                                det_moe_expert_kernel, NULL, NULL) == TRIPI_BATCH_OK,
                  "exec ref B=1");
            memcpy(ref_out[s], out_r, (size_t)H * sizeof(float));
            tripi_moe_batch_free_slot(cref, rs);
        }

        /* Execute batched layer with intentionally scrambled/reversed completion order */
        int32_t scrambled[6] = { 17, 13, 11, 7, 5, 2 };
        TriPiMoeReadPlan plan;
        CHECK(tripi_moe_batch_execute_layer(cb, 1, slots, B, scrambled, 6,
                                            det_moe_expert_kernel, NULL, &plan) == TRIPI_BATCH_OK,
              "exec batch B=%d", B);

        /* Verify deduplicated reads: at most 6 unique experts instead of B*4 reads! */
        CHECK(plan.total_slot_refs == B * K, "total_slot_refs=%d", plan.total_slot_refs);
        CHECK(plan.n_unique_experts <= 6 && plan.n_reads_to_issue == plan.n_unique_experts,
              "expected dedup reads <= 6, got unique=%d reads=%d",
              plan.n_unique_experts, plan.n_reads_to_issue);
        CHECK(plan.dedup_reads_saved == plan.total_slot_refs - plan.n_unique_experts &&
              plan.dedup_reads_saved > 0, "expected dedup savings > 0 for B=%d", B);

        /* Verify read_experts are sorted ascending */
        for (int32_t i = 1; i < plan.n_reads_to_issue; i++) {
            CHECK(plan.read_experts[i - 1] < plan.read_experts[i], "reads not sorted ascending");
        }

        /* Verify BIT-EXACT IEEE-754 parity with isolated B=1 execution! */
        for (int32_t s = 0; s < B; s++) {
            float *out_b = NULL;
            tripi_moe_batch_slot_buffers(cb, slots[s], NULL, &out_b, NULL);
            CHECK(memcmp(out_b, ref_out[s], (size_t)H * sizeof(float)) == 0,
                  "B=%d slot %d failed bit-exact B=1 parity!", B, s);
        }

        tripi_moe_batch_destroy(cb);
        tripi_moe_batch_destroy(cref);
    }
}

static void test_x4_routing_history_prefetcher(void) {
    /* 1. Default OFF must propose 0 candidates and do zero work */
    TriPiRoutingPrefetchConfig cfg_off;
    tripi_stream_routing_prefetch_config_default(&cfg_off, 6, 32, 8);
    CHECK(cfg_off.enabled == 0, "routing prefetcher MUST default OFF");

    TriPiRoutingPrefetcher *pf_off = tripi_stream_routing_prefetch_create(&cfg_off);
    CHECK(pf_off != NULL, "create off prefetcher");
    int32_t r0[2] = { 3, 7 };
    int32_t slots2[2] = { 0, 1 };
    TriPiRoutingPrefetchCandidate cands[8];
    tripi_stream_routing_prefetch_observe(pf_off, 0, 0, r0, 2);
    CHECK(tripi_stream_routing_prefetch_propose(pf_off, 1, slots2, 2, 0, 0, 0,
                                                NULL, NULL, cands, 8) == 0,
          "default OFF prefetcher must propose 0 candidates");
    TriPiRoutingPrefetchStats st_off;
    tripi_stream_routing_prefetch_get_stats(pf_off, &st_off);
    CHECK(st_off.enabled == 0 && st_off.routes_observed == 0u && st_off.prefetches_proposed == 0u,
          "default OFF prefetcher must record zero work");
    tripi_stream_routing_prefetch_destroy(pf_off);

    /* 2. Opt-in enabled: learns co-occurrence, tracks useful/wasted/pollution, protects demand */
    TriPiRoutingPrefetchConfig cfg_on;
    tripi_stream_routing_prefetch_config_default(&cfg_on, 6, 32, 8);
    cfg_on.enabled                 = 1;
    cfg_on.max_candidates_per_call = 4;
    cfg_on.max_inflight_prefetch   = 4;
    cfg_on.total_qd                = 12;
    cfg_on.demand_headroom_qd      = 4; /* Prefetch allowed only while demand+pf < 8 */
    cfg_on.min_confidence          = 0.30;
    cfg_on.max_waste_ratio         = 0.60;

    TriPiRoutingPrefetcher *pf = tripi_stream_routing_prefetch_create(&cfg_on);
    CHECK(pf != NULL, "create enabled prefetcher");

    /* Train strong cross-layer pattern across 2 slots: layer 0 {2, 5} -> layer 1 {9, 12} */
    int32_t l0_ids[2] = { 2, 5 };
    int32_t l1_ids[2] = { 9, 12 };
    for (int step = 0; step < 6; step++) {
        for (int s = 0; s < 2; s++) {
            tripi_stream_routing_prefetch_observe(pf, s, 0, l0_ids, 2);
            tripi_stream_routing_prefetch_observe(pf, s, 1, l1_ids, 2);
        }
    }

    /* Demand-starvation guard: demand_pending > 0 -> MUST defer (0 candidates)! */
    int n_def = tripi_stream_routing_prefetch_propose(pf, 1, slots2, 2,
                                                      /*demand_pending=*/2, 0, 0,
                                                      NULL, NULL, cands, 8);
    CHECK(n_def == 0, "must defer prefetch while demand reads are pending");

    /* Demand-starvation guard: demand_inflight + prefetch_inflight >= total_qd - headroom (8) */
    n_def = tripi_stream_routing_prefetch_propose(pf, 1, slots2, 2,
                                                  0, /*demand_inflight=*/6, /*pf_inflight=*/2,
                                                  NULL, NULL, cands, 8);
    CHECK(n_def == 0, "must defer prefetch when QD headroom would be violated");

    /* Clear queue -> proposes {9, 12} with support_slots == 2 */
    int n_prop = tripi_stream_routing_prefetch_propose(pf, 1, slots2, 2,
                                                       0, 0, 0, NULL, NULL, cands, 8);
    CHECK(n_prop >= 2, "expected >= 2 proposed candidates, got %d", n_prop);
    bool saw9 = false, saw12 = false;
    for (int i = 0; i < n_prop; i++) {
        if (cands[i].expert_id == 9)  { saw9  = true; CHECK(cands[i].support_slots == 2, "sup9"); }
        if (cands[i].expert_id == 12) { saw12 = true; CHECK(cands[i].support_slots == 2, "sup12"); }
    }
    CHECK(saw9 && saw12, "expected experts 9 and 12 to be proposed");

    /* Expert 9 is actually demanded (useful!); expert 12 is evicted unused & displaces hot entry (wasted + pollution!) */
    tripi_stream_routing_prefetch_record_demand(pf, 1, 9, /*was_stall=*/1, /*stall_ns=*/450000u);
    tripi_stream_routing_prefetch_record_eviction(pf, 1, 12, /*displaced_hot=*/1);

    TriPiRoutingPrefetchStats st;
    tripi_stream_routing_prefetch_get_stats(pf, &st);
    CHECK(st.enabled == 1, "enabled flag");
    CHECK(st.demand_guard_deferrals == 2u, "expected 2 demand deferrals, got %llu",
          (unsigned long long)st.demand_guard_deferrals);
    CHECK(st.prefetches_useful == 1u && st.prefetches_wasted == 1u,
          "expected 1 useful & 1 wasted, got %llu / %llu",
          (unsigned long long)st.prefetches_useful, (unsigned long long)st.prefetches_wasted);
    CHECK(st.cache_pollution_events == 1u, "expected 1 pollution event");
    CHECK(st.demand_stalls == 1u && st.demand_stall_ns == 450000u, "demand stall telemetry mismatch");
    CHECK(fabs(st.useful_ratio - 0.5) < 1e-6 && fabs(st.waste_ratio - 0.5) < 1e-6,
          "ratio telemetry mismatch");

    /* Verify waste-ratio circuit breaker suppresses runaway wasted prefetching */
    for (int i = 0; i < 16; i++) {
        int np = tripi_stream_routing_prefetch_propose(pf, 1, slots2, 2, 0, 0, 0,
                                                       NULL, NULL, cands, 8);
        if (np > 0) {
            tripi_stream_routing_prefetch_flush_unused(pf, 1, 1);
        }
    }
    tripi_stream_routing_prefetch_get_stats(pf, &st);
    CHECK(st.waste_gate_suppressions > 0u, "waste circuit breaker should suppress noisy prefetches");
    CHECK(st.cache_pollution_events > 1u, "pollution events should accumulate on flushed unused");

    tripi_stream_routing_prefetch_destroy(pf);
}

/* ============================================================================
 * X4 Tests: LoopRes Ragged Two-Pass Batching, Rollback & Mid-Pass Cancel
 * ============================================================================ */

typedef struct {
    int32_t cancel_seq_id;
    int32_t cancel_tok;
    int32_t cancel_pass;
} LoopResTestCtx;

static int det_loopres_pass_fn(
    uint32_t seq_id,
    int32_t slot_id,
    int32_t token_idx,
    int32_t pass_idx,
    int32_t sb_idx,
    float *hidden,
    const float *residual_bank,
    int32_t bank_slots_valid,
    float *kv_row_cur,
    float *recurrent_state,
    int32_t hidden_dim,
    int32_t kv_state_floats,
    int32_t recurrent_state_floats,
    void *user
) {
    (void)slot_id;
    const LoopResTestCtx *ctx = (const LoopResTestCtx *)user;
    if (ctx && (int32_t)seq_id == ctx->cancel_seq_id &&
        token_idx == ctx->cancel_tok && pass_idx == ctx->cancel_pass) {
        /* Intentionally mutate before returning cancel to verify rollback cleans up! */
        hidden[0] = -99999.0f;
        kv_row_cur[0] = -88888.0f;
        if (recurrent_state_floats > 0) recurrent_state[0] = -77777.0f;
        return TRIPI_BATCH_ERR_CANCELLED;
    }

    /* Depth-routed residual update referencing prelude (bank[0]) & prior pass bank slots */
    const float *anchor = residual_bank;
    const float *prev   = residual_bank + (size_t)(bank_slots_valid - 1) * (size_t)hidden_dim;
    float alpha = 0.25f / (float)(pass_idx + 1);
    float beta  = 0.125f * (float)(sb_idx + 1);
    for (int32_t d = 0; d < hidden_dim; d++) {
        hidden[d] = 0.75f * hidden[d] + alpha * anchor[d] + beta * prev[d] +
                    0.01f * (float)((seq_id + (uint32_t)d) % 7u);
    }
    for (int32_t k = 0; k < kv_state_floats; k++) {
        kv_row_cur[k] += hidden[k % hidden_dim] * (float)(pass_idx + 1) * 0.5f;
    }
    for (int32_t r = 0; r < recurrent_state_floats; r++) {
        recurrent_state[r] = 0.9f * recurrent_state[r] + 0.1f * hidden[r % hidden_dim];
    }
    return TRIPI_BATCH_OK;
}

static void test_x4_loopres_ragged_rollback_cancel_parity(void) {
    TriPiLoopResBatchConfig cfg = {
        .max_slots = 8, .max_batch = 4, .num_loops = 2, .num_superblocks = 2,
        .hidden_dim = 16, .max_kv_tokens = 32, .kv_state_floats = 8, .recurrent_state_floats = 8,
    };
    TriPiLoopResBatchCoord *cb   = tripi_loopres_batch_create(&cfg);
    TriPiLoopResBatchCoord *cref = tripi_loopres_batch_create(&cfg);
    CHECK(cb != NULL && cref != NULL, "loopres create");

    /* 4 sequences with ragged lengths {5, 2, 4, 3}; sequence 2 cancels mid-pass at tok=2, pass=1! */
    int32_t tok_counts[4] = { 5, 2, 4, 3 };
    int32_t b_slots[4], r_slots[4];
    float init_h[4][16], init_rec[4][8];

    for (int i = 0; i < 4; i++) {
        for (int d = 0; d < 16; d++) init_h[i][d] = 0.2f * (float)(i + 1) + 0.05f * (float)d;
        for (int r = 0; r < 8; r++)  init_rec[i][r] = 0.1f * (float)(i * 3 + r);
        CHECK(tripi_loopres_batch_alloc_slot(cb, (uint32_t)(i + 1), init_h[i], init_rec[i],
                                             &b_slots[i]) == TRIPI_BATCH_OK, "alloc batch lr");
        CHECK(tripi_loopres_batch_alloc_slot(cref, (uint32_t)(i + 1), init_h[i], init_rec[i],
                                             &r_slots[i]) == TRIPI_BATCH_OK, "alloc ref lr");
    }

    /* Take explicit snapshot on slot 0 before step, verify rollback later */
    CHECK(tripi_loopres_batch_snapshot(cb, b_slots[0]) == TRIPI_BATCH_OK, "snapshot slot 0");

    LoopResTestCtx lctx = { .cancel_seq_id = 3, .cancel_tok = 2, .cancel_pass = 1 };
    CHECK(tripi_loopres_batch_step_ragged(cb, b_slots, tok_counts, 4,
                                          det_loopres_pass_fn, &lctx) == TRIPI_BATCH_OK,
          "ragged step failed");

    /* Run each sequence serially (B=1) in cref with identical cancel policy */
    for (int i = 0; i < 4; i++) {
        CHECK(tripi_loopres_batch_step_ragged(cref, &r_slots[i], &tok_counts[i], 1,
                                              det_loopres_pass_fn, &lctx) == TRIPI_BATCH_OK,
              "serial step %d failed", i);
    }

    /* Verify bit-exact parity for ALL 4 sequences (including cancelled seq 3 rolled back to tok 2!) */
    for (int i = 0; i < 4; i++) {
        TriPiLoopResSlotInfo bi, ri;
        float bh[16], rh[16], bbank[5 * 16], rbank[5 * 16];
        float bkv[32 * 8] = {0}, rkv[32 * 8] = {0}, brec[8], rrec[8];
        CHECK(tripi_loopres_batch_get_state(cb, b_slots[i], &bi, bh, bbank, bkv, brec) ==
              TRIPI_BATCH_OK, "get batch state %d", i);
        CHECK(tripi_loopres_batch_get_state(cref, r_slots[i], &ri, rh, rbank, rkv, rrec) ==
              TRIPI_BATCH_OK, "get ref state %d", i);

        CHECK(bi.cancelled == ri.cancelled && bi.kv_pos == ri.kv_pos &&
              bi.tokens_committed == ri.tokens_committed,
              "slot %d metadata mismatch: cancel=%d/%d kv=%u/%u",
              i, bi.cancelled, ri.cancelled, bi.kv_pos, ri.kv_pos);
        if (i == 2) {
            /* Seq 3 cancelled at tok=2 pass=1 -> MUST have rolled back cleanly to kv_pos == 2! */
            CHECK(bi.cancelled && bi.kv_pos == 2u && bh[0] > -1000.0f && brec[0] > -1000.0f,
                  "mid-pass cancel must restore pre-token committed state without -99999 poison");
        } else {
            CHECK(!bi.cancelled && bi.kv_pos == (uint32_t)tok_counts[i], "surviving slot kv_pos");
        }
        CHECK(memcmp(bh, rh, sizeof(bh)) == 0, "slot %d hidden parity mismatch", i);
        CHECK(memcmp(bbank, rbank, sizeof(bbank)) == 0, "slot %d residual bank parity mismatch", i);
        CHECK(memcmp(bkv, rkv, (size_t)bi.kv_pos * 8u * sizeof(float)) == 0,
              "slot %d KV parity mismatch", i);
        CHECK(memcmp(brec, rrec, sizeof(brec)) == 0, "slot %d recurrent state parity mismatch", i);
    }

    /* Verify explicit snapshot rollback on slot 0 restores initial state cleanly */
    CHECK(tripi_loopres_batch_rollback(cb, b_slots[0]) == TRIPI_BATCH_OK, "rollback slot 0");
    TriPiLoopResSlotInfo info0;
    float h0[16], rec0[8];
    CHECK(tripi_loopres_batch_get_state(cb, b_slots[0], &info0, h0, NULL, NULL, rec0) ==
          TRIPI_BATCH_OK, "inspect rolled-back slot 0");
    CHECK(info0.kv_pos == 0u && info0.tokens_committed == 0u &&
          memcmp(h0, init_h[0], sizeof(h0)) == 0 &&
          memcmp(rec0, init_rec[0], sizeof(rec0)) == 0,
          "explicit rollback did not restore exact snapshot");

    tripi_loopres_batch_destroy(cb);
    tripi_loopres_batch_destroy(cref);
}

/* ============================================================================
 * X4 Tests: FLUNG Per-Seed Isolation & Compatible-Step Grouping
 * ============================================================================ */

static int det_flung_step_fn(
    uint32_t seq_id,
    int32_t slot_id,
    int32_t flow_step,
    int32_t total_steps,
    int32_t block_size,
    int32_t hidden_dim,
    float *x_t,
    float *hint,
    uint64_t *rng_state,
    int32_t *out_tokens,
    void *user
) {
    (void)slot_id;
    (void)user;
    float t_frac = (float)(flow_step + 1) / (float)total_steps;
    for (int32_t b = 0; b < block_size; b++) {
        float acc = 0.0f;
        for (int32_t d = 0; d < hidden_dim; d++) {
            float noise = (tripi_flung_batch_uniform_f32(rng_state) - 0.5f) * (1.0f - t_frac);
            size_t idx = (size_t)b * (size_t)hidden_dim + (size_t)d;
            x_t[idx]  = 0.8f * x_t[idx] + 0.2f * hint[idx] + noise;
            hint[idx] = 0.5f * hint[idx] + 0.5f * x_t[idx];
            acc += x_t[idx];
        }
        /* Sequence 2 stabilizes at step >= 2 to exercise per-sequence stable_stop;
         * Sequence 4 emits EOT=999 at step == 3 to exercise per-sequence EOT stop! */
        if (seq_id == 2u && flow_step >= 1) {
            out_tokens[b] = 42 + b;
        } else if (seq_id == 4u && flow_step == 3 && b == 0) {
            out_tokens[b] = 999;
        } else {
            out_tokens[b] = (int32_t)(fabsf(acc) * 100.0f) + flow_step;
        }
    }
    return TRIPI_BATCH_OK;
}

static void test_x4_flung_per_seed_parity_and_step_grouping(void) {
    TriPiFlungBatchConfig cfg = { .max_slots = 8, .max_batch = 4, .hidden_dim = 8 };
    TriPiFlungBatchCoord *cb   = tripi_flung_batch_create(&cfg);
    TriPiFlungBatchCoord *cref = tripi_flung_batch_create(&cfg);
    CHECK(cb != NULL && cref != NULL, "flung create");

    /* 5 slots:
     *   0..3 have identical (block_size=4, total_steps=6, kv_type=0) with distinct seeds
     *   4    has block_size=8 -> MUST NOT group with 0..3! */
    TriPiFlungSlotSpec specs[5] = {
        { .seq_id = 1u, .block_size = 4, .total_steps = 6, .stable_stop = 0, .stop_id = 999, .kv_type = 0, .seed = 1001u },
        { .seq_id = 2u, .block_size = 4, .total_steps = 6, .stable_stop = 2, .stop_id = 999, .kv_type = 0, .seed = 2002u },
        { .seq_id = 3u, .block_size = 4, .total_steps = 6, .stable_stop = 0, .stop_id = 999, .kv_type = 0, .seed = 3003u },
        { .seq_id = 4u, .block_size = 4, .total_steps = 6, .stable_stop = 0, .stop_id = 999, .kv_type = 0, .seed = 4004u },
        { .seq_id = 5u, .block_size = 8, .total_steps = 6, .stable_stop = 0, .stop_id = 999, .kv_type = 0, .seed = 5005u },
    };

    int32_t b_slots[5], r_slots[5];
    for (int i = 0; i < 5; i++) {
        float init_x[64] = {0};
        for (int j = 0; j < specs[i].block_size * 8; j++) {
            init_x[j] = 0.1f * (float)(i + 1) + 0.01f * (float)j;
        }
        CHECK(tripi_flung_batch_alloc_slot(cb, &specs[i], init_x, init_x, &b_slots[i]) ==
              TRIPI_BATCH_OK, "alloc batch flung %d", i);
        CHECK(tripi_flung_batch_alloc_slot(cref, &specs[i], init_x, init_x, &r_slots[i]) ==
              TRIPI_BATCH_OK, "alloc ref flung %d", i);
    }

    /* Compatibility check: 0 & 1 compatible, 0 & 4 incompatible (block_size differs) */
    CHECK(tripi_flung_batch_slots_compatible(cb, b_slots[0], b_slots[1]), "0 & 1 compatible");
    CHECK(!tripi_flung_batch_slots_compatible(cb, b_slots[0], b_slots[4]),
          "mismatched block_size must not be compatible");

    /* Attempt to force incompatible group must fail closed */
    TriPiFlungStepGroup bad_g = {
        .flow_step = 0, .total_steps = 6, .block_size = 4, .kv_type = 0,
        .n_slots = 2, .slot_ids = { b_slots[0], b_slots[4] },
    };
    CHECK(tripi_flung_batch_step_group(cb, &bad_g, det_flung_step_fn, NULL) ==
          TRIPI_BATCH_ERR_INCOMPATIBLE, "forced incompatible FLUNG group must reject");

    /* Drive batched groups to completion */
    int rounds = 0;
    while (rounds++ < 32) {
        TriPiFlungStepGroup groups[8];
        int ng = tripi_flung_batch_group_compatible(cb, groups, 8);
        if (ng == 0) break;
        for (int gi = 0; gi < ng; gi++) {
            CHECK(tripi_flung_batch_step_group(cb, &groups[gi], det_flung_step_fn, NULL) ==
                  TRIPI_BATCH_OK, "batch step group failed");
        }
    }

    /* Drive isolated per-seed B=1 runs in cref */
    for (int i = 0; i < 5; i++) {
        for (int s = 0; s < 16; s++) {
            TriPiFlungSlotInfo info;
            tripi_flung_batch_get_state(cref, r_slots[i], &info, NULL, NULL);
            if (info.stopped) break;
            TriPiFlungStepGroup single = {
                .flow_step = info.flow_step, .total_steps = info.total_steps,
                .block_size = info.block_size, .kv_type = info.kv_type,
                .n_slots = 1, .slot_ids = { r_slots[i] },
            };
            CHECK(tripi_flung_batch_step_group(cref, &single, det_flung_step_fn, NULL) ==
                  TRIPI_BATCH_OK, "isolated flung step");
        }
    }

    /* Verify bit-exact parity of latents, tokens, RNG state, and per-sequence stop reasons! */
    for (int i = 0; i < 5; i++) {
        TriPiFlungSlotInfo bi, ri;
        float bx[64] = {0}, rx[64] = {0};
        int32_t bt[8] = {0}, rt[8] = {0};
        CHECK(tripi_flung_batch_get_state(cb, b_slots[i], &bi, bx, bt) == TRIPI_BATCH_OK, "get b");
        CHECK(tripi_flung_batch_get_state(cref, r_slots[i], &ri, rx, rt) == TRIPI_BATCH_OK, "get r");
        CHECK(bi.stopped && ri.stopped && bi.stop_reason == ri.stop_reason &&
              bi.flow_step == ri.flow_step && bi.rng_state == ri.rng_state,
              "slot %d stop/rng mismatch: reason=%d/%d step=%d/%d",
              i, bi.stop_reason, ri.stop_reason, bi.flow_step, ri.flow_step);
        CHECK(memcmp(bx, rx, (size_t)specs[i].block_size * 8u * sizeof(float)) == 0,
              "slot %d latent parity mismatch", i);
        CHECK(memcmp(bt, rt, (size_t)specs[i].block_size * sizeof(int32_t)) == 0,
              "slot %d token parity mismatch", i);
    }

    /* Check specific expected stop reasons */
    TriPiFlungSlotInfo info1, info3;
    tripi_flung_batch_get_state(cb, b_slots[1], &info1, NULL, NULL);
    tripi_flung_batch_get_state(cb, b_slots[3], &info3, NULL, NULL);
    CHECK(info1.stop_reason == TRIPI_FLUNG_STOP_STABLE, "seq 2 must stop via stable_stop");
    CHECK(info3.stop_reason == TRIPI_FLUNG_STOP_EOT, "seq 4 must stop via EOT stop_id");

    tripi_flung_batch_destroy(cb);
    tripi_flung_batch_destroy(cref);
}

/* ============================================================================
 * X4 Tests: Multimodal Prefill Grouping, Cache Isolation & Vision Quarantine
 * ============================================================================ */

typedef struct {
    int  gpu_calls;
    int  cpu_calls;
    int  fail_gpu_on_call; /* 0 = never fail, >0 = fail on Nth GPU span call */
} MmTestProjCtx;

static int det_mm_cpu_proj(
    uint32_t input_id,
    int32_t slot_id,
    int32_t span_idx,
    const TriPiMmSpan *span,
    int32_t proj_dim,
    float *out_span_embeds,
    void *user
) {
    (void)input_id;
    (void)slot_id;
    (void)span_idx;
    MmTestProjCtx *ctx = (MmTestProjCtx *)user;
    if (ctx) ctx->cpu_calls++;
    /* Deterministic function ONLY of media content digest & geometry (never slot_id!) */
    uint32_t seed = 0u;
    for (int i = 0; span->media_digest[i] != '\0'; i++) {
        seed = seed * 33u + (uint8_t)span->media_digest[i];
    }
    for (uint32_t t = 0u; t < span->n_tokens; t++) {
        for (int32_t d = 0; d < proj_dim; d++) {
            out_span_embeds[(size_t)t * (size_t)proj_dim + (size_t)d] =
                (float)((seed + t * 17u + (uint32_t)d) % 97u) * 0.125f + 1.0f;
        }
    }
    return 0;
}

static int det_mm_gpu_proj(
    uint32_t input_id,
    int32_t slot_id,
    int32_t span_idx,
    const TriPiMmSpan *span,
    int32_t proj_dim,
    float *out_span_embeds,
    void *user
) {
    MmTestProjCtx *ctx = (MmTestProjCtx *)user;
    ctx->gpu_calls++;
    if (ctx->fail_gpu_on_call > 0 && ctx->gpu_calls == ctx->fail_gpu_on_call) {
        /* Poison half the buffer before returning timeout error to prove quarantine wipes it! */
        out_span_embeds[0] = -77777.0f;
        return -5; /* EIO / GPU fence timeout */
    }
    /* Compute exact same values as CPU when healthy */
    int saved_cpu = ctx->cpu_calls;
    int rc = det_mm_cpu_proj(input_id, slot_id, span_idx, span, proj_dim, out_span_embeds, user);
    ctx->cpu_calls = saved_cpu;
    return rc;
}

static void make_digest_hex(const char *tag, char out[TRIPI_SHA256_HEX]) {
    tripi_sha256_bytes_hex(tag, strlen(tag), out);
}

static void test_x4_mm_prefill_mixed_grouping_cache_and_quarantine(void) {
    TriPiMmPrefillConfig cfg = {
        .max_slots = 8, .max_batch = 4, .arch = 2,
        .proj_dim = 8, .patch_step = 32, .cache_capacity = 32,
    };
    TriPiMmPrefillBatchCoord *mm = tripi_mm_prefill_create(&cfg);
    CHECK(mm != NULL, "mm prefill create");

    /* Invalid overlapping spans must fail validation */
    TriPiMmPrefillInputSpec bad_spec = {0};
    bad_spec.input_id = 99u;
    bad_spec.n_text_tokens = 32u;
    bad_spec.total_vis_tokens = 8u;
    bad_spec.has_media = true;
    bad_spec.n_spans = 2;
    bad_spec.spans[0] = (TriPiMmSpan){ .token_offset = 4u, .n_tokens = 4u, .embed_offset = 0u,
                                       .img_w = 64, .img_h = 64, .n_frames = 1 };
    bad_spec.spans[1] = (TriPiMmSpan){ .token_offset = 6u, .n_tokens = 4u, .embed_offset = 4u,
                                       .img_w = 64, .img_h = 64, .n_frames = 1 };
    make_digest_hex("bad-img-0", bad_spec.spans[0].media_digest);
    make_digest_hex("bad-img-1", bad_spec.spans[1].media_digest);
    CHECK(tripi_mm_prefill_validate_input(&cfg, &bad_spec, NULL, 0u) == TRIPI_BATCH_ERR_INVALID,
          "overlapping placeholder spans must fail validation");

    /* Mixed batch:
     *   s_txt:  pure text
     *   s_m0:   tenant A, 2 spans (64x64 + 64x64), imgA1 + imgA2
     *   s_m1:   tenant A, 2 spans (64x64 + 64x64), imgB1 + imgB2 (SAME shape, DIFFERENT images!)
     *   s_m2:   tenant B, 2 spans (64x64 + 64x64), imgA1 + imgA2 (SAME image as s_m0, DIFFERENT tenant -> NO cache collision!)
     *   s_diff: tenant A, 1 span (128x64) -> INCOMPATIBLE shape -> separate group! */
    TriPiMmPrefillInputSpec sp_txt = {
        .input_id = 1u, .tenant_id = "tenantA", .n_text_tokens = 20u,
        .total_vis_tokens = 0u, .has_media = false, .n_spans = 0,
    };

    TriPiMmPrefillInputSpec sp_m0 = {
        .input_id = 2u, .tenant_id = "tenantA", .n_text_tokens = 40u,
        .total_vis_tokens = 8u, .has_media = true, .n_spans = 2,
    };
    sp_m0.spans[0] = (TriPiMmSpan){ .token_offset = 2u,  .n_tokens = 4u, .embed_offset = 0u, .img_w = 64, .img_h = 64, .n_frames = 1 };
    sp_m0.spans[1] = (TriPiMmSpan){ .token_offset = 15u, .n_tokens = 4u, .embed_offset = 4u, .img_w = 64, .img_h = 64, .n_frames = 1 };
    make_digest_hex("image-A1", sp_m0.spans[0].media_digest);
    make_digest_hex("image-A2", sp_m0.spans[1].media_digest);

    TriPiMmPrefillInputSpec sp_m1 = sp_m0;
    sp_m1.input_id = 3u;
    sp_m1.spans[0].token_offset = 5u;
    sp_m1.spans[1].token_offset = 22u;
    make_digest_hex("image-B1", sp_m1.spans[0].media_digest);
    make_digest_hex("image-B2", sp_m1.spans[1].media_digest);

    TriPiMmPrefillInputSpec sp_m2 = sp_m0;
    sp_m2.input_id = 4u;
    snprintf(sp_m2.tenant_id, sizeof(sp_m2.tenant_id), "tenantB");

    TriPiMmPrefillInputSpec sp_diff = {
        .input_id = 5u, .tenant_id = "tenantA", .n_text_tokens = 32u,
        .total_vis_tokens = 8u, .has_media = true, .n_spans = 1,
    };
    sp_diff.spans[0] = (TriPiMmSpan){ .token_offset = 3u, .n_tokens = 8u, .embed_offset = 0u, .img_w = 128, .img_h = 64, .n_frames = 1 };
    make_digest_hex("image-wide", sp_diff.spans[0].media_digest);

    int32_t s_txt = -1, s_m0 = -1, s_m1 = -1, s_m2 = -1, s_diff = -1;
    CHECK(tripi_mm_prefill_add_input(mm, &sp_txt,  &s_txt,  NULL, 0u) == TRIPI_BATCH_OK, "add txt");
    CHECK(tripi_mm_prefill_add_input(mm, &sp_m0,   &s_m0,   NULL, 0u) == TRIPI_BATCH_OK, "add m0");
    CHECK(tripi_mm_prefill_add_input(mm, &sp_m1,   &s_m1,   NULL, 0u) == TRIPI_BATCH_OK, "add m1");
    CHECK(tripi_mm_prefill_add_input(mm, &sp_m2,   &s_m2,   NULL, 0u) == TRIPI_BATCH_OK, "add m2");
    CHECK(tripi_mm_prefill_add_input(mm, &sp_diff, &s_diff, NULL, 0u) == TRIPI_BATCH_OK, "add diff");

    /* Verify compatible-shape grouping produces exactly 3 groups:
     *   [s_txt], [s_m0, s_m1, s_m2], [s_diff] */
    TriPiMmPrefillGroup groups[8];
    int ng = tripi_mm_prefill_group_inputs(mm, groups, 8);
    CHECK(ng == 3, "expected 3 shape-compatible groups, got %d", ng);
    CHECK(!groups[0].is_media_group && groups[0].n_slots == 1, "group 0 must be pure text");
    CHECK(groups[1].is_media_group && groups[1].n_slots == 3, "group 1 must group 3 matching media");
    CHECK(groups[2].is_media_group && groups[2].n_slots == 1, "group 2 must isolate 128x64 shape");

    /* Verify distinct cache keys (no collisions across images OR tenants) */
    char k_m0[TRIPI_SHA256_HEX], k_m1[TRIPI_SHA256_HEX], k_m2[TRIPI_SHA256_HEX];
    tripi_mm_prefill_get_output(mm, s_m0, NULL, 0u, NULL, k_m0);
    tripi_mm_prefill_get_output(mm, s_m1, NULL, 0u, NULL, k_m1);
    tripi_mm_prefill_get_output(mm, s_m2, NULL, 0u, NULL, k_m2);
    CHECK(strcmp(k_m0, k_m1) != 0, "distinct images must produce distinct cache keys");
    CHECK(strcmp(k_m0, k_m2) != 0, "distinct tenants must produce distinct cache keys");

    /* Execute pure-text group -> 0 GPU/CPU vision calls */
    MmTestProjCtx pctx = { .gpu_calls = 0, .cpu_calls = 0, .fail_gpu_on_call = 3 };
    TriPiMmExecReport rep;
    CHECK(tripi_mm_prefill_execute_group(mm, &groups[0], det_mm_gpu_proj, det_mm_cpu_proj,
                                         &pctx, &rep) == TRIPI_BATCH_OK, "exec txt group");
    CHECK(pctx.gpu_calls == 0 && pctx.cpu_calls == 0, "text group must not invoke vision");

    /* Execute 3-input media group (6 total spans): GPU fails on 3rd span mid-batch!
     * MUST latch vision_gpu_faulted = true, wipe partial GPU writes, and run FULL CPU
     * projection on ALL 6 spans! */
    CHECK(tripi_mm_prefill_execute_group(mm, &groups[1], det_mm_gpu_proj, det_mm_cpu_proj,
                                         &pctx, &rep) == TRIPI_BATCH_OK,
          "mid-batch GPU fault must recover via full CPU fallback");
    CHECK(rep.gpu_faulted_this_call && rep.used_cpu_fallback &&
          rep.vision_gpu_faulted_after && rep.spans_projected_gpu == 0 &&
          rep.spans_projected_cpu == 6,
          "quarantine fallback report mismatch: fault=%d cpu_fb=%d gpu_sp=%d cpu_sp=%d",
          rep.gpu_faulted_this_call, rep.used_cpu_fallback,
          rep.spans_projected_gpu, rep.spans_projected_cpu);
    CHECK(tripi_mm_prefill_is_vision_gpu_faulted(mm), "vision_gpu_faulted latch must stick");
    CHECK(pctx.cpu_calls == 6, "full CPU fallback must project all 6 spans, got %d", pctx.cpu_calls);

    /* Verify outputs for s_m0 and s_m1 match exact pure-CPU reference (no -77777 poison, no collision!) */
    float out_m0[64], out_m1[64], ref_m0[64], ref_m1[64];
    CHECK(tripi_mm_prefill_get_output(mm, s_m0, out_m0, 64u, NULL, NULL) == TRIPI_BATCH_OK, "out m0");
    CHECK(tripi_mm_prefill_get_output(mm, s_m1, out_m1, 64u, NULL, NULL) == TRIPI_BATCH_OK, "out m1");
    det_mm_cpu_proj(2u, 0, 0, &sp_m0.spans[0], 8, ref_m0, NULL);
    det_mm_cpu_proj(2u, 0, 1, &sp_m0.spans[1], 8, ref_m0 + 32, NULL);
    det_mm_cpu_proj(3u, 0, 0, &sp_m1.spans[0], 8, ref_m1, NULL);
    det_mm_cpu_proj(3u, 0, 1, &sp_m1.spans[1], 8, ref_m1 + 32, NULL);
    CHECK(memcmp(out_m0, ref_m0, sizeof(ref_m0)) == 0, "s_m0 must match full CPU reference exactly");
    CHECK(memcmp(out_m1, ref_m1, sizeof(ref_m1)) == 0, "s_m1 must match full CPU reference exactly");
    CHECK(memcmp(out_m0, out_m1, sizeof(out_m0)) != 0, "s_m0 and s_m1 must not collide");

    /* Subsequent batch (groups[2]) MUST skip GPU completely (0 additional GPU calls!) */
    int gpu_before = pctx.gpu_calls;
    CHECK(tripi_mm_prefill_execute_group(mm, &groups[2], det_mm_gpu_proj, det_mm_cpu_proj,
                                         &pctx, &rep) == TRIPI_BATCH_OK, "post-fault group");
    CHECK(pctx.gpu_calls == gpu_before && rep.used_cpu_fallback && !rep.used_gpu &&
          rep.spans_projected_cpu == 1,
          "quarantined coordinator must skip GPU on all subsequent calls");

    /* Re-submitting identical tenantA media hits projection cache cleanly (0 GPU, 0 CPU calls) */
    int32_t s_m0_dup = -1;
    TriPiMmPrefillInputSpec sp_m0_dup = sp_m0;
    sp_m0_dup.input_id = 42u;
    CHECK(tripi_mm_prefill_add_input(mm, &sp_m0_dup, &s_m0_dup, NULL, 0u) == TRIPI_BATCH_OK, "dup");
    TriPiMmPrefillGroup g_dup = {
        .is_media_group = true, .n_slots = 1, .slot_ids = { s_m0_dup }, .n_spans_per_input = 2,
    };
    int cpu_before = pctx.cpu_calls;
    CHECK(tripi_mm_prefill_execute_group(mm, &g_dup, det_mm_gpu_proj, det_mm_cpu_proj,
                                         &pctx, &rep) == TRIPI_BATCH_OK, "cache hit exec");
    CHECK(rep.spans_from_cache == 2 && pctx.cpu_calls == cpu_before && pctx.gpu_calls == gpu_before,
          "identical tenant+media must hit projection cache with 0 recompute");

    TriPiMmPrefillStats mst;
    tripi_mm_prefill_stats(mm, &mst);
    CHECK(mst.vision_gpu_faulted && mst.gpu_faults_triggered == 1u &&
          mst.cpu_fallback_batches == 2u && mst.cache_hits == 2u,
          "unexpected MM stats");

    tripi_mm_prefill_destroy(mm);

    /* Explicit pre-quarantined coordinator (vision_gpu_faulted=true from start -> 0 GPU calls) */
    TriPiMmPrefillBatchCoord *mm_q = tripi_mm_prefill_create(&cfg);
    CHECK(mm_q != NULL, "mm_q create");
    tripi_mm_prefill_set_vision_gpu_faulted(mm_q, true);
    int32_t sq = -1;
    CHECK(tripi_mm_prefill_add_input(mm_q, &sp_m0, &sq, NULL, 0u) == TRIPI_BATCH_OK, "add sq");
    TriPiMmPrefillGroup gq = {
        .is_media_group = true, .n_slots = 1, .slot_ids = { sq }, .n_spans_per_input = 2,
    };
    MmTestProjCtx qctx = { .gpu_calls = 0, .cpu_calls = 0, .fail_gpu_on_call = 0 };
    CHECK(tripi_mm_prefill_execute_group(mm_q, &gq, det_mm_gpu_proj, det_mm_cpu_proj,
                                         &qctx, &rep) == TRIPI_BATCH_OK, "pre-quarantined exec");
    CHECK(qctx.gpu_calls == 0 && qctx.cpu_calls == 2 && rep.used_cpu_fallback && !rep.used_gpu,
          "pre-set vision_gpu_faulted must make 0 GPU calls and run full CPU projection");
    tripi_mm_prefill_destroy(mm_q);
}

typedef struct {
    TriPiRoutingPrefetcher *pf;
    int32_t                 slot_id;
    int                     iters;
    int                     errors;
} PrefetchThreadArg;

static void *prefetch_tsan_worker(void *arg) {
    PrefetchThreadArg *a = (PrefetchThreadArg *)arg;
    int32_t sids[1] = { a->slot_id };
    for (int i = 0; i < a->iters; i++) {
        int32_t r0[2] = { (a->slot_id * 4 + 0) % 16, (a->slot_id * 4 + 1) % 16 };
        int32_t r1[2] = { (a->slot_id * 4 + 2) % 16, (a->slot_id * 4 + 3) % 16 };
        tripi_stream_routing_prefetch_observe(a->pf, a->slot_id, 0, r0, 2);
        TriPiRoutingPrefetchCandidate cands[4];
        int np = tripi_stream_routing_prefetch_propose(a->pf, 1, sids, 1, 0, 0, 0,
                                                       NULL, NULL, cands, 4);
        if (np < 0) a->errors++;
        tripi_stream_routing_prefetch_observe(a->pf, a->slot_id, 1, r1, 2);
        tripi_stream_routing_prefetch_record_demand(a->pf, 1, r1[0], (i & 1), 1000u);
        if ((i % 7) == 0) {
            tripi_stream_routing_prefetch_record_eviction(a->pf, 1, (r1[1] + 5) % 16, 1);
        }
        TriPiRoutingPrefetchStats st;
        tripi_stream_routing_prefetch_get_stats(a->pf, &st);
        if (st.enabled != 1) a->errors++;
    }
    return NULL;
}

static void test_x4_moe_prefetcher_tsan_concurrency(void) {
    TriPiRoutingPrefetchConfig pcfg;
    tripi_stream_routing_prefetch_config_default(&pcfg, 4, 16, 8);
    pcfg.enabled = 1;
    TriPiRoutingPrefetcher *pf = tripi_stream_routing_prefetch_create(&pcfg);
    CHECK(pf != NULL, "create tsan prefetcher");

    /* Also attach to MoE coordinator and verify safe lifecycle */
    TriPiMoeBatchConfig mcfg = {
        .max_slots = 4, .max_batch = 4, .n_layers = 4,
        .n_experts = 16, .top_k = 2, .hidden_dim = 8, .cache_capacity = 16,
    };
    TriPiMoeBatchCoord *moe = tripi_moe_batch_create(&mcfg);
    CHECK(moe != NULL, "create moe for tsan");
    tripi_moe_batch_attach_prefetcher(moe, pf);

    pthread_t th[4];
    PrefetchThreadArg args[4];
    for (int t = 0; t < 4; t++) {
        args[t].pf      = pf;
        args[t].slot_id = t;
        args[t].iters   = 80;
        args[t].errors  = 0;
        CHECK(pthread_create(&th[t], NULL, prefetch_tsan_worker, &args[t]) == 0, "pthread_create");
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].errors == 0, "prefetch tsan worker %d errors=%d", t, args[t].errors);
    }

    TriPiRoutingPrefetchStats st;
    tripi_stream_routing_prefetch_get_stats(pf, &st);
    CHECK(st.routes_observed == 4ULL * 80ULL * 2ULL, "routes_observed mismatch");
    tripi_moe_batch_attach_prefetcher(moe, NULL);
    tripi_moe_batch_destroy(moe);
    tripi_stream_routing_prefetch_destroy(pf);
}

int main(void) {
    printf("=== TriPi X3+X4 KV Precision & Continuous Batching Host Unit Suite ===\n");
    RUN_TEST(test_x3_inventory_and_mixed_precision_sizing);
    RUN_TEST(test_x3_fixed_graph_rejection);
    RUN_TEST(test_x3_prealloc_dispatch_and_layout_batching);
    RUN_TEST(test_x3_checkpoint_layout_identity_rejection);
    RUN_TEST(test_x3_heterogeneous_slot_pool_oom_bounds_rollback);
    RUN_TEST(test_x3_slot_pool_tsan_concurrency);
    RUN_TEST(test_x4_eligibility_predicates);
    RUN_TEST(test_x4_moe_pin_refcounts_no_early_eviction);
    RUN_TEST(test_x4_moe_dedup_and_b1_reduction_parity);
    RUN_TEST(test_x4_routing_history_prefetcher);
    RUN_TEST(test_x4_loopres_ragged_rollback_cancel_parity);
    RUN_TEST(test_x4_flung_per_seed_parity_and_step_grouping);
    RUN_TEST(test_x4_mm_prefill_mixed_grouping_cache_and_quarantine);
    RUN_TEST(test_x4_moe_prefetcher_tsan_concurrency);

    printf("\nSummary: %d/%d passed (%d failed)\n",
           g_tests_run - g_tests_failed, g_tests_run, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
