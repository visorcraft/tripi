/*
 * test_mkkv_route_unit.c - Host ASan+UBSan+LSan and TSan unit suite for R5+R6:
 *                          csrc/tripi_mkkv_route.{h,c} + scripts/run_mkkv_vs_text_probe.sh.
 */
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "tripi_mkkv.h"
#include "tripi_mkkv_cache.h"
#include "tripi_mkkv_route.h"

/* ============================================================================
 * Minimal MKKV v2 Valid Blob Builders (using real tripi_mkkv_encode_v2_from_f16_layers)
 * ============================================================================ */

static uint8_t *build_valid_mkkv_v2_blob(uint8_t scope_id, uint8_t quant_v2_id,
                                         uint16_t n_kv_heads, uint32_t n_tokens,
                                         size_t *out_len) {
    const uint16_t *lids = NULL;
    size_t n_layers = 0u;
    assert(tripi_mkkv_scope_layers(scope_id, &lids, &n_layers) == 0);
    assert(n_layers > 0u && n_layers <= TRIPI_MKKV_MAX_LAYERS);

    uint8_t qv2[TRIPI_MKKV_MAX_LAYERS];
    uint16_t *kbufs[TRIPI_MKKV_MAX_LAYERS];
    uint16_t *vbufs[TRIPI_MKKV_MAX_LAYERS];
    const uint16_t *kptrs[TRIPI_MKKV_MAX_LAYERS];
    const uint16_t *vptrs[TRIPI_MKKV_MAX_LAYERS];

    for (size_t i = 0u; i < n_layers; i++) {
        qv2[i] = quant_v2_id;
        bool is_glob = tripi_mkkv_is_global_layer(lids[i]);
        size_t hd = is_glob ? 512u : 256u;
        size_t elems = (size_t)n_tokens * (size_t)n_kv_heads * hd;
        kbufs[i] = (uint16_t *)malloc(elems * sizeof(uint16_t));
        vbufs[i] = (uint16_t *)malloc(elems * sizeof(uint16_t));
        assert(kbufs[i] != NULL && vbufs[i] != NULL);
        for (size_t e = 0u; e < elems; e++) {
            float fk = (float)((int)((e + i * 7u) % 13u) - 6) * 0.125f;
            float fv = -fk * 0.5f;
            kbufs[i][e] = tripi_mkkv_f32_to_f16_bits(fk);
            vbufs[i][e] = tripi_mkkv_f32_to_f16_bits(fv);
        }
        kptrs[i] = kbufs[i];
        vptrs[i] = vbufs[i];
    }

    uint8_t *blob = NULL;
    size_t blen = 0u;
    char err[256] = {0};
    int rc = tripi_mkkv_encode_v2_from_f16_layers(
        scope_id, qv2, n_kv_heads, n_tokens, kptrs, vptrs, &blob, &blen, err, sizeof(err));
    for (size_t i = 0u; i < n_layers; i++) {
        free(kbufs[i]);
        free(vbufs[i]);
    }
    if (rc != 0) {
        fprintf(stderr, "encode_v2 failed: %s\n", err);
        assert(rc == 0);
    }
    assert(blob != NULL && blen > 0u);
    *out_len = blen;
    return blob;
}

static void fill_default_backend(TriPiMkkvRouteBackendCtx *b) {
    memset(b, 0, sizeof(*b));
    b->family         = TRIPI_FAMILY_GEMMA4;
    b->model_fp       = "gemma4-e4b-q4t-fp-v1";
    b->tokenizer_fp   = "gemma4-sp-tok-fp-v1";
    b->adapter_digest = NULL;
    b->own_lim        = 24;
    b->n_kv_heads     = 2;
    b->hd_swa         = 256;
    b->hd_glob        = 512;
    b->local_kv_ring  = 576;
    b->global_kv_ring = 2112;
    b->kv_window      = 2048;
    b->tmax           = 4096;
    b->rope_dim       = 128;
    b->rope_base      = 1000000.0;
    b->can_batch      = true;
}

static void make_tokens(int32_t *dst, size_t n, int32_t seed) {
    for (size_t i = 0u; i < n; i++) {
        dst[i] = 100 + seed * 31 + (int32_t)(i % 997u);
    }
}

static int put_verified_page(TriPiMkkvCache *cache,
                             const TriPiMkkvRouteBackendCtx *b,
                             const char *tenant_id,
                             const char *handle,
                             const char *doc_id,
                             const char *doc_rev,
                             uint8_t scope_id,
                             uint8_t quant_v2_id,
                             TriPiMkkvPosPolicy pos_policy,
                             int32_t pos_offset,
                             const int32_t *prefix_toks,
                             size_t n_prefix_toks) {
    size_t blen = 0u;
    uint8_t *blob = build_valid_mkkv_v2_blob(scope_id, quant_v2_id, (uint16_t)b->n_kv_heads,
                                             (uint32_t)n_prefix_toks, &blen);
    TriPiMkkvParsed mp;
    char err[192] = {0};
    assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);

    char psha[65];
    assert(tripi_mkkv_compute_token_prefix_sha256(prefix_toks, n_prefix_toks, psha) == 0);

    TriPiMkkvCtxCompatInput cci;
    memset(&cci, 0, sizeof(cci));
    cci.model_fp                 = b->model_fp;
    cci.tokenizer_fp             = b->tokenizer_fp;
    cci.adapter_digest           = b->adapter_digest;
    cci.template_id              = "gemma";
    cci.renderer_digest          = "rdr-v1";
    cci.enable_thinking          = false;
    cci.tenant_id                = tenant_id;
    cci.doc_id                   = doc_id;
    cci.doc_rev                  = doc_rev;
    cci.compatible_prefix_sha256 = psha;
    cci.pos_policy               = pos_policy;
    cci.pos_offset               = pos_offset;
    cci.kv_window                = b->kv_window;
    cci.global_kv_ring           = b->global_kv_ring;
    cci.rope_dim                 = b->rope_dim;
    cci.rope_base                = b->rope_base;
    tripi_mkkv_ctx_compat_bind_parsed(&cci, &mp);

    TriPiMkkvPutMeta meta;
    assert(tripi_mkkv_put_meta_set_server_verified(&meta, &cci) == 0);
    int rc = tripi_mkkv_cache_put_ex(cache, tenant_id, handle, blob, blen, &meta);
    free(blob);
    return rc;
}

static void fill_good_input(TriPiMkkvRouteInput *in,
                            TriPiMkkvCache *cache,
                            const TriPiMkkvRouteBackendCtx *b,
                            const TriPiMkkvRouteDocCandidate *cands,
                            size_t n_cands,
                            const int32_t *full_toks,
                            size_t n_prefix,
                            uint64_t tail_toks) {
    memset(in, 0, sizeof(*in));
    in->cache                  = cache;
    in->backend                = b;
    in->tenant_id              = "tenant-alpha";
    in->template_id            = "gemma";
    in->renderer_digest        = "rdr-v1";
    in->enable_thinking        = false;
    in->candidates             = cands;
    in->n_candidates           = n_cands;
    in->requested_pos_policy   = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    in->requested_pos_offset   = 0;
    in->rendered_prefix_tokens = full_toks;
    in->n_prefix_tokens        = n_prefix;
    in->full_prompt_tokens     = full_toks;
    in->n_full_prompt_tokens   = n_prefix + (size_t)tail_toks;
    in->tail_tokens            = tail_toks;
    in->max_new                = 128;
}

/* ============================================================================
 * Test 1: Opt-In Default OFF & CLI/Env Mode Precedence
 * ============================================================================ */

static void test_opt_in_off_default(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    assert(cfg.mode == TRIPI_MKKV_ROUTE_MODE_OFF);
    assert(cfg.allowed_modes == TRIPI_MKKV_ROUTE_ALLOWED_PROVEN_MASK);
    assert(cfg.max_global_page_tokens == TRIPI_MKKV_ROUTE_DEFAULT_MAX_GLOBAL_TOKENS);

    /* Mode precedence: CLI > env > default OFF; conflicting CLI flags rejected. */
    TriPiMkkvRouteMode m = TRIPI_MKKV_ROUTE_MODE_ON;
    assert(tripi_mkkv_route_resolve_mode(false, false, NULL, &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_OFF);
    assert(tripi_mkkv_route_resolve_mode(false, false, "shadow", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_SHADOW);
    assert(tripi_mkkv_route_resolve_mode(false, false, "on", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_ON);
    assert(tripi_mkkv_route_resolve_mode(true, false, "off", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_ON);
    assert(tripi_mkkv_route_resolve_mode(false, true, "on", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_SHADOW);
    assert(tripi_mkkv_route_resolve_mode(true, true, NULL, &m) == -1);
    assert(tripi_mkkv_route_resolve_mode(false, false, "bogus", &m) == -1);

    /* Canonical + legacy env resolution: matching dual envs allowed, conflicting rejected. */
    assert(tripi_mkkv_route_resolve_mode_env(false, false, NULL, NULL, &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_OFF);
    assert(tripi_mkkv_route_resolve_mode_env(false, false, "on", NULL, &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_ON);
    assert(tripi_mkkv_route_resolve_mode_env(false, false, NULL, "shadow", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_SHADOW);
    assert(tripi_mkkv_route_resolve_mode_env(false, false, "shadow", "shadow", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_SHADOW);
    assert(tripi_mkkv_route_resolve_mode_env(false, false, "on", "shadow", &m) == -1);
    assert(tripi_mkkv_route_resolve_mode_env(false, false, "bogus", "on", &m) == -1);
    assert(tripi_mkkv_route_resolve_mode_env(false, false, "on", "bogus", &m) == -1);
    assert(tripi_mkkv_route_resolve_mode_env(true, false, "off", "shadow", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_ON);
    assert(tripi_mkkv_route_resolve_mode_env(false, true, "on", "off", &m) == 0 && m == TRIPI_MKKV_ROUTE_MODE_SHADOW);
    assert(tripi_mkkv_route_resolve_mode_env(true, true, "on", "on", &m) == -1);

    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    assert(router != NULL);
    assert(tripi_mkkv_router_mode(router) == TRIPI_MKKV_ROUTE_MODE_OFF);

    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    assert(cache != NULL);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t full_toks[256 + 64];
    make_tokens(full_toks, 256 + 64, 1);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_off_1",
                             "docs/spec.md", "rev1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate cand = { "docs/spec.md", "rev1", 8.5, true };
    TriPiMkkvRouteInput in;
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);

    TriPiMkkvRouteDecision dec;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.fallback_to_text == true);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_DISABLED);
    assert(dec.page_ref == NULL);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);

    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_opt_in_off_default\n");
}

/* ============================================================================
 * Test 2: Shadow Mode Comparison Against R5 Cases (Zero Ref Leak / Zero Mutation)
 * ============================================================================ */

static void test_shadow_mode_vs_r5(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_SHADOW;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    assert(router != NULL);

    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t full_toks[256 + 64];
    make_tokens(full_toks, 256 + 64, 2);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_sh_1",
                             "docs/r5_alpha.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate cand = { "docs/r5_alpha.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);

    /* Case A: Cold turn -> R5 winner -> shadow_would_route == true, use_mkkv == false! */
    TriPiMkkvRouteDecision dec;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.mode == TRIPI_MKKV_ROUTE_MODE_SHADOW);
    assert(dec.use_mkkv == false);
    assert(dec.shadow_would_route == true);
    assert(dec.fallback_to_text == true);
    assert(dec.skip_recall_text_merge == false);
    assert(dec.page_ref == NULL);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_SHADOW_WOULD_ROUTE);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_route_record_shadow_r5_compare(router, &dec, true);

    /* Case B: Warm repeated turn with high split-prefix hit -> warm text wins! */
    in.expected_warm_prefix_hit_tokens = 240u;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.shadow_would_route == false);
    assert(dec.fallback_to_text == true);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_route_record_shadow_r5_compare(router, &dec, false);

    TriPiMkkvRouteStats st;
    tripi_mkkv_router_snapshot(router, &st);
    assert(st.decisions_total == 2u);
    assert(st.routed_total == 0u);
    assert(st.shadow_would_route_total == 1u);
    assert(st.shadow_fallback_total == 1u);
    assert(st.shadow_r5_agreements == 2u);
    assert(st.shadow_r5_disagreements == 0u);

    char prom[4096];
    size_t req = tripi_mkkv_route_format_prometheus(&st, prom, sizeof(prom));
    assert(req > 0u && req < sizeof(prom));
    assert(strstr(prom, "tripi_mkkv_auto_route_shadow_r5_total{match=\"agree\"} 2") != NULL);

    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_shadow_mode_vs_r5\n");
}

/* ============================================================================
 * Test 3: Verified vs Forged Client Provenance & Tenant / Auth Isolation
 * ============================================================================ */

static void test_provenance_and_auth_isolation(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t full_toks[256 + 64];
    make_tokens(full_toks, 256 + 64, 3);
    char psha[65];
    assert(tripi_mkkv_compute_token_prefix_sha256(full_toks, 256u, psha) == 0);

    /* 1. Client attempts to forge SERVER_VERIFIED in JSON -> rejected by R4 parser. */
    char forged_json[512];
    snprintf(forged_json, sizeof(forged_json),
             "{\"doc_id\":\"docs/forged.md\",\"compatible_prefix_sha256\":\"%s\","
             "\"provenance_trust\":\"server_verified\"}", psha);
    TriPiMkkvPutMeta forged_meta;
    char jerr[128] = {0};
    assert(tripi_mkkv_cache_parse_put_meta_json(forged_json, strlen(forged_json),
                                                &forged_meta, jerr, sizeof(jerr)) == -1);

    /* 2. Client-uploaded untrusted page with valid doc_id + prefix_sha256 MUST NOT route! */
    size_t blen = 0u;
    uint8_t *blob = build_valid_mkkv_v2_blob(TRIPI_MKKV_SCOPE_FULL_0_23, 3u, 2u, 256u, &blen);
    TriPiMkkvPutMeta client_meta;
    assert(tripi_mkkv_put_meta_set_client(&client_meta, "docs/forged.md", "v1", psha) == 0);
    assert(client_meta.provenance_trust == TRIPI_MKKV_PROV_CLIENT_UNTRUSTED);
    assert(tripi_mkkv_cache_put_ex(cache, "tenant-alpha", "pg_client", blob, blen, &client_meta)
           == TRIPI_MKKV_CACHE_OK);
    free(blob);

    TriPiMkkvRouteDocCandidate c_forged = { "docs/forged.md", "v1", 9.5, true };
    TriPiMkkvRouteInput in;
    fill_good_input(&in, cache, &b, &c_forged, 1u, full_toks, 256u, 64u);

    TriPiMkkvRouteDecision dec;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.fallback_to_text == true);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_CACHE_MISS);
    assert(dec.page_ref == NULL);

    /* 3. Now insert a genuinely SERVER_VERIFIED page for tenant-alpha. */
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_srv",
                             "docs/trusted.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    /* Cross-tenant access by tenant-beta MUST miss. */
    TriPiMkkvRouteDocCandidate c_trusted = { "docs/trusted.md", "v1", 9.5, true };
    fill_good_input(&in, cache, &b, &c_trusted, 1u, full_toks, 256u, 64u);
    in.tenant_id = "tenant-beta";
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_CACHE_MISS);

    /* Unauthorized document candidate for tenant-alpha MUST fail closed. */
    TriPiMkkvRouteDocCandidate c_unauth = { "docs/trusted.md", "v1", 9.5, false };
    fill_good_input(&in, cache, &b, &c_unauth, 1u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_UNAUTHORIZED);

    /* Authorized tenant-alpha with exact verified prefix routes cleanly! */
    fill_good_input(&in, cache, &b, &c_trusted, 1u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == true);
    assert(dec.fallback_to_text == false);
    assert(dec.skip_recall_text_merge == true);
    assert(dec.disable_prefix_reuse == true);
    assert(dec.disable_checkpoint_save == true);
    assert(dec.page_ref != NULL);
    assert(dec.pos_offset == 0);
    assert(dec.replaced_prefix_tokens == 256u);
    assert(dec.tail_tokens == 64u);
    assert(tripi_mkkv_cache_active_refs(cache) == 1u);
    tripi_mkkv_cache_release(cache, dec.page_ref);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);

    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_provenance_and_auth_isolation\n");
}

/* ============================================================================
 * Test 4: Strict Exclusion of Approximate Modes (TOP_17_23 & FA_5_11_17_23@offset)
 * ============================================================================ */

static void test_approximate_mode_exclusion(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    /* Attempt to pass unknown/extra bits in allowed_modes -> must be masked out! */
    cfg.allowed_modes = 0xFFFFFFFFu;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t full_toks[256 + 64];
    make_tokens(full_toks, 256 + 64, 4);

    /* Put server-verified TOP_17_23 @ 0 (partial layers) and FA_5_11_17_23 @ 64 (nonzero offset). */
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_top17",
                             "docs/partial.md", "v1",
                             TRIPI_MKKV_SCOPE_TOP_17_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_fa4",
                             "docs/rebased.md", "v1",
                             TRIPI_MKKV_SCOPE_FA_5_11_17_23, 3u,
                             TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED, 64,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    /* 1. Partial layers TOP_17_23 @ 0 MUST NOT route! */
    TriPiMkkvRouteDocCandidate c_part = { "docs/partial.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    fill_good_input(&in, cache, &b, &c_part, 1u, full_toks, 256u, 64u);
    TriPiMkkvRouteDecision dec;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.fallback_to_text == true);
    assert(dec.page_ref == NULL);

    /* 2. Nonzero offset FA_5_11_17_23 @ 64 MUST NOT route (explicit APPROX_MODE_EXCLUDED)! */
    TriPiMkkvRouteDocCandidate c_fa = { "docs/rebased.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &b, &c_fa, 1u, full_toks, 256u, 64u);
    in.requested_pos_policy = TRIPI_MKKV_POS_GLOBAL_ROPE_REBASED;
    in.requested_pos_offset = 64;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_APPROX_MODE_EXCLUDED);
    assert(dec.page_ref == NULL);

    /* 3. Nonzero offset even with ZERO_OFFSET_EXACT enum MUST be rejected! */
    in.requested_pos_policy = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    in.requested_pos_offset = 1;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_APPROX_MODE_EXCLUDED);

    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_approximate_mode_exclusion\n");
}

/* ============================================================================
 * Test 5: Checked Integer Overflow & Exact Ring / Window / Tmax Boundaries
 * ============================================================================ */

static void test_checked_overflow_and_capacity_bounds(void) {
    char d[192];

    /* Checked add overflow detection */
    uint64_t sum = 0u;
    assert(tripi_mkkv_route_checked_add_u64(UINT64_MAX, 1u, &sum) == true);
    assert(tripi_mkkv_route_checked_add_u64(UINT64_MAX - 10u, 11u, &sum) == true);
    assert(tripi_mkkv_route_checked_add_u64(100u, 200u, &sum) == false && sum == 300u);

    /* Overflow inputs into capacity checker (zero UB under UBSan!) */
    assert(tripi_mkkv_route_check_capacity(0, UINT64_MAX, 1u, 128, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW);
    assert(tripi_mkkv_route_check_capacity(0, 256u, UINT64_MAX - 100u, 128, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW);
    assert(tripi_mkkv_route_check_capacity(0, 256u, 64u, INT64_MAX, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW);
    assert(tripi_mkkv_route_check_capacity(-1, 256u, 64u, 128, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW);
    assert(tripi_mkkv_route_check_capacity(0, (uint64_t)INT32_MAX, 1u, 1, false, 576, INT32_MAX, 0, INT32_MAX, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW);

    /* Exact kv_window boundary: <= kv_window passes, kv_window + 1 fails! */
    assert(tripi_mkkv_route_check_capacity(0, 512u, 1536u, 128, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_NONE);
    assert(tripi_mkkv_route_check_capacity(0, 512u, 1537u, 128, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_WINDOW);

    /* Strict < global_kv_ring boundary (with kv_window == 0 unbounded up to ring):
     * 2111 passes; 2112 == global_kv_ring REJECTED! */
    assert(tripi_mkkv_route_check_capacity(0, 512u, 1599u, 128, true, 576, 2112, 0, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_NONE);
    assert(tripi_mkkv_route_check_capacity(0, 512u, 1600u, 128, true, 576, 2112, 0, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_RING);

    /* Local SWA ring boundary: 576 passes; 577 rejected! */
    assert(tripi_mkkv_route_check_capacity(0, 576u, 64u, 128, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_NONE);
    assert(tripi_mkkv_route_check_capacity(0, 577u, 64u, 128, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_LOCAL_RING);

    /* Strict < tmax with positive generation room (`max_new >= 1` and `prompt + max_new <= tmax`): */
    assert(tripi_mkkv_route_check_capacity(0, 256u, 64u, 0, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_NO_GEN_ROOM);
    assert(tripi_mkkv_route_check_capacity(0, 256u, 64u, -5, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_NO_GEN_ROOM);
    assert(tripi_mkkv_route_check_capacity(0, 256u, 64u, 5000, true, 576, 2112, 2048, 4096, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_TMAX);
    assert(tripi_mkkv_route_check_capacity(0, 256u, 743u, 1, true, 576, 2112, 2048, 1000, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_NONE);
    assert(tripi_mkkv_route_check_capacity(0, 256u, 743u, 2, true, 576, 2112, 2048, 1000, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_TMAX);
    assert(tripi_mkkv_route_check_capacity(0, 256u, 744u, 1, true, 576, 2112, 2048, 1000, d, sizeof(d))
           == TRIPI_MKKV_ROUTE_REASON_CAPACITY_TMAX);

    /* End-to-end tripi_mkkv_route_decide() rejections on boundary & overflow inputs */
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);
    int32_t prefix[256];
    make_tokens(prefix, 256u, 5);
    TriPiMkkvRouteDocCandidate cand = { "docs/cap.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    memset(&in, 0, sizeof(in));
    in.cache                  = cache;
    in.backend                = &b;
    in.tenant_id              = "tenant-alpha";
    in.template_id            = "gemma";
    in.candidates             = &cand;
    in.n_candidates           = 1u;
    in.requested_pos_policy   = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    in.requested_pos_offset   = 0;
    in.rendered_prefix_tokens = prefix;
    in.n_prefix_tokens        = 256u;

    TriPiMkkvRouteDecision dec;
    in.tail_tokens = UINT64_MAX;
    in.max_new     = 128;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_CAPACITY_OVERFLOW);

    in.tail_tokens = 2048u - 256u + 1u;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_CAPACITY_WINDOW);

    b.kv_window = 0;
    in.tail_tokens = 2112u - 256u;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_CAPACITY_RING);

    in.tail_tokens = 64u;
    in.max_new = 0;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_NO_GEN_ROOM);

    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);

    printf("[PASS] test_checked_overflow_and_capacity_bounds\n");
}

/* ============================================================================
 * Test 6: Exclusions (Media, Manual Handle, Incompatible Options, Multi-Doc) &
 *         Zero Duplicated/Missing History Verification
 * ============================================================================ */

static void test_exclusions_and_exact_history(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t full_toks[256 + 64];
    make_tokens(full_toks, 256 + 64, 6);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_excl",
                             "docs/main.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 2u, /* INT8_G32 */
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate cand = { "docs/main.md", "v1", 8.0, true };
    TriPiMkkvRouteInput in;
    TriPiMkkvRouteDecision dec;

    /* Media present -> fallback */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.has_media = true;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_HAS_MEDIA);

    /* Explicit manual handle -> fallback */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.has_manual_mkkv = true;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_EXPLICIT_MANUAL_MKKV);

    /* Grammar / JSON schema constraint -> fallback */
    TriPiReqOptions opts;
    memset(&opts, 0, sizeof(opts));
    opts.constraint_kind = TRIPI_CONSTRAINT_JSON_SCHEMA;
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.req_opts = &opts;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_INCOMPATIBLE_OPTIONS);

    /* Active LoRA adapter -> fallback */
    TriPiAdapterSpec ad = { (char *)"lora-abc", 1.0f };
    memset(&opts, 0, sizeof(opts));
    opts.adapters = &ad;
    opts.n_adapters = 1u;
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.req_opts = &opts;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_INCOMPATIBLE_OPTIONS);

    /* Beam search / multi-choice -> fallback */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.has_beam_search = true;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_INCOMPATIBLE_OPTIONS);
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.n_choices = 2;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_INCOMPATIBLE_OPTIONS);

    /* Multi-document close scores (margin < 0.50) -> no dominant doc -> fallback */
    TriPiMkkvRouteDocCandidate multi[2] = {
        { "docs/main.md", "v1", 8.0, true },
        { "docs/peer.md", "v1", 7.8, true },
    };
    fill_good_input(&in, cache, &b, multi, 2u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_NO_DOMINANT_DOC);

    /* Multiple chunks from SAME doc_id MUST aggregate rather than compete with themselves! */
    TriPiMkkvRouteDocCandidate same_doc[2] = {
        { "docs/main.md", "v1", 8.0, true },
        { "docs/main.md", "v1", 7.9, true },
    };
    fill_good_input(&in, cache, &b, same_doc, 2u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv == true);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    /* Divergent rendered prefix token (1 token mutated -> missing/corrupted history!) -> REJECTED! */
    int32_t bad_full[256 + 64];
    memcpy(bad_full, full_toks, sizeof(bad_full));
    bad_full[120] ^= 1;
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.full_prompt_tokens = bad_full;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH);

    /* Duplicated or truncated prompt length mismatch -> REJECTED! */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.n_full_prompt_tokens = 256u + 65u; /* does not equal prefix + tail */
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_PREFIX_MISMATCH);

    /* Empty tail -> REJECTED! */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 0u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_EMPTY_TAIL);

    /* Non-Gemma-4 family -> REJECTED! */
    TriPiMkkvRouteBackendCtx b_dense = b;
    b_dense.family = TRIPI_FAMILY_DENSE;
    fill_good_input(&in, cache, &b_dense, &cand, 1u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL);

    /* Gemma-4 E2B (own_lim=15 < 24) -> REJECTED! */
    TriPiMkkvRouteBackendCtx b_e2b = b;
    b_e2b.own_lim = 15;
    b_e2b.n_kv_heads = 1;
    fill_good_input(&in, cache, &b_e2b, &cand, 1u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.reason == TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL);

    /* Winning-quant allowlist gating: INT4-only router skips INT8_G32 page, routes INT4_G32 page. */
    TriPiMkkvRouteConfig cfg_i4;
    tripi_mkkv_route_config_default(&cfg_i4);
    cfg_i4.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    cfg_i4.allowed_quant_mask = TRIPI_MKKV_QUANT_MASK_INT4_G32;
    TriPiMkkvRouter *r_i4 = tripi_mkkv_router_create(&cfg_i4);
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(r_i4, &in, &dec) == 0 && dec.use_mkkv == false &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_CACHE_MISS);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_excl_i4",
                             "docs/main.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u, /* INT4_G32 */
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_route_decide(r_i4, &in, &dec) == 0 && dec.use_mkkv == true &&
           dec.quant_mask == TRIPI_MKKV_QUANT_MASK_INT4_G32);
    tripi_mkkv_cache_release(cache, dec.page_ref);
    tripi_mkkv_router_destroy(r_i4);

    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_exclusions_and_exact_history\n");
}

/* ============================================================================
 * Test 7: Opportunity-Cost Fallback (Warm Text Wins / Batching / Queue Delay)
 * ============================================================================ */

static void test_opportunity_cost_fallback(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t full_toks[256 + 64];
    make_tokens(full_toks, 256 + 64, 7);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_opp",
                             "docs/opp.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate cand = { "docs/opp.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    TriPiMkkvRouteDecision dec;

    /* 1. Warm text recall with 230/256 split-prefix hit -> warm text wins! */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.expected_warm_prefix_hit_tokens = 230u;
    in.would_save_turn_checkpoint = true;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST);
    assert(dec.lost_prefix_reuse_ms > 300.0);

    /* 2. High continuous-batching contention -> fallback to keep batching active! */
    TriPiMkkvRouteBackendCtx b_busy = b;
    b_busy.can_batch = true;
    b_busy.active_batch_requests = 6;
    b_busy.queued_requests = 5;
    fill_good_input(&in, cache, &b_busy, &cand, 1u, full_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST);
    assert(dec.batching_opportunity_cost_ms >= 350.0);

    /* 3. High queue delay -> fallback */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.expected_queue_delay_ms = 400.0;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST);

    /* 4. Poisoned NaN queue delay -> fail closed */
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);
    in.expected_queue_delay_ms = NAN;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == false);
    assert(dec.reason == TRIPI_MKKV_ROUTE_REASON_OPPORTUNITY_COST);

    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_opportunity_cost_fallback\n");
}

/* ============================================================================
 * Test 8: Stale Handle, Rejected Submit / Deadline / Disconnect Ref Release &
 *         Post-Mutation Clean-State Reset Guard (Only Before First Output Token!)
 * ============================================================================ */

typedef struct {
    int calls;
    int fail_rc;
} MockResetCtx;

static int mock_reset_fn(void *ctx) {
    MockResetCtx *m = (MockResetCtx *)ctx;
    m->calls++;
    return m->fail_rc;
}

static void test_lifecycle_release_and_reset_guard(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t full_toks[256 + 64];
    make_tokens(full_toks, 256 + 64, 8);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_lc",
                             "docs/lc.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate cand = { "docs/lc.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    fill_good_input(&in, cache, &b, &cand, 1u, full_toks, 256u, 64u);

    /* Case 1: Rejected submit -> binding_on_submit_result(false) releases ref cleanly. */
    TriPiMkkvRouteDecision dec;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv);
    assert(tripi_mkkv_cache_active_refs(cache) == 1u);
    TriPiMkkvRouteBinding bind;
    tripi_mkkv_route_binding_init(&bind, cache, &dec);
    assert(dec.page_ref == NULL); /* moved */

    TriPiSchedSubmit sub;
    memset(&sub, 0, sizeof(sub));
    sub.prefix_len = 128;
    sub.pin_checkpoint = true;
    sub.save_turn_checkpoint = true;
    TriPiReqOptions opts;
    memset(&opts, 0, sizeof(opts));
    assert(tripi_mkkv_route_binding_apply_submit(&bind, &sub, &opts) == 0);
    assert(sub.prefix_len == 0);
    assert(sub.pin_checkpoint == false);
    assert(sub.save_turn_checkpoint == false);
    assert(sub.mkkv_pos_offset == 0);
    assert(sub.mkkv_v2_ref != NULL && sub.mkkv_v2_ref_release == tripi_mkkv_route_cache_release_cb);
    assert((opts.state_option_flags & TRIPI_STATE_OPT_NO_PREFIX_REUSE) != 0ULL);

    /* Simulate rejected submit (503 / 429 / 408) -> zero leak, idempotent release. */
    tripi_mkkv_route_binding_on_submit_result(&bind, false);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_route_binding_release(&bind); /* idempotent */
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);

    /* Case 2: Successful submit + concurrent cache deletion (stale handle) + disconnect release. */
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv);
    tripi_mkkv_route_binding_init(&bind, cache, &dec);
    memset(&sub, 0, sizeof(sub));
    assert(tripi_mkkv_route_binding_apply_submit(&bind, &sub, NULL) == 0);
    tripi_mkkv_route_binding_on_submit_result(&bind, true);
    /* Delete from cache while scheduler holds retained ref -> blob remains valid under ASan! */
    assert(tripi_mkkv_cache_del(cache, "tenant-alpha", "pg_lc") == true);
    assert(sub.mkkv_v2_blob[0] == 'M' && sub.mkkv_v2_blob[1] == 'K');
    /* Caller disconnect / binding_release must NOT double-release transferred ref! */
    tripi_mkkv_route_binding_release(&bind);
    assert(tripi_mkkv_cache_active_refs(cache) == 1u);
    /* Scheduler finishes cancelled/disconnected request and invokes release cb once. */
    sub.mkkv_v2_ref_release(sub.mkkv_v2_ref_ctx, sub.mkkv_v2_ref);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);

    /* Next lookup sees stale handle gone -> clean text fallback! */
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_CACHE_MISS);

    /* Case 3: Post-mutation clean-state reset guard (pre-output vs post-output). */
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_lc2",
                             "docs/lc.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             full_toks, 256u) == TRIPI_MKKV_CACHE_OK);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv);
    tripi_mkkv_route_binding_init(&bind, cache, &dec);
    tripi_mkkv_route_binding_on_kv_mutated(&bind);

    /* Missing reset callback after mutation -> fail closed */
    char rerr[128] = {0};
    assert(tripi_mkkv_route_binding_prepare_fallback_retry(&bind, router, NULL, NULL, rerr, sizeof(rerr)) == -1);
    /* Failing reset callback -> fail closed */
    MockResetCtx mfail = { 0, -1 };
    assert(tripi_mkkv_route_binding_prepare_fallback_retry(&bind, router, mock_reset_fn, &mfail, rerr, sizeof(rerr)) == -1);
    assert(mfail.calls == 1);
    /* Succeeding reset callback BEFORE first output token -> clean reset + ref released! */
    MockResetCtx mok = { 0, 0 };
    assert(tripi_mkkv_route_binding_prepare_fallback_retry(&bind, router, mock_reset_fn, &mok, rerr, sizeof(rerr)) == 0);
    assert(mok.calls == 1);
    assert(bind.phase == TRIPI_MKKV_EXEC_RESET_CLEAN);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);

    /* Post-output failure: once >= 1 output token emitted, retry MUST be refused without reset! */
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv);
    tripi_mkkv_route_binding_init(&bind, cache, &dec);
    tripi_mkkv_route_binding_on_kv_mutated(&bind);
    tripi_mkkv_route_binding_on_output_token(&bind);
    MockResetCtx mpost = { 0, 0 };
    assert(tripi_mkkv_route_binding_prepare_fallback_retry(&bind, router, mock_reset_fn, &mpost, rerr, sizeof(rerr)) == -1);
    assert(mpost.calls == 0);
    tripi_mkkv_route_binding_release(&bind);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);

    TriPiMkkvRouteStats st;
    tripi_mkkv_router_snapshot(router, &st);
    assert(st.retry_resets_ok == 1u);
    assert(st.retry_reset_failures == 2u);
    assert(st.retry_blocked_after_output == 1u);

    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_lifecycle_release_and_reset_guard\n");
}

/* ============================================================================
 * Test 9: Multi-Threaded Concurrent Eviction / Routing / Snapshot TSan Stress
 * ============================================================================ */

typedef struct {
    TriPiMkkvRouter          *router;
    TriPiMkkvCache           *cache;
    TriPiMkkvRouteBackendCtx  backend;
    int32_t                   tokens[128 + 32];
    atomic_int                routed_cnt;
    atomic_int                miss_cnt;
    int                       tid;
} StressCtx;

static void *stress_worker(void *arg) {
    StressCtx *s = (StressCtx *)arg;
    TriPiMkkvRouteDocCandidate cand = { "docs/hot.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    fill_good_input(&in, s->cache, &s->backend, &cand, 1u, s->tokens, 128u, 32u);

    for (int iter = 0; iter < 150; iter++) {
        if ((s->tid & 3) == 0 && (iter % 15) == 0) {
            /* Concurrent eviction / re-insertion churn */
            (void)tripi_mkkv_cache_del(s->cache, "tenant-alpha", "pg_hot");
            (void)put_verified_page(s->cache, &s->backend, "tenant-alpha", "pg_hot",
                                    "docs/hot.md", "v1",
                                    TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                                    TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                                    s->tokens, 128u);
        }
        TriPiMkkvRouteDecision dec;
        assert(tripi_mkkv_route_decide(s->router, &in, &dec) == 0);
        if (dec.use_mkkv) {
            TriPiMkkvRouteBinding bind;
            tripi_mkkv_route_binding_init(&bind, s->cache, &dec);
            TriPiSchedSubmit sub;
            memset(&sub, 0, sizeof(sub));
            assert(tripi_mkkv_route_binding_apply_submit(&bind, &sub, NULL) == 0);
            /* Read retained blob concurrently while peers may delete/reinsert */
            assert(sub.mkkv_v2_blob[0] == 'M' && sub.mkkv_v2_blob[3] == 'V');
            if ((iter & 1) == 0) {
                tripi_mkkv_route_binding_on_submit_result(&bind, true);
                sub.mkkv_v2_ref_release(sub.mkkv_v2_ref_ctx, sub.mkkv_v2_ref);
            } else {
                tripi_mkkv_route_binding_on_submit_result(&bind, false);
            }
            atomic_fetch_add(&s->routed_cnt, 1);
        } else {
            assert(dec.page_ref == NULL);
            atomic_fetch_add(&s->miss_cnt, 1);
        }
        if ((iter % 25) == 0) {
            TriPiMkkvRouteStats snap;
            tripi_mkkv_router_snapshot(s->router, &snap);
            char buf[2048];
            (void)tripi_mkkv_route_format_prometheus(&snap, buf, sizeof(buf));
        }
    }
    return NULL;
}

static void test_tsan_concurrent_stress(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    cfg.min_net_savings_ms = 20.0;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    int32_t toks[128 + 32];
    make_tokens(toks, 128 + 32, 9);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_hot",
                             "docs/hot.md", "v1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             toks, 128u) == TRIPI_MKKV_CACHE_OK);

    enum { N_THREADS = 8 };
    pthread_t th[N_THREADS];
    StressCtx ctx[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        memset(&ctx[i], 0, sizeof(ctx[i]));
        ctx[i].router  = router;
        ctx[i].cache   = cache;
        ctx[i].backend = b;
        memcpy(ctx[i].tokens, toks, sizeof(toks));
        ctx[i].tid     = i;
        assert(pthread_create(&th[i], NULL, stress_worker, &ctx[i]) == 0);
    }
    int total_routed = 0, total_miss = 0;
    for (int i = 0; i < N_THREADS; i++) {
        assert(pthread_join(th[i], NULL) == 0);
        total_routed += atomic_load(&ctx[i].routed_cnt);
        total_miss   += atomic_load(&ctx[i].miss_cnt);
    }
    assert(total_routed > 0);
    assert(total_routed + total_miss == N_THREADS * 150);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);

    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_tsan_concurrent_stress (routed=%d miss=%d)\n", total_routed, total_miss);
}

/* ============================================================================
 * Test 10: Run scripts/run_mkkv_vs_text_probe.sh --dry-run & Verify No Fake JSON
 * ============================================================================ */

static void test_r5_probe_dry_run(void) {
    struct stat st_before;
    bool existed_before = (stat("bench/mkkv_vs_text_probe.json", &st_before) == 0);

    FILE *fp = popen("bash scripts/run_mkkv_vs_text_probe.sh --dry-run", "r");
    assert(fp != NULL);
    size_t cap = 65536u, len = 0u;
    char *buf = (char *)malloc(cap);
    assert(buf != NULL);
    for (;;) {
        if (len + 4096u > cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
            assert(buf != NULL);
        }
        size_t n = fread(buf + len, 1u, cap - len - 1u, fp);
        len += n;
        if (n == 0u) break;
    }
    buf[len] = '\0';
    int rc = pclose(fp);
    assert(rc == 0);

    assert(strstr(buf, "\"mode\": \"dry_run\"") != NULL);
    assert(strstr(buf, "\"measured\": false") != NULL);
    assert(strstr(buf, "\"wrote_output_file\": false") != NULL);
    assert(strstr(buf, "\"pass\": true") != NULL);
    assert(strstr(buf, "\"exact_replacement_plan\"") != NULL);
    assert(strstr(buf, "\"approximate_retrieval_plan\"") != NULL);
    assert(strstr(buf, "\"skipped_impossible_plan\"") != NULL);
    assert(strstr(buf, "exceeds_local_kv_ring") != NULL);
    assert(strstr(buf, "exceeds_upload_max_body") != NULL);
    assert(strstr(buf, "missing_history_not_restored\": true") != NULL);
    free(buf);

    /* Ensure dry-run NEVER creates bench/mkkv_vs_text_probe.json! */
    if (!existed_before) {
        struct stat st_after;
        assert(stat("bench/mkkv_vs_text_probe.json", &st_after) != 0);
    }

    /* Also verify gemma4-e2b dry-run profile cleanly logs all 36 layer/layout skips. */
    FILE *fp2 = popen("bash scripts/run_mkkv_vs_text_probe.sh --model-profile gemma4-e2b --dry-run", "r");
    assert(fp2 != NULL);
    cap = 65536u;
    len = 0u;
    buf = (char *)malloc(cap);
    assert(buf != NULL);
    for (;;) {
        if (len + 4096u > cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
            assert(buf != NULL);
        }
        size_t n = fread(buf + len, 1u, cap - len - 1u, fp2);
        len += n;
        if (n == 0u) break;
    }
    buf[len] = '\0';
    rc = pclose(fp2);
    assert(rc == 0);
    assert(strstr(buf, "layer_out_of_range_for_own_lim") != NULL);
    assert(strstr(buf, "global_layer_layout_mismatch") != NULL);
    assert(strstr(buf, "\"pass\": true") != NULL);
    free(buf);

    /* Verify Muse Glimmer live plan dry-run self-check and ensure no fake JSON is created. */
    struct stat st_muse_before;
    bool muse_existed_before = (stat("bench/mkkv_vs_text_probe_muse.json", &st_muse_before) == 0);

    FILE *fp3 = popen("bash scripts/run_mkkv_vs_text_probe.sh --family muse --dry-run", "r");
    assert(fp3 != NULL);
    cap = 65536u;
    len = 0u;
    buf = (char *)malloc(cap);
    assert(buf != NULL);
    for (;;) {
        if (len + 4096u > cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
            assert(buf != NULL);
        }
        size_t n = fread(buf + len, 1u, cap - len - 1u, fp3);
        len += n;
        if (n == 0u) break;
    }
    buf[len] = '\0';
    rc = pclose(fp3);
    assert(rc == 0);
    assert(strstr(buf, "\"mode\": \"dry_run\"") != NULL);
    assert(strstr(buf, "\"family\": \"muse\"") != NULL);
    assert(strstr(buf, "\"measured\": false") != NULL);
    assert(strstr(buf, "\"wrote_output_file\": false") != NULL);
    assert(strstr(buf, "\"scope_id\": 8") != NULL);
    assert(strstr(buf, "\"n_global_layers\": 13") != NULL);
    assert(strstr(buf, "mkkv_vs_text_probe_muse.json") != NULL);
    assert(strstr(buf, "\"no_memory\"") != NULL);
    assert(strstr(buf, "\"text_rag\"") != NULL);
    assert(strstr(buf, "\"page\"") != NULL);
    assert(strstr(buf, "\"decoy_page\"") != NULL);
    assert(strstr(buf, "reset_isolation_post_page") != NULL);
    assert(strstr(buf, "wrong_model_http_400") != NULL);
    assert(strstr(buf, "wrong_geometry_http_400") != NULL);
    assert(strstr(buf, "\"pass\": true") != NULL);
    free(buf);

    if (!muse_existed_before) {
        struct stat st_muse_after;
        assert(stat("bench/mkkv_vs_text_probe_muse.json", &st_muse_after) != 0);
    }

    /* Verify Muse Glimmer dry-run with MongrelKV v1.2.0/v1.3.0 FWHT quant formats (IDs 4 & 5). */
    FILE *fp4 = popen("bash scripts/run_mkkv_vs_text_probe.sh --family muse --quants K_INT8_V_INT4_G32_FWHT,K_INT4_V_INT4_G32_FWHT --dry-run", "r");
    assert(fp4 != NULL);
    cap = 65536u;
    len = 0u;
    buf = (char *)malloc(cap);
    assert(buf != NULL);
    for (;;) {
        if (len + 4096u > cap) {
            cap *= 2u;
            buf = (char *)realloc(buf, cap);
            assert(buf != NULL);
        }
        size_t n = fread(buf + len, 1u, cap - len - 1u, fp4);
        len += n;
        if (n == 0u) break;
    }
    buf[len] = '\0';
    rc = pclose(fp4);
    assert(rc == 0);
    assert(strstr(buf, "\"K_INT8_V_INT4_G32_FWHT\"") != NULL);
    assert(strstr(buf, "\"K_INT4_V_INT4_G32_FWHT\"") != NULL);
    assert(strstr(buf, "\"quant_v2_id\": 4") != NULL);
    assert(strstr(buf, "\"quant_v2_id\": 5") != NULL);
    assert(strstr(buf, "\"bytes_for_128_tokens\": 692556") != NULL);
    assert(strstr(buf, "\"bytes_for_128_tokens\": 479564") != NULL);
    assert(strstr(buf, "\"wrote_output_file\": false") != NULL);
    assert(strstr(buf, "\"pass\": true") != NULL);
    free(buf);

    if (!muse_existed_before) {
        struct stat st_muse_after2;
        assert(stat("bench/mkkv_vs_text_probe_muse.json", &st_muse_after2) != 0);
    }

    printf("[PASS] test_r5_probe_dry_run\n");
}

/* ============================================================================
 * Test 11: Bolt FA_5_11_17_23 (Uniform & Mixed l23q8_restq4) Zero-Offset Routing,
 *          Long Global-Only Pages (> local_kv_ring), Scope Preference & Fail-Closed Guards
 * ============================================================================ */

static uint8_t *build_valid_fa4_l23q8_restq4_blob(uint16_t n_kv_heads, uint32_t n_tokens,
                                                  size_t *out_len) {
    static const uint8_t qv2[4] = { 3u, 3u, 3u, 2u }; /* L5/11/17 INT4_G32, L23 INT8_G32 */
    uint16_t *kbufs[4], *vbufs[4];
    const uint16_t *kptrs[4], *vptrs[4];
    size_t elems = (size_t)n_tokens * (size_t)n_kv_heads * 512u;
    for (size_t i = 0u; i < 4u; i++) {
        kbufs[i] = (uint16_t *)malloc(elems * sizeof(uint16_t));
        vbufs[i] = (uint16_t *)malloc(elems * sizeof(uint16_t));
        assert(kbufs[i] != NULL && vbufs[i] != NULL);
        for (size_t e = 0u; e < elems; e++) {
            float fk = (float)((int)((e + i * 11u) % 13u) - 6) * 0.125f;
            kbufs[i][e] = tripi_mkkv_f32_to_f16_bits(fk);
            vbufs[i][e] = tripi_mkkv_f32_to_f16_bits(-fk * 0.5f);
        }
        kptrs[i] = kbufs[i];
        vptrs[i] = vbufs[i];
    }
    uint8_t *blob = NULL;
    size_t blen = 0u;
    char err[256] = {0};
    int rc = tripi_mkkv_encode_v2_from_f16_layers(
        TRIPI_MKKV_SCOPE_FA_5_11_17_23, qv2, n_kv_heads, n_tokens,
        kptrs, vptrs, &blob, &blen, err, sizeof(err));
    for (size_t i = 0u; i < 4u; i++) {
        free(kbufs[i]);
        free(vbufs[i]);
    }
    assert(rc == 0 && blob != NULL && blen > 0u);
    *out_len = blen;
    return blob;
}

static int put_verified_fa4_l23q8_page(TriPiMkkvCache *cache,
                                       const TriPiMkkvRouteBackendCtx *b,
                                       const char *tenant_id,
                                       const char *handle,
                                       const char *doc_id,
                                       const char *doc_rev,
                                       const int32_t *prefix_toks,
                                       size_t n_prefix_toks) {
    size_t blen = 0u;
    uint8_t *blob = build_valid_fa4_l23q8_restq4_blob((uint16_t)b->n_kv_heads,
                                                      (uint32_t)n_prefix_toks, &blen);
    TriPiMkkvParsed mp;
    char err[192] = {0};
    assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
    assert(mp.scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23 && mp.is_mixed_v2);

    char psha[65];
    assert(tripi_mkkv_compute_token_prefix_sha256(prefix_toks, n_prefix_toks, psha) == 0);

    TriPiMkkvCtxCompatInput cci;
    memset(&cci, 0, sizeof(cci));
    cci.model_fp                 = b->model_fp;
    cci.tokenizer_fp             = b->tokenizer_fp;
    cci.adapter_digest           = b->adapter_digest;
    cci.template_id              = "gemma";
    cci.renderer_digest          = "rdr-v1";
    cci.enable_thinking          = false;
    cci.tenant_id                = tenant_id;
    cci.doc_id                   = doc_id;
    cci.doc_rev                  = doc_rev;
    cci.compatible_prefix_sha256 = psha;
    cci.pos_policy               = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    cci.pos_offset               = 0;
    cci.kv_window                = b->kv_window;
    cci.global_kv_ring           = b->global_kv_ring;
    cci.rope_dim                 = b->rope_dim;
    cci.rope_base                = b->rope_base;
    tripi_mkkv_ctx_compat_bind_parsed(&cci, &mp);
    assert(cci.scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23);
    assert(cci.quant_mask == (uint8_t)(TRIPI_MKKV_QUANT_MASK_INT8_G32 | TRIPI_MKKV_QUANT_MASK_INT4_G32));

    TriPiMkkvPutMeta meta;
    assert(tripi_mkkv_put_meta_set_server_verified(&meta, &cci) == 0);
    int rc = tripi_mkkv_cache_put_ex(cache, tenant_id, handle, blob, blen, &meta);
    free(blob);
    return rc;
}

static void test_fa_5_11_17_23_l23q8_restq4_auto_route(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 32u);
    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);

    /* 1. Short (256-tok) mixed-v2 l23q8_restq4 FA_5_11_17_23@0 auto-routes cleanly! */
    int32_t short_toks[256 + 64];
    make_tokens(short_toks, 256 + 64, 11);
    assert(put_verified_fa4_l23q8_page(cache, &b, "tenant-alpha", "pg_fa4_short",
                                       "docs/bolt_fa4.md", "rev1",
                                       short_toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate c_short = { "docs/bolt_fa4.md", "rev1", 9.0, true };
    TriPiMkkvRouteInput in;
    TriPiMkkvRouteDecision dec;
    fill_good_input(&in, cache, &b, &c_short, 1u, short_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == true);
    assert(dec.scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23);
    assert(dec.quant_mask == (uint8_t)(TRIPI_MKKV_QUANT_MASK_INT8_G32 | TRIPI_MKKV_QUANT_MASK_INT4_G32));
    assert(dec.pos_offset == 0);
    assert(dec.replaced_prefix_tokens == 256u);
    assert(strstr(dec.detail, "fa_5_11_17_23@0") != NULL);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    /* 2. Long (1024-tok > local_kv_ring=576 & > max_page_tokens=512) FA_5_11_17_23 l23q8_restq4@0
     *    auto-routes cleanly within global_kv_ring=2112 & kv_window=2048! */
    int32_t long_toks[1024 + 128];
    make_tokens(long_toks, 1024 + 128, 12);
    assert(put_verified_fa4_l23q8_page(cache, &b, "tenant-alpha", "pg_fa4_long",
                                       "docs/bolt_long.md", "rev1",
                                       long_toks, 1024u) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvRouteDocCandidate c_long = { "docs/bolt_long.md", "rev1", 9.0, true };
    fill_good_input(&in, cache, &b, &c_long, 1u, long_toks, 1024u, 128u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv == true);
    assert(dec.scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23);
    assert(dec.replaced_prefix_tokens == 1024u);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    /* 3. Scope preference: when FULL_0_23 and FA_5_11_17_23 BOTH exist for a short prefix,
     *    FULL_0_23 wins under PROVEN_MASK; FA_5_11_17_23 wins when only FA4 is allowed. */
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_full_same",
                             "docs/bolt_fa4.md", "rev1",
                             TRIPI_MKKV_SCOPE_FULL_0_23, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             short_toks, 256u) == TRIPI_MKKV_CACHE_OK);
    fill_good_input(&in, cache, &b, &c_short, 1u, short_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv &&
           dec.scope_id == TRIPI_MKKV_SCOPE_FULL_0_23);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    TriPiMkkvRouteConfig cfg_fa4_only = cfg;
    cfg_fa4_only.allowed_modes = TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO;
    TriPiMkkvRouter *r_fa4 = tripi_mkkv_router_create(&cfg_fa4_only);
    assert(tripi_mkkv_route_decide(r_fa4, &in, &dec) == 0 && dec.use_mkkv &&
           dec.scope_id == TRIPI_MKKV_SCOPE_FA_5_11_17_23);
    tripi_mkkv_cache_release(cache, dec.page_ref);
    tripi_mkkv_router_destroy(r_fa4);

    /* 4. Fail-closed checks:
     *    a) FULL_0_23-only router rejects FA_5_11_17_23 long page with CAPACITY_LOCAL_RING.
     *    b) INT4-only quant allowlist rejects mixed l23q8_restq4 (INT8|INT4).
     *    c) Mismatched model_fp, tokenizer_fp, adapter_digest, own_lim=15 (E2B), hd_glob!=512,
     *       and unproven scopes (DONOR_23_ONLY / FA_PLUS_22) all fail closed! */
    TriPiMkkvRouteConfig cfg_full_only = cfg;
    cfg_full_only.allowed_modes = TRIPI_MKKV_ROUTE_ALLOWED_FULL_ZERO_OFFSET;
    TriPiMkkvRouter *r_full = tripi_mkkv_router_create(&cfg_full_only);
    fill_good_input(&in, cache, &b, &c_long, 1u, long_toks, 1024u, 128u);
    assert(tripi_mkkv_route_decide(r_full, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_CAPACITY_LOCAL_RING);
    tripi_mkkv_router_destroy(r_full);

    TriPiMkkvRouteConfig cfg_i4_only = cfg;
    cfg_i4_only.allowed_modes = TRIPI_MKKV_ROUTE_ALLOWED_FA_5_11_17_23_ZERO;
    cfg_i4_only.allowed_quant_mask = TRIPI_MKKV_QUANT_MASK_INT4_G32;
    TriPiMkkvRouter *r_i4 = tripi_mkkv_router_create(&cfg_i4_only);
    fill_good_input(&in, cache, &b, &c_long, 1u, long_toks, 1024u, 128u);
    assert(tripi_mkkv_route_decide(r_i4, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_CACHE_MISS);
    tripi_mkkv_router_destroy(r_i4);

    /* Model fingerprint mismatch -> miss */
    TriPiMkkvRouteBackendCtx b_wrong_model = b;
    b_wrong_model.model_fp = "other-bolt-model-fp-v2";
    fill_good_input(&in, cache, &b_wrong_model, &c_long, 1u, long_toks, 1024u, 128u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_CACHE_MISS);

    /* Gemma-4 E2B (own_lim=15) -> unsupported model */
    TriPiMkkvRouteBackendCtx b_e2b = b;
    b_e2b.own_lim = 15;
    fill_good_input(&in, cache, &b_e2b, &c_long, 1u, long_toks, 1024u, 128u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL);

    /* Wrong global head_dim -> numeric/geom invalid (when page is stored under same ctx_compat) */
    TriPiMkkvRouteBackendCtx b_bad_hd = b;
    b_bad_hd.hd_glob = 256;
    fill_good_input(&in, cache, &b_bad_hd, &c_long, 1u, long_toks, 1024u, 128u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_NUMERIC_OR_GEOM_INVALID);

    /* Unproven partial scopes (DONOR_23_ONLY & FA_PLUS_22) remain strictly excluded! */
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_donor23",
                             "docs/donor23.md", "v1",
                             TRIPI_MKKV_SCOPE_DONOR_23_ONLY, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             short_toks, 256u) == TRIPI_MKKV_CACHE_OK);
    assert(put_verified_page(cache, &b, "tenant-alpha", "pg_fap22",
                             "docs/fap22.md", "v1",
                             TRIPI_MKKV_SCOPE_FA_PLUS_22, 3u,
                             TRIPI_MKKV_POS_ZERO_OFFSET_EXACT, 0,
                             short_toks, 256u) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvRouteDocCandidate c_d23 = { "docs/donor23.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &b, &c_d23, 1u, short_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv);
    TriPiMkkvRouteDocCandidate c_fp22 = { "docs/fap22.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &b, &c_fp22, 1u, short_toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv);

    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_fa_5_11_17_23_l23q8_restq4_auto_route\n");
}

static void build_generic_global_page(const uint16_t *lids, size_t n_layers, uint16_t hd,
                                      uint16_t n_kv_heads, uint32_t n_tokens, uint8_t qv2,
                                      uint8_t **out_blob, size_t *out_len) {
    assert(n_layers > 0u && n_layers <= TRIPI_MKKV_MAX_LAYERS);
    uint16_t hds[TRIPI_MKKV_MAX_LAYERS];
    uint8_t  qs[TRIPI_MKKV_MAX_LAYERS];
    const uint16_t *sk[TRIPI_MKKV_MAX_LAYERS];
    const uint16_t *sv[TRIPI_MKKV_MAX_LAYERS];
    size_t n_el = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)hd;
    uint16_t *kbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
    uint16_t *vbuf = (uint16_t *)calloc(n_el, sizeof(uint16_t));
    assert(kbuf && vbuf);
    for (size_t e = 0u; e < n_el; e++) {
        kbuf[e] = tripi_mkkv_f32_to_f16_bits((float)((int)(e % 9u) - 4) * 0.25f);
        vbuf[e] = tripi_mkkv_f32_to_f16_bits((float)((int)(e % 7u) - 3) * 0.25f);
    }
    for (size_t i = 0u; i < n_layers; i++) {
        hds[i] = hd;
        qs[i]  = qv2;
        sk[i]  = kbuf;
        sv[i]  = vbuf;
    }
    char err[256] = {0};
    assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
               lids, hds, n_layers, qs, n_kv_heads, n_tokens,
               sk, sv, out_blob, out_len, err, sizeof(err)) == 0);
    free(kbuf);
    free(vbuf);
}

static int put_verified_generic_global_page(TriPiMkkvCache *cache,
                                            const TriPiMkkvRouteBackendCtx *b,
                                            const char *tenant_id,
                                            const char *handle,
                                            const char *doc_id,
                                            const char *doc_rev,
                                            const uint16_t *lids,
                                            size_t n_layers,
                                            uint16_t hd,
                                            uint8_t qv2,
                                            const int32_t *prefix_toks,
                                            size_t n_prefix_toks) {
    uint8_t *blob = NULL;
    size_t blen = 0u;
    build_generic_global_page(lids, n_layers, hd, (uint16_t)b->n_kv_heads,
                              (uint32_t)n_prefix_toks, qv2, &blob, &blen);
    TriPiMkkvParsed mp;
    char err[256] = {0};
    assert(tripi_mkkv_parse(blob, blen, &mp, err, sizeof(err)) == 0);
    char psha[65];
    assert(tripi_mkkv_compute_token_prefix_sha256(prefix_toks, n_prefix_toks, psha) == 0);
    TriPiMkkvCtxCompatInput cci;
    memset(&cci, 0, sizeof(cci));
    cci.model_fp                 = b->model_fp;
    cci.tokenizer_fp             = b->tokenizer_fp;
    cci.adapter_digest           = b->adapter_digest;
    cci.template_id              = "gemma";
    cci.renderer_digest          = "rdr-v1";
    cci.enable_thinking          = false;
    cci.tenant_id                = tenant_id;
    cci.doc_id                   = doc_id;
    cci.doc_rev                  = doc_rev;
    cci.compatible_prefix_sha256 = psha;
    cci.pos_policy               = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
    cci.pos_offset               = 0;
    cci.kv_window                = b->kv_window;
    cci.global_kv_ring           = b->global_kv_ring;
    cci.rope_dim                 = b->rope_dim;
    cci.rope_base                = b->rope_base;
    tripi_mkkv_ctx_compat_bind_parsed(&cci, &mp);

    TriPiMkkvPutMeta meta;
    assert(tripi_mkkv_put_meta_set_server_verified(&meta, &cci) == 0);
    int rc = tripi_mkkv_cache_put_ex(cache, tenant_id, handle, blob, blen, &meta);
    free(blob);
    return rc;
}

static void test_scope8_over24l_auto_route_and_skip_numeric_scan(void) {
    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    assert((cfg.allowed_modes & TRIPI_MKKV_ROUTE_ALLOWED_GENERIC_GLOBAL_ZERO) != 0u);

    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 32u);
    assert(router && cache);

    int32_t toks[256 + 64];
    make_tokens(toks, 256u + 64u, 900);

    /* 1. Gemma-4 60L hybrid (own_lim=60, 10 global layers [5,11,..,59]) */
    TriPiMkkvRouteBackendCtx b60;
    fill_default_backend(&b60);
    b60.model_fp = "gemma4-60l-31b-v1";
    b60.n_kv_heads = 4;
    b60.hd_glob = 128;
    uint8_t is_swa60[60];
    uint16_t glids60[10];
    size_t gi = 0u;
    for (int l = 0; l < 60; l++) {
        is_swa60[l] = ((l % 6) == 5) ? 0u : 1u;
        if (is_swa60[l] == 0u) glids60[gi++] = (uint16_t)l;
    }
    tripi_mkkv_route_backend_set_global_layers(&b60, is_swa60, 60);
    assert(put_verified_generic_global_page(
               cache, &b60, "tenant-alpha", "g4_60l_pg", "docs/g60.md", "v1",
               glids60, 10u, 128u, 3u, toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate c60 = { "docs/g60.md", "v1", 8.5, true };
    TriPiMkkvRouteInput in;
    TriPiMkkvRouteDecision dec;
    fill_good_input(&in, cache, &b60, &c60, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv && dec.reason == TRIPI_MKKV_ROUTE_REASON_ROUTED);
    assert(dec.scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL);
    uint32_t good_crc = dec.page_ref->content_crc32;
    char good_sha[65];
    memcpy(good_sha, dec.page_ref->content_sha256, 65u);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    /* Confirm auto-router skipped full CPU numeric scan on immutable cache entry! */
    TriPiMkkvRouteStats st;
    tripi_mkkv_router_snapshot(router, &st);
    assert(st.numeric_scan_skipped_total == 1u);

    /* Request-level CRC32 & SHA-256 pins on auto-route: match succeeds, mismatch fails closed! */
    in.pins.has_expected_crc32 = true;
    in.pins.expected_crc32 = good_crc;
    in.pins.has_expected_sha256 = true;
    memcpy(in.pins.expected_sha256, good_sha, 65u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    in.pins.expected_crc32 = good_crc ^ 1u;
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_CTX_MISMATCH);
    memset(&in.pins, 0, sizeof(in.pins));

    /* 2. Pure-global 30-layer (>24L!) scope_id=8 page auto-routes cleanly */
    TriPiMkkvRouteBackendCtx b30_all;
    fill_default_backend(&b30_all);
    b30_all.model_fp = "gemma4-30l-allglob-v1";
    b30_all.n_kv_heads = 2;
    b30_all.hd_glob = 64;
    uint8_t is_swa30_all[30];
    uint16_t lids30_all[30];
    for (int l = 0; l < 30; l++) {
        is_swa30_all[l] = 0u;
        lids30_all[l] = (uint16_t)l;
    }
    tripi_mkkv_route_backend_set_global_layers(&b30_all, is_swa30_all, 30);
    assert(put_verified_generic_global_page(
               cache, &b30_all, "tenant-alpha", "g4_30l_all", "docs/g30all.md", "v1",
               lids30_all, 30u, 64u, 3u, toks, 256u) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvRouteDocCandidate c30 = { "docs/g30all.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &b30_all, &c30, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && dec.use_mkkv &&
           dec.scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL);
    assert(dec.page_ref->n_layers == 30u);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    /* 3. Partial scope_id=8 page missing layer 29 MUST fail closed! */
    assert(put_verified_generic_global_page(
               cache, &b30_all, "tenant-alpha", "g4_29l_partial", "docs/g30partial.md", "v1",
               lids30_all, 29u, 64u, 3u, toks, 256u) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvRouteDocCandidate c30p = { "docs/g30partial.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &b30_all, &c30p, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_APPROX_MODE_EXCLUDED);

    tripi_mkkv_router_snapshot(router, &st);
    assert(st.numeric_scan_skipped_total == 3u);
    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_scope8_over24l_auto_route_and_skip_numeric_scan\n");
}

static void test_fwht_opt_in_auto_route_and_mla_exclusion(void) {
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 16u);
    assert(cache != NULL);

    TriPiMkkvRouteBackendCtx b;
    fill_default_backend(&b);
    b.model_fp = "gemma4-fwht-route-v1";
    b.n_kv_heads = 2;
    b.hd_glob = 128;
    b.rope_dim = 64;
    uint8_t is_swa[8] = { 1, 1, 1, 0, 1, 1, 1, 0 };
    uint16_t glids[2] = { 3u, 7u };
    tripi_mkkv_route_backend_set_global_layers(&b, is_swa, 8);

    int32_t toks[256];
    for (int i = 0; i < 256; i++) toks[i] = 3000 + i;

    /* Put verified layer_quant_id=4 (k_int8_v_int4_g32_fwht) and 5 (k_int4_v_int4_g32_fwht) pages. */
    assert(put_verified_generic_global_page(
               cache, &b, "tenant-alpha", "fwht_q4_pg", "docs/fwht4.md", "v1",
               glids, 2u, 128u, 4u, toks, 256u) == TRIPI_MKKV_CACHE_OK);
    assert(put_verified_generic_global_page(
               cache, &b, "tenant-alpha", "fwht_q5_pg", "docs/fwht5.md", "v1",
               glids, 2u, 128u, 5u, toks, 256u) == TRIPI_MKKV_CACHE_OK);

    /* Default router config MUST NOT route FWHT pages (default allowed_quant_mask excludes IDs 4 & 5). */
    TriPiMkkvRouteConfig cfg_def;
    tripi_mkkv_route_config_default(&cfg_def);
    cfg_def.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *r_def = tripi_mkkv_router_create(&cfg_def);
    assert(r_def != NULL);
    TriPiMkkvRouteDocCandidate c4 = { "docs/fwht4.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    TriPiMkkvRouteDecision dec;
    fill_good_input(&in, cache, &b, &c4, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(r_def, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_CACHE_MISS);
    tripi_mkkv_router_destroy(r_def);

    /* Router configured with ONLY MLA bits MUST strip them (leaving allowed_quant_mask=0 -> reject). */
    TriPiMkkvRouteConfig cfg_mla_only;
    tripi_mkkv_route_config_default(&cfg_mla_only);
    cfg_mla_only.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    cfg_mla_only.allowed_quant_mask = (uint8_t)(TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT |
                                                TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT_B512);
    TriPiMkkvRouter *r_mla = tripi_mkkv_router_create(&cfg_mla_only);
    assert(r_mla != NULL);
    assert(tripi_mkkv_route_decide(r_mla, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL);
    tripi_mkkv_router_destroy(r_mla);

    /* Opt-in router config enabling 2-plane FWHT bits (MLA bits stripped, IDs 4 & 5 routed). */
    TriPiMkkvRouteConfig cfg_fwht;
    tripi_mkkv_route_config_default(&cfg_fwht);
    cfg_fwht.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    cfg_fwht.allowed_quant_mask = TRIPI_MKKV_QUANT_MASK_ALL;
    TriPiMkkvRouter *r_fwht = tripi_mkkv_router_create(&cfg_fwht);
    assert(r_fwht != NULL);

    assert(tripi_mkkv_route_decide(r_fwht, &in, &dec) == 0 && dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_ROUTED);
    assert(dec.page_ref->quant_mask == TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    TriPiMkkvRouteDocCandidate c5 = { "docs/fwht5.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &b, &c5, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(r_fwht, &in, &dec) == 0 && dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_ROUTED);
    assert(dec.page_ref->quant_mask == TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    /* Mixed legacy INT4 (id=3, bit 2 = 0x04) + FWHT ID 5 (bit 5 = 0x20) => quant_mask = 0x24! */
    {
        uint16_t *k_arr = (uint16_t *)calloc(256u * 2u * 128u, sizeof(uint16_t));
        uint16_t *v_arr = (uint16_t *)calloc(256u * 2u * 128u, sizeof(uint16_t));
        assert(k_arr != NULL && v_arr != NULL);
        for (size_t i = 0u; i < 256u * 2u * 128u; i++) {
            k_arr[i] = tripi_mkkv_f32_to_f16_bits(((float)((int)(i % 19u) - 9)) * 0.05f);
            v_arr[i] = tripi_mkkv_f32_to_f16_bits(((float)((int)(i % 17u) - 8)) * 0.05f);
        }
        const uint16_t *sk[2] = { k_arr, k_arr };
        const uint16_t *sv[2] = { v_arr, v_arr };
        const uint16_t hds[2] = { 128u, 128u };
        const uint8_t  lqs[2] = { 3u, 5u }; /* int4_g32 + k_int4_v_int4_g32_fwht => mask 0x24 */
        uint8_t *mblob = NULL;
        size_t mlen = 0u;
        char merr[256] = {0};
        assert(tripi_mkkv_encode_v2_generic_global_from_f16_layers(
                   glids, hds, 2u, lqs, 2u, 256u, sk, sv, &mblob, &mlen, merr, sizeof(merr)) == 0);
        TriPiMkkvParsed mmp;
        assert(tripi_mkkv_parse(mblob, mlen, &mmp, merr, sizeof(merr)) == 0);
        char psha[65];
        assert(tripi_mkkv_compute_token_prefix_sha256(toks, 256u, psha) == 0);
        TriPiMkkvCtxCompatInput cci;
        memset(&cci, 0, sizeof(cci));
        cci.model_fp                 = b.model_fp;
        cci.tokenizer_fp             = b.tokenizer_fp;
        cci.adapter_digest           = b.adapter_digest;
        cci.template_id              = "gemma";
        cci.renderer_digest          = "rdr-v1";
        cci.enable_thinking          = false;
        cci.tenant_id                = "tenant-alpha";
        cci.doc_id                   = "docs/fwht_mixed24.md";
        cci.doc_rev                  = "v1";
        cci.compatible_prefix_sha256 = psha;
        cci.pos_policy               = TRIPI_MKKV_POS_ZERO_OFFSET_EXACT;
        cci.pos_offset               = 0;
        cci.kv_window                = b.kv_window;
        cci.global_kv_ring           = b.global_kv_ring;
        cci.rope_dim                 = b.rope_dim;
        cci.rope_base                = b.rope_base;
        tripi_mkkv_ctx_compat_bind_parsed(&cci, &mmp);
        TriPiMkkvPutMeta pm;
        assert(tripi_mkkv_put_meta_set_server_verified(&pm, &cci) == 0);
        assert(tripi_mkkv_cache_put_ex(cache, "tenant-alpha", "fwht_mix24", mblob, mlen, &pm) == TRIPI_MKKV_CACHE_OK);
        free(mblob);
        free(v_arr);
        free(k_arr);

        TriPiMkkvRouteDocCandidate cmix = { "docs/fwht_mixed24.md", "v1", 9.0, true };
        fill_good_input(&in, cache, &b, &cmix, 1u, toks, 256u, 64u);
        assert(tripi_mkkv_route_decide(r_fwht, &in, &dec) == 0 && dec.use_mkkv &&
               dec.reason == TRIPI_MKKV_ROUTE_REASON_ROUTED);
        assert(dec.page_ref->quant_mask ==
               (uint8_t)(TRIPI_MKKV_QUANT_MASK_INT4_G32 | TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT));
        tripi_mkkv_cache_release(cache, dec.page_ref);
    }

    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_router_destroy(r_fwht);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_fwht_opt_in_auto_route_and_mla_exclusion\n");
}

static void test_muse_glimmer_scope8_route_and_hydrated_reuse(void) {
    TriPiEngineInfo muse, moe;
    memset(&muse, 0, sizeof(muse));
    memset(&moe, 0, sizeof(moe));
    muse.family = TRIPI_FAMILY_MOE;
    snprintf(muse.arch, sizeof(muse.arch), "muse-glimmer");
    muse.tmax = 4096;
    moe.family = TRIPI_FAMILY_MOE;
    snprintf(moe.arch, sizeof(moe.arch), "qwen3moe");
    moe.tmax = 4096;
    assert(tripi_engine_info_supports_mkkv(&muse));
    assert(!tripi_engine_info_supports_mkkv(&moe));
    assert(tripi_engine_info_mkkv_ring(&muse) == 4096);

    TriPiMkkvRouteConfig cfg;
    tripi_mkkv_route_config_default(&cfg);
    cfg.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    TriPiMkkvRouter *router = tripi_mkkv_router_create(&cfg);
    TriPiMkkvCache *cache = tripi_mkkv_cache_create(64u * 1024u * 1024u, 32u);
    assert(router && cache);
    assert(tripi_mkkv_cache_set_model(cache, "muse-glimmer-fp-v1", NULL) == 0);

    int32_t toks[256 + 64];
    make_tokens(toks, 256u + 64u, 42);

    TriPiMkkvRouteBackendCtx bmuse;
    fill_default_backend(&bmuse);
    bmuse.family = TRIPI_FAMILY_MOE;
    bmuse.model_fp = "muse-glimmer-fp-v1";
    bmuse.tokenizer_fp = "muse-inkling2-tok-v1";
    bmuse.own_lim = 8;
    bmuse.n_kv_heads = 2;
    bmuse.hd_swa = 128;
    bmuse.hd_glob = 128;
    bmuse.local_kv_ring = 2048;
    bmuse.global_kv_ring = 4096;
    bmuse.kv_window = 0;
    bmuse.tmax = 4096;
    bmuse.rope_dim = 0;
    bmuse.rope_base = 0.0;
    uint8_t is_swa[8];
    uint16_t glids[2];
    size_t gi = 0u;
    for (int l = 0; l < 8; l++) {
        is_swa[l] = ((l % 4) != 3) ? 1u : 0u;
        if (is_swa[l] == 0u) glids[gi++] = (uint16_t)l;
    }
    tripi_mkkv_route_backend_set_global_layers(&bmuse, is_swa, 8);
    assert(put_verified_generic_global_page(
               cache, &bmuse, "tenant-alpha", "muse_pg", "docs/muse.md", "v1",
               glids, 2u, 128u, 3u, toks, 256u) == TRIPI_MKKV_CACHE_OK);

    TriPiMkkvRouteDocCandidate cm = { "docs/muse.md", "v1", 9.0, true };
    TriPiMkkvRouteInput in;
    TriPiMkkvRouteDecision dec;
    fill_good_input(&in, cache, &bmuse, &cm, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0);
    assert(dec.use_mkkv && dec.reason == TRIPI_MKKV_ROUTE_REASON_ROUTED);
    assert(dec.scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL);
    assert(dec.page_ref != NULL);

    /* Hydrated FP16 cache reuse: MongrelKV v1.2.0 requires finite rope_base > 1.0
     * even for NoPE (rope_dim=0, delta_pos=0); first miss hydrates, second lookup hits. */
    TriPiMkkvHydratedPage *hyd1 = NULL;
    TriPiMkkvHydratedPage *hyd2 = NULL;
    bool hit1 = true, hit2 = false;
    char herr[256] = {0};
    assert(tripi_mkkv_cache_get_or_hydrate_entry(
               cache, dec.page_ref, 0, 0, 0, 0.0, NULL, &hyd1, &hit1, herr, sizeof(herr)) != 0);
    assert(hyd1 == NULL);
    assert(tripi_mkkv_cache_get_or_hydrate_entry(
               cache, dec.page_ref, 0, 0, 0, 10000.0, NULL, &hyd1, &hit1, herr, sizeof(herr)) == 0);
    assert(hyd1 != NULL && !hit1 && hyd1->scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL && !hyd1->has_local);
    assert(tripi_mkkv_cache_get_or_hydrate_entry(
               cache, dec.page_ref, 0, 0, 0, 10000.0, NULL, &hyd2, &hit2, herr, sizeof(herr)) == 0);
    assert(hyd2 != NULL && hit2);
    tripi_mkkv_cache_hydrated_release(cache, hyd1);
    tripi_mkkv_cache_hydrated_release(cache, hyd2);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    /* MongrelKV v1.2.0/v1.3.0 FWHT (IDs 4 & 5) opt-in auto-routing & hydration for Muse Glimmer. */
    assert(put_verified_generic_global_page(
               cache, &bmuse, "tenant-alpha", "muse_fwht4", "docs/muse_fwht4.md", "v1",
               glids, 2u, 128u, 4u, toks, 256u) == TRIPI_MKKV_CACHE_OK);
    assert(put_verified_generic_global_page(
               cache, &bmuse, "tenant-alpha", "muse_fwht5", "docs/muse_fwht5.md", "v1",
               glids, 2u, 128u, 5u, toks, 256u) == TRIPI_MKKV_CACHE_OK);
    TriPiMkkvRouteConfig cfg_fwht;
    tripi_mkkv_route_config_default(&cfg_fwht);
    cfg_fwht.mode = TRIPI_MKKV_ROUTE_MODE_ON;
    cfg_fwht.allowed_quant_mask = TRIPI_MKKV_QUANT_MASK_ALL;
    TriPiMkkvRouter *r_fwht = tripi_mkkv_router_create(&cfg_fwht);
    assert(r_fwht != NULL);
    TriPiMkkvRouteDocCandidate cf4 = { "docs/muse_fwht4.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &bmuse, &cf4, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(r_fwht, &in, &dec) == 0 && dec.use_mkkv &&
           dec.scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL &&
           dec.page_ref->quant_mask == TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT);
    hyd1 = NULL; hit1 = true;
    assert(tripi_mkkv_cache_get_or_hydrate_entry(
               cache, dec.page_ref, 0, 0, 0, 10000.0, NULL, &hyd1, &hit1, herr, sizeof(herr)) == 0);
    assert(hyd1 != NULL && !hit1 && hyd1->layers[0].quant == TRIPI_MKKV_QUANT_K_INT8_V_INT4_G32_FWHT);
    tripi_mkkv_cache_hydrated_release(cache, hyd1);
    tripi_mkkv_cache_release(cache, dec.page_ref);

    TriPiMkkvRouteDocCandidate cf5 = { "docs/muse_fwht5.md", "v1", 9.0, true };
    fill_good_input(&in, cache, &bmuse, &cf5, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(r_fwht, &in, &dec) == 0 && dec.use_mkkv &&
           dec.scope_id == TRIPI_MKKV_SCOPE_GENERIC_GLOBAL &&
           dec.page_ref->quant_mask == TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT);
    hyd1 = NULL; hit1 = true;
    assert(tripi_mkkv_cache_get_or_hydrate_entry(
               cache, dec.page_ref, 0, 0, 0, 10000.0, NULL, &hyd1, &hit1, herr, sizeof(herr)) == 0);
    assert(hyd1 != NULL && !hit1 && hyd1->layers[0].quant == TRIPI_MKKV_QUANT_K_INT4_V_INT4_G32_FWHT);
    tripi_mkkv_cache_hydrated_release(cache, hyd1);
    tripi_mkkv_cache_release(cache, dec.page_ref);
    tripi_mkkv_router_destroy(r_fwht);

    /* Non-Muse MoE geometry without a generic-global mask stays unsupported. */
    TriPiMkkvRouteBackendCtx bmoe;
    fill_default_backend(&bmoe);
    bmoe.family = TRIPI_FAMILY_MOE;
    bmoe.model_fp = "qwen3moe-fp-v1";
    bmoe.expected_global_layer_mask = 0ULL;
    bmoe.own_lim = 8;
    fill_good_input(&in, cache, &bmoe, &cm, 1u, toks, 256u, 64u);
    assert(tripi_mkkv_route_decide(router, &in, &dec) == 0 && !dec.use_mkkv &&
           dec.reason == TRIPI_MKKV_ROUTE_REASON_UNSUPPORTED_MODEL);

    assert(tripi_mkkv_cache_active_refs(cache) == 0u);
    tripi_mkkv_router_destroy(router);
    tripi_mkkv_cache_destroy(cache);
    printf("[PASS] test_muse_glimmer_scope8_route_and_hydrated_reuse\n");
}

int main(void) {
    test_opt_in_off_default();
    test_shadow_mode_vs_r5();
    test_provenance_and_auth_isolation();
    test_approximate_mode_exclusion();
    test_checked_overflow_and_capacity_bounds();
    test_exclusions_and_exact_history();
    test_opportunity_cost_fallback();
    test_lifecycle_release_and_reset_guard();
    test_tsan_concurrent_stress();
    test_r5_probe_dry_run();
    test_fa_5_11_17_23_l23q8_restq4_auto_route();
    test_scope8_over24l_auto_route_and_skip_numeric_scan();
    test_fwht_opt_in_auto_route_and_mla_exclusion();
    test_muse_glimmer_scope8_route_and_hydrated_reuse();
    printf("ALL test_mkkv_route_unit tests PASSED!\n");
    return 0;
}
