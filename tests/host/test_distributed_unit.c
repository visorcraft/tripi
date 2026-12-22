/*
 * test_distributed_unit.c - Host sanitizer (ASan+UBSan+LSan & TSan) unit tests
 *                           for Phase 10 X5 cross-board checkpoint transfer
 *                           manifest (TCXT0001), constant-time HMAC-SHA256 peer
 *                           authentication, replay generation guard, and
 *                           transfer-vs-recompute economics calculator.
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_ckpt_transfer.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
        g_tests_failed++; \
        return; \
    } \
} while (0)

#define RUN_TEST(fn) do { \
    int _before = g_tests_failed; \
    g_tests_run++; \
    fn(); \
    if (g_tests_failed == _before) { \
        printf("  [PASS] %s\n", #fn); \
    } else { \
        printf("  [FAIL] %s\n", #fn); \
    } \
} while (0)

/* ---- Shared fixture builders ---- */

static const uint8_t k_peer_secret[32] = {
    0x41, 0x72, 0x9b, 0x0c, 0x55, 0xe8, 0x13, 0x6f,
    0x20, 0xa4, 0xde, 0x77, 0x89, 0x01, 0xbc, 0x34,
    0xf2, 0x66, 0x19, 0x8a, 0xc3, 0x51, 0x0e, 0x9d,
    0x7b, 0x22, 0x48, 0xe1, 0x3f, 0x95, 0x0a, 0xd6
};

static const uint8_t k_wrong_secret[32] = {
    0x99, 0x72, 0x9b, 0x0c, 0x55, 0xe8, 0x13, 0x6f,
    0x20, 0xa4, 0xde, 0x77, 0x89, 0x01, 0xbc, 0x34,
    0xf2, 0x66, 0x19, 0x8a, 0xc3, 0x51, 0x0e, 0x9d,
    0x7b, 0x22, 0x48, 0xe1, 0x3f, 0x95, 0x0a, 0xd6
};

static void make_test_kv_cfg(TriPiKvAllocConfig *alloc, TriPiKvSlotProfile *prof) {
    memset(alloc, 0, sizeof(*alloc));
    snprintf(alloc->model_id, sizeof(alloc->model_id), "qwen35-9b-hybrid");
    alloc->n_layers = 32u;
    alloc->n_swa_layers = 0u;
    alloc->kv_heads = 4u;
    alloc->head_dim = 256u;
    alloc->supported_codec_mask = TRIPI_KV_CODEC_BIT_ALL;
    alloc->max_tmax = 8192u;
    alloc->recurrent_state_bytes = 512u;
    alloc->fixed_graph_restricted = false;

    memset(prof, 0, sizeof(*prof));
    snprintf(prof->name, sizeof(prof->name), "q8_4k");
    prof->codec = TRIPI_KV_CODEC_Q8_0;
    prof->tmax = 4096u;
    prof->swa_window = 0u;
    prof->sink_tokens = 4u;
    prof->recent_bf16_cap = 0u;
    prof->layout_flags = TRIPI_KV_LAYOUT_FLAG_NONE;
    prof->layout_version = TRIPI_KV_PROFILE_LAYOUT_VERSION;
}

typedef struct {
    TriPiKvAllocConfig        alloc;
    TriPiKvSlotProfile        prof;
    TriPiCkptTransferManifest manifest;
    TriPiCkptTransferExpect   expect;
    int32_t                   tokens[16];
    uint8_t                   payload[1024 + 128 + 512]; /* kv + aux + recurrent */
    char                      model_hex[TRIPI_SHA256_HEX];
    char                      tok_hex[TRIPI_SHA256_HEX];
    char                      adapter_hex[TRIPI_SHA256_HEX];
    char                      aux_hex[TRIPI_SHA256_HEX];
    char                      rec_hex[TRIPI_SHA256_HEX];
} TransferFixture;

static void build_valid_fixture(TransferFixture *fx) {
    memset(fx, 0, sizeof(*fx));
    make_test_kv_cfg(&fx->alloc, &fx->prof);

    for (uint32_t i = 0u; i < 16u; i++) {
        fx->tokens[i] = (int32_t)(1000u + i * 17u);
    }
    for (size_t i = 0u; i < sizeof(fx->payload); i++) {
        fx->payload[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    }

    tripi_sha256_bytes_hex("model:qwen35-9b-q4km-v1", 23u, fx->model_hex);
    tripi_sha256_bytes_hex("tokenizer:qwen35-bpe-v1", 23u, fx->tok_hex);

    TriPiCkptAdapterEntry adapters[2];
    memset(adapters, 0, sizeof(adapters));
    tripi_sha256_bytes_hex("lora:code-v1", 12u, adapters[0].adapter_sha256);
    adapters[0].scale = 0.5f;
    tripi_sha256_bytes_hex("lora:tool-v2", 12u, adapters[1].adapter_sha256);
    adapters[1].scale = 1.0f;
    (void)tripi_ckpt_transfer_adapter_digest(adapters, 2u, fx->adapter_hex);

    tripi_sha256_bytes_hex(fx->payload + 1024u, 128u, fx->aux_hex);
    tripi_sha256_bytes_hex(fx->payload + 1024u + 128u, 512u, fx->rec_hex);

    tripi_ckpt_transfer_manifest_init(&fx->manifest);
    fx->manifest.flags = TRIPI_CKPT_FLAG_HAS_ADAPTERS |
                         TRIPI_CKPT_FLAG_HAS_AUX_STATE |
                         TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE;
    fx->manifest.state_complete = true;
    memcpy(fx->manifest.model_sha256, fx->model_hex, TRIPI_SHA256_HEX);
    memcpy(fx->manifest.tokenizer_sha256, fx->tok_hex, TRIPI_SHA256_HEX);
    memcpy(fx->manifest.adapter_sha256, fx->adapter_hex, TRIPI_SHA256_HEX);
    (void)tripi_ckpt_transfer_bind_kv_profile(&fx->manifest, &fx->alloc, &fx->prof, 16u);
    (void)tripi_ckpt_transfer_hash_tokens(fx->tokens, 16u, fx->manifest.prefix_tokens_sha256);
    memcpy(fx->manifest.aux_state_sha256, fx->aux_hex, TRIPI_SHA256_HEX);
    memcpy(fx->manifest.recurrent_state_sha256, fx->rec_hex, TRIPI_SHA256_HEX);
    fx->manifest.kv_payload_bytes = 1024u;
    fx->manifest.aux_state_bytes = 128u;
    fx->manifest.recurrent_state_bytes = 512u;
    tripi_sha256_bytes_hex(fx->payload, sizeof(fx->payload), fx->manifest.payload_sha256);
    snprintf(fx->manifest.tenant_id, sizeof(fx->manifest.tenant_id), "tenant-alpha");
    snprintf(fx->manifest.source_peer_id, sizeof(fx->manifest.source_peer_id), "cix-p1-board-01");
    fx->manifest.created_unix_ms = 1766400000000ULL;
    fx->manifest.generation = 7ULL;
    fx->manifest.page_id = 42ULL;

    char err[256];
    int rc = tripi_ckpt_transfer_sign(&fx->manifest, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err));
    if (rc != TRIPI_CKPT_XFER_OK) {
        fprintf(stderr, "fixture sign failed: %s\n", err);
    }

    fx->expect.expected_model_sha256 = fx->model_hex;
    fx->expect.expected_tokenizer_sha256 = fx->tok_hex;
    fx->expect.expected_adapter_sha256 = fx->adapter_hex;
    fx->expect.dst_alloc = &fx->alloc;
    fx->expect.dst_profile = &fx->prof;
    fx->expect.expected_prefix_tokens = fx->tokens;
    fx->expect.expected_n_tokens = 16u;
    fx->expect.expected_aux_state_sha256 = fx->aux_hex;
    fx->expect.expected_recurrent_state_sha256 = fx->rec_hex;
    fx->expect.expected_tenant_id = "tenant-alpha";
    fx->expect.require_tenant_match = true;
    fx->expect.expected_source_peer_id = "cix-p1-board-01";
    fx->expect.min_generation = 5ULL;
    fx->expect.now_unix_ms = 1766400005000ULL;
    fx->expect.max_age_ms = 60000ULL;
    fx->expect.max_future_skew_ms = 5000ULL;
}

/* ---- 1. RFC 4231 HMAC-SHA256 & Constant-Time Compare ---- */

static void test_hmac_sha256_rfc4231(void) {
    char hex[TRIPI_SHA256_HEX];

    /* Test Case 1 */
    uint8_t key1[20];
    memset(key1, 0x0b, sizeof(key1));
    CHECK(tripi_ckpt_hmac_sha256_hex(key1, sizeof(key1), "Hi There", 8u, hex) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(hex, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7") == 0);

    /* Test Case 2 */
    CHECK(tripi_ckpt_hmac_sha256_hex((const uint8_t *)"Jefe", 4u,
                                     "what do ya want for nothing?", 28u, hex) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(hex, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843") == 0);

    /* Test Case 3 */
    uint8_t key3[20], data3[50];
    memset(key3, 0xaa, sizeof(key3));
    memset(data3, 0xdd, sizeof(data3));
    CHECK(tripi_ckpt_hmac_sha256_hex(key3, sizeof(key3), data3, sizeof(data3), hex) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(hex, "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe") == 0);

    /* Test Case 4 */
    uint8_t key4[25], data4[50];
    for (size_t i = 0u; i < sizeof(key4); i++) key4[i] = (uint8_t)(i + 1u);
    memset(data4, 0xcd, sizeof(data4));
    CHECK(tripi_ckpt_hmac_sha256_hex(key4, sizeof(key4), data4, sizeof(data4), hex) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(hex, "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b") == 0);

    /* Test Case 6: key > 64 bytes (131 bytes of 0xaa) */
    uint8_t key6[131];
    memset(key6, 0xaa, sizeof(key6));
    const char *msg6 = "Test Using Larger Than Block-Size Key - Hash Key First";
    CHECK(tripi_ckpt_hmac_sha256_hex(key6, sizeof(key6), msg6, strlen(msg6), hex) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(hex, "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54") == 0);

    /* Constant-time comparison checks */
    CHECK(tripi_ckpt_ct_eq("abcdef", "abcdef", 6u));
    CHECK(!tripi_ckpt_ct_eq("abcdef", "abcdeg", 6u));
    CHECK(!tripi_ckpt_ct_eq("abcdef", "bbcdef", 6u));
    CHECK(tripi_ckpt_ct_eq(NULL, NULL, 0u));
    CHECK(!tripi_ckpt_ct_eq(NULL, "a", 1u));
}

/* ---- 2. Manifest Round-Trip & Full Verification ---- */

static void test_manifest_roundtrip_and_verify(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);

    char err[256];
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_OK);

    /* Buffer-too-small query returns exact needed length */
    size_t need_len = 0u;
    char tiny[32];
    CHECK(tripi_ckpt_transfer_to_json(&fx.manifest, tiny, sizeof(tiny), &need_len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_BUFFER_TOO_SMALL);
    CHECK(need_len > sizeof(tiny) && need_len < 8192u);

    /* Full JSON round-trip */
    char json_buf[8192];
    size_t written = 0u;
    CHECK(tripi_ckpt_transfer_to_json(&fx.manifest, json_buf, sizeof(json_buf), &written, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(written == need_len);

    TriPiCkptTransferManifest decoded;
    CHECK(tripi_ckpt_transfer_from_json(json_buf, written, &decoded, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);

    CHECK(strcmp(decoded.magic, TRIPI_CKPT_XFER_MAGIC) == 0);
    CHECK(decoded.format_version == TRIPI_CKPT_XFER_VERSION);
    CHECK(decoded.flags == fx.manifest.flags);
    CHECK(decoded.state_complete == true);
    CHECK(decoded.n_tokens == fx.manifest.n_tokens);
    CHECK(decoded.kv_layout.codec == fx.manifest.kv_layout.codec);
    CHECK(decoded.kv_layout.tmax == fx.manifest.kv_layout.tmax);
    CHECK(decoded.generation == fx.manifest.generation);
    CHECK(decoded.page_id == fx.manifest.page_id);
    CHECK(strcmp(decoded.tenant_id, fx.manifest.tenant_id) == 0);
    CHECK(strcmp(decoded.hmac_sha256, fx.manifest.hmac_sha256) == 0);

    CHECK(tripi_ckpt_transfer_verify(&decoded, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
}

/* ---- 3. HMAC Authentication, Tamper & Forged Peer Rejection ---- */

static void test_hmac_tamper_and_forged_peer_rejection(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);
    char err[256];

    /* Wrong shared secret */
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_wrong_secret, sizeof(k_wrong_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUTH_FAILED);

    /* Short/weak secret rejected */
    CHECK(tripi_ckpt_transfer_sign(&fx.manifest, k_peer_secret, 8u, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INVALID);
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, 8u, &fx.expect, NULL, 0u,
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INVALID);

    /* Flip 1 nibble in HMAC */
    TriPiCkptTransferManifest m = fx.manifest;
    m.hmac_sha256[0] = (m.hmac_sha256[0] == 'a') ? 'b' : 'a';
    CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUTH_FAILED);

    /* Tamper generation after signing */
    m = fx.manifest;
    m.generation += 1ULL;
    CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUTH_FAILED);

    /* Tamper tenant_id after signing */
    m = fx.manifest;
    snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-evil");
    CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUTH_FAILED);

    /* Tamper kv_layout.sink_tokens after signing */
    m = fx.manifest;
    m.kv_layout.sink_tokens = 8u;
    CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUTH_FAILED);

    /* Tamper payload byte while keeping manifest intact */
    uint8_t bad_payload[sizeof(fx.payload)];
    memcpy(bad_payload, fx.payload, sizeof(bad_payload));
    bad_payload[500] ^= 0x01u;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, bad_payload, sizeof(bad_payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH);

    /* Truncated payload length */
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload) - 1u,
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_PAYLOAD_HASH_MISMATCH);

    /* Valid HMAC from untrusted source_peer_id */
    m = fx.manifest;
    snprintf(m.source_peer_id, sizeof(m.source_peer_id), "rogue-peer-99");
    CHECK(tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_PEER_UNTRUSTED);
}

/* ---- 4. Live Device / Vulkan / AIPU / VPU Pointer Prohibition ---- */

static void test_forbidden_device_pointer_flags(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);
    char err[256];
    char json_buf[8192];
    size_t len = 0u;

    const uint32_t bad_flags[4] = {
        TRIPI_CKPT_FLAG_LIVE_DEVICE_PTR,
        TRIPI_CKPT_FLAG_LIVE_VULKAN_HANDLE,
        TRIPI_CKPT_FLAG_LIVE_AIPU_HANDLE,
        TRIPI_CKPT_FLAG_LIVE_VPU_HANDLE
    };

    for (size_t i = 0u; i < 4u; i++) {
        TriPiCkptTransferManifest m = fx.manifest;
        m.flags |= bad_flags[i];
        CHECK(tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN);
        CHECK(tripi_ckpt_transfer_to_json(&m, json_buf, sizeof(json_buf), &len, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN);
        CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                         &fx.expect, fx.payload, sizeof(fx.payload),
                                         err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN);
    }

    /* Unknown flag bit rejected fail-closed */
    TriPiCkptTransferManifest unk = fx.manifest;
    unk.flags |= (1u << 12);
    CHECK(tripi_ckpt_transfer_sign(&unk, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_UNKNOWN_FLAGS);

    /* JSON carrying forbidden flag value (1<<16 = 65536) rejected on parse */
    CHECK(tripi_ckpt_transfer_to_json(&fx.manifest, json_buf, sizeof(json_buf), &len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    char *flags_pos = strstr(json_buf, "\"flags\":");
    CHECK(flags_pos != NULL);
    char bad_json[8400];
    size_t prefix_len = (size_t)(flags_pos - json_buf);
    const char *after_comma = strchr(flags_pos, ',');
    CHECK(after_comma != NULL);
    snprintf(bad_json, sizeof(bad_json), "%.*s\"flags\":%u%s",
             (int)prefix_len, json_buf, (unsigned)(fx.manifest.flags | TRIPI_CKPT_FLAG_LIVE_DEVICE_PTR),
             after_comma);
    TriPiCkptTransferManifest parsed;
    CHECK(tripi_ckpt_transfer_from_json(bad_json, strlen(bad_json), &parsed, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN);

    /* JSON carrying explicit forbidden "live_device_ptr" key rejected */
    snprintf(bad_json, sizeof(bad_json), "{\"live_device_ptr\":\"0xdeadbeef\"}");
    CHECK(tripi_ckpt_transfer_from_json(bad_json, strlen(bad_json), &parsed, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_DEVICE_PTR_FORBIDDEN);
}

/* ---- 5. Incomplete State Fail-Closed ---- */

static void test_incomplete_state_fail_closed(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);
    char err[256];
    char json_buf[8192];
    size_t len = 0u;

    /* Direct state_complete = false rejected everywhere */
    TriPiCkptTransferManifest inc = fx.manifest;
    inc.state_complete = false;
    CHECK(tripi_ckpt_transfer_sign(&inc, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE);
    CHECK(tripi_ckpt_transfer_to_json(&inc, json_buf, sizeof(json_buf), &len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE);
    CHECK(tripi_ckpt_transfer_verify(&inc, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE);

    /* JSON with state_complete:false rejected on parse */
    CHECK(tripi_ckpt_transfer_to_json(&fx.manifest, json_buf, sizeof(json_buf), &len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    char *sc_pos = strstr(json_buf, "\"state_complete\":true");
    CHECK(sc_pos != NULL);
    char bad_json[8400];
    snprintf(bad_json, sizeof(bad_json), "%.*s\"state_complete\":false%s",
             (int)(sc_pos - json_buf), json_buf, sc_pos + strlen("\"state_complete\":true"));
    TriPiCkptTransferManifest parsed;
    CHECK(tripi_ckpt_transfer_from_json(bad_json, strlen(bad_json), &parsed, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE);

    /* Destination requires recurrent_state_bytes > 0, but checkpoint omitted recurrent state */
    TriPiCkptTransferManifest no_rec = fx.manifest;
    no_rec.flags &= ~TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE;
    no_rec.recurrent_state_bytes = 0u;
    tripi_ckpt_transfer_empty_state_digest(no_rec.recurrent_state_sha256);
    tripi_sha256_bytes_hex(fx.payload, 1024u + 128u, no_rec.payload_sha256);
    CHECK(tripi_ckpt_transfer_sign(&no_rec, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_verify(&no_rec, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, 1024u + 128u,
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE);
}

/* ---- 6. Semantic Mismatch Rejections (Model/Tok/Adapter/KV/Prefix/Aux/Tenant/Stale) ---- */

static void test_semantic_mismatch_rejections(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);
    char err[256];
    char alt_hex[TRIPI_SHA256_HEX];

    /* Model mismatch */
    TriPiCkptTransferExpect exp = fx.expect;
    tripi_sha256_bytes_hex("model:other-model", 17u, alt_hex);
    exp.expected_model_sha256 = alt_hex;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_MODEL_MISMATCH);

    /* Tokenizer mismatch */
    exp = fx.expect;
    tripi_sha256_bytes_hex("tokenizer:other-bpe", 19u, alt_hex);
    exp.expected_tokenizer_sha256 = alt_hex;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_TOKENIZER_MISMATCH);

    /* Adapter composition mismatch (scale or order changed) */
    TriPiCkptAdapterEntry diff_adapters[2];
    memset(diff_adapters, 0, sizeof(diff_adapters));
    tripi_sha256_bytes_hex("lora:code-v1", 12u, diff_adapters[0].adapter_sha256);
    diff_adapters[0].scale = 0.75f; /* altered scale */
    tripi_sha256_bytes_hex("lora:tool-v2", 12u, diff_adapters[1].adapter_sha256);
    diff_adapters[1].scale = 1.0f;
    CHECK(tripi_ckpt_transfer_adapter_digest(diff_adapters, 2u, alt_hex) == TRIPI_CKPT_XFER_OK);
    exp = fx.expect;
    exp.expected_adapter_sha256 = alt_hex;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_ADAPTER_MISMATCH);

    /* KV layout mismatch: codec F16 vs Q8_0 */
    TriPiKvSlotProfile diff_prof = fx.prof;
    diff_prof.codec = TRIPI_KV_CODEC_F16;
    exp = fx.expect;
    exp.dst_profile = &diff_prof;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH);

    /* KV layout mismatch: window / sink difference */
    diff_prof = fx.prof;
    diff_prof.swa_window = 1024u;
    exp = fx.expect;
    exp.dst_profile = &diff_prof;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH);

    /* KV layout mismatch: fixed-graph restricted board vs dynamic checkpoint */
    TriPiKvAllocConfig fixed_alloc = fx.alloc;
    fixed_alloc.fixed_graph_restricted = true;
    fixed_alloc.fixed_graph_flags = TRIPI_KV_FIXED_GRAPH_RING;
    fixed_alloc.fixed_profile = fx.prof;
    exp = fx.expect;
    exp.dst_alloc = &fixed_alloc;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_KV_LAYOUT_MISMATCH);

    /* Exact token prefix mismatch */
    int32_t bad_tokens[16];
    memcpy(bad_tokens, fx.tokens, sizeof(bad_tokens));
    bad_tokens[15] += 1;
    exp = fx.expect;
    exp.expected_prefix_tokens = bad_tokens;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH);

    /* Prefix length mismatch */
    exp = fx.expect;
    exp.expected_n_tokens = 15u;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_PREFIX_MISMATCH);

    /* Auxiliary state hash mismatch */
    exp = fx.expect;
    tripi_sha256_bytes_hex("aux:mismatch", 12u, alt_hex);
    exp.expected_aux_state_sha256 = alt_hex;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH);

    /* Recurrent state hash mismatch */
    exp = fx.expect;
    tripi_sha256_bytes_hex("rec:mismatch", 12u, alt_hex);
    exp.expected_recurrent_state_sha256 = alt_hex;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUX_RECURRENT_MISMATCH);

    /* Tenant mismatch */
    exp = fx.expect;
    exp.expected_tenant_id = "tenant-beta";
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_TENANT_MISMATCH);

    /* Stale generation */
    exp = fx.expect;
    exp.min_generation = 8ULL;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_STALE_GENERATION);

    /* Expired TTL */
    exp = fx.expect;
    exp.now_unix_ms = fx.manifest.created_unix_ms + 120000ULL;
    exp.max_age_ms = 60000ULL;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_STALE_GENERATION);

    /* Excessive future clock skew */
    exp = fx.expect;
    exp.now_unix_ms = fx.manifest.created_unix_ms - 30000ULL;
    exp.max_future_skew_ms = 5000ULL;
    CHECK(tripi_ckpt_transfer_verify(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_STALE_GENERATION);
}

/* ---- 7. Strict JSON Validation Rejections ---- */

static void test_strict_json_rejections(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);
    char json_buf[8192];
    size_t len = 0u;
    char err[256];
    TriPiCkptTransferManifest out;

    CHECK(tripi_ckpt_transfer_to_json(&fx.manifest, json_buf, sizeof(json_buf), &len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);

    /* Wrong magic TCXT0002 */
    char bad[8400];
    memcpy(bad, json_buf, len + 1u);
    char *mp = strstr(bad, "TCXT0001");
    CHECK(mp != NULL);
    mp[7] = '2';
    CHECK(tripi_ckpt_transfer_from_json(bad, strlen(bad), &out, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_MAGIC_OR_VERSION);

    /* Trailing garbage */
    snprintf(bad, sizeof(bad), "%s garbage", json_buf);
    CHECK(tripi_ckpt_transfer_from_json(bad, strlen(bad), &out, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INVALID);

    /* Unknown root key */
    snprintf(bad, sizeof(bad), "%.*s,\"extra_key\":1}", (int)(len - 1u), json_buf);
    CHECK(tripi_ckpt_transfer_from_json(bad, strlen(bad), &out, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INVALID);

    /* Duplicate key */
    snprintf(bad, sizeof(bad), "%.*s,\"generation\":99}", (int)(len - 1u), json_buf);
    CHECK(tripi_ckpt_transfer_from_json(bad, strlen(bad), &out, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INVALID);

    /* Non-object JSON */
    CHECK(tripi_ckpt_transfer_from_json("[]", 2u, &out, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_INVALID);
}

/* ---- 8. Transfer-vs-Recompute Economics Break-Even Math ---- */

static void test_transfer_economics_math(void) {
    char err[256];
    TriPiCkptEconomicsInput in;
    TriPiCkptEconomicsResult out;

    /* Exact closed-form verification:
     *   bpt = 50,000 B/tok, link = 250 MB/s (250,000 B/ms -> c_xfer = 0.2 ms/tok)
     *   prefill = 100 tok/s (c_recomp = 10.0 ms/tok)
     *   rtt = 2.0 ms, serdes = 47.0 ms, fixed_state = 0
     *   Parity break-even: 49.0 / (10.0 - 0.2) = 5.0 tokens
     *   15%-margin break-even: 49.0 / (8.5 - 0.2) = 49.0 / 8.3 tokens
     */
    memset(&in, 0, sizeof(in));
    in.bytes_per_token = 50000.0;
    in.prefix_tokens = 100u;
    in.link_bandwidth_mbps = 250.0;
    in.rtt_handshake_ms = 2.0;
    in.serdes_ms = 47.0;
    in.target_prefill_tps = 100.0;
    in.transfer_win_margin = 0.15;
    in.state_complete = true;
    in.kv_layout_compatible = true;
    in.replica_has_warm_prefix = false;

    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(out.can_break_even == true);
    CHECK(out.can_break_even_with_margin == true);
    CHECK(fabs(out.breakeven_prefix_tokens - 5.0) < 1e-9);
    CHECK(fabs(out.margin_breakeven_tokens - (49.0 / 8.3)) < 1e-9);
    CHECK(fabs(out.wire_transfer_ms - 20.0) < 1e-9);
    CHECK(fabs(out.total_transfer_ms - 69.0) < 1e-9);
    CHECK(fabs(out.local_recompute_ms - 1000.0) < 1e-9);
    CHECK(out.decision == TRIPI_CKPT_DECISION_TRANSFER);
    CHECK(out.prefer_independent_replicas == false);

    /* Below break-even (short prefix = 4 tokens): RECOMPUTE_LOCAL */
    in.prefix_tokens = 4u;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(out.decision == TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL);
    CHECK(out.prefer_independent_replicas == true);

    /* Warm replica locality hit: always INDEPENDENT_REPLICA */
    in.prefix_tokens = 4096u;
    in.replica_has_warm_prefix = true;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(out.decision == TRIPI_CKPT_DECISION_INDEPENDENT_REPLICA);
    CHECK(out.prefer_independent_replicas == true);

    /* Incomplete state disables cross-board transfer: RECOMPUTE_LOCAL */
    in.replica_has_warm_prefix = false;
    in.state_complete = false;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(out.decision == TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL);

    /* Incompatible KV layout disables cross-board transfer: RECOMPUTE_LOCAL */
    in.state_complete = true;
    in.kv_layout_compatible = false;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(out.decision == TRIPI_CKPT_DECISION_RECOMPUTE_LOCAL);

    /* Link asymptotically slower than local prefill (c_xfer = 2.0 ms/tok > c_recomp = 1.667 ms/tok):
     * Transfer NEVER breaks even -> INDEPENDENT_REPLICA! */
    in.kv_layout_compatible = true;
    in.kv_bytes = 0u;
    in.bytes_per_token = 200000.0;
    in.link_bandwidth_mbps = 100.0;
    in.target_prefill_tps = 600.0;
    in.prefix_tokens = 8192u;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(out.can_break_even == false);
    CHECK(out.breakeven_prefix_tokens == 0.0);
    CHECK(out.decision == TRIPI_CKPT_DECISION_INDEPENDENT_REPLICA);
    CHECK(out.prefer_independent_replicas == true);

    /* Explicit kv_bytes path (2048 tokens of 64 KiB/tok = 134,217,728 bytes @ 112 MB/s, 17.14 tok/s) */
    memset(&in, 0, sizeof(in));
    in.kv_bytes = 128ULL * 1024ULL * 1024ULL;
    in.prefix_tokens = 2048u;
    in.link_bandwidth_mbps = 112.0;
    in.rtt_handshake_ms = 1.0;
    in.serdes_ms = 35.0;
    in.target_prefill_tps = 17.14;
    in.state_complete = true;
    in.kv_layout_compatible = true;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(out.decision == TRIPI_CKPT_DECISION_TRANSFER);
    CHECK(out.effective_total_bytes == in.kv_bytes);
    CHECK(fabs(out.effective_bytes_per_token - 65536.0) < 1e-6);
    CHECK(out.transfer_speedup_ratio > 50.0);

    /* Invalid inputs rejected cleanly without NaN or div-by-zero */
    in.link_bandwidth_mbps = 0.0;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INVALID);
    in.link_bandwidth_mbps = NAN;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INVALID);
    in.link_bandwidth_mbps = 112.0;
    in.target_prefill_tps = -5.0;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INVALID);
    in.target_prefill_tps = 50.0;
    in.transfer_win_margin = 0.99;
    CHECK(tripi_ckpt_transfer_eval_economics(&in, &out, err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INVALID);
}

/* ---- 9. Concurrent Multi-Threaded Sign/Verify + Generation Guard (TSan Stress) ---- */

typedef struct {
    int                       tid;
    TriPiCkptGenerationGuard *guard;
    const TransferFixture    *base_fx;
    _Atomic int              *errors;
    _Atomic int              *shared_accepts;
    _Atomic int              *shared_stale_rejects;
} ConcurrentWorkerArgs;

static void *concurrent_worker_fn(void *arg) {
    ConcurrentWorkerArgs *w = (ConcurrentWorkerArgs *)arg;
    char err[256];
    char json_buf[8192];

    for (int iter = 0; iter < 40; iter++) {
        TriPiCkptTransferManifest m = w->base_fx->manifest;
        snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-t%d", w->tid);
        m.page_id = (uint64_t)(100 + w->tid);
        m.generation = (uint64_t)(iter + 1);

        if (tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) != TRIPI_CKPT_XFER_OK) {
            atomic_fetch_add(w->errors, 1);
            continue;
        }
        size_t len = 0u;
        if (tripi_ckpt_transfer_to_json(&m, json_buf, sizeof(json_buf), &len, err, sizeof(err)) != TRIPI_CKPT_XFER_OK) {
            atomic_fetch_add(w->errors, 1);
            continue;
        }
        TriPiCkptTransferManifest dec;
        if (tripi_ckpt_transfer_from_json(json_buf, len, &dec, err, sizeof(err)) != TRIPI_CKPT_XFER_OK) {
            atomic_fetch_add(w->errors, 1);
            continue;
        }

        TriPiCkptTransferExpect exp = w->base_fx->expect;
        exp.expected_tenant_id = m.tenant_id;
        exp.min_generation = 1ULL;
        if (tripi_ckpt_transfer_verify(&dec, k_peer_secret, sizeof(k_peer_secret),
                                       &exp, w->base_fx->payload, sizeof(w->base_fx->payload),
                                       err, sizeof(err)) != TRIPI_CKPT_XFER_OK) {
            atomic_fetch_add(w->errors, 1);
            continue;
        }

        /* Per-thread monotonic page must accept increasing generation and reject replay */
        if (tripi_ckpt_gen_guard_check_and_advance(w->guard, m.tenant_id, m.page_id, m.generation) !=
            TRIPI_CKPT_XFER_OK) {
            atomic_fetch_add(w->errors, 1);
        }
        if (tripi_ckpt_gen_guard_check_and_advance(w->guard, m.tenant_id, m.page_id, m.generation) !=
            TRIPI_CKPT_XFER_ERR_STALE_GENERATION) {
            atomic_fetch_add(w->errors, 1);
        }

        /* Contended shared page across all threads: exactly one thread can win any generation */
        int r = tripi_ckpt_gen_guard_check_and_advance(w->guard, "shared-tenant", 9999ULL, (uint64_t)(iter + 1));
        if (r == TRIPI_CKPT_XFER_OK) {
            atomic_fetch_add(w->shared_accepts, 1);
        } else if (r == TRIPI_CKPT_XFER_ERR_STALE_GENERATION) {
            atomic_fetch_add(w->shared_stale_rejects, 1);
        } else {
            atomic_fetch_add(w->errors, 1);
        }
    }
    return NULL;
}

static void test_concurrent_verify_and_gen_guard(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);

    TriPiCkptGenerationGuard *guard = tripi_ckpt_gen_guard_create(64u);
    CHECK(guard != NULL);

    _Atomic int errors = 0;
    _Atomic int shared_accepts = 0;
    _Atomic int shared_stale_rejects = 0;

    enum { N_THREADS = 8 };
    pthread_t threads[N_THREADS];
    ConcurrentWorkerArgs args[N_THREADS];

    for (int i = 0; i < N_THREADS; i++) {
        args[i].tid = i;
        args[i].guard = guard;
        args[i].base_fx = &fx;
        args[i].errors = &errors;
        args[i].shared_accepts = &shared_accepts;
        args[i].shared_stale_rejects = &shared_stale_rejects;
        CHECK(pthread_create(&threads[i], NULL, concurrent_worker_fn, &args[i]) == 0);
    }
    for (int i = 0; i < N_THREADS; i++) {
        CHECK(pthread_join(threads[i], NULL) == 0);
    }

    CHECK(atomic_load(&errors) == 0);
    int acc = atomic_load(&shared_accepts);
    int rej = atomic_load(&shared_stale_rejects);
    CHECK(acc >= 1 && acc <= 40);
    CHECK(acc + rej == N_THREADS * 40);

    uint64_t final_gen = 0u;
    CHECK(tripi_ckpt_gen_guard_peek(guard, "shared-tenant", 9999ULL, &final_gen));
    CHECK(final_gen == 40ULL);

    for (int i = 0; i < N_THREADS; i++) {
        char tid[32];
        snprintf(tid, sizeof(tid), "tenant-t%d", i);
        CHECK(tripi_ckpt_gen_guard_peek(guard, tid, (uint64_t)(100 + i), &final_gen));
        CHECK(final_gen == 40ULL);
    }

    tripi_ckpt_gen_guard_destroy(guard);
}

int main(void) {
    printf("=== TriPi X5 Distributed Checkpoint Transfer Unit Suite ===\n");
    RUN_TEST(test_hmac_sha256_rfc4231);
    RUN_TEST(test_manifest_roundtrip_and_verify);
    RUN_TEST(test_hmac_tamper_and_forged_peer_rejection);
    RUN_TEST(test_forbidden_device_pointer_flags);
    RUN_TEST(test_incomplete_state_fail_closed);
    RUN_TEST(test_semantic_mismatch_rejections);
    RUN_TEST(test_strict_json_rejections);
    RUN_TEST(test_transfer_economics_math);
    RUN_TEST(test_concurrent_verify_and_gen_guard);

    printf("Result: %d/%d tests passed (%d failed)\n",
           g_tests_run - g_tests_failed, g_tests_run, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
