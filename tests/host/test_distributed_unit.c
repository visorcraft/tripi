/*
 * test_distributed_unit.c - Host sanitizer (ASan+UBSan+LSan & TSan) unit tests
 *                           for Phase 10 X5 cross-board checkpoint transfer
 *                           manifest (TCXT0001), constant-time HMAC-SHA256 peer
 *                           authentication, replay generation guard, and
 *                           transfer-vs-recompute economics calculator.
 */
#define _POSIX_C_SOURCE 200809L

#include "tripi_ckpt_transfer.h"
#include "tripi_mkkv.h"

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

/* ---- Helpers to construct valid wire blobs for MKKV v2, CHSP v1, MHSP v1 ---- */

static void wr_u16_le_t(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void wr_u32_le_t(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Build a valid Gemma-4 MKKV v2 page for scope_id=3 (donor_23_only: layer 23, global hd=512, int8_g32). */
static uint8_t *build_valid_mkkv_v2_blob(uint32_t n_tokens, size_t *out_len) {
    const uint16_t n_kv_heads = 2u;
    const uint16_t head_dim = 512u; /* layer 23 is global */
    const size_t elems = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)head_dim;
    const size_t data_len = elems;             /* int8_g32 */
    const size_t scale_len = (elems / 32u) * 2u;
    const size_t total = 20u + 24u + data_len * 2u + scale_len * 2u;

    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return NULL;
    memcpy(buf + 0u, "MKKV", 4u);
    wr_u16_le_t(buf + 4u, 2u);          /* version = 2 */
    buf[6u] = 3u;                       /* scope_id = DONOR_23_ONLY */
    buf[7u] = 0xFFu;                    /* mixed v2 marker */
    wr_u16_le_t(buf + 8u, 0u);          /* v2 header group_size = 0 */
    wr_u16_le_t(buf + 10u, n_kv_heads);
    wr_u32_le_t(buf + 12u, n_tokens);
    wr_u16_le_t(buf + 16u, 1u);         /* n_layers = 1 (layer 23) */
    wr_u16_le_t(buf + 18u, 0u);         /* flags = 0 */

    uint8_t *d = buf + 20u;
    wr_u16_le_t(d + 0u, 23u);           /* layer_id = 23 */
    wr_u16_le_t(d + 2u, head_dim);
    d[4u] = 2u;                         /* v2 quant_id = 2 (int8_g32) */
    d[5u] = 32u;                        /* group_size = 32 */
    d[6u] = 0u;
    d[7u] = 0u;
    wr_u32_le_t(d + 8u,  (uint32_t)data_len);
    wr_u32_le_t(d + 12u, (uint32_t)data_len);
    wr_u32_le_t(d + 16u, (uint32_t)scale_len);
    wr_u32_le_t(d + 20u, (uint32_t)scale_len);

    for (size_t i = 44u; i < total; i++) {
        buf[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
    }
    *out_len = total;
    return buf;
}

/* Build a valid Cascade 3 CHSP v1 or Qwen4 MHSP v1 wire page with real SHA-256 fingerprints. */
static uint8_t *build_valid_hybrid_page(
    bool is_mhsp,
    uint32_t n_pos,
    uint32_t tmax,
    const uint8_t model_fp[32],
    const uint8_t tok_fp[32],
    const uint8_t adapter_fp[32],
    const uint8_t prefix_fp[32],
    size_t payload_bytes,
    size_t *out_len
) {
    uint32_t header_bytes = is_mhsp ? 228u : (152u + 58u + 4u + 4u);
    size_t total = (size_t)header_bytes + payload_bytes;
    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return NULL;

    memcpy(buf + 0u, is_mhsp ? "MHSP" : "CHSP", 4u);
    wr_u16_le_t(buf + 4u, 1u);           /* version = 1 */
    wr_u16_le_t(buf + 6u, 0u);           /* flags = 0 (enable_thinking = 0) */
    wr_u32_le_t(buf + 8u, header_bytes);
    wr_u32_le_t(buf + 12u, (uint32_t)payload_bytes);
    wr_u32_le_t(buf + 16u, n_pos);
    wr_u32_le_t(buf + 20u, tmax);
    memcpy(buf + 24u,  model_fp,   32u);
    memcpy(buf + 56u,  tok_fp,     32u);
    memcpy(buf + 88u,  adapter_fp, 32u);
    memcpy(buf + 120u, prefix_fp,  32u);

    if (is_mhsp) {
        uint8_t *fh = buf + 152u;
        wr_u32_le_t(fh + 0u, 256u);  /* hidden */
        wr_u32_le_t(fh + 4u, 4u);    /* n_layers */
        fh[72u] = 1u;                /* kv_type = Q8_0 */
        fh[73u] = 1u;                /* has_mtp = 1 */
        fh[74u] = 0u;                /* enable_thinking = 0 */
        fh[75u] = 0u;                /* reserved = 0 */
    } else {
        uint8_t *fh = buf + 152u;
        wr_u32_le_t(fh + 0u, 256u);  /* hidden */
        fh[52u] = 0u;                /* kv_type = F16 */
        fh[53u] = 1u;                /* last_hidden_valid = 1 */
        wr_u16_le_t(fh + 54u, 4u);   /* position_contract_len */
        wr_u16_le_t(fh + 56u, 4u);   /* layer_pattern_len */
        memcpy(fh + 58u, "pos1", 4u);
        memcpy(fh + 62u, "ME*E", 4u);
    }

    for (size_t i = header_bytes; i < total; i++) {
        buf[i] = (uint8_t)((i * 53u + 11u) & 0xFFu);
    }
    *out_len = total;
    return buf;
}

/* ---- 10. Live Format 1: TriPi v4 TriPiSnapshot (TV4S v1 Dense/MoE KV + GDN + last_hidden) ---- */

static void test_v4_snapshot_tv4s_roundtrip_and_rejections(void) {
    uint8_t k0[128], v0[128], conv1[64], gdn1[256];
    float last_h[16];
    for (size_t i = 0u; i < sizeof(k0); i++)    k0[i]    = (uint8_t)(i ^ 0x5Au);
    for (size_t i = 0u; i < sizeof(v0); i++)    v0[i]    = (uint8_t)(i + 17u);
    for (size_t i = 0u; i < sizeof(conv1); i++) conv1[i] = (uint8_t)(i * 3u);
    for (size_t i = 0u; i < sizeof(gdn1); i++)  gdn1[i]  = (uint8_t)(i * 7u + 1u);
    for (size_t i = 0u; i < 16u; i++)           last_h[i] = (float)i * 0.25f - 1.5f;

    TriPiCkptV4LayerView layers[2];
    memset(layers, 0, sizeof(layers));
    layers[0].k_data = k0;       layers[0].k_bytes = sizeof(k0);
    layers[0].v_data = v0;       layers[0].v_bytes = sizeof(v0);
    layers[1].conv_state = conv1; layers[1].conv_bytes = sizeof(conv1);
    layers[1].gdn_state  = gdn1;  layers[1].gdn_bytes  = sizeof(gdn1);

    TriPiCkptV4SnapshotView src;
    memset(&src, 0, sizeof(src));
    src.position = 16u;
    src.n_layers = 2u;
    src.hidden = 16u;
    src.k_fmt = TRIPI_KV_Q8_0;
    src.v_fmt = TRIPI_KV_Q8_0;
    src.rng_state = 0x123456789ABCDEF0ULL;
    src.last_hidden = last_h;
    src.last_hidden_bytes = sizeof(last_h);
    src.layers = layers;

    uint8_t *blob = NULL;
    size_t blob_len = 0u;
    TriPiCkptV4SnapshotSummary enc_sum;
    char err[256];
    CHECK(tripi_ckpt_v4_snapshot_encode(&src, &blob, &blob_len, &enc_sum, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(blob != NULL && blob_len == enc_sum.total_bytes);
    CHECK(tripi_ckpt_transfer_detect_payload_format(blob, blob_len) == TRIPI_CKPT_FMT_V4_SNAPSHOT);

    /* Zero-copy parse back & verify bit-exact layer buffers + last_hidden */
    TriPiCkptV4SnapshotSummary dec_sum;
    TriPiCkptV4LayerView dec_layers[2];
    const float *dec_lh = NULL;
    CHECK(tripi_ckpt_v4_snapshot_parse(blob, blob_len, &dec_sum, dec_layers, 2u, &dec_lh, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(dec_sum.position == 16u && dec_sum.n_layers == 2u && dec_sum.hidden == 16u);
    CHECK(dec_sum.rng_state == src.rng_state);
    CHECK(dec_sum.recurrent_bytes == sizeof(conv1) + sizeof(gdn1));
    CHECK(dec_lh != NULL && memcmp(dec_lh, last_h, sizeof(last_h)) == 0);
    CHECK(dec_layers[0].k_bytes == sizeof(k0) && memcmp(dec_layers[0].k_data, k0, sizeof(k0)) == 0);
    CHECK(dec_layers[0].v_bytes == sizeof(v0) && memcmp(dec_layers[0].v_data, v0, sizeof(v0)) == 0);
    CHECK(dec_layers[1].conv_bytes == sizeof(conv1) && memcmp(dec_layers[1].conv_state, conv1, sizeof(conv1)) == 0);
    CHECK(dec_layers[1].gdn_bytes == sizeof(gdn1) && memcmp(dec_layers[1].gdn_state, gdn1, sizeof(gdn1)) == 0);

    /* Seal into TCXT0001 manifest, sign, JSON round-trip, and verify */
    TriPiKvAllocConfig alloc;
    TriPiKvSlotProfile prof;
    make_test_kv_cfg(&alloc, &prof);
    alloc.recurrent_state_bytes = sizeof(conv1) + sizeof(gdn1);

    int32_t tokens[16];
    for (uint32_t i = 0u; i < 16u; i++) tokens[i] = (int32_t)(500u + i);

    TriPiCkptTransferManifest m;
    tripi_ckpt_transfer_manifest_init(&m);
    tripi_sha256_bytes_hex("model:v4-qwen35-hybrid", 22u, m.model_sha256);
    tripi_sha256_bytes_hex("tok:v4-bpe", 10u, m.tokenizer_sha256);
    CHECK(tripi_ckpt_transfer_bind_kv_profile(&m, &alloc, &prof, 16u) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_hash_tokens(tokens, 16u, m.prefix_tokens_sha256) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_seal_v4_snapshot(&m, blob, blob_len, NULL, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(m.state_format == TRIPI_CKPT_FMT_V4_SNAPSHOT);
    CHECK((m.flags & TRIPI_CKPT_FLAG_HAS_AUX_STATE) != 0u);
    CHECK((m.flags & TRIPI_CKPT_FLAG_HAS_RECURRENT_STATE) != 0u);
    snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-v4");
    snprintf(m.source_peer_id, sizeof(m.source_peer_id), "board-v4-a");
    m.created_unix_ms = 1766400000000ULL;
    m.generation = 1ULL;
    m.page_id = 1001ULL;
    CHECK(tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);

    char json_buf[8192];
    size_t json_len = 0u;
    CHECK(tripi_ckpt_transfer_to_json(&m, json_buf, sizeof(json_buf), &json_len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(strstr(json_buf, "\"state_format\":\"v4_snapshot\"") != NULL);

    TriPiCkptTransferManifest dec;
    CHECK(tripi_ckpt_transfer_from_json(json_buf, json_len, &dec, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(dec.state_format == TRIPI_CKPT_FMT_V4_SNAPSHOT);

    TriPiCkptTransferExpect exp;
    memset(&exp, 0, sizeof(exp));
    exp.expected_model_sha256 = m.model_sha256;
    exp.expected_tokenizer_sha256 = m.tokenizer_sha256;
    exp.dst_alloc = &alloc;
    exp.dst_profile = &prof;
    exp.expected_prefix_tokens = tokens;
    exp.expected_n_tokens = 16u;
    exp.check_state_format = true;
    exp.expected_state_format = TRIPI_CKPT_FMT_V4_SNAPSHOT;
    CHECK(tripi_ckpt_transfer_verify(&dec, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, blob, blob_len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);

    /* Negative: expected format mismatch -> FORMAT_MISMATCH */
    exp.expected_state_format = TRIPI_CKPT_FMT_MKKV_V2;
    CHECK(tripi_ckpt_transfer_verify(&dec, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, blob, blob_len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH);

    /* Negative: tampered state_format after signing -> AUTH_FAILED (bound into HMAC) */
    TriPiCkptTransferManifest tam = dec;
    tam.state_format = TRIPI_CKPT_FMT_RAW_KV_V1;
    CHECK(tripi_ckpt_transfer_verify(&tam, k_peer_secret, sizeof(k_peer_secret),
                                     NULL, blob, blob_len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_AUTH_FAILED);

    /* Negative: truncated TV4S blob -> PAYLOAD_INVALID */
    CHECK(tripi_ckpt_v4_snapshot_parse(blob, blob_len - 1u, &dec_sum, NULL, 0u, NULL, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);

    free(blob);
}

/* ---- 11. Live Format 2: Gemma-4 MKKV v2 Pages ---- */

static void test_mkkv_v2_manifest_seal_verify_and_rejections(void) {
    size_t mkkv_len = 0u;
    uint8_t *mkkv = build_valid_mkkv_v2_blob(8u, &mkkv_len);
    CHECK(mkkv != NULL);
    CHECK(tripi_ckpt_transfer_detect_payload_format(mkkv, mkkv_len) == TRIPI_CKPT_FMT_MKKV_V2);

    TriPiCkptMkkvV2Info info;
    char err[256];
    CHECK(tripi_ckpt_mkkv_v2_inspect(mkkv, mkkv_len, &info, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(info.version == 2u && info.scope_id == 3u && info.n_tokens == 8u && info.n_layers == 1u);
    CHECK(info.has_local == false && (info.layer_mask & (1ULL << 23)) != 0ULL);

    TriPiKvAllocConfig alloc;
    TriPiKvSlotProfile prof;
    make_test_kv_cfg(&alloc, &prof);
    snprintf(alloc.model_id, sizeof(alloc.model_id), "gemma4-e4b");
    alloc.n_layers = 42u;
    alloc.kv_heads = 2u;
    alloc.head_dim = 512u;
    alloc.recurrent_state_bytes = 0u;

    int32_t tokens[8] = { 2, 101, 202, 303, 404, 505, 606, 707 };
    TriPiCkptTransferManifest m;
    tripi_ckpt_transfer_manifest_init(&m);
    tripi_sha256_bytes_hex("model:gemma4-e4b", 16u, m.model_sha256);
    tripi_sha256_bytes_hex("tok:gemma4-spm", 14u, m.tokenizer_sha256);
    CHECK(tripi_ckpt_transfer_bind_kv_profile(&m, &alloc, &prof, 8u) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_hash_tokens(tokens, 8u, m.prefix_tokens_sha256) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_seal_mkkv_v2(&m, mkkv, mkkv_len, NULL, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-g4");
    snprintf(m.source_peer_id, sizeof(m.source_peer_id), "board-g4-01");
    m.created_unix_ms = 1766400001000ULL;
    m.generation = 2ULL;
    m.page_id = 2002ULL;
    CHECK(tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);

    char json_buf[8192];
    size_t jlen = 0u;
    CHECK(tripi_ckpt_transfer_to_json(&m, json_buf, sizeof(json_buf), &jlen, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);
    CHECK(strstr(json_buf, "\"state_format\":\"mkkv_v2\"") != NULL);

    TriPiCkptTransferManifest dec;
    CHECK(tripi_ckpt_transfer_from_json(json_buf, jlen, &dec, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    TriPiCkptTransferExpect exp;
    memset(&exp, 0, sizeof(exp));
    exp.dst_alloc = &alloc;
    exp.dst_profile = &prof;
    exp.expected_prefix_tokens = tokens;
    exp.expected_n_tokens = 8u;
    exp.check_state_format = true;
    exp.expected_state_format = TRIPI_CKPT_FMT_MKKV_V2;
    CHECK(tripi_ckpt_transfer_verify(&dec, k_peer_secret, sizeof(k_peer_secret),
                                     &exp, mkkv, mkkv_len, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_OK);

    /* Negative: corrupt reserved byte in MKKV v2 descriptor rejected */
    mkkv[20u + 6u] = 0x01u;
    CHECK(tripi_ckpt_mkkv_v2_inspect(mkkv, mkkv_len, &info, err, sizeof(err)) ==
          TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);

    free(mkkv);
}

/* ---- 12. Live Format 3: Cascade 3 CHSP v1 & Qwen4 MHSP v1 Hybrid Pages ---- */

static void sha256_raw_t(const void *data, size_t len, uint8_t out[TRIPI_SHA256_BYTES]) {
    TriPiSha256 ctx;
    tripi_sha256_init(&ctx);
    if (len > 0u) tripi_sha256_update(&ctx, data, len);
    tripi_sha256_final(&ctx, out);
}

static void test_hybrid_chsp_and_mhsp_v1_roundtrip_and_cross_family_rejection(void) {
    uint8_t model_fp[32], tok_fp[32], zero_adp[32], pfx_fp[32];
    sha256_raw_t("model:hybrid-v1", 15u, model_fp);
    sha256_raw_t("tok:hybrid-v1", 13u, tok_fp);
    memset(zero_adp, 0, sizeof(zero_adp));
    sha256_raw_t("prefix:hybrid-12", 16u, pfx_fp);

    for (int kind = 0; kind < 2; kind++) {
        bool is_mhsp = (kind == 1);
        size_t page_len = 0u;
        uint8_t *page = build_valid_hybrid_page(is_mhsp, 12u, 4096u,
                                                model_fp, tok_fp, zero_adp, pfx_fp,
                                                1024u, &page_len);
        CHECK(page != NULL);
        TriPiCkptStateFormat exp_fmt = is_mhsp ? TRIPI_CKPT_FMT_HYBRID_MHSP_V1
                                               : TRIPI_CKPT_FMT_HYBRID_CHSP_V1;
        CHECK(tripi_ckpt_transfer_detect_payload_format(page, page_len) == exp_fmt);

        TriPiKvAllocConfig alloc;
        TriPiKvSlotProfile prof;
        make_test_kv_cfg(&alloc, &prof);
        alloc.recurrent_state_bytes = 512u; /* hybrid payload (1024) >= 512 */

        char err[256];
        TriPiCkptTransferManifest m;
        tripi_ckpt_transfer_manifest_init(&m);
        CHECK(tripi_ckpt_transfer_bind_kv_profile(&m, &alloc, &prof, 12u) == TRIPI_CKPT_XFER_OK);
        TriPiCkptHybridPageInfo hinfo;
        CHECK(tripi_ckpt_transfer_seal_hybrid_page(&m, page, page_len, &hinfo, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);
        CHECK(m.state_format == exp_fmt);
        CHECK(strcmp(hinfo.magic, is_mhsp ? "MHSP" : "CHSP") == 0);
        CHECK(strcmp(m.model_sha256, hinfo.model_sha256) == 0);
        CHECK(strcmp(m.tokenizer_sha256, hinfo.tokenizer_sha256) == 0);
        CHECK(strcmp(m.prefix_tokens_sha256, hinfo.prefix_tokens_sha256) == 0);

        snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-hybrid");
        snprintf(m.source_peer_id, sizeof(m.source_peer_id), "board-hyb-1");
        m.created_unix_ms = 1766400002000ULL;
        m.generation = (uint64_t)(kind + 1);
        m.page_id = (uint64_t)(3000 + kind);
        CHECK(tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);

        char json_buf[8192];
        size_t jlen = 0u;
        CHECK(tripi_ckpt_transfer_to_json(&m, json_buf, sizeof(json_buf), &jlen, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);
        TriPiCkptTransferManifest dec;
        CHECK(tripi_ckpt_transfer_from_json(json_buf, jlen, &dec, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);

        TriPiCkptTransferExpect exp;
        memset(&exp, 0, sizeof(exp));
        exp.dst_alloc = &alloc;
        exp.dst_profile = &prof;
        exp.expected_model_sha256 = hinfo.model_sha256;
        exp.expected_tokenizer_sha256 = hinfo.tokenizer_sha256;
        exp.expected_prefix_tokens_sha256 = hinfo.prefix_tokens_sha256;
        exp.expected_n_tokens = 12u;
        exp.check_state_format = true;
        exp.expected_state_format = exp_fmt;
        CHECK(tripi_ckpt_transfer_verify(&dec, k_peer_secret, sizeof(k_peer_secret),
                                         &exp, page, page_len, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);

        /* Cross-family rejection: validate CHSP bytes as MHSP (or vice versa) -> FORMAT_MISMATCH */
        TriPiCkptStateFormat wrong_fmt = is_mhsp ? TRIPI_CKPT_FMT_HYBRID_CHSP_V1
                                                 : TRIPI_CKPT_FMT_HYBRID_MHSP_V1;
        CHECK(tripi_ckpt_transfer_validate_payload(wrong_fmt, NULL, page, page_len, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_FORMAT_MISMATCH);

        /* Enable-thinking non-zero flag in envelope rejected fail-closed */
        page[6u] = 1u;
        CHECK(tripi_ckpt_hybrid_page_inspect(page, page_len, &hinfo, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);

        free(page);
    }

    /* Export request canonical HMAC helper check */
    char h1[TRIPI_SHA256_HEX], h2[TRIPI_SHA256_HEX], h3[TRIPI_SHA256_HEX];
    CHECK(tripi_ckpt_transfer_sign_export_req(k_peer_secret, sizeof(k_peer_secret),
                                              "router-1", "qwen4", "tenant-a",
                                              "pfx-abc", "h-1", 1766400000000ULL, h1) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_sign_export_req(k_peer_secret, sizeof(k_peer_secret),
                                              "router-1", "qwen4", "tenant-a",
                                              "pfx-abc", "h-1", 1766400000000ULL, h2) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_transfer_sign_export_req(k_wrong_secret, sizeof(k_wrong_secret),
                                              "router-1", "qwen4", "tenant-a",
                                              "pfx-abc", "h-1", 1766400000000ULL, h3) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(h1, h2) == 0 && strcmp(h1, h3) != 0);
}

/* Build a geometry-populated CHSP v1/v2 wire page with exact derived section lengths. */
static uint8_t *build_geom_chsp_page(
    uint16_t version,
    uint16_t flags,
    uint32_t n_pos,
    uint32_t tmax,
    const uint8_t model_fp[32],
    const uint8_t tok_fp[32],
    const uint8_t adapter_fp[32],
    const uint8_t prefix_fp[32],
    size_t *out_len,
    uint64_t *out_expanded_rec_bytes
) {
    const uint32_t hidden = 64u, n_mamba = 4u, n_attn = 1u;
    const uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 64u, rope_dim = 32u;
    const uint32_t ssm_conv_k = 4u, ssm_inner = 64u, ssm_groups = 2u;
    const uint32_t ssm_state = 32u, ssm_n_heads = 4u, ssm_head_dim = 16u;
    const uint8_t kv_type = 0u; /* F16 */

    const uint64_t conv_dim = (uint64_t)ssm_inner + 2u * (uint64_t)ssm_groups * (uint64_t)ssm_state;
    const uint64_t conv_elems = (uint64_t)(ssm_conv_k - 1u) * conv_dim;
    const uint64_t ssm_elems = (uint64_t)ssm_n_heads * (uint64_t)ssm_head_dim * (uint64_t)ssm_state;
    uint64_t ssm_wire = 0u;
    if (version == 1u)      ssm_wire = ssm_elems * 4u;
    else if (flags == 2u)   ssm_wire = ((ssm_elems + 31u) / 32u) * 2u + ssm_elems;
    else                    ssm_wire = ssm_elems * 2u;

    const uint64_t mamba_wire = (uint64_t)n_mamba * (conv_elems * 4u + ssm_wire);
    const uint64_t mamba_fp32 = (uint64_t)n_mamba * (conv_elems * 4u + ssm_elems * 4u);
    const uint64_t attn_wire = (uint64_t)n_attn * 2u * (uint64_t)n_pos * (uint64_t)n_kv_heads * (uint64_t)head_dim * 2u;
    const uint64_t payload_bytes = mamba_wire + attn_wire + (uint64_t)hidden * 4u;
    const uint32_t header_bytes = 152u + 58u + 4u + 5u;
    const size_t total = (size_t)header_bytes + (size_t)payload_bytes;

    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return NULL;
    memcpy(buf + 0u, "CHSP", 4u);
    wr_u16_le_t(buf + 4u, version);
    wr_u16_le_t(buf + 6u, flags);
    wr_u32_le_t(buf + 8u, header_bytes);
    wr_u32_le_t(buf + 12u, (uint32_t)payload_bytes);
    wr_u32_le_t(buf + 16u, n_pos);
    wr_u32_le_t(buf + 20u, tmax);
    memcpy(buf + 24u, model_fp, 32u);
    memcpy(buf + 56u, tok_fp, 32u);
    memcpy(buf + 88u, adapter_fp, 32u);
    memcpy(buf + 120u, prefix_fp, 32u);

    uint8_t *fh = buf + 152u;
    wr_u32_le_t(fh + 0u,  hidden);
    wr_u32_le_t(fh + 4u,  n_mamba);
    wr_u32_le_t(fh + 8u,  n_attn);
    wr_u32_le_t(fh + 12u, n_heads);
    wr_u32_le_t(fh + 16u, n_kv_heads);
    wr_u32_le_t(fh + 20u, head_dim);
    wr_u32_le_t(fh + 24u, rope_dim);
    wr_u32_le_t(fh + 28u, ssm_conv_k);
    wr_u32_le_t(fh + 32u, ssm_inner);
    wr_u32_le_t(fh + 36u, ssm_groups);
    wr_u32_le_t(fh + 40u, ssm_state);
    wr_u32_le_t(fh + 44u, ssm_n_heads);
    wr_u32_le_t(fh + 48u, ssm_head_dim);
    fh[52u] = kv_type;
    fh[53u] = 1u; /* last_hidden_valid */
    wr_u16_le_t(fh + 54u, 4u);
    wr_u16_le_t(fh + 56u, 5u);
    memcpy(fh + 58u, "pos1", 4u);
    memcpy(fh + 62u, "MMMM*", 5u);

    for (size_t i = header_bytes; i < total; i++) buf[i] = (uint8_t)((i * 17u + 3u) & 0x3Fu);
    if (out_len) *out_len = total;
    if (out_expanded_rec_bytes) *out_expanded_rec_bytes = mamba_fp32;
    return buf;
}

/* Build a geometry-populated MHSP v1/v2 wire page with canonical layer table. */
static uint8_t *build_geom_mhsp_page(
    uint16_t version,
    uint16_t flags,
    uint32_t n_pos,
    uint32_t tmax,
    const uint8_t model_fp[32],
    const uint8_t tok_fp[32],
    const uint8_t adapter_fp[32],
    const uint8_t prefix_fp[32],
    size_t *out_len,
    uint64_t *out_expanded_rec_bytes
) {
    const uint32_t hidden = 16u, n_layers = 4u, n_qsa = 1u, n_gdn = 3u;
    const uint32_t n_kv_heads = 2u, head_dim = 64u, idx_hd = 4u, idx_kpool = 2u;
    const uint32_t ple_index = 0u, hc = 2u;
    const uint32_t gdn_nk = 2u, gdn_nv = 4u, gdn_dk = 16u, gdn_dv = 32u, gdn_dconv = 3u;
    const uint32_t ple_conv_k = 2u, ple_ngram = 2u, vocab = 256u;
    const uint8_t kv_type = 0u, has_mtp = 1u;
    const uint32_t n_rows = n_layers + has_mtp;

    const uint64_t kv_bytes = (uint64_t)n_pos * n_kv_heads * head_dim * 2u;
    const uint64_t ring_bytes = 64u * idx_hd * 4u;
    const uint64_t pool_bytes = (uint64_t)(n_pos / idx_kpool) * idx_hd * 4u;
    const uint64_t gdn_c = 2u * gdn_nk * gdn_dk + gdn_nv * gdn_dv;
    const uint64_t conv_bytes = (uint64_t)(gdn_dconv - 1u) * gdn_c * 4u;
    const uint64_t gdn_elems = (uint64_t)gdn_nv * gdn_dk * gdn_dv;
    uint64_t gdn_wire = 0u;
    if (version == 1u)    gdn_wire = gdn_elems * 4u;
    else if (flags == 2u) gdn_wire = ((gdn_elems + 31u) / 32u) * 2u + gdn_elems;
    else                  gdn_wire = gdn_elems * 2u;
    const uint64_t gdn_fp32 = gdn_elems * 4u;
    const uint64_t ple_bytes = (uint64_t)(ple_conv_k - 1u) * ple_ngram * hc * hidden * 4u;
    const uint64_t tok_bytes = (uint64_t)n_pos * 4u;
    const uint64_t nextn_bytes = (uint64_t)hc * hidden * 4u;

    /* Row 0: QSA (KV + INDEXER), Rows 1..3: GDN (CONV + GDN), Row 4: MTP (KV) */
    const uint64_t payload_bytes = (uint64_t)n_rows * 16u +
                                   2u * (2u * kv_bytes) +
                                   (ring_bytes + pool_bytes) +
                                   (uint64_t)n_gdn * (conv_bytes + gdn_wire) +
                                   ple_bytes + tok_bytes + nextn_bytes;
    const uint64_t expanded_rec = (uint64_t)n_gdn * (conv_bytes + gdn_fp32) + ple_bytes;
    const uint32_t header_bytes = 228u;
    const size_t total = (size_t)header_bytes + (size_t)payload_bytes;

    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return NULL;
    memcpy(buf + 0u, "MHSP", 4u);
    wr_u16_le_t(buf + 4u, version);
    wr_u16_le_t(buf + 6u, flags);
    wr_u32_le_t(buf + 8u, header_bytes);
    wr_u32_le_t(buf + 12u, (uint32_t)payload_bytes);
    wr_u32_le_t(buf + 16u, n_pos);
    wr_u32_le_t(buf + 20u, tmax);
    memcpy(buf + 24u, model_fp, 32u);
    memcpy(buf + 56u, tok_fp, 32u);
    memcpy(buf + 88u, adapter_fp, 32u);
    memcpy(buf + 120u, prefix_fp, 32u);

    uint8_t *fh = buf + 152u;
    const uint32_t g18[18] = {
        hidden, n_layers, n_qsa, n_gdn, n_kv_heads, head_dim, idx_hd, idx_kpool,
        ple_index, hc, gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_dconv, ple_conv_k, ple_ngram, vocab
    };
    for (int i = 0; i < 18; i++) wr_u32_le_t(fh + (size_t)i * 4u, g18[i]);
    fh[72u] = kv_type;
    fh[73u] = has_mtp;
    fh[74u] = 0u;
    fh[75u] = 0u;

    uint8_t *rp = buf + 228u;
    for (uint32_t i = 0u; i < n_rows; i++) {
        wr_u16_le_t(rp + 0u, (uint16_t)i);
        if (i == 0u) {
            rp[2u] = 2u; /* QSA */
            rp[3u] = 0x03u; /* KV | INDEXER */
            wr_u32_le_t(rp + 4u, idx_kpool);
            wr_u32_le_t(rp + 8u, n_pos / idx_kpool);
        } else if (i < n_layers) {
            rp[2u] = 1u; /* GDN */
            rp[3u] = 0x0Cu; /* CONV | GDN */
            wr_u32_le_t(rp + 4u, 1u);
            wr_u32_le_t(rp + 8u, n_pos);
        } else {
            rp[2u] = 3u; /* MTP */
            rp[3u] = 0x01u; /* KV */
            wr_u32_le_t(rp + 4u, 1u);
            wr_u32_le_t(rp + 8u, n_pos);
        }
        wr_u32_le_t(rp + 12u, 0u);
        rp += 16u;
    }

    if (out_len) *out_len = total;
    if (out_expanded_rec_bytes) *out_expanded_rec_bytes = expanded_rec;
    return buf;
}

static void test_hybrid_v2_verify_last_hidden_and_reused_manifest_adapter(void) {
    uint8_t model_fp[32], tok_fp[32], zero_adp[32], nonzero_adp[32], pfx_fp[32];
    sha256_raw_t("model:hybrid-v2", 15u, model_fp);
    sha256_raw_t("tok:hybrid-v2", 13u, tok_fp);
    memset(zero_adp, 0, sizeof(zero_adp));
    sha256_raw_t("adapter:lora-v2", 15u, nonzero_adp);
    sha256_raw_t("prefix:hybrid-8", 15u, pfx_fp);

    const uint16_t v2_flags[2] = { 0x0002u, 0x0004u }; /* Int8Group32, Bf16 */
    char err[256];

    /* 1. H1(a): CHSP v2 & MHSP v2 pages whose wire payload < FP32 dst_alloc->recurrent_state_bytes */
    for (int kind = 0; kind < 2; kind++) {
        bool is_mhsp = (kind == 1);
        for (int fi = 0; fi < 2; fi++) {
            size_t page_len = 0u;
            uint64_t expanded_rec = 0u;
            uint8_t *page = is_mhsp
                ? build_geom_mhsp_page(2u, v2_flags[fi], 8u, 4096u, model_fp, tok_fp,
                                       zero_adp, pfx_fp, &page_len, &expanded_rec)
                : build_geom_chsp_page(2u, v2_flags[fi], 8u, 4096u, model_fp, tok_fp,
                                       zero_adp, pfx_fp, &page_len, &expanded_rec);
            CHECK(page != NULL);
            CHECK(page_len < expanded_rec); /* Confirm wire payload is genuinely smaller than FP32 state! */

            TriPiKvAllocConfig alloc;
            TriPiKvSlotProfile prof;
            make_test_kv_cfg(&alloc, &prof);
            alloc.recurrent_state_bytes = (size_t)expanded_rec;

            TriPiCkptTransferManifest m;
            tripi_ckpt_transfer_manifest_init(&m);
            CHECK(tripi_ckpt_transfer_bind_kv_profile(&m, &alloc, &prof, 8u) == TRIPI_CKPT_XFER_OK);
            TriPiCkptHybridPageInfo hinfo;
            CHECK(tripi_ckpt_transfer_seal_hybrid_page(&m, page, page_len, &hinfo, err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_OK);
            CHECK(hinfo.version == 2u && hinfo.flags == v2_flags[fi]);
            CHECK(hinfo.has_geometry_bounds && hinfo.expanded_recurrent_bytes == expanded_rec);
            CHECK(m.recurrent_state_bytes < (uint64_t)alloc.recurrent_state_bytes);

            snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-hyb-v2");
            snprintf(m.source_peer_id, sizeof(m.source_peer_id), "board-v2-a");
            m.created_unix_ms = 1766400010000ULL;
            m.generation = (uint64_t)(kind * 2 + fi + 1);
            m.page_id = (uint64_t)(4000 + kind * 2 + fi);
            CHECK(tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_OK);

            TriPiCkptTransferExpect exp;
            memset(&exp, 0, sizeof(exp));
            exp.dst_alloc = &alloc;
            exp.dst_profile = &prof;
            exp.expected_model_sha256 = hinfo.model_sha256;
            exp.expected_tokenizer_sha256 = hinfo.tokenizer_sha256;
            exp.expected_prefix_tokens_sha256 = hinfo.prefix_tokens_sha256;
            exp.expected_n_tokens = 8u;
            exp.check_state_format = true;
            exp.expected_state_format = is_mhsp ? TRIPI_CKPT_FMT_HYBRID_MHSP_V1
                                                : TRIPI_CKPT_FMT_HYBRID_CHSP_V1;
            /* Valid v2 page passes verify cleanly against full FP32 dst_alloc->recurrent_state_bytes! */
            CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                             &exp, page, page_len, err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_OK);

            /* Destination requiring strictly more FP32 recurrent state fails INCOMPLETE_STATE! */
            alloc.recurrent_state_bytes = (size_t)expanded_rec + 4u;
            TriPiCkptTransferManifest m_bigger = m;
            CHECK(tripi_ckpt_transfer_bind_kv_profile(&m_bigger, &alloc, &prof, 8u) == TRIPI_CKPT_XFER_OK);
            CHECK(tripi_ckpt_transfer_sign(&m_bigger, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_OK);
            CHECK(tripi_ckpt_transfer_verify(&m_bigger, k_peer_secret, sizeof(k_peer_secret),
                                             &exp, page, page_len, err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_ERR_INCOMPLETE_STATE);

            /* Truncated payload_bytes in header fails inspect cleanly */
            uint8_t *trunc = (uint8_t *)malloc(page_len - 8u);
            CHECK(trunc != NULL);
            memcpy(trunc, page, page_len - 8u);
            wr_u32_le_t(trunc + 12u, hinfo.payload_bytes - 8u);
            CHECK(tripi_ckpt_hybrid_page_inspect(trunc, page_len - 8u, &hinfo, err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
            free(trunc);

            /* Invalid v2 flags (0x0000, 0x0006, 0x0008) rejected via shared helper */
            page[6u] = 0x00u;
            CHECK(tripi_ckpt_hybrid_page_inspect(page, page_len, &hinfo, err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
            page[6u] = 0x06u;
            CHECK(tripi_ckpt_hybrid_page_inspect(page, page_len, &hinfo, err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
            page[6u] = 0x08u;
            CHECK(tripi_ckpt_hybrid_page_inspect(page, page_len, &hinfo, err, sizeof(err)) ==
                  TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);

            free(page);
        }
    }

    /* 2. H7(b): CHSP last_hidden_valid == 0 MUST be rejected fail-closed */
    {
        size_t chsp_len = 0u;
        uint64_t exp_rec = 0u;
        uint8_t *chsp = build_geom_chsp_page(1u, 0u, 8u, 4096u, model_fp, tok_fp,
                                             zero_adp, pfx_fp, &chsp_len, &exp_rec);
        CHECK(chsp != NULL);
        TriPiCkptHybridPageInfo hinfo;
        CHECK(tripi_ckpt_hybrid_page_inspect(chsp, chsp_len, &hinfo, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);
        chsp[152u + 53u] = 0u; /* last_hidden_valid = 0 */
        CHECK(tripi_ckpt_hybrid_page_inspect(chsp, chsp_len, &hinfo, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
        free(chsp);
    }

    /* 3. A-E1: Sealing an adapter-free page into a reused manifest clears HAS_ADAPTERS & resets digest */
    {
        size_t len_adp = 0u, len_base = 0u;
        uint64_t rec1 = 0u, rec2 = 0u;
        uint8_t *pg_adp = build_geom_chsp_page(2u, 0x0002u, 8u, 4096u, model_fp, tok_fp,
                                               nonzero_adp, pfx_fp, &len_adp, &rec1);
        uint8_t *pg_base = build_geom_chsp_page(2u, 0x0002u, 8u, 4096u, model_fp, tok_fp,
                                                zero_adp, pfx_fp, &len_base, &rec2);
        CHECK(pg_adp != NULL && pg_base != NULL);

        TriPiKvAllocConfig alloc;
        TriPiKvSlotProfile prof;
        make_test_kv_cfg(&alloc, &prof);
        alloc.recurrent_state_bytes = (size_t)rec2;

        TriPiCkptTransferManifest m;
        tripi_ckpt_transfer_manifest_init(&m);
        CHECK(tripi_ckpt_transfer_bind_kv_profile(&m, &alloc, &prof, 8u) == TRIPI_CKPT_XFER_OK);

        char empty_adp_hex[TRIPI_SHA256_HEX];
        CHECK(tripi_ckpt_transfer_adapter_digest(NULL, 0u, empty_adp_hex) == TRIPI_CKPT_XFER_OK);

        /* First seal adapter-bearing page */
        TriPiCkptHybridPageInfo hi_adp;
        CHECK(tripi_ckpt_transfer_seal_hybrid_page(&m, pg_adp, len_adp, &hi_adp, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);
        CHECK((m.flags & TRIPI_CKPT_FLAG_HAS_ADAPTERS) != 0u);
        CHECK(strcmp(m.adapter_sha256, hi_adp.adapter_sha256) == 0);
        CHECK(strcmp(m.adapter_sha256, empty_adp_hex) != 0);

        /* Reuse SAME manifest to seal adapter-free page (no manifest_init!) */
        TriPiCkptHybridPageInfo hi_base;
        CHECK(tripi_ckpt_transfer_seal_hybrid_page(&m, pg_base, len_base, &hi_base, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);
        CHECK((m.flags & TRIPI_CKPT_FLAG_HAS_ADAPTERS) == 0u);
        CHECK(strcmp(m.adapter_sha256, empty_adp_hex) == 0);

        snprintf(m.tenant_id, sizeof(m.tenant_id), "tenant-reuse");
        snprintf(m.source_peer_id, sizeof(m.source_peer_id), "board-reuse-a");
        m.created_unix_ms = 1766400020000ULL;
        m.generation = 1ULL;
        m.page_id = 4099ULL;
        CHECK(tripi_ckpt_transfer_sign(&m, k_peer_secret, sizeof(k_peer_secret), err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);

        TriPiCkptTransferExpect exp;
        memset(&exp, 0, sizeof(exp));
        exp.dst_alloc = &alloc;
        exp.dst_profile = &prof;
        exp.expected_adapter_sha256 = empty_adp_hex;
        CHECK(tripi_ckpt_transfer_verify(&m, k_peer_secret, sizeof(k_peer_secret),
                                         &exp, pg_base, len_base, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_OK);

        free(pg_adp);
        free(pg_base);
    }
}

/* ---- 13. S4-F5/F6/F7: Manifest Handle Auth, Derived page_id, Peer-Scoped & Two-Phase Replay Guard ---- */

static void test_handle_page_id_peer_scoped_and_two_phase_guard(void) {
    TransferFixture fx;
    build_valid_fixture(&fx);
    char err[256];

    /* S4-F5: Handle round-trip, HMAC binding, invalid handle rejection, effective_handle */
    snprintf(fx.manifest.handle, sizeof(fx.manifest.handle), "custom_page_01:v2");
    CHECK(tripi_ckpt_transfer_sign(&fx.manifest, k_peer_secret, sizeof(k_peer_secret),
                                   err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    char json_buf[8192];
    size_t jlen = 0u;
    CHECK(tripi_ckpt_transfer_to_json(&fx.manifest, json_buf, sizeof(json_buf), &jlen,
                                      err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(strstr(json_buf, "\"handle\":\"custom_page_01:v2\"") != NULL);

    TriPiCkptTransferManifest dec;
    CHECK(tripi_ckpt_transfer_from_json(json_buf, jlen, &dec, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(dec.handle, "custom_page_01:v2") == 0);
    CHECK(tripi_ckpt_transfer_verify(&dec, k_peer_secret, sizeof(k_peer_secret),
                                     &fx.expect, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_OK);

    /* Tampering or stripping manifest handle MUST fail HMAC verification */
    TriPiCkptTransferManifest tam = dec;
    snprintf(tam.handle, sizeof(tam.handle), "custom_page_02:v2");
    CHECK(tripi_ckpt_transfer_verify(&tam, k_peer_secret, sizeof(k_peer_secret),
                                     NULL, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUTH_FAILED);
    tam.handle[0] = '\0';
    CHECK(tripi_ckpt_transfer_verify(&tam, k_peer_secret, sizeof(k_peer_secret),
                                     NULL, fx.payload, sizeof(fx.payload),
                                     err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_AUTH_FAILED);

    /* Invalid handle characters rejected */
    TriPiCkptTransferManifest badh = fx.manifest;
    snprintf(badh.handle, sizeof(badh.handle), "../bad_handle");
    CHECK(tripi_ckpt_transfer_sign(&badh, k_peer_secret, sizeof(k_peer_secret),
                                   err, sizeof(err)) == TRIPI_CKPT_XFER_ERR_INVALID);

    /* Effective handle helper: custom, conflict rejection, and auto-derived fallbacks */
    char eff_h[TRIPI_CKPT_XFER_HANDLE_MAX];
    CHECK(tripi_ckpt_transfer_effective_handle(&dec, NULL, eff_h, sizeof(eff_h)) == TRIPI_CKPT_XFER_OK);
    CHECK(strcmp(eff_h, "custom_page_01:v2") == 0);
    CHECK(tripi_ckpt_transfer_effective_handle(&dec, "other_handle", eff_h, sizeof(eff_h)) ==
          TRIPI_CKPT_XFER_ERR_INVALID);
    dec.handle[0] = '\0';
    dec.state_format = TRIPI_CKPT_FMT_MKKV_V2;
    CHECK(tripi_ckpt_transfer_effective_handle(&dec, NULL, eff_h, sizeof(eff_h)) == TRIPI_CKPT_XFER_OK);
    CHECK(strncmp(eff_h, "mkkv_", 5u) == 0 && strlen(eff_h) == 37u);
    dec.state_format = TRIPI_CKPT_FMT_HYBRID_CHSP_V1;
    CHECK(tripi_ckpt_transfer_effective_handle(&dec, NULL, eff_h, sizeof(eff_h)) == TRIPI_CKPT_XFER_OK);
    CHECK(strncmp(eff_h, "chsp_", 5u) == 0 && strlen(eff_h) == 29u);
    dec.state_format = TRIPI_CKPT_FMT_HYBRID_MHSP_V1;
    CHECK(tripi_ckpt_transfer_effective_handle(&dec, NULL, eff_h, sizeof(eff_h)) == TRIPI_CKPT_XFER_OK);
    CHECK(strncmp(eff_h, "mhsp_", 5u) == 0 && strlen(eff_h) == 29u);
    dec.state_format = TRIPI_CKPT_FMT_V4_SNAPSHOT;
    CHECK(tripi_ckpt_transfer_effective_handle(&dec, NULL, eff_h, sizeof(eff_h)) == TRIPI_CKPT_XFER_OK);
    CHECK(strncmp(eff_h, "v4_", 3u) == 0 && strlen(eff_h) == 27u);

    /* S4-F6: Deterministic non-zero page_id derivation */
    uint64_t p1 = tripi_ckpt_transfer_derive_page_id("tenant-a", "handle-1", NULL, NULL);
    uint64_t p2 = tripi_ckpt_transfer_derive_page_id("tenant-a", "handle-2", NULL, NULL);
    uint64_t p3 = tripi_ckpt_transfer_derive_page_id("tenant-b", "handle-1", NULL, NULL);
    uint64_t p4 = tripi_ckpt_transfer_derive_page_id("tenant-a", NULL, "prefix-aaa", NULL);
    uint64_t p5 = tripi_ckpt_transfer_derive_page_id("tenant-a", NULL, "prefix-bbb", NULL);
    CHECK(p1 != 0ULL && p1 == tripi_ckpt_transfer_derive_page_id("tenant-a", "handle-1", NULL, NULL));
    CHECK(p1 != p2 && p1 != p3 && p4 != p5 && p1 != p4);

    /* S4-F6 + S4-F7: Peer-scoped & two-phase reserve/abort/commit replay guard */
    TriPiCkptGenerationGuard *g = tripi_ckpt_gen_guard_create(16u);
    CHECK(g != NULL);

    /* Reserve peer-a gen=1, reject concurrent duplicate reserve, abort -> retry succeeds! */
    CHECK(tripi_ckpt_gen_guard_reserve_peer(g, "peer-a", "tenant-a", 42ULL, 1ULL) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_gen_guard_reserve_peer(g, "peer-a", "tenant-a", 42ULL, 1ULL) ==
          TRIPI_CKPT_XFER_ERR_STALE_GENERATION);
    uint64_t peeked = 0ULL;
    CHECK(!tripi_ckpt_gen_guard_peek_peer(g, "peer-a", "tenant-a", 42ULL, &peeked));

    /* Abort transient failure -> exact same (peer-a, tenant-a, 42, gen=1) retry MUST succeed */
    tripi_ckpt_gen_guard_abort_peer(g, "peer-a", "tenant-a", 42ULL, 1ULL);
    CHECK(tripi_ckpt_gen_guard_reserve_peer(g, "peer-a", "tenant-a", 42ULL, 1ULL) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_gen_guard_commit_peer(g, "peer-a", "tenant-a", 42ULL, 1ULL) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_gen_guard_peek_peer(g, "peer-a", "tenant-a", 42ULL, &peeked) && peeked == 1ULL);

    /* Replay of peer-a gen=1 is rejected */
    CHECK(tripi_ckpt_gen_guard_reserve_peer(g, "peer-a", "tenant-a", 42ULL, 1ULL) ==
          TRIPI_CKPT_XFER_ERR_STALE_GENERATION);

    /* Independent peer-b exporting exact same (tenant-a, page_id=42, gen=1) MUST NOT collide! */
    CHECK(tripi_ckpt_gen_guard_reserve_peer(g, "peer-b", "tenant-a", 42ULL, 1ULL) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_gen_guard_commit_peer(g, "peer-b", "tenant-a", 42ULL, 1ULL) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_gen_guard_peek_peer(g, "peer-b", "tenant-a", 42ULL, &peeked) && peeked == 1ULL);

    /* Abort on a higher generation preserves previous committed watermark (1) */
    CHECK(tripi_ckpt_gen_guard_reserve_peer(g, "peer-a", "tenant-a", 42ULL, 2ULL) == TRIPI_CKPT_XFER_OK);
    tripi_ckpt_gen_guard_abort_peer(g, "peer-a", "tenant-a", 42ULL, 2ULL);
    CHECK(tripi_ckpt_gen_guard_peek_peer(g, "peer-a", "tenant-a", 42ULL, &peeked) && peeked == 1ULL);
    CHECK(tripi_ckpt_gen_guard_reserve_peer(g, "peer-a", "tenant-a", 42ULL, 2ULL) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_gen_guard_commit_peer(g, "peer-a", "tenant-a", 42ULL, 2ULL) == TRIPI_CKPT_XFER_OK);
    CHECK(tripi_ckpt_gen_guard_peek_peer(g, "peer-a", "tenant-a", 42ULL, &peeked) && peeked == 2ULL);

    tripi_ckpt_gen_guard_destroy(g);
}

/* ---- 14. Cross-engine parity fixes 1d & 3d: v1.2.0 MLA/FWHT inspect + full-page decoded byte scan & env caps ---- */

static uint8_t *build_v120_mkkv_v2_blob(uint8_t scope_id,
                                        uint16_t n_layers,
                                        const uint16_t *layer_ids,
                                        const uint16_t *head_dims,
                                        const uint8_t *quant_ids,
                                        uint16_t n_kv_heads,
                                        uint32_t n_tokens,
                                        size_t *out_len) {
    const bool is_mla = (scope_id == 9u);
    size_t total = 20u + (size_t)n_layers * 24u;
    size_t k_lens[4] = {0}, v_lens[4] = {0}, ks_lens[4] = {0}, vs_lens[4] = {0};
    for (uint16_t i = 0u; i < n_layers; i++) {
        size_t elems = (size_t)n_tokens * (size_t)n_kv_heads * (size_t)head_dims[i];
        uint8_t q = quant_ids[i];
        if (q == 1u) {
            k_lens[i] = elems * 2u;
            v_lens[i] = is_mla ? 0u : elems * 2u;
        } else if (q == 2u) {
            k_lens[i] = elems;
            v_lens[i] = is_mla ? 0u : elems;
            ks_lens[i] = (elems / 32u) * 2u;
            vs_lens[i] = is_mla ? 0u : (elems / 32u) * 2u;
        } else if (q == 3u || q == 5u || q == 6u || q == 7u) {
            k_lens[i] = elems / 2u;
            v_lens[i] = is_mla ? 0u : (elems / 2u);
            ks_lens[i] = (elems / 32u) * 2u;
            vs_lens[i] = is_mla ? 0u : (elems / 32u) * 2u;
        } else if (q == 4u) {
            k_lens[i] = elems;
            v_lens[i] = elems / 2u;
            ks_lens[i] = (elems / 32u) * 2u;
            vs_lens[i] = (elems / 32u) * 2u;
        }
        total += k_lens[i] + v_lens[i] + ks_lens[i] + vs_lens[i];
    }

    uint8_t *buf = (uint8_t *)calloc(1u, total);
    if (!buf) return NULL;
    memcpy(buf, "MKKV", 4u);
    wr_u16_le_t(buf + 4u, 2u);
    buf[6u] = scope_id;
    buf[7u] = 0xFFu;
    wr_u16_le_t(buf + 8u, 0u);
    wr_u16_le_t(buf + 10u, n_kv_heads);
    wr_u32_le_t(buf + 12u, n_tokens);
    wr_u16_le_t(buf + 16u, n_layers);
    wr_u16_le_t(buf + 18u, 0u);

    size_t pos = 20u;
    for (uint16_t i = 0u; i < n_layers; i++) {
        uint8_t *d = buf + pos;
        wr_u16_le_t(d + 0u, layer_ids[i]);
        wr_u16_le_t(d + 2u, head_dims[i]);
        d[4u] = quant_ids[i];
        d[5u] = (quant_ids[i] == 1u) ? 0u : 32u;
        d[6u] = 0u;
        d[7u] = 0u;
        wr_u32_le_t(d + 8u,  (uint32_t)k_lens[i]);
        wr_u32_le_t(d + 12u, (uint32_t)v_lens[i]);
        wr_u32_le_t(d + 16u, (uint32_t)ks_lens[i]);
        wr_u32_le_t(d + 20u, (uint32_t)vs_lens[i]);
        pos += 24u + k_lens[i] + v_lens[i] + ks_lens[i] + vs_lens[i];
    }
    *out_len = total;
    return buf;
}

static void test_ckpt_v120_and_full_page_byte_caps(void) {
    unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES");
    unsetenv("MONGRELKV_MAX_BLOB_BYTES");
    unsetenv("TRIPI_MKKV_MAX_DECODED_BYTES");
    unsetenv("MONGRELKV_MAX_DECODED_BYTES");

    char err[256];
    TriPiCkptMkkvV2Info info;

    /* 1. v1.2.0 generic_global (scope_id=8) with FWHT layer_quant_id 4 & 5 */
    {
        const uint16_t lids[2] = { 0u, 1u };
        const uint16_t hds[2]  = { 128u, 128u };
        const uint8_t  qs[2]   = { 4u, 5u };
        size_t blen = 0u;
        uint8_t *blob = build_v120_mkkv_v2_blob(8u, 2u, lids, hds, qs, 2u, 4u, &blen);
        CHECK(blob != NULL);
        CHECK(tripi_ckpt_mkkv_v2_inspect(blob, blen, &info, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
        CHECK(info.scope_id == 8u && info.n_layers == 2u && !info.has_local);
        CHECK((info.quant_mask & TRIPI_MKKV_QUANT_MASK_K_INT8_V_INT4_G32_FWHT) != 0u);
        CHECK((info.quant_mask & TRIPI_MKKV_QUANT_MASK_K_INT4_V_INT4_G32_FWHT) != 0u);

        /* Full-page decoded byte scan: 2 layers x (4 * 2 * 128) elems x 2 (K+V) x 4B FP32 = 16384 bytes total!
         * Setting decoded cap to 4096 (smaller than layer 0 alone = 8192) MUST still report exact FULL-PAGE
         * minimum "at least 16384", not partial layer-0 8192! */
        setenv("MONGRELKV_MAX_DECODED_BYTES", "4096", 1);
        err[0] = '\0';
        CHECK(tripi_ckpt_mkkv_v2_inspect(blob, blen, &info, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
        CHECK(strstr(err, "MONGRELKV_MAX_DECODED_BYTES") != NULL &&
              strstr(err, "at least 16384") != NULL);

        /* Blob cap tighter than blen + tight decoded cap -> blob cap MUST fire FIRST with exact min hint! */
        char small_b[32], want_min[64];
        snprintf(small_b, sizeof(small_b), "%zu", blen - 1u);
        snprintf(want_min, sizeof(want_min), "at least %zu", blen);
        setenv("MONGRELKV_MAX_BLOB_BYTES", small_b, 1);
        err[0] = '\0';
        CHECK(tripi_ckpt_mkkv_v2_inspect(blob, blen, &info, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
        CHECK(strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL &&
              strstr(err, want_min) != NULL);

        unsetenv("MONGRELKV_MAX_BLOB_BYTES");
        unsetenv("MONGRELKV_MAX_DECODED_BYTES");
        free(blob);
    }

    /* 2. v1.2.0 generic_mla (scope_id=9) with quant_id=6 (hd=512) & quant_id=7 (hd=576 b512) */
    {
        const uint16_t lids[1] = { 0u };
        const uint16_t hd512[1] = { 512u };
        const uint16_t hd576[1] = { 576u };
        const uint8_t q6[1] = { 6u };
        const uint8_t q7[1] = { 7u };
        const uint8_t q4[1] = { 4u };
        size_t blen = 0u;

        uint8_t *b6 = build_v120_mkkv_v2_blob(9u, 1u, lids, hd512, q6, 1u, 4u, &blen);
        CHECK(b6 != NULL);
        CHECK(tripi_ckpt_mkkv_v2_inspect(b6, blen, &info, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
        CHECK(info.scope_id == 9u && (info.quant_mask & TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT) != 0u);
        free(b6);

        uint8_t *b7 = build_v120_mkkv_v2_blob(9u, 1u, lids, hd576, q7, 1u, 4u, &blen);
        CHECK(b7 != NULL);
        CHECK(tripi_ckpt_mkkv_v2_inspect(b7, blen, &info, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
        CHECK(info.scope_id == 9u && (info.quant_mask & TRIPI_MKKV_QUANT_MASK_MLA_INT4_G32_FWHT_B512) != 0u);
        free(b7);

        /* Reject quant=7 on wrong head_dim (512 != 576) and non-MLA quant=4 on scope=9 */
        uint8_t *bad7 = build_v120_mkkv_v2_blob(9u, 1u, lids, hd512, q7, 1u, 4u, &blen);
        CHECK(bad7 != NULL);
        CHECK(tripi_ckpt_mkkv_v2_inspect(bad7, blen, &info, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
        free(bad7);

        uint8_t *bad4 = build_v120_mkkv_v2_blob(9u, 1u, lids, hd512, q4, 1u, 4u, &blen);
        CHECK(bad4 != NULL);
        CHECK(tripi_ckpt_mkkv_v2_inspect(bad4, blen, &info, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
        free(bad4);
    }

    /* 3. Hybrid page inspect env caps & exact min hints */
    {
        uint8_t fp[32];
        memset(fp, 0x33, sizeof(fp));
        size_t plen = 0u;
        uint8_t *hp = build_valid_hybrid_page(true, 8u, 1024u, fp, fp, fp, fp, 1024u, &plen);
        CHECK(hp != NULL);

        TriPiCkptHybridPageInfo hinfo;
        char small_b[32], want_min[64];
        snprintf(small_b, sizeof(small_b), "%zu", plen - 1u);
        snprintf(want_min, sizeof(want_min), "at least %zu", plen);
        setenv("MONGRELKV_MAX_BLOB_BYTES", small_b, 1);
        err[0] = '\0';
        CHECK(tripi_ckpt_hybrid_page_inspect(hp, plen, &hinfo, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);
        CHECK(strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL && strstr(err, want_min) != NULL);

        setenv("MONGRELKV_MAX_BLOB_BYTES", "invalid_cap", 1);
        CHECK(tripi_ckpt_hybrid_page_inspect(hp, plen, &hinfo, err, sizeof(err)) ==
              TRIPI_CKPT_XFER_ERR_PAYLOAD_INVALID);

        unsetenv("MONGRELKV_MAX_BLOB_BYTES");
        unsetenv("MONGRELKV_MAX_DECODED_BYTES");
        CHECK(tripi_ckpt_hybrid_page_inspect(hp, plen, &hinfo, err, sizeof(err)) == TRIPI_CKPT_XFER_OK);
        free(hp);
    }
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
    RUN_TEST(test_v4_snapshot_tv4s_roundtrip_and_rejections);
    RUN_TEST(test_mkkv_v2_manifest_seal_verify_and_rejections);
    RUN_TEST(test_hybrid_chsp_and_mhsp_v1_roundtrip_and_cross_family_rejection);
    RUN_TEST(test_hybrid_v2_verify_last_hidden_and_reused_manifest_adapter);
    RUN_TEST(test_handle_page_id_peer_scoped_and_two_phase_guard);
    RUN_TEST(test_ckpt_v120_and_full_page_byte_caps);

    printf("Result: %d/%d tests passed (%d failed)\n",
           g_tests_run - g_tests_failed, g_tests_run, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
