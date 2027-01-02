/*
 * test_cascade_hybrid_unit.c - Host unit tests for the CHSP v1 hybrid-state page codec.
 *
 * Build & run:
 *   cc -std=gnu11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Icsrc \
 *      tests/host/test_cascade_hybrid_unit.c csrc/tripi_nemotron_h.c \
 *      csrc/tripi_gguf.c csrc/tripi_hash.c -lm -pthread -o /tmp/test_cascade_hybrid_unit
 *   /tmp/test_cascade_hybrid_unit
 */
#include "tripi_nemotron_h.h"
#include "tripi_hash.h"
#include "tripi_hybrid_cache.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

#define ENVELOPE_BYTES 152u
#define FAMILY_FIXED  58u
#define KV_F16        0u
#define KV_Q8_0       1u
#define KV_F32        2u

static const char *k_contract = "pure_nope";
static const char *k_pattern  = "ME*M";

static void make_mini_cfg(TriPiNemotronHConfig *cfg, int32_t head_dim) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers     = 4;
    cfg->hidden_size  = 32;
    cfg->vocab_size   = 64;
    cfg->max_context  = 64;
    cfg->rms_norm_eps = 1e-5f;

    cfg->n_heads    = 4;
    cfg->n_kv_heads = 2;
    cfg->head_dim   = head_dim;
    cfg->rope_dim   = 0;
    cfg->rope_theta = 10000.0f;

    cfg->ssm_conv_kernel = 4;
    cfg->ssm_state_size  = 8;
    cfg->ssm_n_groups    = 2;
    cfg->ssm_inner_size  = 64;
    cfg->ssm_n_heads     = 4;
    cfg->ssm_head_dim    = 16;

    cfg->n_experts             = 4;
    cfg->n_experts_used        = 2;
    cfg->moe_ff_size           = 32;
    cfg->shared_ff_size        = 32;
    cfg->n_shared_experts      = 1;
    cfg->norm_topk_prob        = true;
    cfg->routed_scaling_factor = 1.0f;

    tripi_nh_detect_layer_types(NULL, NULL, cfg->n_layers, k_pattern, cfg->layer_types);
    cfg->n_mamba_layers = 2;
    cfg->n_moe_layers   = 1;
    cfg->n_attn_layers  = 1;
}

static TriPiNemotronH *make_model(TriPiNemotronHKvType kv, int32_t head_dim, int32_t max_seq) {
    TriPiNemotronHConfig cfg;
    make_mini_cfg(&cfg, head_dim);
    TriPiNemotronHOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.max_seq_len = max_seq;
    opts.n_threads   = 1;
    opts.kv_type     = kv;
    opts.chunk_size  = 4;
    char err[256] = {0};
    TriPiNemotronH *m = tripi_nh_create_synthetic(&cfg, &opts, 0x51EDULL, err, sizeof(err));
    if (!m) fprintf(stderr, "synthetic model creation failed: %s\n", err);
    return m;
}

typedef struct {
    size_t conv_elems;
    size_t ssm_elems;
    size_t mamba_layer_bytes;
    size_t head_bytes;
    size_t attn_tensor_bytes;
    size_t header_bytes;
    size_t payload_bytes;
    size_t mamba_total;
    size_t attn_total;
} Lay;

static uint16_t rd16(const uint8_t *p) { return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8)); }
static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void wr16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu); }
static void wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void compute_layout(const TriPiNemotronH *m, uint8_t kv_type, size_t n_pos, Lay *lay) {
    const TriPiNemotronHConfig *c = tripi_nh_config(m);
    size_t conv_dim = (size_t)c->ssm_inner_size + 2u * (size_t)c->ssm_n_groups * (size_t)c->ssm_state_size;
    lay->conv_elems = (size_t)(c->ssm_conv_kernel - 1) * conv_dim;
    lay->ssm_elems  = (size_t)c->ssm_n_heads * (size_t)c->ssm_head_dim * (size_t)c->ssm_state_size;
    lay->mamba_layer_bytes = (lay->conv_elems + lay->ssm_elems) * 4u;
    lay->head_bytes = (kv_type == KV_Q8_0) ? ((size_t)c->head_dim / 32u) * 34u : (size_t)c->head_dim * 2u;
    lay->attn_tensor_bytes = n_pos * (size_t)c->n_kv_heads * lay->head_bytes;
    lay->mamba_total = (size_t)c->n_mamba_layers * lay->mamba_layer_bytes;
    lay->attn_total  = (size_t)c->n_attn_layers * 2u * lay->attn_tensor_bytes;
    lay->header_bytes = ENVELOPE_BYTES + FAMILY_FIXED + strlen(k_contract) + strlen(k_pattern);
    lay->payload_bytes = lay->mamba_total + lay->attn_total + (size_t)c->hidden_size * 4u;
}

static void fill_fp(uint8_t fp[32], uint8_t seed) { memset(fp, seed, 32); }

static uint8_t *capture_page(TriPiNemotronH *m, const uint8_t mfp[32], const uint8_t tfp[32],
                             const uint8_t afp[32], const uint8_t psha[32], size_t *out_len) {
    size_t need = tripi_nh_chsp_size(m, strlen(k_contract), strlen(k_pattern));
    if (need == 0) return NULL;
    uint8_t *buf = (uint8_t *)malloc(need);
    if (!buf) return NULL;
    size_t len = 0;
    int rc = tripi_nh_chsp_serialize(m, mfp, tfp, afp, psha, k_contract, k_pattern, buf, need, &len);
    if (rc != 0 || len != need) { free(buf); return NULL; }
    *out_len = len;
    return buf;
}

/* --------------------------------------------------------------------------
 * 1. Wire format + bit-exact round trip (F16 and Q8_0)
 * -------------------------------------------------------------------------- */
static void test_round_trip(TriPiNemotronHKvType kv, uint8_t kv_wire) {
    char label[128];
    snprintf(label, sizeof(label), "kv_type=%u", (unsigned)kv_wire);

    TriPiNemotronH *m = make_model(kv, 32, 32);
    CHECK(m != NULL, "synthetic model created");
    if (!m) return;

    uint8_t mfp[32], tfp[32], afp[32], psha[32];
    fill_fp(mfp, 0x11); fill_fp(tfp, 0x22); fill_fp(afp, 0x33); fill_fp(psha, 0x44);

    const int32_t prompt[5] = { 3, 17, 5, 41, 12 };
    CHECK(tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0, "prefix prefill succeeds");

    const float *lh = tripi_nh_last_hidden(m);
    CHECK(lh != NULL, "last_hidden available after prefill");
    float lh_ref[64];
    if (lh) memcpy(lh_ref, lh, 32u * sizeof(float));

    size_t len = 0;
    uint8_t *page = capture_page(m, mfp, tfp, afp, psha, &len);
    CHECK(page != NULL, "CHSP serialize succeeds");
    if (!page) { tripi_nh_close(m); return; }

    Lay lay;
    compute_layout(m, kv_wire, 5u, &lay);
    CHECK(len == lay.header_bytes + lay.payload_bytes, "page length equals header_bytes + payload_bytes");

    /* Envelope */
    CHECK(memcmp(page, "CHSP", 4) == 0, "magic is CHSP");
    CHECK(rd16(page + 4) == 1u, "version is 1");
    CHECK(rd16(page + 6) == 0u, "flags are zero");
    CHECK(rd32(page + 8) == (uint32_t)lay.header_bytes, "header_bytes matches the family header");
    CHECK(rd32(page + 12) == (uint32_t)lay.payload_bytes, "payload_bytes matches the derived sections");
    CHECK(rd32(page + 16) == 5u, "n_pos is the prefill length");
    CHECK(rd32(page + 20) == 32u, "tmax is the served max_seq_len");
    CHECK(memcmp(page + 24, mfp, 32) == 0, "model fingerprint recorded");
    CHECK(memcmp(page + 56, tfp, 32) == 0, "tokenizer fingerprint recorded");
    CHECK(memcmp(page + 88, afp, 32) == 0, "adapter fingerprint recorded");
    CHECK(memcmp(page + 120, psha, 32) == 0, "prefix token digest recorded");

    /* Family header */
    const uint8_t *fam = page + ENVELOPE_BYTES;
    const TriPiNemotronHConfig *c = tripi_nh_config(m);
    CHECK(rd32(fam + 0) == (uint32_t)c->hidden_size, "family header hidden");
    CHECK(rd32(fam + 4) == (uint32_t)c->n_mamba_layers, "family header n_mamba");
    CHECK(rd32(fam + 8) == (uint32_t)c->n_attn_layers, "family header n_attn");
    CHECK(rd32(fam + 12) == (uint32_t)c->n_heads, "family header n_heads");
    CHECK(rd32(fam + 16) == (uint32_t)c->n_kv_heads, "family header n_kv_heads");
    CHECK(rd32(fam + 20) == (uint32_t)c->head_dim, "family header head_dim");
    CHECK(rd32(fam + 24) == (uint32_t)c->rope_dim, "family header rope_dim");
    CHECK(rd32(fam + 24) == 0u, "family header rope_dim is 0 (pure NoPE)");
    CHECK(rd32(fam + 28) == (uint32_t)c->ssm_conv_kernel, "family header ssm_conv_kernel");
    CHECK(rd32(fam + 32) == (uint32_t)c->ssm_inner_size, "family header ssm_inner_size");
    CHECK(rd32(fam + 36) == (uint32_t)c->ssm_n_groups, "family header ssm_n_groups");
    CHECK(rd32(fam + 40) == (uint32_t)c->ssm_state_size, "family header ssm_state_size");
    CHECK(rd32(fam + 44) == (uint32_t)c->ssm_n_heads, "family header ssm_n_heads");
    CHECK(rd32(fam + 48) == (uint32_t)c->ssm_head_dim, "family header ssm_head_dim");
    CHECK(fam[52] == kv_wire, "family header kv_type");
    CHECK(fam[53] == 1u, "family header last_hidden_valid is 1");
    CHECK(rd16(fam + 54) == (uint16_t)strlen(k_contract), "position_contract_len");
    CHECK(rd16(fam + 56) == (uint16_t)strlen(k_pattern), "layer_pattern_len");
    CHECK(memcmp(fam + FAMILY_FIXED, k_contract, strlen(k_contract)) == 0, "position contract bytes");
    CHECK(memcmp(fam + FAMILY_FIXED + strlen(k_contract), k_pattern, strlen(k_pattern)) == 0,
          "layer pattern bytes");

    /* Derived lengths */
    size_t conv_dim = (size_t)c->ssm_inner_size + 2u * (size_t)c->ssm_n_groups * (size_t)c->ssm_state_size;
    CHECK(lay.conv_elems == (size_t)(c->ssm_conv_kernel - 1) * conv_dim, "conv elements per Mamba layer");
    CHECK(lay.ssm_elems == (size_t)c->ssm_n_heads * (size_t)c->ssm_head_dim * (size_t)c->ssm_state_size,
          "SSM elements per Mamba layer");
    CHECK(lay.head_bytes == (kv_wire == KV_Q8_0 ? ((size_t)c->head_dim / 32u) * 34u : (size_t)c->head_dim * 2u),
          "head bytes for the recorded kv_type");
    CHECK(lay.attn_tensor_bytes == 5u * (size_t)c->n_kv_heads * lay.head_bytes, "attention tensor bytes");

    /* Reset then restore: last_hidden and a re-serialize must be bit-exact. */
    tripi_nh_reset(m);
    CHECK(tripi_nh_last_hidden(m) == NULL, "last_hidden invalid after reset");
    char err[256] = {0};
    CHECK(tripi_nh_chsp_restore(m, page, len, mfp, tfp, afp, err, sizeof(err)) == 0, "CHSP restore succeeds");
    if (err[0] != '\0') fprintf(stderr, "restore error text: %s\n", err);
    CHECK(tripi_nh_pos(m) == 5, "position restored to n_pos");
    const float *lh2 = tripi_nh_last_hidden(m);
    CHECK(lh2 != NULL, "last_hidden valid after restore");
    if (lh2) CHECK(memcmp(lh2, lh_ref, 32u * sizeof(float)) == 0, "last_hidden restored bit-exactly");

    size_t len2 = 0;
    uint8_t *page2 = capture_page(m, mfp, tfp, afp, psha, &len2);
    CHECK(page2 != NULL, "re-serialize after restore succeeds");
    if (page2) {
        CHECK(len2 == len, "re-serialized length is identical");
        CHECK(memcmp(page2, page, len) == 0, "round trip is bit-exact");
        free(page2);
    }

    /* A capture with no adapter fingerprint records all-zero adapter bytes. */
    size_t len3 = 0;
    uint8_t *page3 = capture_page(m, mfp, tfp, NULL, psha, &len3);
    CHECK(page3 != NULL, "serialize with NULL adapter fingerprint succeeds");
    if (page3) {
        uint8_t zero[32];
        memset(zero, 0, sizeof(zero));
        CHECK(memcmp(page3 + 88, zero, 32) == 0, "absent adapter fingerprint is all zero");
        free(page3);
    }

    free(page);
    tripi_nh_close(m);
    (void)label;
}

/* --------------------------------------------------------------------------
 * 2. Fail-closed restore matrix
 * -------------------------------------------------------------------------- */
static void expect_restore_fail(TriPiNemotronH *m, const uint8_t *page, size_t len,
                                const uint8_t mfp[32], const uint8_t tfp[32], const char *what) {
    int32_t pos_before = tripi_nh_pos(m);
    char err[256] = {0};
    int rc = tripi_nh_chsp_restore(m, page, len, mfp, tfp, NULL, err, sizeof(err));
    if (rc == 0) {
        g_fail++;
        fprintf(stderr, "FAIL: restore unexpectedly succeeded: %s\n", what);
        return;
    }
    if (err[0] == '\0') {
        g_fail++;
        fprintf(stderr, "FAIL: restore failed without a message: %s\n", what);
        return;
    }
    if (tripi_nh_pos(m) != pos_before) {
        g_fail++;
        fprintf(stderr, "FAIL: failed restore mutated position: %s\n", what);
        return;
    }
    g_pass++;
}

static void test_fail_closed(void) {
    TriPiNemotronH *m = make_model(TRIPI_NH_KV_F16, 32, 32);
    CHECK(m != NULL, "model for fail-closed matrix");
    if (!m) return;

    uint8_t mfp[32], tfp[32], afp[32], psha[32];
    fill_fp(mfp, 0x11); fill_fp(tfp, 0x22); fill_fp(afp, 0x33); fill_fp(psha, 0x44);

    const int32_t prompt[5] = { 3, 17, 5, 41, 12 };
    CHECK(tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0, "prefix prefill for fail-closed matrix");

    size_t len = 0;
    uint8_t *page = capture_page(m, mfp, tfp, afp, psha, &len);
    CHECK(page != NULL, "page captured for fail-closed matrix");
    if (!page) { tripi_nh_close(m); return; }

    Lay lay;
    compute_layout(m, KV_F16, 5u, &lay);
    const size_t conv_off = lay.header_bytes;
    const size_t ssm_off  = lay.header_bytes + lay.conv_elems * 4u;
    const size_t lh_off   = lay.header_bytes + lay.mamba_total + lay.attn_total;

    uint8_t *mut = (uint8_t *)malloc(len + 8u);
    CHECK(mut != NULL, "mutation buffer");
    if (!mut) { free(page); tripi_nh_close(m); return; }

    /* wrong magic */
    memcpy(mut, page, len);
    memcpy(mut, "MHSP", 4);
    expect_restore_fail(m, mut, len, mfp, tfp, "wrong magic MHSP");

    /* version != 1 */
    memcpy(mut, page, len);
    wr16(mut + 4, 2u);
    expect_restore_fail(m, mut, len, mfp, tfp, "version != 1");

    /* enable_thinking flag bit set */
    memcpy(mut, page, len);
    wr16(mut + 6, 0x0001u);
    expect_restore_fail(m, mut, len, mfp, tfp, "enable_thinking flag set");

    /* reserved flag bit set */
    memcpy(mut, page, len);
    wr16(mut + 6, 0x0002u);
    expect_restore_fail(m, mut, len, mfp, tfp, "reserved flag bit set");

    /* F32 kv_type */
    memcpy(mut, page, len);
    mut[ENVELOPE_BYTES + 52] = KV_F32;
    expect_restore_fail(m, mut, len, mfp, tfp, "kv_type 2 (F32)");

    /* unknown kv_type */
    memcpy(mut, page, len);
    mut[ENVELOPE_BYTES + 52] = 7u;
    expect_restore_fail(m, mut, len, mfp, tfp, "unknown kv_type");

    /* kv_type mismatch against the served model */
    memcpy(mut, page, len);
    mut[ENVELOPE_BYTES + 52] = KV_Q8_0;
    expect_restore_fail(m, mut, len, mfp, tfp, "kv_type differs from served kv_type");

    /* rope_dim mismatch (legacy bogus 84 vs pure-NoPE 0) */
    memcpy(mut, page, len);
    wr32(mut + ENVELOPE_BYTES + 24, 84u);
    expect_restore_fail(m, mut, len, mfp, tfp, "rope_dim mismatch (84 vs 0)");

    /* Q8_0 with head_dim % 32 != 0 */
    memcpy(mut, page, len);
    mut[ENVELOPE_BYTES + 52] = KV_Q8_0;
    wr32(mut + ENVELOPE_BYTES + 20, 48u);
    expect_restore_fail(m, mut, len, mfp, tfp, "Q8_0 with head_dim 48");

    /* last_hidden_valid == 0 */
    memcpy(mut, page, len);
    mut[ENVELOPE_BYTES + 53] = 0u;
    expect_restore_fail(m, mut, len, mfp, tfp, "last_hidden_valid == 0");

    /* non-finite FP32 in conv state */
    memcpy(mut, page, len);
    wr32(mut + conv_off, 0x7F800000u); /* +inf */
    expect_restore_fail(m, mut, len, mfp, tfp, "non-finite conv FP32");

    /* non-finite FP32 in SSM state */
    memcpy(mut, page, len);
    wr32(mut + ssm_off, 0x7FC00000u); /* NaN */
    expect_restore_fail(m, mut, len, mfp, tfp, "non-finite SSM FP32");

    /* non-finite FP32 in last_hidden */
    memcpy(mut, page, len);
    wr32(mut + lh_off, 0xFF800000u); /* -inf */
    expect_restore_fail(m, mut, len, mfp, tfp, "non-finite last_hidden FP32");

    /* n_pos > tmax */
    memcpy(mut, page, len);
    wr32(mut + 20, 4u);
    expect_restore_fail(m, mut, len, mfp, tfp, "n_pos > tmax");

    /* n_pos == 0 */
    memcpy(mut, page, len);
    wr32(mut + 16, 0u);
    expect_restore_fail(m, mut, len, mfp, tfp, "n_pos == 0");

    /* n_pos above the served max_seq_len */
    memcpy(mut, page, len);
    wr32(mut + 16, 64u);
    wr32(mut + 20, 64u);
    expect_restore_fail(m, mut, len, mfp, tfp, "n_pos above served max_seq_len");

    /* truncated payload */
    memcpy(mut, page, len);
    expect_restore_fail(m, mut, len - 1u, mfp, tfp, "truncated page");

    /* trailing byte (payload_bytes no longer matches the length) */
    memcpy(mut, page, len);
    mut[len] = 0u;
    expect_restore_fail(m, mut, len + 1u, mfp, tfp, "oversized page");

    /* declared payload_bytes disagrees with the derived sections */
    memcpy(mut, page, len);
    wr32(mut + 12, (uint32_t)(lay.payload_bytes + 4u));
    wr32(mut + 8, (uint32_t)(lay.header_bytes - 4u));
    expect_restore_fail(m, mut, len, mfp, tfp, "declared lengths disagree");

    /* page shorter than the common envelope */
    expect_restore_fail(m, page, 100u, mfp, tfp, "page shorter than the envelope");

    /* geometry mismatch */
    memcpy(mut, page, len);
    wr32(mut + ENVELOPE_BYTES + 0, 64u);
    expect_restore_fail(m, mut, len, mfp, tfp, "hidden geometry mismatch");

    memcpy(mut, page, len);
    wr32(mut + ENVELOPE_BYTES + 4, 3u);
    expect_restore_fail(m, mut, len, mfp, tfp, "n_mamba geometry mismatch");

    memcpy(mut, page, len);
    wr32(mut + ENVELOPE_BYTES + 40, 16u);
    expect_restore_fail(m, mut, len, mfp, tfp, "ssm_state_size geometry mismatch");

    /* family header length disagrees with header_bytes */
    memcpy(mut, page, len);
    wr16(mut + ENVELOPE_BYTES + 54, (uint16_t)(strlen(k_contract) + 1u));
    expect_restore_fail(m, mut, len, mfp, tfp, "position_contract_len disagrees");

    /* fingerprint mismatch (page side and expectation side) */
    memcpy(mut, page, len);
    mut[24] ^= 0xFFu;
    expect_restore_fail(m, mut, len, mfp, tfp, "model fingerprint mismatch");
    memcpy(mut, page, len);
    mut[56] ^= 0xFFu;
    expect_restore_fail(m, mut, len, mfp, tfp, "tokenizer fingerprint mismatch");
    uint8_t other[32];
    fill_fp(other, 0x99);
    expect_restore_fail(m, page, len, other, tfp, "expected model fingerprint mismatch");
    expect_restore_fail(m, page, len, mfp, other, "expected tokenizer fingerprint mismatch");

    /* Null arguments fail closed */
    char err[128] = {0};
    CHECK(tripi_nh_chsp_restore(NULL, page, len, mfp, tfp, afp, err, sizeof(err)) != 0, "null model rejected");
    CHECK(tripi_nh_chsp_restore(m, NULL, len, mfp, tfp, afp, err, sizeof(err)) != 0, "null page rejected");
    CHECK(tripi_nh_chsp_restore(m, page, len, NULL, tfp, afp, err, sizeof(err)) != 0, "null model fp rejected");

    /* The valid page still restores after every rejection above. */
    CHECK(tripi_nh_chsp_restore(m, page, len, mfp, tfp, afp, err, sizeof(err)) == 0,
          "valid page restores after the fail-closed matrix");

    free(mut);
    free(page);
    tripi_nh_close(m);
}

/* --------------------------------------------------------------------------
 * 3. Capture-side fail-closed conditions
 * -------------------------------------------------------------------------- */
static void test_serialize_guards(void) {
    uint8_t mfp[32], tfp[32], afp[32], psha[32];
    fill_fp(mfp, 0x11); fill_fp(tfp, 0x22); fill_fp(afp, 0x33); fill_fp(psha, 0x44);

    /* No position yet: nothing to capture. */
    TriPiNemotronH *m = make_model(TRIPI_NH_KV_F16, 32, 32);
    CHECK(m != NULL, "model for serialize guards");
    if (m) {
        CHECK(tripi_nh_chsp_size(m, strlen(k_contract), strlen(k_pattern)) == 0u,
              "size is 0 with no position");
        uint8_t buf[4096];
        size_t out_len = 123u;
        CHECK(tripi_nh_chsp_serialize(m, mfp, tfp, afp, psha, k_contract, k_pattern,
                                      buf, sizeof(buf), &out_len) != 0,
              "serialize fails with no position");
        CHECK(out_len == 0u, "failed serialize reports zero length");
        tripi_nh_close(m);
    }

    /* F32 KV is unreachable through the codec. */
    TriPiNemotronH *mf = make_model(TRIPI_NH_KV_F32, 32, 32);
    CHECK(mf != NULL, "F32 model for serialize guards");
    if (mf) {
        const int32_t prompt[3] = { 1, 2, 3 };
        CHECK(tripi_nh_prefill(mf, prompt, 3, NULL, NULL) == 0, "F32 prefill");
        CHECK(tripi_nh_chsp_size(mf, strlen(k_contract), strlen(k_pattern)) == 0u,
              "F32 kv_type yields no page size");
        uint8_t buf[8192];
        size_t out_len = 0;
        CHECK(tripi_nh_chsp_serialize(mf, mfp, tfp, afp, psha, k_contract, k_pattern,
                                      buf, sizeof(buf), &out_len) != 0,
              "F32 kv_type serialize fails closed");
        tripi_nh_close(mf);
    }

    /* Q8_0 with head_dim % 32 != 0 must fail closed, never fall back to F16. */
    TriPiNemotronH *mq = make_model(TRIPI_NH_KV_Q8_0, 48, 32);
    CHECK(mq != NULL, "Q8_0 head_dim 48 model");
    if (mq) {
        const int32_t prompt[3] = { 1, 2, 3 };
        CHECK(tripi_nh_prefill(mq, prompt, 3, NULL, NULL) == 0, "Q8_0 head_dim 48 prefill");
        CHECK(tripi_nh_chsp_size(mq, strlen(k_contract), strlen(k_pattern)) == 0u,
              "Q8_0 head_dim 48 yields no page size");
        uint8_t buf[8192];
        size_t out_len = 0;
        CHECK(tripi_nh_chsp_serialize(mq, mfp, tfp, afp, psha, k_contract, k_pattern,
                                      buf, sizeof(buf), &out_len) != 0,
              "Q8_0 head_dim 48 serialize fails closed");
        tripi_nh_close(mq);
    }

    /* Output capacity smaller than the page fails closed. */
    TriPiNemotronH *mc = make_model(TRIPI_NH_KV_F16, 32, 32);
    CHECK(mc != NULL, "model for capacity guard");
    if (mc) {
        const int32_t prompt[5] = { 3, 17, 5, 41, 12 };
        CHECK(tripi_nh_prefill(mc, prompt, 5, NULL, NULL) == 0, "prefill for capacity guard");
        size_t need = tripi_nh_chsp_size(mc, strlen(k_contract), strlen(k_pattern));
        CHECK(need > 0u, "page size is positive");
        uint8_t small[64];
        size_t out_len = 0;
        CHECK(tripi_nh_chsp_serialize(mc, mfp, tfp, afp, psha, k_contract, k_pattern,
                                      small, sizeof(small), &out_len) != 0,
              "undersized output buffer fails closed");
        CHECK(tripi_nh_chsp_serialize(mc, NULL, tfp, afp, psha, k_contract, k_pattern,
                                      small, sizeof(small), &out_len) != 0,
              "null model fingerprint fails closed");
        tripi_nh_close(mc);
    }

    /* A u16 contract length overflow is rejected. */
    TriPiNemotronH *mo = make_model(TRIPI_NH_KV_F16, 32, 32);
    if (mo) {
        const int32_t prompt[2] = { 1, 2 };
        CHECK(tripi_nh_prefill(mo, prompt, 2, NULL, NULL) == 0, "prefill for length guard");
        CHECK(tripi_nh_chsp_size(mo, 70000u, 4u) == 0u, "oversized contract length rejected");
        tripi_nh_close(mo);
    }
}

/* --------------------------------------------------------------------------
 * 4. Restore parity: serialize -> reset -> restore -> decode_step
 * -------------------------------------------------------------------------- */
static void test_restore_parity(TriPiNemotronHKvType kv) {
    TriPiNemotronH *m = make_model(kv, 32, 32);
    CHECK(m != NULL, "model for parity");
    if (!m) return;

    uint8_t mfp[32], tfp[32], afp[32], psha[32];
    fill_fp(mfp, 0x11); fill_fp(tfp, 0x22); fill_fp(afp, 0x33); fill_fp(psha, 0x44);

    const int32_t prefix[5] = { 3, 17, 5, 41, 12 };
    const int32_t cont[2]   = { 8, 29 };

    CHECK(tripi_nh_prefill(m, prefix, 5, NULL, NULL) == 0, "prefix prefill");

    size_t len = 0;
    uint8_t *page = capture_page(m, mfp, tfp, afp, psha, &len);
    CHECK(page != NULL, "prefix state captured");
    if (!page) { tripi_nh_close(m); return; }

    /* Uninterrupted continuation from the captured state. */
    float ref_logits[64];
    int32_t ref_tok = -1;
    for (int i = 0; i < 2; i++) {
        int rc = tripi_nh_decode_step(m, cont[i], (i == 1) ? ref_logits : NULL, (i == 1) ? &ref_tok : NULL);
        CHECK(rc == 0, "reference decode step");
    }
    const float *ref_h = tripi_nh_last_hidden(m);
    CHECK(ref_h != NULL, "reference last_hidden");
    float ref_hidden[64];
    if (ref_h) memcpy(ref_hidden, ref_h, 32u * sizeof(float));

    /* serialize -> reset -> restore -> decode_step */
    char err[256] = {0};
    tripi_nh_reset(m);
    CHECK(tripi_nh_chsp_restore(m, page, len, mfp, tfp, afp, err, sizeof(err)) == 0, "restore before continuation");
    CHECK(tripi_nh_pos(m) == 5, "restored position is the prefix length");
    float got_logits[64];
    int32_t got_tok = -1;
    for (int i = 0; i < 2; i++) {
        int rc = tripi_nh_decode_step(m, cont[i], (i == 1) ? got_logits : NULL, (i == 1) ? &got_tok : NULL);
        CHECK(rc == 0, "restored decode step");
    }
    const float *got_h = tripi_nh_last_hidden(m);
    CHECK(got_h != NULL, "restored last_hidden");
    if (got_h) CHECK(memcmp(got_h, ref_hidden, 32u * sizeof(float)) == 0,
                     "restored continuation reproduces last_hidden exactly");
    CHECK(got_tok == ref_tok, "restored continuation reproduces the top-1 token");
    CHECK(memcmp(got_logits, ref_logits, sizeof(ref_logits)) == 0,
          "restored continuation reproduces the logits exactly");

    /* Attention-only ablation must diverge: Mamba state is zeroed first. */
    tripi_nh_reset(m);
    CHECK(tripi_nh_chsp_restore_attn_only(m, page, len, mfp, tfp, afp, err, sizeof(err)) == 0,
          "attention-only restore succeeds");
    CHECK(tripi_nh_pos(m) == 5, "attention-only restore sets the position");
    float abl_logits[64];
    int32_t abl_tok = -1;
    for (int i = 0; i < 2; i++) {
        int rc = tripi_nh_decode_step(m, cont[i], (i == 1) ? abl_logits : NULL, (i == 1) ? &abl_tok : NULL);
        CHECK(rc == 0, "attention-only decode step");
    }
    const float *abl_h = tripi_nh_last_hidden(m);
    int diverged = 0;
    if (abl_h && memcmp(abl_h, ref_hidden, 32u * sizeof(float)) != 0) diverged = 1;
    if (abl_tok != ref_tok) diverged = 1;
    if (memcmp(abl_logits, ref_logits, sizeof(ref_logits)) != 0) diverged = 1;
    CHECK(diverged == 1, "attention-only restore diverges from the full restore");

    free(page);
    tripi_nh_close(m);
}

/* --------------------------------------------------------------------------
 * 5. Pure CHSP validation (no slot mutation), tmax equality, and admission
 * -------------------------------------------------------------------------- */
typedef struct {
    const TriPiNemotronH *m;
    uint8_t model_fp[32];
    uint8_t tok_fp[32];
    uint8_t adapter_fp[32];
} ValidateCtx;

static int chsp_page_validator(void *user, const uint8_t *page, size_t len,
                               char *err, size_t err_cap) {
    const ValidateCtx *c = (const ValidateCtx *)user;
    if (!c || !c->m) return -1;
    return tripi_nh_chsp_validate(c->m, page, len, c->model_fp, c->tok_fp, c->adapter_fp,
                                  err, err_cap);
}

/* Mirrors the load-route contract: admit first, store only on success. */
static TriPiHybridStatus admit_and_store(TriPiHybridCache *cache, const char *handle,
                                         const uint8_t *page, size_t len,
                                         TriPiHybridFamily family,
                                         const TriPiHybridFingerprintPolicy *pol,
                                         const TriPiHybridPageValidator *validator,
                                         char *err, size_t err_cap) {
    TriPiHybridEnvelope env;
    memset(&env, 0, sizeof(env));
    TriPiHybridStatus st = tripi_hybrid_admit_page(page, len, family, pol, validator,
                                                   &env, err, err_cap);
    if (st != TRIPI_HYBRID_OK) return st; /* rejected pages never reach the cache */
    TriPiHybridPageInfo info;
    memset(&info, 0, sizeof(info));
    return tripi_hybrid_cache_put(cache, "t1", handle, page, len, family, pol, &info,
                                  err, err_cap);
}

static void test_validate_pure(void) {
    TriPiNemotronH *m = make_model(TRIPI_NH_KV_F16, 32, 32);
    CHECK(m != NULL, "model for pure validation");
    if (!m) return;

    uint8_t mfp[32], tfp[32], afp[32], psha[32], other[32];
    fill_fp(mfp, 0x11); fill_fp(tfp, 0x22); fill_fp(afp, 0x33); fill_fp(psha, 0x44);
    fill_fp(other, 0x99);

    const int32_t prompt[5] = { 3, 17, 5, 41, 12 };
    CHECK(tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0, "prefill for pure validation");

    size_t len = 0;
    uint8_t *page = capture_page(m, mfp, tfp, afp, psha, &len);
    CHECK(page != NULL, "page for pure validation");
    if (!page) { tripi_nh_close(m); return; }

    const int32_t pos_before = tripi_nh_pos(m);
    const float *lh = tripi_nh_last_hidden(m);
    float lh_ref[64];
    if (lh) memcpy(lh_ref, lh, 32u * sizeof(float));

    char err[256] = {0};
    CHECK(tripi_nh_chsp_validate(m, page, len, mfp, tfp, afp, err, sizeof(err)) == 0,
          "pure validation accepts a served page");
    CHECK(tripi_nh_pos(m) == pos_before, "pure validation leaves the position untouched");
    const float *lh2 = tripi_nh_last_hidden(m);
    CHECK(lh2 != NULL && memcmp(lh2, lh_ref, 32u * sizeof(float)) == 0,
          "pure validation leaves last_hidden untouched");

    /* Adapter fingerprint is enforced when an expectation is supplied. */
    CHECK(tripi_nh_chsp_validate(m, page, len, mfp, tfp, other, err, sizeof(err)) != 0,
          "pure validation rejects an adapter fingerprint mismatch");
    CHECK(err[0] != '\0', "rejected adapter fingerprint reports a reason");
    CHECK(tripi_nh_chsp_validate(m, page, len, mfp, tfp, NULL, err, sizeof(err)) == 0,
          "NULL adapter expectation skips the adapter check");

    uint8_t *mut = (uint8_t *)malloc(len + 8u);
    CHECK(mut != NULL, "mutation buffer for pure validation");
    if (mut) {
        /* Bogus payload */
        memcpy(mut, page, len);
        memcpy(mut, "MHSP", 4);
        CHECK(tripi_nh_chsp_validate(m, mut, len, mfp, tfp, afp, err, sizeof(err)) != 0,
              "pure validation rejects a bogus page magic");

        /* Wrong served geometry */
        memcpy(mut, page, len);
        wr32(mut + ENVELOPE_BYTES + 0, 64u);
        CHECK(tripi_nh_chsp_validate(m, mut, len, mfp, tfp, afp, err, sizeof(err)) != 0,
              "pure validation rejects a wrong-geometry page");

        /* Wrong tmax (served max_seq_len is 32) */
        memcpy(mut, page, len);
        wr32(mut + 20, 64u);
        CHECK(tripi_nh_chsp_validate(m, mut, len, mfp, tfp, afp, err, sizeof(err)) != 0,
              "pure validation rejects tmax != served max_seq_len");

        /* Truncated payload */
        CHECK(tripi_nh_chsp_validate(m, page, len - 1u, mfp, tfp, afp, err, sizeof(err)) != 0,
              "pure validation rejects a truncated page");
        free(mut);
    }

    CHECK(tripi_nh_pos(m) == pos_before, "no rejected validation mutated the slot");

    free(page);
    tripi_nh_close(m);
}

static void test_restore_rejects_tmax_mismatch(void) {
    TriPiNemotronH *m = make_model(TRIPI_NH_KV_F16, 32, 32);
    CHECK(m != NULL, "model for tmax equality");
    if (!m) return;

    uint8_t mfp[32], tfp[32], afp[32], psha[32];
    fill_fp(mfp, 0x11); fill_fp(tfp, 0x22); fill_fp(afp, 0x33); fill_fp(psha, 0x44);

    const int32_t prompt[5] = { 3, 17, 5, 41, 12 };
    CHECK(tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0, "prefill for tmax equality");

    size_t len = 0;
    uint8_t *page = capture_page(m, mfp, tfp, afp, psha, &len);
    CHECK(page != NULL, "page for tmax equality");
    if (!page) { tripi_nh_close(m); return; }

    uint8_t *mut = (uint8_t *)malloc(len);
    CHECK(mut != NULL, "mutation buffer for tmax equality");
    if (mut) {
        char err[256] = {0};
        const int32_t pos_before = tripi_nh_pos(m);

        /* tmax above the served max_seq_len (n_pos still fits) must fail closed. */
        memcpy(mut, page, len);
        wr32(mut + 20, 64u);
        CHECK(tripi_nh_chsp_restore(m, mut, len, mfp, tfp, afp, err, sizeof(err)) != 0,
              "restore rejects tmax above the served max_seq_len");
        CHECK(err[0] != '\0', "tmax mismatch reports a reason");
        CHECK(tripi_nh_pos(m) == pos_before, "rejected tmax restore leaves the position untouched");

        /* tmax below the served max_seq_len must fail closed as well. */
        memcpy(mut, page, len);
        wr32(mut + 20, 16u);
        CHECK(tripi_nh_chsp_restore(m, mut, len, mfp, tfp, afp, err, sizeof(err)) != 0,
              "restore rejects tmax below the served max_seq_len");
        CHECK(tripi_nh_pos(m) == pos_before, "second rejected restore leaves the position untouched");

        /* The unmodified page still restores. */
        CHECK(tripi_nh_chsp_restore(m, page, len, mfp, tfp, afp, err, sizeof(err)) == 0,
              "page with the served tmax restores");
        free(mut);
    }

    free(page);
    tripi_nh_close(m);
}

static void test_admission_never_caches(void) {
    TriPiNemotronH *m = make_model(TRIPI_NH_KV_F16, 32, 32);
    CHECK(m != NULL, "model for admission");
    if (!m) return;

    uint8_t mfp[32], tfp[32], afp[32], psha[32];
    fill_fp(mfp, 0x11); fill_fp(tfp, 0x22); fill_fp(afp, 0x33); fill_fp(psha, 0x44);

    const int32_t prompt[5] = { 3, 17, 5, 41, 12 };
    CHECK(tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0, "prefill for admission");

    size_t len = 0;
    uint8_t *page = capture_page(m, mfp, tfp, afp, psha, &len);
    CHECK(page != NULL, "page for admission");
    if (!page) { tripi_nh_close(m); return; }

    char mhex[TRIPI_SHA256_HEX], thex[TRIPI_SHA256_HEX], ahex[TRIPI_SHA256_HEX];
    tripi_sha256_hex(mfp, mhex);
    tripi_sha256_hex(tfp, thex);
    tripi_sha256_hex(afp, ahex);

    TriPiHybridFingerprintPolicy pol;
    pol.model_fingerprint_hex     = mhex;
    pol.tokenizer_fingerprint_hex = thex;
    pol.adapter_fingerprint_hex   = ahex;

    ValidateCtx vc;
    vc.m = m;
    memcpy(vc.model_fp, mfp, 32u);
    memcpy(vc.tok_fp, tfp, 32u);
    memcpy(vc.adapter_fp, afp, 32u);
    TriPiHybridPageValidator validator;
    validator.validate = chsp_page_validator;
    validator.user     = &vc;

    TriPiHybridCache *cache = tripi_hybrid_cache_create(0u, 0u);
    CHECK(cache != NULL, "cache for admission");
    if (!cache) { free(page); tripi_nh_close(m); return; }

    char err[256] = {0};

    /* Bogus payload, wrong geometry, wrong tmax, and adapter mismatch never enter the cache. */
    uint8_t *mut = (uint8_t *)malloc(len + 8u);
    CHECK(mut != NULL, "mutation buffer for admission");
    if (mut) {
        memcpy(mut, page, len);
        memcpy(mut, "MHSP", 4);
        CHECK(admit_and_store(cache, "bogus", mut, len, TRIPI_HYBRID_FAMILY_CASCADE,
                              &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
              "bogus payload is rejected on load");
        CHECK(tripi_hybrid_cache_entries(cache) == 0u, "bogus payload was never cached");

        memcpy(mut, page, len);
        wr32(mut + ENVELOPE_BYTES + 20, 48u);
        CHECK(admit_and_store(cache, "geom", mut, len, TRIPI_HYBRID_FAMILY_CASCADE,
                              &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
              "wrong geometry is rejected on load");
        CHECK(tripi_hybrid_cache_entries(cache) == 0u, "wrong-geometry page was never cached");

        memcpy(mut, page, len);
        wr32(mut + 20, 64u);
        CHECK(admit_and_store(cache, "tmax", mut, len, TRIPI_HYBRID_FAMILY_CASCADE,
                              &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
              "wrong tmax is rejected on load");
        CHECK(tripi_hybrid_cache_entries(cache) == 0u, "wrong-tmax page was never cached");

        memcpy(mut, page, len);
        mut[88] ^= 0xFFu; /* adapter fingerprint */
        CHECK(admit_and_store(cache, "adapter", mut, len, TRIPI_HYBRID_FAMILY_CASCADE,
                              &pol, &validator, err, sizeof(err)) != TRIPI_HYBRID_OK,
              "adapter fingerprint mismatch is rejected on load");
        CHECK(tripi_hybrid_cache_entries(cache) == 0u, "adapter-mismatch page was never cached");
        free(mut);
    }

    /* The served page is admitted and stored. */
    CHECK(admit_and_store(cache, "good", page, len, TRIPI_HYBRID_FAMILY_CASCADE,
                          &pol, &validator, err, sizeof(err)) == TRIPI_HYBRID_OK,
          "served page is admitted and stored");
    CHECK(tripi_hybrid_cache_entries(cache) == 1u, "only the admitted page is cached");

    tripi_hybrid_cache_destroy(cache);
    free(page);
    tripi_nh_close(m);
}

static void test_v2_and_kv_finiteness_conformance(void) {
    uint8_t mfp[32], tfp[32], afp[32], psha[32];
    fill_fp(mfp, 0x15); fill_fp(tfp, 0x25); fill_fp(afp, 0x35); fill_fp(psha, 0x45);
    const int32_t prompt[5] = { 3, 17, 5, 41, 12 };

    /* 1. F16 KV NaN in CHSP v1 fails closed */
    {
        TriPiNemotronH *m = make_model(TRIPI_NH_KV_F16, 32, 32);
        CHECK(m != NULL && tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0, "CHSP F16 KV NaN prefill");
        size_t len = 0u;
        uint8_t *page = capture_page(m, mfp, tfp, afp, psha, &len);
        CHECK(page != NULL, "CHSP F16 KV NaN capture");
        if (page) {
            Lay lay; compute_layout(m, KV_F16, 5u, &lay);
            uint8_t *mut = (uint8_t *)malloc(len);
            memcpy(mut, page, len);
            size_t kv_off = lay.header_bytes + lay.mamba_total;
            mut[kv_off + 0u] = 0x00u; mut[kv_off + 1u] = 0x7Eu; /* FP16 NaN in K */
            expect_restore_fail(m, mut, len, mfp, tfp, "CHSP v1 F16 K NaN rejected");
            memcpy(mut, page, len);
            mut[kv_off + lay.attn_tensor_bytes + 0u] = 0x00u;
            mut[kv_off + lay.attn_tensor_bytes + 1u] = 0x7Cu; /* FP16 +Inf in V */
            expect_restore_fail(m, mut, len, mfp, tfp, "CHSP v1 F16 V +Inf rejected");
            free(mut);
            free(page);
        }
        tripi_nh_close(m);
    }

    /* 2. CHSP v2 Int8Group32 & Bf16 roundtrip + Q8_0 KV +Inf scale + canonical Int8Group32 negatives */
    const int rqs[2] = { TRIPI_HYBRID_RECURRENT_INT8_G32, TRIPI_HYBRID_RECURRENT_BF16 };
    const TriPiNemotronHKvType kvs[2] = { TRIPI_NH_KV_Q8_0, TRIPI_NH_KV_F16 };
    for (int ri = 0; ri < 2; ri++) {
        TriPiNemotronH *m = make_model(kvs[ri], 32, 32);
        TriPiNemotronH *m2 = make_model(kvs[ri], 32, 32);
        CHECK(m != NULL && m2 != NULL && tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0,
              "CHSP v2 synthetic models");
        if (m && m2) {
            char err[256] = {0};
            size_t need = tripi_nh_chsp_size_ex(m, rqs[ri], strlen(k_contract), strlen(k_pattern));
            CHECK(need > 0u, "CHSP v2 size_ex > 0");
            uint8_t *page = (uint8_t *)malloc(need);
            size_t len = 0u;
            CHECK(tripi_nh_chsp_serialize_ex(m, rqs[ri], mfp, tfp, afp, psha, k_contract, k_pattern,
                                             page, need, &len, err, sizeof(err)) == 0 && len == need,
                  "CHSP v2 serialize_ex succeeds");
            CHECK(rd16(page + 4) == 2u &&
                  rd16(page + 6) == tripi_hybrid_recurrent_flags((TriPiHybridRecurrentQuant)rqs[ri]),
                  "CHSP v2 envelope version=2 & exact quant flags");

            CHECK(tripi_nh_chsp_validate(m2, page, len, mfp, tfp, afp, err, sizeof(err)) == 0,
                  "CHSP v2 validate succeeds");
            CHECK(tripi_nh_chsp_restore(m2, page, len, mfp, tfp, afp, err, sizeof(err)) == 0,
                  "CHSP v2 restore succeeds");

            /* Re-encoding restored model preserves exact length & validates cleanly
             * (Bf16 is 100% byte-identical; Int8Group32 keeps last_hidden bit-exact and valid). */
            uint8_t *reenc = (uint8_t *)malloc(need);
            size_t rlen = 0u;
            CHECK(tripi_nh_chsp_serialize_ex(m2, rqs[ri], mfp, tfp, afp, psha, k_contract, k_pattern,
                                             reenc, need, &rlen, err, sizeof(err)) == 0 && rlen == len,
                  "CHSP v2 restored model re-encodes with exact length");
            CHECK(tripi_nh_chsp_validate(m2, reenc, rlen, mfp, tfp, afp, err, sizeof(err)) == 0,
                  "CHSP v2 re-encoded page validates cleanly");
            CHECK(memcmp(tripi_nh_last_hidden(m), tripi_nh_last_hidden(m2),
                         (size_t)tripi_nh_config(m)->hidden_size * sizeof(float)) == 0,
                  "CHSP v2 preserves last_hidden bit-identically");
            if (rqs[ri] == TRIPI_HYBRID_RECURRENT_BF16) {
                CHECK(memcmp(reenc, page, len) == 0,
                      "CHSP v2 Bf16 restored model re-encodes byte-identically");
            }
            free(reenc);

            Lay lay; compute_layout(m, (kvs[ri] == TRIPI_NH_KV_Q8_0) ? KV_Q8_0 : KV_F16, 5u, &lay);
            uint64_t ssm_wire = 0u;
            (void)tripi_hybrid_recurrent_wire_bytes(lay.ssm_elems, (TriPiHybridRecurrentQuant)rqs[ri], &ssm_wire);
            size_t ssm_off = lay.header_bytes + lay.conv_elems * 4u;
            size_t kv_off  = lay.header_bytes + 2u * (lay.conv_elems * 4u + (size_t)ssm_wire);
            uint8_t *mut = (uint8_t *)malloc(len);

            if (rqs[ri] == TRIPI_HYBRID_RECURRENT_INT8_G32) {
                /* Q8_0 KV +Inf scale */
                memcpy(mut, page, len);
                mut[kv_off + 0u] = 0x00u; mut[kv_off + 1u] = 0x7Cu;
                expect_restore_fail(m2, mut, len, mfp, tfp, "CHSP v2 Q8_0 KV +Inf scale rejected");
                /* Int8Group32 q == -128 */
                memcpy(mut, page, len);
                mut[ssm_off + 2u] = (uint8_t)(int8_t)-128;
                expect_restore_fail(m2, mut, len, mfp, tfp, "CHSP v2 Int8Group32 q == -128 rejected");
                /* Int8Group32 negative scale */
                memcpy(mut, page, len);
                mut[ssm_off + 0u] = 0x00u; mut[ssm_off + 1u] = 0xBCu;
                expect_restore_fail(m2, mut, len, mfp, tfp, "CHSP v2 Int8Group32 negative scale rejected");
                /* Int8Group32 zero scale with non-zero q */
                memcpy(mut, page, len);
                mut[ssm_off + 0u] = 0x00u; mut[ssm_off + 1u] = 0x00u;
                mut[ssm_off + 2u] = 1u;
                expect_restore_fail(m2, mut, len, mfp, tfp, "CHSP v2 Int8Group32 zero scale non-zero q rejected");
            } else {
                /* Bf16 NaN in SSM */
                memcpy(mut, page, len);
                mut[ssm_off + 0u] = 0xC0u; mut[ssm_off + 1u] = 0x7Fu;
                expect_restore_fail(m2, mut, len, mfp, tfp, "CHSP v2 Bf16 SSM NaN rejected");
            }
            free(mut);
            free(page);
        }
        if (m) tripi_nh_close(m);
        if (m2) tripi_nh_close(m2);
    }

    /* 3. H5: Explicit Int8Group32 (8,321,040.0f) & BF16 (3.3961775e38f) overflow boundary checks
     *        with preserved error diagnostic string on tripi_nh_chsp_serialize_ex() failure. */
    {
        TriPiNemotronH *m = make_model(TRIPI_NH_KV_F16, 32, 32);
        CHECK(m != NULL && tripi_nh_prefill(m, prompt, 5, NULL, NULL) == 0, "CHSP overflow boundary prefill");
        size_t v1_len = 0u;
        uint8_t *v1_page = capture_page(m, mfp, tfp, afp, psha, &v1_len);
        CHECK(v1_page != NULL, "CHSP overflow boundary v1 capture");
        if (m && v1_page) {
            Lay lay; compute_layout(m, KV_F16, 5u, &lay);
            size_t ssm_off = lay.header_bytes + lay.conv_elems * 4u;
            char err[256] = {0};

            /* Helper values injected cleanly into live SSM state via valid finite FP32 v1 restore */
            const struct {
                int         rq;
                float       val;
                int         expect_ok;
                const char *err_substr;
                const char *label;
            } cases[] = {
                { TRIPI_HYBRID_RECURRENT_INT8_G32,  8321040.0f,    0, "Int8Group32 scale overflow", "CHSP Int8Group32 overflow at 8,321,040.0f" },
                { TRIPI_HYBRID_RECURRENT_INT8_G32,  8321039.0f,    1, NULL,                         "CHSP Int8Group32 accepts 8,321,039.0f" },
                { TRIPI_HYBRID_RECURRENT_BF16,      3.3961775e38f, 0, "overflow BF16",              "CHSP BF16 overflow at +3.3961775e38f" },
                { TRIPI_HYBRID_RECURRENT_BF16,     -3.3961775e38f, 0, "overflow BF16",              "CHSP BF16 overflow at -3.3961775e38f" },
                { TRIPI_HYBRID_RECURRENT_BF16,      3.3961773e38f, 1, NULL,                         "CHSP BF16 accepts 3.3961773e38f" },
            };

            uint8_t *mut = (uint8_t *)malloc(v1_len);
            for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
                memcpy(mut, v1_page, v1_len);
                uint32_t fbits = 0u;
                memcpy(&fbits, &cases[ci].val, sizeof(fbits));
                wr32(mut + ssm_off, fbits);
                CHECK(tripi_nh_chsp_restore(m, mut, v1_len, mfp, tfp, afp, err, sizeof(err)) == 0,
                      "CHSP v1 restore of finite FP32 boundary value");

                size_t need = tripi_nh_chsp_size_ex(m, cases[ci].rq, strlen(k_contract), strlen(k_pattern));
                CHECK(need > 0u, "CHSP size_ex is capacity-only for finite FP32 boundary value");
                uint8_t *out_buf = (uint8_t *)malloc(need);
                size_t out_len = 999u;
                err[0] = '\0';
                int rc = tripi_nh_chsp_serialize_ex(m, cases[ci].rq, mfp, tfp, afp, psha,
                                                    k_contract, k_pattern,
                                                    out_buf, need, &out_len, err, sizeof(err));
                if (cases[ci].expect_ok) {
                    CHECK(rc == 0 && out_len == need, cases[ci].label);
                } else {
                    CHECK(rc < 0 && out_len == 0u && err[0] != '\0' &&
                          strstr(err, cases[ci].err_substr) != NULL,
                          cases[ci].label);
                }
                free(out_buf);
            }
            free(mut);
        }

        /* 4. CHSP-v2.md §3 strict conformance: canonical layer_pattern helper, invalid pattern,
         *    NUL/non-printable position_contract, and ssm_inner_size mismatch. */
        {
            char err[256] = {0};
            char lp_buf[32] = {0};
            size_t lp_n = tripi_nh_chsp_layer_pattern(m, lp_buf, sizeof(lp_buf));
            CHECK(lp_n == 4u && strcmp(lp_buf, "ME*M") == 0,
                  "tripi_nh_chsp_layer_pattern emits exact canonical ME*M pattern");

            /* Serialize rejects invalid layer_pattern (e.g. "hybrid_state_v1" or wrong M count) */
            size_t bad_need = tripi_nh_chsp_size_ex(m, TRIPI_HYBRID_RECURRENT_FP32,
                                                    strlen(k_contract), strlen("hybrid_state_v1"));
            uint8_t *tmp_buf = (uint8_t *)malloc(bad_need > 0u ? bad_need : 4096u);
            size_t tmp_len = 0u;
            err[0] = '\0';
            CHECK(tripi_nh_chsp_serialize_ex(m, TRIPI_HYBRID_RECURRENT_FP32, mfp, tfp, afp, psha,
                                             k_contract, "hybrid_state_v1",
                                             tmp_buf, bad_need, &tmp_len, err, sizeof(err)) < 0,
                  "CHSP serialize rejects invalid layer_pattern 'hybrid_state_v1'");
            CHECK(tripi_nh_chsp_serialize_ex(m, TRIPI_HYBRID_RECURRENT_FP32, mfp, tfp, afp, psha,
                                             k_contract, "MEEM",
                                             tmp_buf, bad_need, &tmp_len, err, sizeof(err)) < 0,
                  "CHSP serialize rejects layer_pattern with wrong attn count");
            CHECK(tripi_nh_chsp_serialize_ex(m, TRIPI_HYBRID_RECURRENT_FP32, mfp, tfp, afp, psha,
                                             "bad\x01""contract", k_pattern,
                                             tmp_buf, bad_need, &tmp_len, err, sizeof(err)) < 0,
                  "CHSP serialize rejects control byte in position_contract");
            free(tmp_buf);

            /* Parse/validate rejects embedded NUL in position_contract & invalid layer_pattern */
            uint8_t *mut = (uint8_t *)malloc(v1_len);
            memcpy(mut, v1_page, v1_len);
            mut[ENVELOPE_BYTES + FAMILY_FIXED + 2u] = '\0';
            CHECK(tripi_nh_chsp_validate(m, mut, v1_len, mfp, tfp, afp, err, sizeof(err)) != 0,
                  "CHSP validate rejects embedded NUL in position_contract");

            memcpy(mut, v1_page, v1_len);
            mut[ENVELOPE_BYTES + FAMILY_FIXED + strlen(k_contract) + 0u] = 'X';
            CHECK(tripi_nh_chsp_validate(m, mut, v1_len, mfp, tfp, afp, err, sizeof(err)) != 0,
                  "CHSP validate rejects invalid char in layer_pattern");

            memcpy(mut, v1_page, v1_len);
            mut[ENVELOPE_BYTES + FAMILY_FIXED + strlen(k_contract) + 2u] = 'E'; /* drops '*' */
            CHECK(tripi_nh_chsp_validate(m, mut, v1_len, mfp, tfp, afp, err, sizeof(err)) != 0,
                  "CHSP validate rejects layer_pattern count mismatch");
            free(mut);
        }

        /* 5. Cross-engine parity fix 1c: CHSP env-backed byte caps, blob-before-decoded priority,
         *    exact minimum override hints, and fail-closed invalid env rejection. */
        {
            unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES");
            unsetenv("MONGRELKV_MAX_BLOB_BYTES");
            unsetenv("TRIPI_MKKV_MAX_DECODED_BYTES");
            unsetenv("MONGRELKV_MAX_DECODED_BYTES");

            char err[256] = {0};
            char small_s[32], min_blob_s[64], exact_s[32];
            snprintf(small_s, sizeof(small_s), "%zu", v1_len - 1u);
            snprintf(min_blob_s, sizeof(min_blob_s), "at least %zu", v1_len);
            snprintf(exact_s, sizeof(exact_s), "%zu", v1_len);

            /* Blob cap tighter than v1_len + decoded cap=16 -> blob cap MUST fire FIRST */
            setenv("MONGRELKV_MAX_BLOB_BYTES", small_s, 1);
            setenv("MONGRELKV_MAX_DECODED_BYTES", "16", 1);

            uint8_t *out_buf = (uint8_t *)malloc(v1_len);
            size_t out_len = 0u;
            CHECK(tripi_nh_chsp_serialize_ex(m, TRIPI_HYBRID_RECURRENT_FP32, mfp, tfp, afp, psha,
                                             k_contract, k_pattern,
                                             out_buf, v1_len, &out_len, err, sizeof(err)) < 0 &&
                  strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL &&
                  strstr(err, min_blob_s) != NULL,
                  "CHSP serialize blob-before-decoded priority & exact min hint");

            err[0] = '\0';
            CHECK(tripi_nh_chsp_validate(m, v1_page, v1_len, mfp, tfp, afp, err, sizeof(err)) != 0 &&
                  strstr(err, "MONGRELKV_MAX_BLOB_BYTES") != NULL &&
                  strstr(err, min_blob_s) != NULL,
                  "CHSP validate blob-before-decoded priority & exact min hint");

            /* Relax blob cap to exact v1_len while decoded cap stays 16 -> decoded cap fires with exact hint */
            setenv("MONGRELKV_MAX_BLOB_BYTES", exact_s, 1);
            err[0] = '\0';
            CHECK(tripi_nh_chsp_validate(m, v1_page, v1_len, mfp, tfp, afp, err, sizeof(err)) != 0 &&
                  strstr(err, "MONGRELKV_MAX_DECODED_BYTES") != NULL &&
                  strstr(err, "at least ") != NULL,
                  "CHSP validate decoded cap emits exact min hint");

            /* Invalid env rejected fail-closed */
            setenv("MONGRELKV_MAX_BLOB_BYTES", "not_a_number", 1);
            CHECK(tripi_nh_chsp_validate(m, v1_page, v1_len, mfp, tfp, afp, err, sizeof(err)) != 0,
                  "CHSP validate fails closed on invalid MONGRELKV_MAX_BLOB_BYTES");

            /* Adequate caps succeed */
            setenv("MONGRELKV_MAX_BLOB_BYTES", exact_s, 1);
            setenv("MONGRELKV_MAX_DECODED_BYTES", "1048576", 1);
            CHECK(tripi_nh_chsp_validate(m, v1_page, v1_len, mfp, tfp, afp, err, sizeof(err)) == 0,
                  "CHSP validate succeeds when env caps cover blob and decoded bytes");

            free(out_buf);
            unsetenv("TRIPI_MKKV_MAX_BLOB_BYTES");
            unsetenv("MONGRELKV_MAX_BLOB_BYTES");
            unsetenv("TRIPI_MKKV_MAX_DECODED_BYTES");
            unsetenv("MONGRELKV_MAX_DECODED_BYTES");
        }
        free(v1_page);
        if (m) tripi_nh_close(m);
    }
}

int main(void) {
    printf("=== CHSP v1/v2 hybrid-state codec unit tests ===\n");
    test_round_trip(TRIPI_NH_KV_F16, KV_F16);
    test_round_trip(TRIPI_NH_KV_Q8_0, KV_Q8_0);
    test_fail_closed();
    test_serialize_guards();
    test_restore_parity(TRIPI_NH_KV_F16);
    test_restore_parity(TRIPI_NH_KV_Q8_0);
    test_validate_pure();
    test_restore_rejects_tmax_mismatch();
    test_admission_never_caches();
    test_v2_and_kv_finiteness_conformance();

    printf("passed=%d failed=%d\n", g_pass, g_fail);
    if (g_fail != 0) {
        printf("RESULT: FAIL\n");
        return 1;
    }
    printf("RESULT: PASS\n");
    return 0;
}
