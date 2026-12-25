/*
 * Host-native ASan+UBSan+LSan + TSan unit tests for V1:
 *   - csrc/tripi_recall_plan.c double-free fix in recall_compute_embed /
 *     tripi_recall_embed_from_table_checked (zero/degenerate/NaN norm cleanup)
 *   - csrc/tripi_embed_static.{h,c} checked static-table embedding provider
 *   - Role-aware encode contract (TRIPI_EMBED_ROLE_STATIC vs TRIPI_EMBED_ROLE_NONE)
 *   - OpenAI (/v1/embeddings, /embedding) & Ollama (/api/embed, /api/embeddings)
 *     JSON request validation, float/base64 serialization, explicit "static"
 *     metadata, OOM/budget checks, and 400 rejection for generative models.
 */
#define _GNU_SOURCE

#include "tripi_backend_bind.h"
#include "tripi_embed_static.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_pld.h"
#include "tripi_recall_plan.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Portable host stubs for symbols referenced by untested paths in tripi_recall_plan.c */
int tripi_bind_recall_ops(const char *lib_dir_opt, TriPiRecallOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)out;
    if (err && err_cap > 0) err[0] = '\0';
    return -1;
}
int tripi_pld_add_corpus_block(TriPiPld *pld, const int32_t *tokens, int n_tokens) {
    (void)pld; (void)tokens; (void)n_tokens; return 0;
}
/* Real portable row dequantizer stub for tripi_recall_plan.c -> tripi_v4_dequant_rows_f32 */
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids,
                               int n_rows, int K, float *out_f32) {
    (void)rt;
    size_t rb = 0u;
    if (!src || !row_ids || !out_f32 || n_rows <= 0 || K <= 0 ||
        !tripi_embed_static_dtype_supported(type, K, &rb)) {
        if (out_f32 && n_rows > 0 && K > 0) memset(out_f32, 0, (size_t)n_rows * (size_t)K * sizeof(float));
        return;
    }
    for (int r = 0; r < n_rows; r++) {
        TriPiGgufTensor t;
        memset(&t, 0, sizeof(t));
        t.name      = "row";
        t.ndims     = 1u;
        t.dims[0]   = (uint64_t)K;
        t.ggml_type = type;
        t.ptr       = src + (size_t)row_ids[r] * rb;
        (void)tripi_gguf_dequant_f32(&t, out_f32 + (size_t)r * (size_t)K);
    }
}

static atomic_int g_pass = 0;
static atomic_int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { atomic_fetch_add(&g_pass, 1); } \
    else { \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        atomic_fetch_add(&g_fail, 1); \
    } \
} while (0)

static uint16_t f32_to_bf16(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, 4u);
    return (uint16_t)(bits >> 16);
}

static uint16_t f32_to_fp16_simple(float x) {
    /* Exact for small integers/halves used in tests */
    if (x == 0.0f) return 0u;
    uint32_t bits = 0u;
    memcpy(&bits, &x, 4u);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3FFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)mant);
}

/* Build deterministic F32 embedding table [vocab, H] with special rows for edge-case tests:
 *   row 0 ('\0'): zero vector
 *   row 'Z' (90): all-zero vector (degenerate norm test)
 *   row 'N' (78): contains NaN
 *   row 'I' (73): contains +Inf
 *   row 'P' (80): +v, row 'M' (77): -v (so "PM" cancels to exact zero vector!)
 *   other rows: non-zero distinct deterministic vectors
 */
static float *build_test_f32_table(int32_t vocab, int32_t H) {
    float *tbl = (float *)calloc((size_t)vocab * (size_t)H, sizeof(float));
    if (!tbl) return NULL;
    for (int32_t r = 1; r < vocab; r++) {
        float *row = tbl + (size_t)r * (size_t)H;
        for (int32_t h = 0; h < H; h++) {
            int v = ((r * 31 + h * 17) % 19) - 9;
            if (v == 0) v = 1;
            row[h] = (float)v * 0.25f;
        }
    }
    /* Special edge rows */
    memset(tbl + (size_t)'Z' * (size_t)H, 0, (size_t)H * sizeof(float));
    tbl[(size_t)'N' * (size_t)H + 0] = NAN;
    tbl[(size_t)'I' * (size_t)H + 0] = INFINITY;
    for (int32_t h = 0; h < H; h++) {
        float pv = (float)(h + 1) * 0.125f;
        tbl[(size_t)'P' * (size_t)H + h] = pv;
        tbl[(size_t)'M' * (size_t)H + h] = -pv;
    }
    return tbl;
}

/* 1. Prove recall_compute_embed / tripi_recall_embed_from_table_checked double-free is fixed! */
static void test_recall_double_free_fix_under_asan(void) {
    const int32_t vocab = 257;
    const int32_t H = 32;
    float *tbl = build_test_f32_table(vocab, H);
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("test", 256);
    CHECK(tbl != NULL && tok != NULL, "alloc test table/tok");

    TriPiGgufTensor ten;
    memset(&ten, 0, sizeof(ten));
    ten.name      = "token_embd.weight";
    ten.ndims     = 2u;
    ten.dims[0]   = (uint64_t)H;
    ten.dims[1]   = (uint64_t)vocab;
    ten.ggml_type = 0; /* F32 */
    ten.ptr       = (const uint8_t *)tbl;
    ten.nbytes    = (uint64_t)vocab * (uint64_t)H * sizeof(float);

    float vec[16];
    /* All-zero row 'Z' -> degenerate norm! Old code double-freed `ids` right here! */
    int rc = tripi_recall_embed_from_table_checked(tok, &ten, "Z", 1, vec, 16);
    CHECK(rc < 0, "zero vector must fail cleanly without double-free (rc=%d)", rc);

    /* Canceling sum "PM" -> exact zero norm! Old code double-freed `ids` right here too! */
    rc = tripi_recall_embed_from_table_checked(tok, &ten, "PM", 2, vec, 16);
    CHECK(rc < 0, "canceling zero norm must fail cleanly without double-free (rc=%d)", rc);

    /* NaN row 'N' and +Inf row 'I' -> nonfinite! */
    rc = tripi_recall_embed_from_table_checked(tok, &ten, "N", 1, vec, 16);
    CHECK(rc < 0, "NaN row must fail cleanly (rc=%d)", rc);
    rc = tripi_recall_embed_from_table_checked(tok, &ten, "I", 1, vec, 16);
    CHECK(rc < 0, "Inf row must fail cleanly (rc=%d)", rc);

    /* Shrink tensor vocab to 50 so 'a' (97) is out-of-range -> rejected before dequant! */
    TriPiGgufTensor small_ten = ten;
    small_ten.dims[1] = 50u;
    rc = tripi_recall_embed_from_table_checked(tok, &small_ten, "abc", 3, vec, 16);
    CHECK(rc < 0, "out-of-range token id must be rejected (rc=%d)", rc);

    /* Valid text -> normalized finite vector */
    rc = tripi_recall_embed_from_table_checked(tok, &ten, "hello", 5, vec, 16);
    CHECK(rc == 0, "valid static recall embed failed (rc=%d)", rc);
    double ss = 0.0;
    bool all_fin = true;
    for (int d = 0; d < 16; d++) {
        if (!isfinite(vec[d])) all_fin = false;
        ss += (double)vec[d] * (double)vec[d];
    }
    CHECK(all_fin && fabs(ss - 1.0) < 1e-4, "recall static vec not unit L2 norm (ss=%.6f)", ss);

    tripi_tok_free(tok);
    free(tbl);
}

/* 2. Missing matrix, truncated matrix, unsupported dtype, invalid IDs, empty input */
static void test_provider_validation_and_error_paths(void) {
    const int32_t vocab = 257;
    const int32_t H = 64;
    float *tbl = build_test_f32_table(vocab, H);
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("test", 256);
    char err[256] = {0};

    /* Missing matrix */
    CHECK(tripi_embed_static_create_borrowed("static-emb", tok, NULL, 1024, 0, H, vocab, NULL, err, sizeof(err)) == NULL,
          "NULL embedding matrix must fail");
    CHECK(tripi_embed_static_create_borrowed("static-emb", tok, (const uint8_t *)tbl, 0, 0, H, vocab, NULL, err, sizeof(err)) == NULL,
          "0-byte embedding matrix must fail");

    /* Truncated matrix */
    size_t full_bytes = (size_t)vocab * (size_t)H * sizeof(float);
    CHECK(tripi_embed_static_create_borrowed("static-emb", tok, (const uint8_t *)tbl, full_bytes - 4u, 0, H, vocab, NULL, err, sizeof(err)) == NULL,
          "truncated embedding matrix must fail");

    /* Unsupported dtype & unaligned hidden dim */
    CHECK(tripi_embed_static_create_borrowed("static-emb", tok, (const uint8_t *)tbl, full_bytes, 99, H, vocab, NULL, err, sizeof(err)) == NULL,
          "unsupported ggml_type=99 must fail");
    CHECK(tripi_embed_static_create_borrowed("static-emb", tok, (const uint8_t *)tbl, full_bytes, 8, 20, vocab, NULL, err, sizeof(err)) == NULL,
          "Q8_0 with H=20 (not multiple of 32) must fail");

    /* Missing / empty model_id */
    CHECK(tripi_embed_static_create_borrowed("", tok, (const uint8_t *)tbl, full_bytes, 0, H, vocab, NULL, err, sizeof(err)) == NULL,
          "empty model_id must fail");

    /* Create valid provider with documented dimensions {16, 64} */
    TriPiEmbedStaticConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.default_dim = 16;
    cfg.allowed_dims[0] = 16;
    cfg.allowed_dims[1] = 64;
    cfg.n_allowed_dims = 2u;

    TriPiEmbedStaticProvider *prov = tripi_embed_static_create_borrowed(
        "tripi-static-v1", tok, (const uint8_t *)tbl, full_bytes, 0, H, vocab, &cfg, err, sizeof(err));
    CHECK(prov != NULL, "valid provider creation failed: %s", err);
    CHECK(tripi_embed_static_role(prov) == TRIPI_EMBED_ROLE_STATIC, "role must be STATIC");
    CHECK(strcmp(tripi_embed_role_name(tripi_embed_static_role(prov)), "static") == 0, "role name must be 'static'");
    CHECK(tripi_embed_static_dim_allowed(prov, 16) && tripi_embed_static_dim_allowed(prov, 64) &&
          !tripi_embed_static_dim_allowed(prov, 32), "documented dims mismatch");

    TriPiEmbedRequest req;
    TriPiEmbedResponse resp;

    /* Empty input list */
    tripi_embed_request_init(&req);
    CHECK(tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err)) == TRIPI_EMBED_ERR_EMPTY_INPUT,
          "empty input list must return EMPTY_INPUT");

    /* Empty string input */
    TriPiEmbedInput empty_in = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "", .text_len = 0u };
    req.inputs = &empty_in;
    req.n_inputs = 1u;
    CHECK(tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err)) == TRIPI_EMBED_ERR_EMPTY_INPUT,
          "empty string must return EMPTY_INPUT");

    /* Invalid token IDs: negative, == vocab, > vocab, and invalid ID AFTER token 256 */
    int32_t bad_neg[2] = { 10, -1 };
    TriPiEmbedInput in_neg = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = bad_neg, .n_tokens = 2u };
    req.inputs = &in_neg;
    CHECK(tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err)) == TRIPI_EMBED_ERR_INVALID_TOKEN_ID,
          "negative token ID must return INVALID_TOKEN_ID");

    int32_t bad_oob[2] = { 10, vocab };
    TriPiEmbedInput in_oob = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = bad_oob, .n_tokens = 2u };
    req.inputs = &in_oob;
    CHECK(tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err)) == TRIPI_EMBED_ERR_INVALID_TOKEN_ID,
          "vocab-OOB token ID must return INVALID_TOKEN_ID");

    int32_t bad_tail[260];
    for (int i = 0; i < 259; i++) bad_tail[i] = 'a';
    bad_tail[259] = vocab + 5;
    TriPiEmbedInput in_tail = { .kind = TRIPI_EMBED_INPUT_TOKENS, .token_ids = bad_tail, .n_tokens = 260u };
    req.inputs = &in_tail;
    CHECK(tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err)) == TRIPI_EMBED_ERR_INVALID_TOKEN_ID,
          "OOB token ID after 256 must still be rejected");

    /* Undocumented dimension rejected */
    TriPiEmbedInput good_in = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "hello", .text_len = 5u };
    tripi_embed_request_init(&req);
    req.inputs = &good_in;
    req.n_inputs = 1u;
    req.dimensions = 32;
    CHECK(tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err)) == TRIPI_EMBED_ERR_DIM_UNSUPPORTED,
          "undocumented dim=32 must return DIM_UNSUPPORTED");

    /* Zero/degenerate/NaN/Inf vectors NEVER silently become hash vectors! */
    const char *bad_texts[] = { "Z", "PM", "N", "I" };
    for (size_t b = 0; b < 4u; b++) {
        TriPiEmbedInput bi = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = bad_texts[b], .text_len = strlen(bad_texts[b]) };
        tripi_embed_request_init(&req);
        req.inputs = &bi;
        req.n_inputs = 1u;
        TriPiEmbedStatus st = tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err));
        CHECK(st == TRIPI_EMBED_ERR_DEGENERATE_NORM && resp.vectors == NULL,
              "degenerate/nonfinite '%s' must fail explicitly without hash fallback (st=%d)", bad_texts[b], (int)st);
    }

    /* Prove valid public static vector != legacy hash vector and matches table pooling bit-for-bit */
    tripi_embed_request_init(&req);
    req.inputs = &good_in;
    req.n_inputs = 1u;
    CHECK(tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err)) == TRIPI_EMBED_OK,
          "valid encode failed: %s", err);
    float hash_vec[16];
    tripi_recall_embed_hash("hello", 5, hash_vec, 16);
    float max_diff_hash = 0.0f;
    double norm2 = 0.0;
    for (int d = 0; d < 16; d++) {
        float diff = fabsf(resp.vectors[d] - hash_vec[d]);
        if (diff > max_diff_hash) max_diff_hash = diff;
        norm2 += (double)resp.vectors[d] * (double)resp.vectors[d];
    }
    CHECK(max_diff_hash > 0.05f, "public static vector unexpectedly matched hash vector (max_diff=%.6f)", max_diff_hash);
    CHECK(fabs(norm2 - 1.0) < 1e-4, "public static vector not L2 normalized (norm2=%.6f)", norm2);
    CHECK(strcmp(resp.role_label, "static") == 0 && strcmp(resp.model, "tripi-static-v1") == 0,
          "explicit static role metadata missing (role=%s model=%s)", resp.role_label, resp.model);

    /* Cross-check parity against tripi_recall_embed_from_table_checked */
    TriPiGgufTensor ten;
    memset(&ten, 0, sizeof(ten));
    ten.ndims = 2u; ten.dims[0] = (uint64_t)H; ten.dims[1] = (uint64_t)vocab;
    ten.ggml_type = 0; ten.ptr = (const uint8_t *)tbl;
    float rec_vec[16];
    CHECK(tripi_recall_embed_from_table_checked(tok, &ten, "hello", 5, rec_vec, 16) == 0, "recall table check");
    float max_diff_rec = 0.0f;
    for (int d = 0; d < 16; d++) {
        float diff = fabsf(resp.vectors[d] - rec_vec[d]);
        if (diff > max_diff_rec) max_diff_rec = diff;
    }
    CHECK(max_diff_rec < 1e-6f, "static provider and recall_compute_embed diverged (max_diff=%.6e)", max_diff_rec);

    tripi_embed_response_free(&resp);
    tripi_embed_static_destroy(prov);
    tripi_tok_free(tok);
    free(tbl);
}

/* 3. >256-token truncation policy (FIRST_N vs REJECT) & quantized dtypes (F16, BF16, Q8_0) */
static void test_truncation_and_quantized_dtypes(void) {
    const int32_t vocab = 257;
    const int32_t H = 32;
    float *tbl_f32 = build_test_f32_table(vocab, H);
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("test", 256);
    char err[256] = {0};

    TriPiEmbedStaticProvider *prov = tripi_embed_static_create_borrowed(
        "static-trunc", tok, (const uint8_t *)tbl_f32,
        (size_t)vocab * (size_t)H * sizeof(float), 0, H, vocab, NULL, err, sizeof(err));
    CHECK(prov != NULL, "prov create: %s", err);

    /* Build a 300-byte input where bytes 0..255 are 'a'..'j' and bytes 256..299 are 'x' */
    char long_text[301];
    for (int i = 0; i < 256; i++) long_text[i] = (char)('a' + (i % 10));
    for (int i = 256; i < 300; i++) long_text[i] = 'x';
    long_text[300] = '\0';

    TriPiEmbedInput in_256 = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = long_text, .text_len = 256u };
    TriPiEmbedInput in_300 = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = long_text, .text_len = 300u };

    TriPiEmbedRequest r256, r300, rrej;
    TriPiEmbedResponse o256, o300, orej;
    tripi_embed_request_init(&r256); r256.inputs = &in_256; r256.n_inputs = 1u;
    tripi_embed_request_init(&r300); r300.inputs = &in_300; r300.n_inputs = 1u;
    tripi_embed_request_init(&rrej); rrej.inputs = &in_300; rrej.n_inputs = 1u; rrej.truncation = TRIPI_EMBED_TRUNC_REJECT;

    CHECK(tripi_embed_static_encode(prov, &r256, &o256, err, sizeof(err)) == TRIPI_EMBED_OK, "256 tok encode");
    CHECK(tripi_embed_static_encode(prov, &r300, &o300, err, sizeof(err)) == TRIPI_EMBED_OK, "300 tok trunc encode");
    CHECK(o300.prompt_tokens[0] == 300 && o300.used_tokens[0] == 256 && o300.truncated[0] == 1u,
          "expected prompt=300 used=256 trunc=1, got %d/%d/%u",
          o300.prompt_tokens[0], o300.used_tokens[0], o300.truncated[0]);
    CHECK(o256.truncated[0] == 0u, "256-token input should not be marked truncated");
    CHECK(memcmp(o256.vectors, o300.vectors, (size_t)H * sizeof(float)) == 0,
          "first-256 truncation must match 256-token prefix bit-for-bit");

    CHECK(tripi_embed_static_encode(prov, &rrej, &orej, err, sizeof(err)) == TRIPI_EMBED_ERR_TOO_LONG,
          "REJECT policy must fail >256 tokens with TOO_LONG");

    /* Quantized dtypes: BF16 (30), F16 (1), and Q8_0 (8) match F32 table! */
    uint16_t *tbl_bf16 = (uint16_t *)calloc((size_t)vocab * (size_t)H, sizeof(uint16_t));
    uint16_t *tbl_f16  = (uint16_t *)calloc((size_t)vocab * (size_t)H, sizeof(uint16_t));
    uint8_t  *tbl_q8   = (uint8_t  *)calloc((size_t)vocab, 34u); /* H=32 -> 1 block = 34B */
    for (int32_t r = 0; r < vocab; r++) {
        uint16_t scale_fp16 = f32_to_fp16_simple(0.25f);
        memcpy(tbl_q8 + (size_t)r * 34u, &scale_fp16, 2u);
        for (int32_t h = 0; h < H; h++) {
            float v = tbl_f32[(size_t)r * (size_t)H + h];
            tbl_bf16[(size_t)r * (size_t)H + h] = f32_to_bf16(v);
            tbl_f16[(size_t)r * (size_t)H + h]  = f32_to_fp16_simple(v);
            int qv = isfinite(v) ? (int)lrintf(v / 0.25f) : 0;
            if (qv > 127) qv = 127;
            if (qv < -128) qv = -128;
            ((int8_t *)(tbl_q8 + (size_t)r * 34u + 2u))[h] = (int8_t)qv;
        }
    }

    TriPiEmbedStaticProvider *p_bf16 = tripi_embed_static_create_borrowed(
        "s-bf16", tok, (const uint8_t *)tbl_bf16, (size_t)vocab * (size_t)H * 2u, 30, H, vocab, NULL, err, sizeof(err));
    TriPiEmbedStaticProvider *p_f16 = tripi_embed_static_create_borrowed(
        "s-f16", tok, (const uint8_t *)tbl_f16, (size_t)vocab * (size_t)H * 2u, 1, H, vocab, NULL, err, sizeof(err));
    TriPiEmbedStaticProvider *p_q8 = tripi_embed_static_create_borrowed(
        "s-q8", tok, tbl_q8, (size_t)vocab * 34u, 8, H, vocab, NULL, err, sizeof(err));
    CHECK(p_bf16 && p_f16 && p_q8, "quantized static providers failed to init");

    TriPiEmbedInput hi = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "hello world", .text_len = 11u };
    TriPiEmbedRequest rq; tripi_embed_request_init(&rq); rq.inputs = &hi; rq.n_inputs = 1u;
    TriPiEmbedResponse rf32, rbf16, rf16, rq8;
    CHECK(tripi_embed_static_encode(prov,   &rq, &rf32,  err, sizeof(err)) == TRIPI_EMBED_OK, "f32 encode");
    CHECK(tripi_embed_static_encode(p_bf16, &rq, &rbf16, err, sizeof(err)) == TRIPI_EMBED_OK, "bf16 encode");
    CHECK(tripi_embed_static_encode(p_f16,  &rq, &rf16,  err, sizeof(err)) == TRIPI_EMBED_OK, "f16 encode");
    CHECK(tripi_embed_static_encode(p_q8,   &rq, &rq8,   err, sizeof(err)) == TRIPI_EMBED_OK, "q8 encode");

    double max_err_bf16 = 0.0, max_err_f16 = 0.0, max_err_q8 = 0.0;
    for (int d = 0; d < H; d++) {
        double e1 = fabs((double)rf32.vectors[d] - (double)rbf16.vectors[d]);
        double e2 = fabs((double)rf32.vectors[d] - (double)rf16.vectors[d]);
        double e3 = fabs((double)rf32.vectors[d] - (double)rq8.vectors[d]);
        if (e1 > max_err_bf16) max_err_bf16 = e1;
        if (e2 > max_err_f16)  max_err_f16  = e2;
        if (e3 > max_err_q8)   max_err_q8   = e3;
    }
    CHECK(max_err_bf16 < 1e-5 && max_err_f16 < 1e-5 && max_err_q8 < 1e-5,
          "quantized dequant parity mismatch (bf16=%.2e f16=%.2e q8=%.2e)",
          max_err_bf16, max_err_f16, max_err_q8);

    tripi_embed_response_free(&rf32);
    tripi_embed_response_free(&rbf16);
    tripi_embed_response_free(&rf16);
    tripi_embed_response_free(&rq8);
    tripi_embed_response_free(&o256);
    tripi_embed_response_free(&o300);
    tripi_embed_static_destroy(p_bf16);
    tripi_embed_static_destroy(p_f16);
    tripi_embed_static_destroy(p_q8);
    tripi_embed_static_destroy(prov);
    free(tbl_bf16);
    free(tbl_f16);
    free(tbl_q8);
    tripi_tok_free(tok);
    free(tbl_f32);
}

/* 4. Deterministic OOM / allocation failure injection & budget enforcement */
typedef struct {
    int fail_on_call;
    int call_count;
} FailAllocCtx;

static void *fail_malloc(size_t n, void *vctx) {
    FailAllocCtx *c = (FailAllocCtx *)vctx;
    c->call_count++;
    if (c->fail_on_call > 0 && c->call_count == c->fail_on_call) return NULL;
    return malloc(n);
}

static void fail_free(void *p, void *vctx) {
    (void)vctx;
    free(p);
}

static void test_oom_and_budgets(void) {
    const int32_t vocab = 257;
    const int32_t H = 32;
    float *tbl = build_test_f32_table(vocab, H);
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("test", 256);
    char err[256] = {0};

    /* Inject OOM on provider allocation (call 1) */
    FailAllocCtx fctx = { .fail_on_call = 1, .call_count = 0 };
    TriPiEmbedStaticConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.alloc.malloc_fn = fail_malloc;
    cfg.alloc.free_fn   = fail_free;
    cfg.alloc.ctx       = &fctx;
    CHECK(tripi_embed_static_create_borrowed("oom-prov", tok, (const uint8_t *)tbl,
                                             (size_t)vocab * (size_t)H * sizeof(float), 0, H, vocab,
                                             &cfg, err, sizeof(err)) == NULL,
          "provider create should return NULL on OOM");

    /* Inject OOM at EVERY internal allocation during encode (calls 1..6) */
    fctx.fail_on_call = 0;
    fctx.call_count = 0;
    TriPiEmbedStaticProvider *prov = tripi_embed_static_create_borrowed(
        "oom-prov", tok, (const uint8_t *)tbl,
        (size_t)vocab * (size_t)H * sizeof(float), 0, H, vocab, &cfg, err, sizeof(err));
    CHECK(prov != NULL, "provider create failed: %s", err);

    TriPiEmbedInput hi = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "hello", .text_len = 5u };
    TriPiEmbedRequest req; tripi_embed_request_init(&req); req.inputs = &hi; req.n_inputs = 1u;
    for (int k = 1; k <= 6; k++) {
        fctx.call_count = 0;
        fctx.fail_on_call = k;
        TriPiEmbedResponse resp;
        TriPiEmbedStatus st = tripi_embed_static_encode(prov, &req, &resp, err, sizeof(err));
        CHECK(st == TRIPI_EMBED_ERR_OOM && resp.vectors == NULL,
              "OOM injection at alloc #%d must return ERR_OOM cleanly (got st=%d)", k, (int)st);
    }
    fctx.fail_on_call = 0;
    tripi_embed_static_destroy(prov);

    /* Budget limits: max_inputs, max_total_tokens, max_output_floats, max_mem_bytes */
    TriPiEmbedStaticConfig bcfg;
    memset(&bcfg, 0, sizeof(bcfg));
    bcfg.max_inputs        = 2u;
    bcfg.max_total_tokens  = 10u;
    bcfg.max_output_floats = 40u;
    bcfg.max_mem_bytes     = 1024u * 1024u;
    TriPiEmbedStaticProvider *bprov = tripi_embed_static_create_borrowed(
        "budget-prov", tok, (const uint8_t *)tbl,
        (size_t)vocab * (size_t)H * sizeof(float), 0, H, vocab, &bcfg, err, sizeof(err));
    CHECK(bprov != NULL, "budget prov create");

    TriPiEmbedInput three[3] = {
        { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "a", .text_len = 1u },
        { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "b", .text_len = 1u },
        { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "c", .text_len = 1u },
    };
    TriPiEmbedResponse bresp;
    tripi_embed_request_init(&req); req.inputs = three; req.n_inputs = 3u;
    CHECK(tripi_embed_static_encode(bprov, &req, &bresp, err, sizeof(err)) == TRIPI_EMBED_ERR_BUDGET_EXCEEDED,
          "exceeding max_inputs must return BUDGET_EXCEEDED");

    /* 2 inputs * 32 dims = 64 floats > max_output_floats=40 */
    req.n_inputs = 2u;
    CHECK(tripi_embed_static_encode(bprov, &req, &bresp, err, sizeof(err)) == TRIPI_EMBED_ERR_BUDGET_EXCEEDED,
          "exceeding max_output_floats product must return BUDGET_EXCEEDED");

    /* 1 input with 12 tokens > max_total_tokens=10 */
    TriPiEmbedInput tok12 = { .kind = TRIPI_EMBED_INPUT_TEXT, .text = "abcdefghijkl", .text_len = 12u };
    req.inputs = &tok12; req.n_inputs = 1u;
    CHECK(tripi_embed_static_encode(bprov, &req, &bresp, err, sizeof(err)) == TRIPI_EMBED_ERR_BUDGET_EXCEEDED,
          "exceeding max_total_tokens must return BUDGET_EXCEEDED");

    tripi_embed_static_destroy(bprov);
    tripi_tok_free(tok);
    free(tbl);
}

/* 5. OpenAI (/v1/embeddings, /embedding) & Ollama (/api/embed, /api/embeddings) JSON + 400 check */
static void test_openai_and_ollama_json_contracts(void) {
    const int32_t vocab = 257;
    const int32_t H = 32;
    float *tbl = build_test_f32_table(vocab, H);
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("test", 256);
    char err[256] = {0};

    TriPiEmbedStaticConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.default_dim = 16;
    cfg.allowed_dims[0] = 16;
    cfg.allowed_dims[1] = 32;
    cfg.n_allowed_dims = 2u;

    TriPiEmbedStaticProvider *prov = tripi_embed_static_create_borrowed(
        "static-embed-model", tok, (const uint8_t *)tbl,
        (size_t)vocab * (size_t)H * sizeof(float), 0, H, vocab, &cfg, err, sizeof(err));
    CHECK(prov != NULL, "prov create: %s", err);

    /* 5a. Incompatible generative model (TRIPI_EMBED_ROLE_NONE) MUST return HTTP 400 everywhere! */
    int status = 0;
    TriPiJsonBuf jb;

    const char *gen_req_oai = "{\"model\":\"qwen3.5-35b\",\"input\":\"hello\"}";
    tripi_jb_init(&jb, 256);
    TriPiEmbedStatus st = tripi_embed_handle_openai_json(
        NULL, "qwen3.5-35b", TRIPI_EMBED_ROLE_NONE, true,
        gen_req_oai, strlen(gen_req_oai), &status, &jb);
    CHECK(status == 400 && st == TRIPI_EMBED_ERR_UNSUPPORTED_MODEL,
          "OpenAI /v1/embeddings generative model must return 400 (got %d st=%d body=%s)", status, (int)st, jb.buf);
    tripi_jb_free(&jb);

    tripi_jb_init(&jb, 256);
    st = tripi_embed_handle_openai_json(
        NULL, "qwen3.5-35b", TRIPI_EMBED_ROLE_NONE, false,
        "{\"content\":\"hello\"}", 19, &status, &jb);
    CHECK(status == 400 && st == TRIPI_EMBED_ERR_UNSUPPORTED_MODEL,
          "OpenAI /embedding generative model must return 400 (got %d)", status);
    tripi_jb_free(&jb);

    tripi_jb_init(&jb, 256);
    st = tripi_embed_handle_ollama_json(
        NULL, "qwen3.5-35b", TRIPI_EMBED_ROLE_NONE, false, 0,
        gen_req_oai, strlen(gen_req_oai), &status, &jb);
    CHECK(status == 400 && st == TRIPI_EMBED_ERR_UNSUPPORTED_MODEL &&
          strstr(jb.buf, "does not support embeddings") != NULL,
          "Ollama /api/embed generative model must return 400 (got %d body=%s)", status, jb.buf);
    tripi_jb_free(&jb);

    const char *gen_req_oll_leg = "{\"model\":\"qwen3.5-35b\",\"prompt\":\"hello\"}";
    tripi_jb_init(&jb, 256);
    st = tripi_embed_handle_ollama_json(
        NULL, "qwen3.5-35b", TRIPI_EMBED_ROLE_NONE, true, 0,
        gen_req_oll_leg, strlen(gen_req_oll_leg), &status, &jb);
    CHECK(status == 400 && st == TRIPI_EMBED_ERR_UNSUPPORTED_MODEL,
          "Ollama /api/embeddings generative model must return 400 (got %d)", status);
    tripi_jb_free(&jb);

    /* 5b. Unknown model returns 404 */
    const char *wrong_model = "{\"model\":\"other-model\",\"input\":\"hello\"}";
    tripi_jb_init(&jb, 256);
    st = tripi_embed_handle_openai_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, true,
        wrong_model, strlen(wrong_model), &status, &jb);
    CHECK(status == 404 && st == TRIPI_EMBED_ERR_MODEL_NOT_FOUND, "wrong model must return 404 (got %d)", status);
    tripi_jb_free(&jb);

    /* 5c. OpenAI float array serialization (2 inputs, preserving order & explicit "static" metadata) */
    const char *oai_float_req =
        "{\"model\":\"static-embed-model\",\"input\":[\"alpha\",\"beta\"],\"encoding_format\":\"float\",\"dimensions\":16}";
    tripi_jb_init(&jb, 512);
    st = tripi_embed_handle_openai_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, true,
        oai_float_req, strlen(oai_float_req), &status, &jb);
    CHECK(status == 200 && st == TRIPI_EMBED_OK, "OpenAI float req failed (%d): %s", status, jb.buf);
    TriPiJson *jf = tripi_json_parse(jb.buf, jb.len);
    CHECK(jf != NULL, "OpenAI float JSON parse failed");
    const char *role_top = tripi_json_get_str(jf, "embedding_role", "");
    const TriPiJson *jmeta = tripi_json_get(jf, "tripi_metadata");
    const char *role_meta = tripi_json_get_str(jmeta, "role", "");
    const char *trunc_meta = tripi_json_get_str(jmeta, "truncation_policy", "");
    const TriPiJson *jdata = tripi_json_get(jf, "data");
    CHECK(strcmp(role_top, "static") == 0 && strcmp(role_meta, "static") == 0 &&
          strcmp(trunc_meta, "first_256") == 0,
          "OpenAI metadata must explicitly label 'static' and 'first_256' (top=%s meta=%s trunc=%s)",
          role_top, role_meta, trunc_meta);
    CHECK(jdata && jdata->type == TRIPI_JSON_ARRAY && jdata->v.arr.len == 2u, "expected 2 embeddings");
    float parsed_f0[16] = {0}, parsed_f1[16] = {0};
    if (jdata && jdata->v.arr.len == 2u) {
        const TriPiJson *e0 = tripi_json_get(jdata->v.arr.items[0], "embedding");
        const TriPiJson *e1 = tripi_json_get(jdata->v.arr.items[1], "embedding");
        CHECK(tripi_json_get_i64(jdata->v.arr.items[0], "index", -1) == 0 &&
              tripi_json_get_i64(jdata->v.arr.items[1], "index", -1) == 1, "index order mismatch");
        CHECK(e0 && e0->v.arr.len == 16u && e1 && e1->v.arr.len == 16u, "dim 16 mismatch");
        for (int d = 0; d < 16; d++) {
            parsed_f0[d] = (float)e0->v.arr.items[d]->v.num;
            parsed_f1[d] = (float)e1->v.arr.items[d]->v.num;
        }
    }
    tripi_json_free(jf);
    tripi_jb_free(&jb);

    /* 5d. OpenAI base64 serialization & exact IEEE-754 LE float32 round-trip parity */
    const char *oai_b64_req =
        "{\"model\":\"static-embed-model\",\"input\":[\"alpha\",\"beta\"],\"encoding_format\":\"base64\",\"dimensions\":16}";
    tripi_jb_init(&jb, 512);
    st = tripi_embed_handle_openai_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, true,
        oai_b64_req, strlen(oai_b64_req), &status, &jb);
    CHECK(status == 200 && st == TRIPI_EMBED_OK, "OpenAI base64 req failed (%d): %s", status, jb.buf);
    TriPiJson *jb64 = tripi_json_parse(jb.buf, jb.len);
    CHECK(jb64 != NULL, "OpenAI base64 JSON parse");
    const TriPiJson *bd = tripi_json_get(jb64, "data");
    CHECK(bd && bd->v.arr.len == 2u, "base64 data len");
    if (bd && bd->v.arr.len == 2u) {
        const TriPiJson *s0 = tripi_json_get(bd->v.arr.items[0], "embedding");
        const TriPiJson *s1 = tripi_json_get(bd->v.arr.items[1], "embedding");
        CHECK(s0 && s0->type == TRIPI_JSON_STRING && s1 && s1->type == TRIPI_JSON_STRING, "base64 string expected");
        float *dv0 = NULL, *dv1 = NULL;
        size_t dc0 = 0u, dc1 = 0u;
        CHECK(tripi_embed_base64_decode_f32_le(s0->v.str.s, s0->v.str.len, &dv0, &dc0) == 0 && dc0 == 16u,
              "base64 decode 0 failed");
        CHECK(tripi_embed_base64_decode_f32_le(s1->v.str.s, s1->v.str.len, &dv1, &dc1) == 0 && dc1 == 16u,
              "base64 decode 1 failed");
        double max_d0 = 0.0, max_d1 = 0.0;
        for (int d = 0; d < 16; d++) {
            double x0 = fabs((double)dv0[d] - (double)parsed_f0[d]);
            double x1 = fabs((double)dv1[d] - (double)parsed_f1[d]);
            if (x0 > max_d0) max_d0 = x0;
            if (x1 > max_d1) max_d1 = x1;
        }
        CHECK(max_d0 < 1e-5 && max_d1 < 1e-5, "base64 vs float mismatch (%.2e, %.2e)", max_d0, max_d1);
        free(dv0);
        free(dv1);
    }
    tripi_json_free(jb64);
    tripi_jb_free(&jb);

    /* 5e. OpenAI token-ID array & array-of-token-ID-arrays input forms */
    const char *tok_arr_req = "{\"model\":\"static-embed-model\",\"input\":[[97,108,112,104,97],[98,101,116,97]]}";
    tripi_jb_init(&jb, 512);
    st = tripi_embed_handle_openai_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, true,
        tok_arr_req, strlen(tok_arr_req), &status, &jb);
    CHECK(status == 200 && st == TRIPI_EMBED_OK, "OpenAI token-ID arrays failed (%d): %s", status, jb.buf);
    tripi_jb_free(&jb);

    /* 5f. Ollama /api/embed (with :latest tag matching) & /api/embeddings & callback */
    const char *oll_req = "{\"model\":\"static-embed-model:latest\",\"input\":[\"alpha\",\"beta\"]}";
    tripi_jb_init(&jb, 512);
    st = tripi_embed_handle_ollama_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, false, 12345LL,
        oll_req, strlen(oll_req), &status, &jb);
    CHECK(status == 200 && st == TRIPI_EMBED_OK &&
          strstr(jb.buf, "\"embedding_role\":\"static\"") != NULL &&
          strstr(jb.buf, "\"embeddings\":[[") != NULL,
          "Ollama /api/embed failed (%d): %s", status, jb.buf);
    tripi_jb_free(&jb);

    const char *oll_leg = "{\"model\":\"static-embed-model\",\"prompt\":\"alpha\"}";
    tripi_jb_init(&jb, 512);
    st = tripi_embed_handle_ollama_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, true, 0,
        oll_leg, strlen(oll_leg), &status, &jb);
    CHECK(status == 200 && st == TRIPI_EMBED_OK &&
          strstr(jb.buf, "\"embedding_role\":\"static\"") != NULL &&
          strstr(jb.buf, "\"embedding\":[") != NULL,
          "Ollama /api/embeddings failed (%d): %s", status, jb.buf);
    tripi_jb_free(&jb);

    /* 5g. Ollama strict 'model' validation: missing, non-string, and empty MUST return 400 */
    const char *oll_bad_models[3] = {
        "{\"input\":\"alpha\"}",
        "{\"model\":123,\"input\":\"alpha\"}",
        "{\"model\":\"\",\"input\":\"alpha\"}",
    };
    for (int i = 0; i < 3; i++) {
        tripi_jb_init(&jb, 256);
        st = tripi_embed_handle_ollama_json(
            prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, false, 0,
            oll_bad_models[i], strlen(oll_bad_models[i]), &status, &jb);
        CHECK(status == 400 && st == TRIPI_EMBED_ERR_INVALID_ARG,
              "Ollama /api/embed invalid model[%d] must return 400 (got %d st=%d body=%s)",
              i, status, (int)st, jb.buf);
        tripi_jb_free(&jb);
    }
    const char *oll_leg_bad = "{\"model\":123,\"prompt\":\"alpha\"}";
    tripi_jb_init(&jb, 256);
    st = tripi_embed_handle_ollama_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, true, 0,
        oll_leg_bad, strlen(oll_leg_bad), &status, &jb);
    CHECK(status == 400 && st == TRIPI_EMBED_ERR_INVALID_ARG,
          "Ollama /api/embeddings non-string model must return 400 (got %d st=%d)", status, (int)st);
    tripi_jb_free(&jb);

    /* 5h. Dynamic truncation_policy metadata matches provider max_tokens (default first_256 vs custom first_64 vs reject) */
    TriPiEmbedStaticConfig cfg64;
    memset(&cfg64, 0, sizeof(cfg64));
    cfg64.max_tokens_per_input = 64;
    TriPiEmbedStaticProvider *prov64 = tripi_embed_static_create_borrowed(
        "static-64", tok, (const uint8_t *)tbl,
        (size_t)vocab * (size_t)H * sizeof(float), 0, H, vocab, &cfg64, err, sizeof(err));
    CHECK(prov64 != NULL, "prov64 create: %s", err);

    const char *oai_64_req = "{\"model\":\"static-64\",\"input\":\"alpha\"}";
    tripi_jb_init(&jb, 512);
    st = tripi_embed_handle_openai_json(
        prov64, "static-64", TRIPI_EMBED_ROLE_STATIC, true,
        oai_64_req, strlen(oai_64_req), &status, &jb);
    CHECK(status == 200 && st == TRIPI_EMBED_OK &&
          strstr(jb.buf, "\"truncation_policy\":\"first_64\"") != NULL &&
          strstr(jb.buf, "\"max_tokens\":64") != NULL,
          "OpenAI custom max_tokens truncation_policy mismatch: %s", jb.buf);
    tripi_jb_free(&jb);

    const char *oai_rej_req = "{\"model\":\"static-64\",\"input\":\"alpha\",\"truncate\":false}";
    tripi_jb_init(&jb, 512);
    st = tripi_embed_handle_openai_json(
        prov64, "static-64", TRIPI_EMBED_ROLE_STATIC, true,
        oai_rej_req, strlen(oai_rej_req), &status, &jb);
    CHECK(status == 200 && st == TRIPI_EMBED_OK &&
          strstr(jb.buf, "\"truncation_policy\":\"reject\"") != NULL,
          "OpenAI reject truncation_policy mismatch: %s", jb.buf);
    tripi_jb_free(&jb);
    tripi_embed_static_destroy(prov64);

    /* Direct Ollama backend callback */
    const char *cb_in[2] = { "alpha", "beta" };
    float *cb_vecs = NULL;
    int cb_dim = 0, cb_toks = 0;
    CHECK(tripi_embed_static_ollama_callback(prov, cb_in, 2, &cb_vecs, &cb_dim, &cb_toks, err, sizeof(err)) == 0 &&
          cb_vecs != NULL && cb_dim == 16 && cb_toks == 9,
          "Ollama callback failed (dim=%d toks=%d err=%s)", cb_dim, cb_toks, err);
    free(cb_vecs);

    /* Degenerate norm through OpenAI JSON fails explicitly with 422 (NEVER returns 200 hash!) */
    const char *deg_req = "{\"model\":\"static-embed-model\",\"input\":\"PM\"}";
    tripi_jb_init(&jb, 256);
    st = tripi_embed_handle_openai_json(
        prov, "static-embed-model", TRIPI_EMBED_ROLE_STATIC, true,
        deg_req, strlen(deg_req), &status, &jb);
    CHECK(status == 422 && st == TRIPI_EMBED_ERR_DEGENERATE_NORM,
          "OpenAI degenerate norm must fail explicitly with 422 (got %d st=%d)", status, (int)st);
    tripi_jb_free(&jb);

    tripi_embed_static_destroy(prov);
    tripi_tok_free(tok);
    free(tbl);
}

/* 6. Concurrent read-only safety across 4 threads (TSan verification) */
typedef struct {
    const TriPiEmbedStaticProvider *prov;
    int tid;
} ConcArg;

static void *conc_embed_worker(void *varg) {
    ConcArg *a = (ConcArg *)varg;
    char msg[256];
    snprintf(msg, sizeof(msg), "{\"model\":\"conc-static\",\"input\":[\"thread_%d_hello\",\"world_%d\"],\"encoding_format\":\"%s\"}",
             a->tid, a->tid, (a->tid & 1) ? "base64" : "float");
    for (int iter = 0; iter < 50; iter++) {
        int status = 0;
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 512);
        TriPiEmbedStatus st = tripi_embed_handle_openai_json(
            a->prov, "conc-static", TRIPI_EMBED_ROLE_STATIC, true,
            msg, strlen(msg), &status, &jb);
        CHECK(status == 200 && st == TRIPI_EMBED_OK, "conc worker %d iter %d failed", a->tid, iter);
        tripi_jb_free(&jb);
    }
    return NULL;
}

static void test_concurrent_encode_tsan(void) {
    const int32_t vocab = 257;
    const int32_t H = 32;
    float *tbl = build_test_f32_table(vocab, H);
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("test", 256);
    char err[256] = {0};

    TriPiEmbedStaticProvider *prov = tripi_embed_static_create_borrowed(
        "conc-static", tok, (const uint8_t *)tbl,
        (size_t)vocab * (size_t)H * sizeof(float), 0, H, vocab, NULL, err, sizeof(err));
    CHECK(prov != NULL, "conc prov create");

    pthread_t th[4];
    ConcArg args[4];
    for (int t = 0; t < 4; t++) {
        args[t].prov = prov;
        args[t].tid = t;
        CHECK(pthread_create(&th[t], NULL, conc_embed_worker, &args[t]) == 0, "pthread_create");
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
    }

    tripi_embed_static_destroy(prov);
    tripi_tok_free(tok);
    free(tbl);
}

int main(void) {
    test_recall_double_free_fix_under_asan();
    test_provider_validation_and_error_paths();
    test_truncation_and_quantized_dtypes();
    test_oom_and_budgets();
    test_openai_and_ollama_json_contracts();
    test_concurrent_encode_tsan();

    int pass = atomic_load(&g_pass);
    int fail = atomic_load(&g_fail);
    if (fail == 0) {
        printf("PASS: test_embed_static_unit (%d checks)\n", pass);
        return 0;
    }
    fprintf(stderr, "FAIL: test_embed_static_unit (%d passed, %d failed)\n", pass, fail);
    return 1;
}
