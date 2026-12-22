/*
 * test_fim_ctx_unit.c - Host-native ASan+UBSan+LSan & TSan verification suite for P4:
 *   llama-server conveniences (/props, scoped/redacted /slots, /tokenize, /detokenize,
 *   echo usage semantics), built-in per-model FIM (independent of Jinja), and
 *   context overflow policies (reject default, truncate, bounded non-recursive summarize,
 *   and experimental positional-only shift) in csrc/tripi_fim_ctx.{h,c}.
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
#include <unistd.h>

#include "tripi_auth.h"
#include "tripi_fim_ctx.h"
#include "tripi_gguf.h"
#include "tripi_json.h"
#include "tripi_tokenizer.h"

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
 * Synthetic GGUF Tokenizer Builder (BPE + Customizable FIM/Special Sentinels)
 * ============================================================================ */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} GgufBuf;

static void gb_reserve(GgufBuf *b, size_t extra) {
    if (b->len + extra <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + extra) nc *= 2u;
    uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
    CHECK(nb != NULL, "oom GgufBuf");
    b->buf = nb;
    b->cap = nc;
}

static void gb_bytes(GgufBuf *b, const void *p, size_t n) {
    gb_reserve(b, n);
    memcpy(b->buf + b->len, p, n);
    b->len += n;
}

static void gb_u32(GgufBuf *b, uint32_t v) { gb_bytes(b, &v, 4u); }
static void gb_u64(GgufBuf *b, uint64_t v) { gb_bytes(b, &v, 8u); }
static void gb_bool(GgufBuf *b, bool v) { uint8_t u = v ? 1u : 0u; gb_bytes(b, &u, 1u); }

static void gb_str(GgufBuf *b, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    gb_u64(b, n);
    gb_bytes(b, s, (size_t)n);
}

static void gb_kv_str(GgufBuf *b, const char *k, const char *v) {
    gb_str(b, k); gb_u32(b, 8u); gb_str(b, v);
}

static void gb_kv_u32(GgufBuf *b, const char *k, uint32_t v) {
    gb_str(b, k); gb_u32(b, 4u); gb_u32(b, v);
}

static void gb_kv_bool(GgufBuf *b, const char *k, bool v) {
    gb_str(b, k); gb_u32(b, 7u); gb_bool(b, v);
}

static void gb_kv_str_arr(GgufBuf *b, const char *k, const char *const *vals, size_t n) {
    gb_str(b, k); gb_u32(b, 9u); gb_u32(b, 8u); gb_u64(b, (uint64_t)n);
    for (size_t i = 0u; i < n; i++) gb_str(b, vals[i]);
}

static void gb_kv_i32_arr(GgufBuf *b, const char *k, const int32_t *vals, size_t n) {
    gb_str(b, k); gb_u32(b, 9u); gb_u32(b, 5u); gb_u64(b, (uint64_t)n);
    for (size_t i = 0u; i < n; i++) gb_bytes(b, &vals[i], 4u);
}

static TriPiTokenizer *build_custom_bpe_tok(
    const char *arch,
    bool add_bos,
    const char *const *extra_specials,
    size_t n_extra_specials
) {
    char b2u[256][5];
    uint8_t direct[256] = {0};
    for (int i = '!'; i <= '~'; i++) direct[i] = 1;
    for (int i = 0xA1; i <= 0xAC; i++) direct[i] = 1;
    for (int i = 0xAE; i <= 0xFF; i++) direct[i] = 1;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; i++) {
        uint32_t cp = direct[i] ? (uint32_t)i : next_cp++;
        if (cp < 0x80u) {
            b2u[i][0] = (char)cp;
            b2u[i][1] = '\0';
        } else {
            b2u[i][0] = (char)(0xC0u | (cp >> 6));
            b2u[i][1] = (char)(0x80u | (cp & 0x3Fu));
            b2u[i][2] = '\0';
        }
    }

    const char *base_specials[] = {
        "<|im_start|>",        /* 256 */
        "<|im_end|>",          /* 257 */
        "<|endoftext|>",       /* 258 */
        "<|begin_of_text|>",   /* 259 */
        "<|end_of_text|>",     /* 260 */
    };
    const size_t n_base = sizeof(base_specials) / sizeof(base_specials[0]);
    const size_t n_vocab = 256u + n_base + n_extra_specials;
    CHECK(n_vocab <= 320u, "vocab cap");

    const char *vocab[320];
    int32_t ttypes[320];
    for (size_t i = 0u; i < 256u; i++) { vocab[i] = b2u[i]; ttypes[i] = 1; }
    for (size_t i = 0u; i < n_base; i++) { vocab[256u + i] = base_specials[i]; ttypes[256u + i] = 3; }
    for (size_t i = 0u; i < n_extra_specials; i++) {
        vocab[256u + n_base + i] = extra_specials[i];
        ttypes[256u + n_base + i] = 3;
    }

    const char *merges[] = { "d e", "r e", "t u", "i n" };

    GgufBuf gb = { NULL, 0, 0 };
    gb_bytes(&gb, "GGUF", 4u);
    gb_u32(&gb, 3u);
    gb_u64(&gb, 0ULL);
    gb_u64(&gb, 9ULL);
    gb_kv_str(&gb, "general.architecture", arch);
    gb_kv_str(&gb, "tokenizer.ggml.model", "gpt2");
    gb_kv_bool(&gb, "tokenizer.ggml.add_bos_token", add_bos);
    gb_kv_u32(&gb, "tokenizer.ggml.bos_token_id", 259u);
    gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", 258u);
    gb_kv_u32(&gb, "tokenizer.ggml.eot_token_id", 257u);
    gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, n_vocab);
    gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", ttypes, n_vocab);
    gb_kv_str_arr(&gb, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(merges[0]));

    static unsigned seq = 0u;
    char path[160];
    snprintf(path, sizeof(path), "/tmp/tripi_fim_ctx_unit_%d_%u_%s.gguf",
             (int)getpid(), ++seq, arch);
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "fopen temp gguf");
    CHECK(fwrite(gb.buf, 1u, gb.len, f) == gb.len, "fwrite temp gguf");
    fclose(f);
    free(gb.buf);

    TriPiGguf *g = tripi_gguf_open(path);
    CHECK(g != NULL, "tripi_gguf_open");
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    tripi_gguf_close(g);
    unlink(path);
    CHECK(tok != NULL, "tripi_tok_from_gguf");
    return tok;
}

/* ============================================================================
 * Test 1: GET /props (Metadata & Zero Secrets)
 * ============================================================================ */

static void test_props_endpoint(const TriPiTokenizer *qwen_tok) {
    TriPiEngineInfo info;
    memset(&info, 0, sizeof(info));
    info.family                   = TRIPI_FAMILY_MOE;
    info.vocab                    = tripi_tok_vocab_size(qwen_tok);
    info.tmax                     = 32768;
    info.effective_context_window = 16384;
    info.can_batch                = true;
    snprintf(info.arch, sizeof(info.arch), "qwen35moe");
    snprintf(info.default_template, sizeof(info.default_template), "qwen35");

    TriPiGenParams gp;
    memset(&gp, 0, sizeof(gp));
    gp.max_new        = 512;
    gp.temperature    = 0.6f;
    gp.top_k          = 40;
    gp.top_p          = 0.95f;
    gp.repeat_penalty = 1.05f;
    gp.seed           = 42ULL;

    TriPiPropsSnapshot snap;
    tripi_fim_ctx_props_from_engine_info(
        &info, qwen_tok, &gp, "qwen3.5-coder", "coder", 4,
        true, true, false, false, &snap
    );

    TriPiJsonBuf jb;
    tripi_jb_init(&jb, 512u);
    CHECK(tripi_fim_ctx_format_props(&snap, &jb) == 0, "format /props");

    char err[256] = {0};
    TriPiJson *j = tripi_json_parse_ex(jb.buf, jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
    CHECKF(j != NULL && j->type == TRIPI_JSON_OBJECT, "/props valid JSON: %s", err);

    CHECK(strcmp(tripi_json_get_str(j, "model_id", ""), "qwen3.5-coder") == 0, "props model_id");
    CHECK(strcmp(tripi_json_get_str(j, "model_alias", ""), "coder") == 0, "props model_alias");
    CHECK(strcmp(tripi_json_get_str(j, "arch", ""), "qwen35moe") == 0, "props arch");
    CHECK(tripi_json_get_i64(j, "total_slots", 0) == 4, "props total_slots");
    CHECK(tripi_json_get_i64(j, "n_ctx", 0) == 16384, "props n_ctx");
    CHECK(tripi_json_get_i64(j, "tmax", 0) == 32768, "props tmax");
    CHECK(tripi_json_get_i64(j, "vocab_size", 0) == tripi_tok_vocab_size(qwen_tok), "props vocab");

    const TriPiJson *jcaps = tripi_json_get(j, "capabilities");
    CHECK(jcaps && jcaps->type == TRIPI_JSON_OBJECT, "props capabilities");
    CHECK(tripi_json_get_bool(jcaps, "fim", false) == true, "props fim true");
    CHECK(strcmp(tripi_json_get_str(jcaps, "fim_family", ""), "qwen") == 0, "props fim_family");
    CHECK(tripi_json_get_bool(jcaps, "tools", false) == true, "props tools true");
    CHECK(tripi_json_get_bool(jcaps, "batching", false) == true, "props batching true");
    CHECK(tripi_json_get_bool(jcaps, "embeddings", true) == false, "props embeddings false");

    const TriPiJson *jmod = tripi_json_get(j, "modalities");
    CHECK(jmod && tripi_json_get_bool(jmod, "vision", false) == true, "props vision true");

    /* Zero secrets / filesystem paths / credential fields */
    CHECK(strstr(jb.buf, "api_key") == NULL, "props no api_key");
    CHECK(strstr(jb.buf, "secret") == NULL, "props no secret");
    CHECK(strstr(jb.buf, "tenant") == NULL, "props no tenant");
    CHECK(strstr(jb.buf, "/home/") == NULL, "props no fs path");

    tripi_json_free(j);
    tripi_jb_free(&jb);
    printf("[PASS] test_props_endpoint\n");
}

/* ============================================================================
 * Test 2: Scoped & Strictly Redacted GET /slots
 * ============================================================================ */

static void test_slots_scoped_and_redacted(void) {
    TriPiSlotSnapshot slots[2];
    memset(slots, 0, sizeof(slots));
    slots[0].slot_id                = 0;
    slots[0].task_id                = 1001ULL;
    slots[0].n_ctx                  = 4096;
    slots[0].speculative            = true;
    slots[0].state                  = TRIPI_SLOT_STATE_PROCESSING;
    slots[0].n_prompt_tokens        = 128;
    slots[0].n_decoded_tokens       = 42;
    slots[0].n_past                 = 170;
    slots[0].n_cached               = 64;
    slots[0].has_next_token         = true;
    snprintf(slots[0].model_id, sizeof(slots[0].model_id), "qwen3-coder");
    /* Inject sensitive private data that MUST NEVER leak */
    slots[0].private_prompt_text     = "TOP_SECRET_PROMPT_DO_NOT_LEAK_991";
    slots[0].private_tenant_id       = "tenant-super-private-alpha";
    slots[0].private_conversation_id = "conv-hidden-uuid-4444";
    slots[0].private_user_content    = "PRIVATE_USER_PASSWORD_XYZ";
    slots[0].private_api_key_id      = "sk-live-secret-key-id";

    slots[1].slot_id = 1;
    slots[1].n_ctx   = 4096;
    slots[1].state   = TRIPI_SLOT_STATE_IDLE;
    snprintf(slots[1].model_id, sizeof(slots[1].model_id), "qwen3-coder");

    TriPiAuthPrincipal anon;
    memset(&anon, 0, sizeof(anon));
    TriPiAuthPrincipal inf_only;
    memset(&inf_only, 0, sizeof(inf_only));
    inf_only.mode          = TRIPI_AUTH_MODE_SCOPED;
    inf_only.authenticated = true;
    inf_only.scopes        = TRIPI_AUTH_SCOPE_INFERENCE;
    snprintf(inf_only.tenant_id, sizeof(inf_only.tenant_id), "tenant-a");

    TriPiAuthPrincipal metrics_p = inf_only;
    metrics_p.scopes = TRIPI_AUTH_SCOPE_METRICS;

    TriPiAuthPrincipal admin_p = inf_only;
    admin_p.scopes = TRIPI_AUTH_SCOPE_ADMIN;

    int http = 0;
    char err[256] = {0};
    TriPiJsonBuf jb;

    /* Scoped unauthenticated -> 401 */
    tripi_jb_init(&jb, 128u);
    CHECK(tripi_fim_ctx_handle_slots(TRIPI_AUTH_MODE_SCOPED, &anon, slots, 2u, &jb, &http, err, sizeof(err)) != 0,
          "scoped anon denied");
    CHECK(http == 401, "scoped anon 401");
    tripi_jb_free(&jb);

    /* Scoped inference-only -> 403 */
    tripi_jb_init(&jb, 128u);
    CHECK(tripi_fim_ctx_handle_slots(TRIPI_AUTH_MODE_SCOPED, &inf_only, slots, 2u, &jb, &http, err, sizeof(err)) != 0,
          "scoped inference-only denied");
    CHECK(http == 403, "scoped inference-only 403");
    tripi_jb_free(&jb);

    /* Legacy key unauthenticated -> 401 */
    tripi_jb_init(&jb, 128u);
    CHECK(tripi_fim_ctx_handle_slots(TRIPI_AUTH_MODE_LEGACY_KEY, &anon, slots, 2u, &jb, &http, err, sizeof(err)) != 0,
          "legacy unauth denied");
    CHECK(http == 401, "legacy unauth 401");
    tripi_jb_free(&jb);

    /* Scoped metrics scope -> 200 & strictly redacted */
    tripi_jb_init(&jb, 256u);
    CHECK(tripi_fim_ctx_handle_slots(TRIPI_AUTH_MODE_SCOPED, &metrics_p, slots, 2u, &jb, &http, err, sizeof(err)) == 0,
          "scoped metrics allowed");
    CHECK(http == 200, "scoped metrics 200");
    CHECK(strstr(jb.buf, "TOP_SECRET_PROMPT") == NULL, "no prompt leak");
    CHECK(strstr(jb.buf, "tenant-super-private") == NULL, "no tenant leak");
    CHECK(strstr(jb.buf, "conv-hidden-uuid") == NULL, "no conversation leak");
    CHECK(strstr(jb.buf, "PRIVATE_USER_PASSWORD") == NULL, "no user content leak");
    CHECK(strstr(jb.buf, "sk-live-secret") == NULL, "no api key leak");

    TriPiJson *jarr = tripi_json_parse_ex(jb.buf, jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
    CHECK(jarr && jarr->type == TRIPI_JSON_ARRAY && jarr->v.arr.len == 2u, "slots JSON array");
    const TriPiJson *s0 = tripi_json_at(jarr, 0u);
    CHECK(tripi_json_get_i64(s0, "id", -1) == 0, "slot 0 id");
    CHECK(tripi_json_get_i64(s0, "n_prompt_tokens", -1) == 128, "slot 0 n_prompt_tokens");
    CHECK(tripi_json_get_i64(s0, "n_decoded_tokens", -1) == 42, "slot 0 n_decoded_tokens");
    CHECK(tripi_json_get_bool(s0, "is_processing", false) == true, "slot 0 processing");
    CHECK(tripi_json_get_bool(s0, "redacted", false) == true, "slot 0 redacted flag");
    CHECK(tripi_json_get(s0, "prompt") == NULL, "slot 0 has no prompt key");
    CHECK(tripi_json_get(s0, "tenant_id") == NULL, "slot 0 has no tenant_id key");
    tripi_json_free(jarr);
    tripi_jb_free(&jb);

    /* Scoped admin scope -> 200 */
    tripi_jb_init(&jb, 256u);
    CHECK(tripi_fim_ctx_handle_slots(TRIPI_AUTH_MODE_SCOPED, &admin_p, slots, 2u, &jb, &http, err, sizeof(err)) == 0,
          "scoped admin allowed");
    CHECK(http == 200, "scoped admin 200");
    tripi_jb_free(&jb);

    /* No-auth mode -> 200 & still strictly redacted */
    tripi_jb_init(&jb, 256u);
    CHECK(tripi_fim_ctx_handle_slots(TRIPI_AUTH_MODE_NONE, NULL, slots, 2u, &jb, &http, err, sizeof(err)) == 0,
          "no-auth mode allowed");
    CHECK(http == 200 && strstr(jb.buf, "TOP_SECRET_PROMPT") == NULL, "no-auth still redacted");
    tripi_jb_free(&jb);

    printf("[PASS] test_slots_scoped_and_redacted\n");
}

/* ============================================================================
 * Test 3: POST /tokenize <-> POST /detokenize Round-Trips & Validation
 * ============================================================================ */

static void test_tokenize_detokenize(const TriPiTokenizer *llama_bos_tok) {
    char err[256] = {0};
    int http = 0;

    /* 3a. UTF-8 round-trip: ASCII + code + CJK + emoji + accented Latin */
    const char *samples[] = {
        "",
        "int main(void) { return 0; }\n",
        "Hello, \xE4\xB8\x96\xE7\x95\x8C! caf\xC3\xA9 \xF0\x9F\x9A\x80",
        "line1\r\nline2\t\"quoted\"\\slash",
    };
    for (size_t i = 0u; i < sizeof(samples) / sizeof(samples[0]); i++) {
        TriPiJsonBuf req_jb, tok_jb, detok_req_jb, detok_jb;
        tripi_jb_init(&req_jb, 128u);
        tripi_jb_puts(&req_jb, "{\"content\":");
        tripi_jb_cstr(&req_jb, samples[i]);
        tripi_jb_puts(&req_jb, ",\"add_special\":false,\"parse_special\":false,\"with_pieces\":false}");

        tripi_jb_init(&tok_jb, 256u);
        CHECKF(tripi_fim_ctx_handle_tokenize(llama_bos_tok, req_jb.buf, req_jb.len, &tok_jb, &http, err, sizeof(err)) == 0,
               "tokenize sample %zu failed: %s", i, err);
        CHECK(http == 200, "tokenize 200");

        TriPiJson *jt = tripi_json_parse_ex(tok_jb.buf, tok_jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECK(jt != NULL, "parse tokenize response");
        const TriPiJson *arr = tripi_json_get(jt, "tokens");
        CHECK(arr && arr->type == TRIPI_JSON_ARRAY, "tokens array");
        if (samples[i][0] == '\0') CHECK(arr->v.arr.len == 0u, "empty input -> 0 tokens");
        else CHECK(arr->v.arr.len > 0u, "non-empty input -> >0 tokens");

        /* Feed exact tokens back into /detokenize */
        tripi_jb_init(&detok_req_jb, 256u);
        tripi_jb_puts(&detok_req_jb, "{\"tokens\":");
        tripi_jb_json(&detok_req_jb, arr);
        tripi_jb_putc(&detok_req_jb, '}');

        tripi_jb_init(&detok_jb, 256u);
        CHECKF(tripi_fim_ctx_handle_detokenize(llama_bos_tok, detok_req_jb.buf, detok_req_jb.len,
                                               &detok_jb, &http, err, sizeof(err)) == 0,
               "detokenize sample %zu failed: %s", i, err);
        CHECK(http == 200, "detokenize 200");

        TriPiJson *jd = tripi_json_parse_ex(detok_jb.buf, detok_jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECK(jd != NULL, "parse detokenize response");
        const char *got = tripi_json_get_str(jd, "content", NULL);
        CHECKF(got != NULL && strcmp(got, samples[i]) == 0,
               "round-trip mismatch [%zu]: got='%s' want='%s'", i, got ? got : "(null)", samples[i]);

        tripi_json_free(jd);
        tripi_json_free(jt);
        tripi_jb_free(&req_jb);
        tripi_jb_free(&tok_jb);
        tripi_jb_free(&detok_req_jb);
        tripi_jb_free(&detok_jb);
    }

    /* 3b. add_special=true prepends BOS (259) on BOS-default tokenizer, add_special=false does not */
    {
        const char *b_no  = "{\"content\":\"hi\",\"add_special\":false}";
        const char *b_yes = "{\"content\":\"hi\",\"add_special\":true}";
        TriPiJsonBuf j1, j2;
        tripi_jb_init(&j1, 128u); tripi_jb_init(&j2, 128u);
        CHECK(tripi_fim_ctx_handle_tokenize(llama_bos_tok, b_no, strlen(b_no), &j1, &http, err, sizeof(err)) == 0, "add_special=false");
        CHECK(tripi_fim_ctx_handle_tokenize(llama_bos_tok, b_yes, strlen(b_yes), &j2, &http, err, sizeof(err)) == 0, "add_special=true");
        TriPiJson *p1 = tripi_json_parse_ex(j1.buf, j1.len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        TriPiJson *p2 = tripi_json_parse_ex(j2.buf, j2.len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        const TriPiJson *t1 = tripi_json_get(p1, "tokens");
        const TriPiJson *t2 = tripi_json_get(p2, "tokens");
        CHECK(t2->v.arr.len == t1->v.arr.len + 1u, "add_special adds 1 BOS");
        CHECK(tripi_json_at(t2, 0u)->num_exact.i64 == tripi_tok_bos_id(llama_bos_tok), "first token is BOS");
        tripi_json_free(p1); tripi_json_free(p2);
        tripi_jb_free(&j1); tripi_jb_free(&j2);
    }

    /* 3c. parse_special=false vs parse_special=true on "<|im_start|>" */
    {
        const char *b_lit = "{\"content\":\"<|im_start|>\",\"parse_special\":false}";
        const char *b_sp  = "{\"content\":\"<|im_start|>\",\"parse_special\":true,\"with_pieces\":true}";
        TriPiJsonBuf j1, j2;
        tripi_jb_init(&j1, 128u); tripi_jb_init(&j2, 128u);
        CHECK(tripi_fim_ctx_handle_tokenize(llama_bos_tok, b_lit, strlen(b_lit), &j1, &http, err, sizeof(err)) == 0, "parse_special=false");
        CHECK(tripi_fim_ctx_handle_tokenize(llama_bos_tok, b_sp, strlen(b_sp), &j2, &http, err, sizeof(err)) == 0, "parse_special=true");
        TriPiJson *p1 = tripi_json_parse_ex(j1.buf, j1.len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        TriPiJson *p2 = tripi_json_parse_ex(j2.buf, j2.len, TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        const TriPiJson *t1 = tripi_json_get(p1, "tokens");
        const TriPiJson *t2 = tripi_json_get(p2, "tokens");
        CHECK(t1->v.arr.len > 1u, "parse_special=false splits special string");
        CHECK(t2->v.arr.len == 1u, "parse_special=true matches 1 special token");
        const TriPiJson *e0 = tripi_json_at(t2, 0u);
        CHECK(tripi_json_get_i64(e0, "id", -1) == 256, "special id 256");
        CHECK(strcmp(tripi_json_get_str(e0, "piece", ""), "<|im_start|>") == 0, "with_pieces special piece");
        tripi_json_free(p1); tripi_json_free(p2);
        tripi_jb_free(&j1); tripi_jb_free(&j2);
    }

    /* 3d. with_pieces on multi-byte UTF-8 byte-level tokens emits valid JSON (string or byte array) */
    {
        const char *b_mb = "{\"content\":\"\xE4\xB8\x96\",\"with_pieces\":true}";
        TriPiJsonBuf jmb;
        tripi_jb_init(&jmb, 256u);
        CHECK(tripi_fim_ctx_handle_tokenize(llama_bos_tok, b_mb, strlen(b_mb), &jmb, &http, err, sizeof(err)) == 0, "mb with_pieces");
        TriPiJson *pmb = tripi_json_parse_ex(jmb.buf, jmb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECKF(pmb != NULL, "mb with_pieces valid UTF-8 JSON: %s", err);
        const TriPiJson *tarr = tripi_json_get(pmb, "tokens");
        CHECK(tarr && tarr->v.arr.len == 3u, "3 UTF-8 bytes");
        /* First byte 0xE4 is incomplete UTF-8 -> emitted as byte array [228] */
        const TriPiJson *p0 = tripi_json_get(tripi_json_at(tarr, 0u), "piece");
        CHECK(p0 && p0->type == TRIPI_JSON_ARRAY && p0->v.arr.len == 1u &&
              tripi_json_at(p0, 0u)->num_exact.i64 == 0xE4, "incomplete UTF-8 piece emitted as byte array");
        tripi_json_free(pmb);
        tripi_jb_free(&jmb);
    }

    /* 3e. Negative validation cases -> HTTP 400 */
    const char *bad_tok_bodies[] = {
        "{}",
        "{\"content\":123}",
        "{\"content\":\"a\",\"content\":\"b\"}",
        "{\"content\":\"ok\",\"add_special\":\"yes\"}",
        "{\"content\":\"ok\",\"unknown_field\":1}",
        "not json",
    };
    for (size_t i = 0u; i < sizeof(bad_tok_bodies) / sizeof(bad_tok_bodies[0]); i++) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 64u);
        CHECK(tripi_fim_ctx_handle_tokenize(llama_bos_tok, bad_tok_bodies[i], strlen(bad_tok_bodies[i]),
                                            &jb, &http, err, sizeof(err)) != 0, "reject bad /tokenize");
        CHECK(http == 400, "bad /tokenize -> 400");
        tripi_jb_free(&jb);
    }

    const char *bad_detok_bodies[] = {
        "{}",
        "{\"tokens\":\"nope\"}",
        "{\"tokens\":[-1]}",
        "{\"tokens\":[999999]}",
        "{\"tokens\":[1.5]}",
        "{\"tokens\":[\"12\"]}",
        "{\"tokens\":[1],\"bad\":true}",
    };
    for (size_t i = 0u; i < sizeof(bad_detok_bodies) / sizeof(bad_detok_bodies[0]); i++) {
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 64u);
        CHECK(tripi_fim_ctx_handle_detokenize(llama_bos_tok, bad_detok_bodies[i], strlen(bad_detok_bodies[i]),
                                              &jb, &http, err, sizeof(err)) != 0, "reject bad /detokenize");
        CHECK(http == 400, "bad /detokenize -> 400");
        tripi_jb_free(&jb);
    }

    printf("[PASS] test_tokenize_detokenize\n");
}

/* ============================================================================
 * Test 4: OpenAI `echo` Completion Helper Semantics
 * ============================================================================ */

static void test_echo_helper(void) {
    char err[128] = {0};
    TriPiEchoResult r;

    /* echo = false */
    CHECK(tripi_fim_ctx_apply_echo(false, "def f():\n", 9u, "    return 1", 12u, 10, 4,
                                   &r, err, sizeof(err)) == 0, "echo=false ok");
    CHECK(strcmp(r.output_text, "    return 1") == 0, "echo=false text");
    CHECK(r.echoed == false && r.echoed_prefix_bytes == 0u && r.echoed_prefix_tokens == 0, "echo=false meta");
    CHECK(r.prompt_tokens == 10 && r.completion_tokens == 4 && r.total_tokens == 14, "echo=false usage");
    tripi_echo_result_free(&r);

    /* echo = true: echoed prefix included in text, NEVER double-counted into completion_tokens! */
    CHECK(tripi_fim_ctx_apply_echo(true, "def f():\n", 9u, "    return 1", 12u, 10, 4,
                                   &r, err, sizeof(err)) == 0, "echo=true ok");
    CHECK(strcmp(r.output_text, "def f():\n    return 1") == 0, "echo=true text");
    CHECK(r.echoed == true && r.echoed_prefix_bytes == 9u && r.completion_byte_offset == 9u, "echo=true offsets");
    CHECK(r.echoed_prefix_tokens == 10, "echo=true echoed_prefix_tokens");
    CHECK(r.prompt_tokens == 10 && r.completion_tokens == 4 && r.total_tokens == 14, "echo=true exact usage");
    tripi_echo_result_free(&r);

    /* Invalid negative counts rejected */
    CHECK(tripi_fim_ctx_apply_echo(true, "a", 1u, "b", 1u, -1, 2, &r, err, sizeof(err)) != 0, "neg prompt rejected");
    CHECK(tripi_fim_ctx_apply_echo(true, "a", 1u, "b", 1u, 1, -2, &r, err, sizeof(err)) != 0, "neg comp rejected");

    printf("[PASS] test_echo_helper\n");
}

/* ============================================================================
 * Test 5: Built-In Per-Model FIM (Qwen, DeepSeek, CodeLlama, StarCoder, Collisions)
 * ============================================================================ */

static void test_builtin_fim(void) {
    int http = 0;
    char err[256] = {0};

    /* 5a. Qwen FIM (PSM, SPM, collision immunity, empty spans, Unicode, /infill, CLI, OpenAI) */
    const char *qwen_fim_toks[] = {
        "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_sep|>", "<|fim_pad|>"
    };
    TriPiTokenizer *qwen_tok = build_custom_bpe_tok("qwen35moe", false, qwen_fim_toks, 5u);
    TriPiFimPolicy qpol;
    CHECKF(tripi_fim_resolve_policy(qwen_tok, "qwen35moe", NULL, &qpol, &http, err, sizeof(err)) == 0,
           "qwen fim resolve: %s", err);
    CHECK(qpol.supported && qpol.family == TRIPI_FIM_FAMILY_QWEN, "qwen fim family");
    CHECK(qpol.prefix_id == 261 && qpol.suffix_id == 262 && qpol.middle_id == 263, "qwen exact sentinel IDs");
    CHECK(qpol.file_sep_id == 264 && qpol.pad_id == 265, "qwen optional sentinel IDs");
    CHECK(qpol.n_stop_strings >= 4u && qpol.n_stop_token_ids >= 4u, "qwen stops populated");

    /* Exact PSM token order + synthetic code infill */
    {
        TriPiFimRequest req;
        CHECK(tripi_fim_from_cli_suffix("def add(a, b):\n    ", "\n\nprint(add(2, 3))",
                                        TRIPI_FIM_ORDER_PSM, &req, err, sizeof(err)) == 0, "cli suffix req");
        TriPiFimPrepared prep;
        CHECKF(tripi_fim_build(qwen_tok, &qpol, &req, &prep, &http, err, sizeof(err)) == 0,
               "qwen psm build: %s", err);
        CHECK(prep.order_used == TRIPI_FIM_ORDER_PSM, "order PSM");
        CHECK(prep.n_bos_tokens == 0, "qwen no BOS");
        CHECK(prep.prefix_sentinel_pos == 0 && prep.prompt_ids[0] == qpol.prefix_id, "PSM prefix sentinel at 0");
        CHECK(prep.suffix_sentinel_pos == 1 + prep.n_prefix_tokens &&
              prep.prompt_ids[prep.suffix_sentinel_pos] == qpol.suffix_id, "PSM suffix sentinel pos");
        CHECK(prep.middle_sentinel_pos == prep.n_prompt - 1 &&
              prep.prompt_ids[prep.middle_sentinel_pos] == qpol.middle_id, "PSM middle sentinel last");
        CHECK(prep.n_prompt == 3 + prep.n_prefix_tokens + prep.n_suffix_tokens, "exact PSM length");

        /* Verify decoded prefix and suffix slices match exact input code */
        size_t dl = 0u;
        char *dp = tripi_tok_decode(qwen_tok, prep.prompt_ids + 1, prep.n_prefix_tokens, false, &dl);
        char *ds = tripi_tok_decode(qwen_tok, prep.prompt_ids + prep.suffix_sentinel_pos + 1,
                                    prep.n_suffix_tokens, false, &dl);
        CHECK(strcmp(dp, "def add(a, b):\n    ") == 0, "PSM prefix exact decode");
        CHECK(strcmp(ds, "\n\nprint(add(2, 3))") == 0, "PSM suffix exact decode");
        free(dp); free(ds);

        /* Format synthetic infill completion response */
        TriPiJsonBuf rjb;
        tripi_jb_init(&rjb, 256u);
        const char *mid = "return a + b";
        CHECK(tripi_fim_format_infill_response("qwen3.5-coder", mid, strlen(mid),
                                               prep.n_prompt, 5, true, false, "<|endoftext|>", &rjb) == 0,
              "infill response format");
        TriPiJson *jr = tripi_json_parse_ex(rjb.buf, rjb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECK(jr && strcmp(tripi_json_get_str(jr, "content", ""), "return a + b") == 0, "infill content");
        CHECK(tripi_json_get_i64(jr, "tokens_evaluated", -1) == prep.n_prompt, "infill tokens_evaluated");
        tripi_json_free(jr);
        tripi_jb_free(&rjb);
        tripi_fim_prepared_free(&prep);
        tripi_fim_request_free(&req);
    }

    /* Sentinel collision immunity: user prefix & suffix literally contain FIM sentinel tags! */
    {
        const char *evil_pre = "const char *s = \"<|fim_prefix|><|fim_suffix|><|fim_middle|>\";\n";
        const char *evil_suf = "\n// end <|fim_middle|> <|file_sep|>";
        TriPiFimRequest req;
        tripi_fim_request_init(&req);
        req.prefix     = evil_pre;
        req.prefix_len = strlen(evil_pre);
        req.suffix     = evil_suf;
        req.suffix_len = strlen(evil_suf);

        TriPiFimPrepared prep;
        CHECKF(tripi_fim_build(qwen_tok, &qpol, &req, &prep, &http, err, sizeof(err)) == 0,
               "collision build: %s", err);
        CHECK(prep.sentinel_collision_detected == true, "collision detected");
        CHECK(prep.sentinel_collision_neutralized == true, "collision neutralized");

        /* Verify NO token outside the 3 real sentinel slots holds ANY sentinel ID! */
        for (int32_t i = 0; i < prep.n_prompt; i++) {
            if (i == prep.prefix_sentinel_pos || i == prep.suffix_sentinel_pos || i == prep.middle_sentinel_pos) {
                continue;
            }
            CHECKF(prep.prompt_ids[i] != qpol.prefix_id &&
                   prep.prompt_ids[i] != qpol.suffix_id &&
                   prep.prompt_ids[i] != qpol.middle_id &&
                   prep.prompt_ids[i] != qpol.file_sep_id,
                   "user token %d leaked sentinel ID %d", i, prep.prompt_ids[i]);
        }
        /* And decoding the user spans still reproduces the literal text verbatim! */
        size_t dl = 0u;
        char *dp = tripi_tok_decode(qwen_tok, prep.prompt_ids + 1, prep.n_prefix_tokens, false, &dl);
        char *ds = tripi_tok_decode(qwen_tok, prep.prompt_ids + prep.suffix_sentinel_pos + 1,
                                    prep.n_suffix_tokens, false, &dl);
        CHECK(strcmp(dp, evil_pre) == 0, "collision prefix round-trip preserved");
        CHECK(strcmp(ds, evil_suf) == 0, "collision suffix round-trip preserved");
        free(dp); free(ds);
        tripi_fim_prepared_free(&prep);
    }

    /* Empty spans & Multi-byte Unicode */
    {
        const char *cases[4][2] = {
            { "", "" },
            { "", "return 42;" },
            { "int x = ", "" },
            { "// \xE6\xB5\x8B\xE8\xAF\x95 \xF0\x9F\x9A\x80\nint \xCE\xB1 = ", "; // caf\xC3\xA9" },
        };
        for (size_t c = 0u; c < 4u; c++) {
            TriPiFimRequest req;
            tripi_fim_request_init(&req);
            req.prefix     = cases[c][0];
            req.prefix_len = strlen(cases[c][0]);
            req.suffix     = cases[c][1];
            req.suffix_len = strlen(cases[c][1]);
            TriPiFimPrepared prep;
            CHECK(tripi_fim_build(qwen_tok, &qpol, &req, &prep, &http, err, sizeof(err)) == 0, "edge case build");
            CHECK(prep.prompt_ids[prep.prefix_sentinel_pos] == qpol.prefix_id &&
                  prep.prompt_ids[prep.suffix_sentinel_pos] == qpol.suffix_id &&
                  prep.prompt_ids[prep.middle_sentinel_pos] == qpol.middle_id, "edge sentinels exact");
            if (cases[c][0][0] == '\0') CHECK(prep.n_prefix_tokens == 0, "empty prefix -> 0 toks");
            if (cases[c][1][0] == '\0') CHECK(prep.n_suffix_tokens == 0, "empty suffix -> 0 toks");
            size_t dl = 0u;
            char *dp = tripi_tok_decode(qwen_tok, prep.prompt_ids + prep.prefix_sentinel_pos + 1,
                                        prep.n_prefix_tokens, false, &dl);
            char *ds = tripi_tok_decode(qwen_tok, prep.prompt_ids + prep.suffix_sentinel_pos + 1,
                                        prep.n_suffix_tokens, false, &dl);
            CHECK(strcmp(dp, cases[c][0]) == 0 && strcmp(ds, cases[c][1]) == 0, "unicode/empty exact decode");
            free(dp); free(ds);
            tripi_fim_prepared_free(&prep);
        }
    }

    /* OpenAI /v1/completions suffix & llama-server /infill (SPM + input_extra) */
    {
        const char *oa_no_suf = "{\"prompt\":\"hello\"}";
        TriPiJson *j0 = tripi_json_parse_ex(oa_no_suf, strlen(oa_no_suf), TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        TriPiFimRequest r0;
        bool has_fim = true;
        CHECK(tripi_fim_from_openai_completion_json(j0, &r0, &has_fim, &http, err, sizeof(err)) == 0 && !has_fim,
              "no suffix -> has_fim=false");
        tripi_fim_request_free(&r0);
        tripi_json_free(j0);

        const char *oa_fim = "{\"prompt\":\"fn main() { \",\"suffix\":\" }\"}";
        TriPiJson *j1 = tripi_json_parse_ex(oa_fim, strlen(oa_fim), TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        TriPiFimRequest r1;
        CHECK(tripi_fim_from_openai_completion_json(j1, &r1, &has_fim, &http, err, sizeof(err)) == 0 && has_fim,
              "openai suffix -> has_fim=true");
        CHECK(strcmp(r1.prefix, "fn main() { ") == 0 && strcmp(r1.suffix, " }") == 0, "openai fields");
        tripi_fim_request_free(&r1);
        tripi_json_free(j1);

        const char *infill_json =
            "{\"input_prefix\":\"int x = \",\"input_suffix\":\";\",\"spm_infill\":true,"
            "\"input_extra\":[{\"filename\":\"hdr.h\",\"text\":\"#define K 7\\n\"}]}";
        TriPiJson *j2 = tripi_json_parse_ex(infill_json, strlen(infill_json), TRIPI_JSON_PARSE_STRICT, NULL, 0u);
        TriPiFimRequest r2;
        CHECKF(tripi_fim_from_infill_json(j2, &r2, &http, err, sizeof(err)) == 0, "infill json: %s", err);
        TriPiFimPrepared p2;
        CHECKF(tripi_fim_build(qwen_tok, &qpol, &r2, &p2, &http, err, sizeof(err)) == 0, "infill spm build: %s", err);
        CHECK(p2.order_used == TRIPI_FIM_ORDER_SPM, "spm_infill -> SPM");
        CHECK(p2.n_extra_tokens > 0 && p2.prompt_ids[0] == qpol.file_sep_id, "input_extra uses file_sep");
        CHECK(p2.suffix_sentinel_pos < p2.prefix_sentinel_pos &&
              p2.prefix_sentinel_pos < p2.middle_sentinel_pos, "SPM order: SUF -> PRE -> MID");
        CHECK(p2.middle_sentinel_pos == p2.n_prompt - 1, "SPM ends with MID");
        tripi_fim_prepared_free(&p2);
        tripi_fim_request_free(&r2);
        tripi_json_free(j2);
    }

    /* 5b. DeepSeek Unicode fullwidth sentinels */
    {
        const char *ds_toks[] = {
            "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "begin\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "hole\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "fim\xE2\x96\x81" "end\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
        };
        TriPiTokenizer *ds_tok = build_custom_bpe_tok("deepseek2", true, ds_toks, 4u);
        TriPiFimPolicy dpol;
        CHECKF(tripi_fim_resolve_policy(ds_tok, "deepseek2", NULL, &dpol, &http, err, sizeof(err)) == 0,
               "deepseek resolve: %s", err);
        CHECK(dpol.family == TRIPI_FIM_FAMILY_DEEPSEEK && dpol.default_add_bos == true, "deepseek policy");
        TriPiFimRequest req;
        tripi_fim_request_init(&req);
        req.prefix = "a"; req.prefix_len = 1u;
        req.suffix = "b"; req.suffix_len = 1u;
        TriPiFimPrepared prep;
        CHECK(tripi_fim_build(ds_tok, &dpol, &req, &prep, &http, err, sizeof(err)) == 0, "deepseek build");
        CHECK(prep.n_bos_tokens == 1 && prep.prompt_ids[0] == dpol.bos_id, "deepseek BOS at 0");
        CHECK(prep.prefix_sentinel_pos == 1 && prep.prompt_ids[1] == dpol.prefix_id, "deepseek PRE at 1");
        tripi_fim_prepared_free(&prep);
        tripi_tok_free(ds_tok);
    }

    /* 5c. CodeLlama (<PRE>, <SUF>, <MID>, <EOT>) + SPM_CODELLAMA order */
    {
        const char *cl_toks[] = { "<PRE>", "<SUF>", "<MID>", "<EOT>" };
        TriPiTokenizer *cl_tok = build_custom_bpe_tok("llama", true, cl_toks, 4u);
        TriPiFimPolicy cpol;
        CHECKF(tripi_fim_resolve_policy(cl_tok, "llama", NULL, &cpol, &http, err, sizeof(err)) == 0,
               "codellama resolve: %s", err);
        CHECK(cpol.family == TRIPI_FIM_FAMILY_CODELLAMA, "codellama family");
        TriPiFimRequest req;
        tripi_fim_request_init(&req);
        req.prefix = "pre"; req.prefix_len = 3u;
        req.suffix = "suf"; req.suffix_len = 3u;
        req.order  = TRIPI_FIM_ORDER_SPM_CODELLAMA;
        TriPiFimPrepared prep;
        CHECK(tripi_fim_build(cl_tok, &cpol, &req, &prep, &http, err, sizeof(err)) == 0, "codellama spm build");
        /* [BOS] <PRE> <SUF> suffix <MID> prefix */
        CHECK(prep.prompt_ids[0] == cpol.bos_id &&
              prep.prompt_ids[1] == cpol.prefix_id &&
              prep.prompt_ids[2] == cpol.suffix_id &&
              prep.middle_sentinel_pos == 3 + prep.n_suffix_tokens &&
              prep.n_prompt == prep.middle_sentinel_pos + 1 + prep.n_prefix_tokens,
              "CodeLlama SPM exact token order");
        tripi_fim_prepared_free(&prep);
        tripi_tok_free(cl_tok);
    }

    /* 5d. Incapable model & missing sentinel rejection (400) */
    {
        /* PixelLM byte identity tokenizer */
        TriPiTokenizer *pix_tok = tripi_tok_create_byte_identity("pixellm", 256);
        TriPiFimPolicy p;
        CHECK(tripi_fim_resolve_policy(pix_tok, "pixellm", NULL, &p, &http, err, sizeof(err)) != 0 && http == 400,
              "pixellm rejected 400");
        tripi_tok_free(pix_tok);

        /* Gemma-4 without FIM sentinels */
        TriPiTokenizer *g4_tok = build_custom_bpe_tok("gemma4", true, NULL, 0u);
        CHECK(tripi_fim_resolve_policy(g4_tok, "gemma4", NULL, &p, &http, err, sizeof(err)) != 0 && http == 400,
              "gemma4 without FIM rejected 400");
        tripi_tok_free(g4_tok);

        /* Qwen missing <|fim_middle|> (partial sentinels) */
        const char *partial_toks[] = { "<|fim_prefix|>", "<|fim_suffix|>" };
        TriPiTokenizer *bad_q = build_custom_bpe_tok("qwen3", false, partial_toks, 2u);
        CHECK(tripi_fim_resolve_policy(bad_q, "qwen3", NULL, &p, &http, err, sizeof(err)) != 0 && http == 400,
              "missing fim_middle rejected 400");
        tripi_tok_free(bad_q);

        /* FLUNG explicitly incapable */
        TriPiTokenizer *flung_tok = build_custom_bpe_tok("flung", false, qwen_fim_toks, 5u);
        CHECK(tripi_fim_resolve_policy(flung_tok, "flung", NULL, &p, &http, err, sizeof(err)) != 0 && http == 400,
              "flung incapable rejected 400");
        tripi_tok_free(flung_tok);
    }

    tripi_tok_free(qwen_tok);
    printf("[PASS] test_builtin_fim\n");
}

/* ============================================================================
 * Test 6: Context Overflow Policies (Reject, Truncate, Summarize, Shift)
 * ============================================================================ */

/* Deterministic token counter: 5 tokens base + 1 token per 2 bytes of content/tool_calls + 4 per msg */
static int32_t mock_count_tokens(const TriPiCtxMessage *msgs, size_t n_msgs, void *user) {
    (void)user;
    int32_t total = 5;
    for (size_t i = 0u; i < n_msgs; i++) {
        size_t len = msgs[i].content ? strlen(msgs[i].content) : 0u;
        size_t tc_len = msgs[i].tool_calls_json ? strlen(msgs[i].tool_calls_json) : 0u;
        total += 4 + (int32_t)((len + tc_len + 1u) / 2u);
    }
    return total;
}

typedef struct {
    int      calls;
    uint32_t last_depth;
    bool     emit_oversized;
} MockSumCtx;

static int mock_summarize_cb(
    const TriPiCtxMessage *omitted_msgs,
    size_t n_omitted,
    int32_t max_summary_tokens,
    uint32_t depth,
    char *out_summary,
    size_t out_cap,
    int32_t *out_in_toks,
    int32_t *out_out_toks,
    void *user
) {
    MockSumCtx *ctx = (MockSumCtx *)user;
    ctx->calls++;
    ctx->last_depth = depth;
    CHECK(depth == 1u, "summarizer depth MUST strictly be 1");
    int32_t in_t = mock_count_tokens(omitted_msgs, n_omitted, NULL);
    *out_in_toks = in_t;
    if (ctx->emit_oversized) {
        size_t fill = (out_cap > 2000u) ? 1800u : (out_cap - 1u);
        memset(out_summary, 'X', fill);
        out_summary[fill] = '\0';
        *out_out_toks = (int32_t)(fill / 2u);
        return 0;
    }
    snprintf(out_summary, out_cap, "Summary of %zu turns (cap=%d)", n_omitted, max_summary_tokens);
    *out_out_toks = 12;
    return 0;
}

static void test_context_overflow_policies(const TriPiTokenizer *tok) {
    /* 6a. Precedence & default = REJECT */
    TriPiContextOverflowMode m;
    CHECK(tripi_ctx_overflow_resolve_mode(NULL, NULL, NULL, &m) == 0 && m == TRIPI_CTX_OVERFLOW_REJECT,
          "default mode is REJECT");
    CHECK(tripi_ctx_overflow_resolve_mode(NULL, NULL, "truncate", &m) == 0 && m == TRIPI_CTX_OVERFLOW_TRUNCATE,
          "env fallback");
    CHECK(tripi_ctx_overflow_resolve_mode(NULL, "summarize", "truncate", &m) == 0 && m == TRIPI_CTX_OVERFLOW_SUMMARIZE,
          "cfg overrides env");
    CHECK(tripi_ctx_overflow_resolve_mode("shift", "summarize", "truncate", &m) == 0 && m == TRIPI_CTX_OVERFLOW_SHIFT,
          "cli overrides cfg");
    CHECK(tripi_ctx_overflow_mode_parse("bogus", &m) != 0, "invalid mode rejected");

    /* Build realistic multi-turn agentic conversation with TWO atomic tool-call pairs */
    const char *conv_json =
        "["
        "{\"role\":\"system\",\"content\":\"You are a precise C11 systems engineer.\"},"
        "{\"role\":\"user\",\"content\":\"Turn 1: please inspect the old build configuration thoroughly.\"},"
        "{\"role\":\"assistant\",\"content\":\"Calling read tools.\",\"tool_calls\":["
            "{\"id\":\"call_old_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"a.c\"}},"
            "{\"id\":\"call_old_2\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"b.c\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_old_1\",\"content\":\"Old file a.c contents: 012345678901234567890123456789\"},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_old_2\",\"content\":\"Old file b.c contents: abcdefghijklmnopqrstuvwxyz0123\"},"
        "{\"role\":\"user\",\"content\":\"Turn 2: now check the new header.\"},"
        "{\"role\":\"assistant\",\"content\":\"Reading new header.\",\"tool_calls\":["
            "{\"id\":\"call_new_1\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"new.h\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_new_1\",\"content\":\"New header ok.\"},"
        "{\"role\":\"user\",\"content\":\"Final question: summarize status.\"}"
        "]";

    char err[256] = {0};
    TriPiJson *jmsgs = tripi_json_parse_ex(conv_json, strlen(conv_json),
                                           TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
    CHECKF(jmsgs != NULL, "parse conv fixture: %s", err);

    TriPiCtxMessage *msgs = NULL;
    size_t n_msgs = 0u;
    CHECK(tripi_ctx_messages_from_json(jmsgs, &msgs, &n_msgs, err, sizeof(err)) == 0 && n_msgs == 9u,
          "messages_from_json 9 msgs");
    tripi_json_free(jmsgs);

    int32_t full_toks = mock_count_tokens(msgs, n_msgs, NULL);
    /* Also verify default tokenizer-backed counter works cleanly */
    int32_t real_tok_cnt = tripi_ctx_default_count_tokens(msgs, n_msgs, (void *)tok);
    CHECK(real_tok_cnt > 20, "default tokenizer counter > 20");

    /* 6b. Default REJECT rejects overflow with HTTP 400 */
    {
        TriPiContextPolicy pol;
        tripi_ctx_policy_default(&pol, full_toks); /* full_toks + 64 reserve > full_toks -> overflow */
        pol.output_reserve_tokens = 64;
        TriPiCtxPolicyResult res;
        CHECK(tripi_ctx_apply_message_policy(&pol, msgs, n_msgs, mock_count_tokens, NULL, NULL, NULL, &res) ==
              TRIPI_CTX_ERR_OVERFLOW, "default reject overflows");
        CHECK(res.http_status == 400, "reject -> 400");
        tripi_ctx_policy_result_free(&res);
    }

    /* 6c. Opt-in TRUNCATE: preserves system + atomic (assistant tool_call + matching tool_result) pairs */
    {
        /* Choose budget so Turn 1 + Old atomic tool group (3 msgs) are dropped, while
         * System + Turn 2 + New atomic tool group + Final user survive! */
        TriPiContextPolicy pol;
        tripi_ctx_policy_default(&pol, 240);
        pol.mode                  = TRIPI_CTX_OVERFLOW_TRUNCATE;
        pol.output_reserve_tokens = 40; /* prompt_budget = 200 */
        TriPiCtxPolicyResult res;
        CHECKF(tripi_ctx_apply_message_policy(&pol, msgs, n_msgs, mock_count_tokens, NULL, NULL, NULL, &res) ==
               TRIPI_CTX_OK, "truncate ok: %s", res.detail);
        CHECK(res.http_status == 200 && res.modified == true, "truncate modified");
        CHECK(res.invalidate_checkpoints == true && res.disable_prefix_reuse == true,
              "truncate invalidates checkpoints");
        CHECK(res.final_prompt_tokens == mock_count_tokens(res.out_msgs, res.n_out_msgs, NULL),
              "exact recomputed prompt length");
        CHECK(res.final_prompt_tokens + pol.output_reserve_tokens <= pol.tmax, "fits within tmax");
        CHECK(res.omitted_messages >= 4u && res.omitted_tokens == full_toks - res.final_prompt_tokens,
              "omitted counts accurate");

        /* Verify system message preserved at index 0 */
        CHECK(strcmp(res.out_msgs[0].role, "system") == 0 &&
              strstr(res.out_msgs[0].content, "C11 systems engineer") != NULL,
              "system message preserved");

        /* Verify NO orphaned tool messages and NO dangling assistant tool_calls! */
        for (size_t i = 0u; i < res.n_out_msgs; i++) {
            if (strcmp(res.out_msgs[i].role, "tool") == 0) {
                bool found_parent = false;
                for (size_t p = 0u; p < i; p++) {
                    if (strcmp(res.out_msgs[p].role, "assistant") == 0) {
                        for (size_t k = 0u; k < res.out_msgs[p].n_tool_call_ids; k++) {
                            if (strcmp(res.out_msgs[p].tool_call_ids[k], res.out_msgs[i].tool_call_id) == 0) {
                                found_parent = true;
                            }
                        }
                    }
                }
                CHECK(found_parent, "no orphaned tool_result after truncation");
            }
            if (strcmp(res.out_msgs[i].role, "assistant") == 0 && res.out_msgs[i].n_tool_call_ids > 0u) {
                for (size_t k = 0u; k < res.out_msgs[i].n_tool_call_ids; k++) {
                    bool found_res = false;
                    for (size_t q = i + 1u; q < res.n_out_msgs; q++) {
                        if (strcmp(res.out_msgs[q].role, "tool") == 0 &&
                            res.out_msgs[q].tool_call_id &&
                            strcmp(res.out_msgs[q].tool_call_id, res.out_msgs[i].tool_call_ids[k]) == 0) {
                            found_res = true;
                        }
                    }
                    CHECK(found_res, "no dangling assistant tool_call after truncation");
                }
            }
        }
        /* Verify final user question survived */
        CHECK(strstr(res.out_msgs[res.n_out_msgs - 1u].content, "Final question") != NULL,
              "latest user turn preserved");

        /* Verify JSON serialization round-trip of truncated messages */
        TriPiJsonBuf out_jb;
        tripi_jb_init(&out_jb, 256u);
        CHECK(tripi_ctx_messages_to_json(res.out_msgs, res.n_out_msgs, &out_jb) == 0, "messages_to_json");
        TriPiJson *re = tripi_json_parse_ex(out_jb.buf, out_jb.len, TRIPI_JSON_PARSE_STRICT, err, sizeof(err));
        CHECKF(re && re->type == TRIPI_JSON_ARRAY && re->v.arr.len == res.n_out_msgs, "reparse json: %s", err);
        tripi_json_free(re);
        tripi_jb_free(&out_jb);
        tripi_ctx_policy_result_free(&res);
    }

    /* 6d. Impossible budget pre-submit rejection (system + reserve > tmax) */
    {
        TriPiContextPolicy pol;
        tripi_ctx_policy_default(&pol, 40);
        pol.mode                  = TRIPI_CTX_OVERFLOW_TRUNCATE;
        pol.output_reserve_tokens = 30; /* system alone is ~29 tokens -> 29 + 30 > 40! */
        TriPiCtxPolicyResult res;
        CHECK(tripi_ctx_apply_message_policy(&pol, msgs, n_msgs, mock_count_tokens, NULL, NULL, NULL, &res) ==
              TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET, "impossible system+reserve rejected pre-submit");
        CHECK(res.http_status == 400, "impossible budget -> 400");
        tripi_ctx_policy_result_free(&res);
    }

    /* 6e. Opt-in SUMMARIZE: bounded non-recursive depth=1, provenance, cost accounting, NO loops */
    {
        MockSumCtx sctx = { 0, 0u, false };
        TriPiContextPolicy pol;
        tripi_ctx_policy_default(&pol, 280);
        pol.mode                  = TRIPI_CTX_OVERFLOW_SUMMARIZE;
        pol.output_reserve_tokens = 40; /* prompt_budget = 240 */
        pol.summary_max_tokens    = 64;
        pol.summarization_depth   = 0u;

        TriPiCtxPolicyResult res;
        CHECKF(tripi_ctx_apply_message_policy(&pol, msgs, n_msgs, mock_count_tokens, NULL,
                                              mock_summarize_cb, &sctx, &res) == TRIPI_CTX_OK,
               "summarize ok: %s", res.detail);
        CHECK(sctx.calls == 1 && sctx.last_depth == 1u, "summarizer called once at depth=1");
        CHECK(res.summary_applied == true && res.summary_depth_used == 1u, "summary metadata");
        CHECK(res.invalidate_checkpoints == true && res.disable_prefix_reuse == true,
              "summarize invalidates checkpoints");
        CHECK(strstr(res.summary_provenance, "[tripi:context_summary v1 depth=1") != NULL,
              "explicit provenance marker");
        CHECK(res.summary_input_tokens > 0 && res.summary_output_tokens == 12, "summary cost accounting");
        CHECK(res.total_accounting_prompt_tokens == res.final_prompt_tokens + res.summary_input_tokens,
              "total prompt accounting includes summary input");
        CHECK(res.total_accounting_completion_tokens == 12, "total completion accounting includes summary output");
        CHECK(res.final_prompt_tokens + pol.output_reserve_tokens <= pol.tmax, "final fits tmax");

        /* Check inserted summary message has is_summary=true and provenance prefix */
        bool found_sum_msg = false;
        for (size_t i = 0u; i < res.n_out_msgs; i++) {
            if (res.out_msgs[i].is_summary) {
                CHECK(strstr(res.out_msgs[i].content, "[tripi:context_summary v1 depth=1") != NULL,
                      "summary msg carries provenance");
                found_sum_msg = true;
            }
        }
        CHECK(found_sum_msg, "summary message inserted");

        /* Recursion test #1: policy.summarization_depth == 1 MUST be rejected with 0 summarizer calls */
        pol.summarization_depth = 1u;
        TriPiCtxPolicyResult r_rec1;
        CHECK(tripi_ctx_apply_message_policy(&pol, msgs, n_msgs, mock_count_tokens, NULL,
                                             mock_summarize_cb, &sctx, &r_rec1) ==
              TRIPI_CTX_ERR_RECURSIVE_SUMMARY, "depth=1 rejected");
        CHECK(r_rec1.http_status == 400 && sctx.calls == 1, "no recursive summarizer call on depth>=1");
        tripi_ctx_policy_result_free(&r_rec1);

        /* Recursion test #2: feeding UNMUTATED res.out_msgs (summary pinned with role="system")
         * plus extra turns back into SUMMARIZE MUST refuse with 0 summarizer calls! */
        pol.summarization_depth = 0u;
        pol.tmax = 280;
        pol.output_reserve_tokens = 40;
        size_t n_ext = res.n_out_msgs + 2u;
        TriPiCtxMessage *unmut_in = (TriPiCtxMessage *)calloc(n_ext, sizeof(TriPiCtxMessage));
        CHECK(unmut_in != NULL, "oom unmut_in");
        for (size_t i = 0u; i < res.n_out_msgs; i++) unmut_in[i] = res.out_msgs[i];
        unmut_in[res.n_out_msgs].role = (char *)"user";
        unmut_in[res.n_out_msgs].content = (char *)"Additional long follow-up message 0123456789012345678901234567890123456789012345678901234567890123456789";
        unmut_in[res.n_out_msgs + 1u].role = (char *)"user";
        unmut_in[res.n_out_msgs + 1u].content = (char *)"Second long follow-up message abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789";
        TriPiCtxPolicyResult r_rec_unmut;
        CHECK(tripi_ctx_apply_message_policy(&pol, unmut_in, n_ext, mock_count_tokens, NULL,
                                             mock_summarize_cb, &sctx, &r_rec_unmut) ==
              TRIPI_CTX_ERR_RECURSIVE_SUMMARY, "unmutated summary history refused");
        CHECK(r_rec_unmut.http_status == 400 && sctx.calls == 1, "0 extra summarizer calls on unmutated summary");
        free(unmut_in);
        tripi_ctx_policy_result_free(&r_rec_unmut);

        /* Recursion test #3: also reject when summary appears as non-system user message */
        pol.tmax = 140;
        pol.output_reserve_tokens = 20;
        TriPiCtxMessage *resum_in = (TriPiCtxMessage *)calloc(res.n_out_msgs, sizeof(TriPiCtxMessage));
        CHECK(resum_in != NULL, "oom resum_in");
        for (size_t i = 0u; i < res.n_out_msgs; i++) {
            resum_in[i] = res.out_msgs[i];
            if (resum_in[i].is_summary) resum_in[i].role = (char *)"user";
        }
        TriPiCtxPolicyResult r_rec2;
        CHECK(tripi_ctx_apply_message_policy(&pol, resum_in, res.n_out_msgs, mock_count_tokens, NULL,
                                             mock_summarize_cb, &sctx, &r_rec2) ==
              TRIPI_CTX_ERR_RECURSIVE_SUMMARY, "re-summarizing existing summary rejected");
        CHECK(r_rec2.http_status == 400 && sctx.calls == 1, "no recursive loop on existing summary");
        free(resum_in);
        tripi_ctx_policy_result_free(&r_rec2);
        tripi_ctx_policy_result_free(&res);

        /* Oversized summarizer output that violates prompt_budget -> rejected cleanly */
        sctx.calls = 0;
        sctx.emit_oversized = true;
        pol.tmax = 280;
        pol.output_reserve_tokens = 40;
        pol.summarization_depth = 0u;
        TriPiCtxPolicyResult r_big;
        CHECK(tripi_ctx_apply_message_policy(&pol, msgs, n_msgs, mock_count_tokens, NULL,
                                             mock_summarize_cb, &sctx, &r_big) == TRIPI_CTX_ERR_OVERFLOW,
              "oversized summary rejected");
        tripi_ctx_policy_result_free(&r_big);

        /* Impossible budget rejects BEFORE invoking summarizer */
        sctx.calls = 0;
        sctx.emit_oversized = false;
        pol.tmax = 40;
        pol.output_reserve_tokens = 30;
        TriPiCtxPolicyResult r_imp;
        CHECK(tripi_ctx_apply_message_policy(&pol, msgs, n_msgs, mock_count_tokens, NULL,
                                             mock_summarize_cb, &sctx, &r_imp) == TRIPI_CTX_ERR_IMPOSSIBLE_BUDGET,
              "impossible summary budget rejected pre-submit");
        CHECK(sctx.calls == 0, "summarizer NOT called on impossible budget");
        tripi_ctx_policy_result_free(&r_imp);
    }

    /* 6f. Experimental SHIFT: rejects ALL recurrent/hybrid/LoopRes families, allows positional Dense/MoE */
    {
        int32_t toks[200];
        for (int32_t i = 0; i < 200; i++) toks[i] = 1000 + i;

        TriPiContextPolicy sp;
        tripi_ctx_policy_default(&sp, 128);
        sp.mode                  = TRIPI_CTX_OVERFLOW_SHIFT;
        sp.output_reserve_tokens = 28; /* prompt_budget = 100 */
        sp.shift_keep_sinks      = 4;

        /* Recurrent / hybrid / LoopRes layouts MUST be rejected */
        struct {
            TriPiModelFamily fam;
            const char      *arch;
            bool             rec;
            bool             loopres;
        } bad_layouts[] = {
            { TRIPI_FAMILY_MOE,        "qwen35moe",   true,  false }, /* GDN recurrent */
            { TRIPI_FAMILY_MOE,        "lfm2moe",     true,  false }, /* ShortConv recurrent */
            { TRIPI_FAMILY_NEMOTRON_H, "nemotron_h",  true,  false }, /* Mamba-2 SSM */
            { TRIPI_FAMILY_DENSE,      "qwen3",       false, true  }, /* LoopRes */
            { TRIPI_FAMILY_QWEN4,      "qwen4exp",    false, false }, /* Qwen4 GDN/HC */
            { TRIPI_FAMILY_GEMMA4,     "gemma4",      false, false }, /* Gemma-4 SWA/global ring */
            { TRIPI_FAMILY_FLUNG,      "flung",       false, false }, /* FLUNG diffusion */
            { TRIPI_FAMILY_PIXELLM,    "pixellm",     false, false }, /* PixelLM */
            { TRIPI_FAMILY_MOE,        "qwen35moe",   false, false }, /* arch hint catches GDN even if flag omitted */
        };
        for (size_t i = 0u; i < sizeof(bad_layouts) / sizeof(bad_layouts[0]); i++) {
            TriPiCtxKvLayoutInfo lay;
            memset(&lay, 0, sizeof(lay));
            lay.family        = bad_layouts[i].fam;
            lay.has_recurrent = bad_layouts[i].rec;
            lay.has_loopres   = bad_layouts[i].loopres;
            snprintf(lay.arch, sizeof(lay.arch), "%s", bad_layouts[i].arch);

            TriPiCtxPolicyResult r;
            CHECKF(tripi_ctx_apply_token_shift_policy(&sp, &lay, toks, 200, &r) ==
                   TRIPI_CTX_ERR_SHIFT_UNSUPPORTED_LAYOUT,
                   "shift MUST reject bad layout #%zu (%s)", i, bad_layouts[i].arch);
            CHECK(r.http_status == 400, "shift reject -> 400");
            tripi_ctx_policy_result_free(&r);
        }

        /* Validated pure positional non-recurrent Dense layout succeeds! */
        TriPiCtxKvLayoutInfo good_lay;
        memset(&good_lay, 0, sizeof(good_lay));
        good_lay.family        = TRIPI_FAMILY_DENSE;
        good_lay.has_recurrent = false;
        good_lay.has_loopres   = false;
        snprintf(good_lay.arch, sizeof(good_lay.arch), "llama");

        TriPiCtxPolicyResult rs;
        CHECKF(tripi_ctx_apply_token_shift_policy(&sp, &good_lay, toks, 200, &rs) == TRIPI_CTX_OK,
               "positional dense shift ok: %s", rs.detail);
        CHECK(rs.http_status == 200 && rs.modified == true && rs.invalidate_checkpoints == true, "shift flags");
        CHECK(rs.n_out_tokens == 100 && rs.final_prompt_tokens == 100, "shifted length == 100");
        CHECK(rs.shift_sinks_kept == 4 && rs.shift_discard_start == 4 &&
              rs.shift_discard_count == 100 && rs.shift_tail_kept == 96, "shift geometry");
        /* Verify exact sinks [0..3] and exact tail [104..199] preserved! */
        for (int32_t i = 0; i < 4; i++) CHECK(rs.out_tokens[i] == toks[i], "sink token exact");
        for (int32_t i = 0; i < 96; i++) CHECK(rs.out_tokens[4 + i] == toks[104 + i], "tail token exact");
        tripi_ctx_policy_result_free(&rs);
    }

    tripi_ctx_messages_free(msgs, n_msgs);
    printf("[PASS] test_context_overflow_policies\n");
}

/* ============================================================================
 * Test 7: Multi-Threaded Concurrent Read-Only Safety (TSan Verification)
 * ============================================================================ */

typedef struct {
    const TriPiTokenizer *tok;
    const TriPiFimPolicy *pol;
    int                   tid;
} MtArg;

static void *mt_worker(void *arg) {
    const MtArg *a = (const MtArg *)arg;
    for (int iter = 0; iter < 40; iter++) {
        char body[128];
        snprintf(body, sizeof(body), "{\"content\":\"thread %d iter %d <|fim_prefix|>\",\"with_pieces\":true}",
                 a->tid, iter);
        TriPiJsonBuf jb;
        tripi_jb_init(&jb, 256u);
        int http = 0;
        char err[128] = {0};
        CHECK(tripi_fim_ctx_handle_tokenize(a->tok, body, strlen(body), &jb, &http, err, sizeof(err)) == 0 &&
              http == 200, "mt tokenize");
        tripi_jb_free(&jb);

        TriPiFimRequest req;
        tripi_fim_request_init(&req);
        req.prefix     = "int f() { <|fim_middle|> ";
        req.prefix_len = strlen(req.prefix);
        req.suffix     = " }";
        req.suffix_len = 2u;
        TriPiFimPrepared prep;
        CHECK(tripi_fim_build(a->tok, a->pol, &req, &prep, &http, err, sizeof(err)) == 0 &&
              prep.sentinel_collision_neutralized, "mt fim build");
        tripi_fim_prepared_free(&prep);
    }
    return NULL;
}

static void test_concurrent_safety(const TriPiTokenizer *qwen_tok) {
    TriPiFimPolicy pol;
    int http = 0;
    CHECK(tripi_fim_resolve_policy(qwen_tok, "qwen35moe", NULL, &pol, &http, NULL, 0u) == 0, "mt policy");
    pthread_t th[4];
    MtArg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tok = qwen_tok;
        args[i].pol = &pol;
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, mt_worker, &args[i]) == 0, "pthread_create");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    printf("[PASS] test_concurrent_safety\n");
}

int main(void) {
    const char *qwen_fim_toks[] = {
        "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|file_sep|>", "<|fim_pad|>"
    };
    TriPiTokenizer *qwen_tok  = build_custom_bpe_tok("qwen35moe", false, qwen_fim_toks, 5u);
    TriPiTokenizer *llama_tok = build_custom_bpe_tok("llama", true, NULL, 0u);

    test_props_endpoint(qwen_tok);
    test_slots_scoped_and_redacted();
    test_tokenize_detokenize(llama_tok);
    test_echo_helper();
    test_builtin_fim();
    test_context_overflow_policies(qwen_tok);
    test_concurrent_safety(qwen_tok);

    tripi_tok_free(qwen_tok);
    tripi_tok_free(llama_tok);
    printf("ALL test_fim_ctx_unit PASSED\n");
    return 0;
}
