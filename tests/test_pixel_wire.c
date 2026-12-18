/*
 * test_pixel_wire.c - Host ASan/UBSan and live-board integration tests for
 *                     pixelLM-10M engine, byte tokenizer, UTF-8 SSE buffering,
 *                     empty-prompt handling, and 768-byte context cap.
 */
#define _GNU_SOURCE

#include "test_harness.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_engine_c.h"
#include "tripi_pixel.h"
#include "tripi_tokenizer.h"

int test_pixel_wire_tokenizer_and_utf8(void) {
    TriPiTokenizer *tok = tripi_tok_create_byte_identity("pixellm", TRIPI_PIXEL_EOS_ID);
    EXPECT(tok != NULL, "tripi_tok_create_byte_identity failed");
    EXPECT(tripi_tok_mode(tok) == TRIPI_TOK_MODE_BYTES, "mode must be TRIPI_TOK_MODE_BYTES");
    EXPECT(tripi_tok_vocab_size(tok) == 257, "vocab_size must be 257");
    EXPECT(tripi_tok_eos_id(tok) == 256, "eos_id must be 256");
    EXPECT(tripi_tok_bos_id(tok) == -1, "bos_id must be -1");
    EXPECT(!tripi_tok_add_bos_default(tok), "add_bos_default must be false");
    EXPECT(tripi_tok_is_eos(tok, 256), "256 must be EOS");
    EXPECT(!tripi_tok_is_eos(tok, 0), "0 must not be EOS");
    EXPECT(strcmp(tripi_tok_arch(tok), "pixellm") == 0, "arch must be pixellm");

    /* Empty prompt encodes to 0 IDs with non-NULL buffer */
    int32_t *ids = NULL;
    int32_t n = tripi_tok_encode(tok, "", 0u, 1, true, &ids);
    EXPECT(n == 0 && ids != NULL, "empty encode must return 0 with non-NULL buffer");
    free(ids);
    ids = NULL;

    /* Embedded NUL byte roundtrip (length-aware) */
    const char nul_in[5] = { 'A', '\0', 'B', '\0', 'C' };
    n = tripi_tok_encode(tok, nul_in, sizeof(nul_in), 1, true, &ids);
    EXPECT(n == 5 && ids != NULL, "embedded NUL encode len=%d", n);
    EXPECT(ids[0] == 'A' && ids[1] == 0 && ids[2] == 'B' && ids[3] == 0 && ids[4] == 'C',
           "embedded NUL byte values mismatch");
    size_t dec_len = 0;
    char *dec = tripi_tok_decode(tok, ids, n, true, &dec_len);
    EXPECT(dec != NULL && dec_len == 5 && memcmp(dec, nul_in, 5u) == 0,
           "embedded NUL decode len=%zu", dec_len);
    free(dec);
    free(ids);
    ids = NULL;

    /* Raw UTF-8 + literal special-looking text must NOT be split or wrapped */
    const char *utf8_sample = "<|im_start|>Hello 東京 你好 café 🚀\nint x = 0;";
    size_t slen = strlen(utf8_sample);
    n = tripi_tok_encode(tok, utf8_sample, slen, 1, true, &ids);
    EXPECT(n == (int32_t)slen && ids != NULL, "utf8 identity encode len=%d exp=%zu", n, slen);
    for (size_t i = 0; i < slen; i++) {
        EXPECT(ids[i] == (int32_t)(uint8_t)utf8_sample[i], "byte mismatch at %zu", i);
    }
    dec = tripi_tok_decode(tok, ids, n, true, &dec_len);
    EXPECT(dec != NULL && dec_len == slen && memcmp(dec, utf8_sample, slen) == 0,
           "utf8 decode mismatch");
    free(dec);
    free(ids);

    /* Streaming UTF-8 SSE buffering: 4-byte emoji + 3-byte CJK + trailing incomplete drop */
    TriPiStreamDecoder sdec;
    tripi_sdec_init(&sdec, tok, true);
    char out[64];

    /* 🚀 = F0 9F 9A 80 */
    EXPECT(tripi_sdec_push(&sdec, 0xF0, out, sizeof(out)) == 0, "emoji b0 buffered");
    EXPECT(tripi_sdec_push(&sdec, 0x9F, out, sizeof(out)) == 0, "emoji b1 buffered");
    EXPECT(tripi_sdec_push(&sdec, 0x9A, out, sizeof(out)) == 0, "emoji b2 buffered");
    size_t r4 = tripi_sdec_push(&sdec, 0x80, out, sizeof(out));
    EXPECT(r4 == 4 && memcmp(out, "\xF0\x9F\x9A\x80", 4u) == 0, "emoji flushed on b3");

    /* 東 = E6 9D B1 */
    EXPECT(tripi_sdec_push(&sdec, 0xE6, out, sizeof(out)) == 0, "cjk b0 buffered");
    EXPECT(tripi_sdec_push(&sdec, 0x9D, out, sizeof(out)) == 0, "cjk b1 buffered");
    size_t r3 = tripi_sdec_push(&sdec, 0xB1, out, sizeof(out));
    EXPECT(r3 == 3 && memcmp(out, "\xE6\x9D\xB1", 3u) == 0, "cjk flushed on b2");

    /* EOS (256) emits nothing */
    EXPECT(tripi_sdec_push(&sdec, 256, out, sizeof(out)) == 0, "EOS must emit 0 bytes");

    /* Truncated trailing UTF-8 sequence must be dropped on finish (errors="ignore") */
    EXPECT(tripi_sdec_push(&sdec, 0xE6, out, sizeof(out)) == 0, "trunc b0 buffered");
    EXPECT(tripi_sdec_push(&sdec, 0x9D, out, sizeof(out)) == 0, "trunc b1 buffered");
    size_t fl = tripi_sdec_finish(&sdec, out, sizeof(out));
    EXPECT(fl == 0 && out[0] == '\0', "incomplete trailing UTF-8 must be dropped, got %zu", fl);

    /* Chat template must NOT invent roles or stop strings for pixellm */
    TriPiChatMessage msg = { "user", "Raw UTF-8 prompt 東京" };
    size_t rlen = 0;
    char *rendered = tripi_chat_render("pixellm", NULL, &msg, 1, false, &rlen);
    EXPECT(rendered != NULL && rlen == strlen(msg.content) &&
           strcmp(rendered, msg.content) == 0,
           "pixellm chat render must pass through raw content");
    free(rendered);

    const char *const *stops = tripi_chat_stop_strings("pixellm", NULL);
    EXPECT(stops != NULL && stops[0] == NULL, "pixellm must have no invented stop strings");

    tripi_tok_free(tok);
    return 0;
}

int test_pixel_wire_engine_and_limits(void) {
    /* Negative path probes must always work on host without model files */
    EXPECT(!tripi_pixel_is_model_path(NULL), "NULL path must not probe as pixellm");
    EXPECT(!tripi_pixel_is_model_path("/nonexistent/pixellm-10m"), "missing path must not probe");

    char root[512];
    resolve_models_root(root, sizeof(root));
    char dir_path[768], file_path[768];
    snprintf(dir_path, sizeof(dir_path), "%s/pixellm-10m", root);
    snprintf(file_path, sizeof(file_path), "%s/pixellm-10m/model.safetensors", root);

    if (!path_is_file(file_path)) {
        if (g_strict_board) {
            EXPECT(false, "strict-board requires %s", file_path);
        }
        g_skip++;
        return 0;
    }

    EXPECT(tripi_pixel_is_model_path(dir_path), "directory path must probe as pixellm");
    EXPECT(tripi_pixel_is_model_path(file_path), "safetensors file path must probe as pixellm");

    /* Open via directory path (early SafeTensors detection before GGUF open) */
    TriPiEngineConfig cfg;
    tripi_engine_config_default(&cfg);
    cfg.gguf_path        = dir_path;
    cfg.pixel_quant_mode = TRIPI_PIXEL_QUANT_Q8_0;
    TriPiEngine *eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "tripi_engine_create(dir) failed");

    TriPiEngineInfo info;
    tripi_engine_info(eng, &info);
    EXPECT(info.family == TRIPI_FAMILY_PIXELLM, "family must be TRIPI_FAMILY_PIXELLM");
    EXPECT(strcmp(info.arch, "pixellm") == 0, "arch must be pixellm");
    EXPECT(info.tmax == 768, "tmax must be 768, got %d", info.tmax);
    EXPECT(info.vocab == 257, "vocab must be 257, got %d", info.vocab);
    EXPECT(tripi_engine_pixel_model(eng) != NULL, "pixel_model getter must be non-NULL");

    /* Empty prompt (n_prompt == 0) must succeed via learned BOS */
    TriPiGenParams gp;
    tripi_gen_params_default(&gp);
    gp.max_new     = 18;
    gp.temperature = 0.0f;
    int32_t *gen_ids = NULL;
    int n_gen = 0;
    TriPiGenStats st;
    int rc = tripi_engine_generate_ids(eng, NULL, 0, &gp, NULL, NULL, &gen_ids, &n_gen, &st);
    EXPECT(rc == 0 && n_gen > 0, "empty prompt generation failed rc=%d n_gen=%d", rc, n_gen);
    free(gen_ids);

    /* 768-byte context limit must reject n_prompt == 768 with -2 */
    int32_t full_ctx[768];
    for (int i = 0; i < 768; i++) full_ctx[i] = 'a';
    rc = tripi_engine_generate_ids(eng, full_ctx, 768, &gp, NULL, NULL, NULL, NULL, &st);
    EXPECT(rc == -2, "768-byte prompt must be rejected with -2, got %d", rc);

    tripi_engine_destroy(eng);

    /* Also open via direct model.safetensors file path */
    cfg.gguf_path        = file_path;
    cfg.pixel_quant_mode = TRIPI_PIXEL_QUANT_BF16;
    eng = tripi_engine_create(&cfg);
    EXPECT(eng != NULL, "tripi_engine_create(model.safetensors) failed");
    tripi_engine_info(eng, &info);
    EXPECT(info.family == TRIPI_FAMILY_PIXELLM, "file path family mismatch");
    tripi_engine_destroy(eng);

    return 0;
}
