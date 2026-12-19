/*
 * test_anima_pipe.c - Unit & board tests for Anima-Gem-2.9B PNG/Base64,
 * HF tokenizers (Qwen3 BPE + T5 Unigram), Qwen3-0.6B + AnimaLLMAdapter,
 * and Wan 2.1 T=1 2D-collapsed VAE decoder.
 */
#define _GNU_SOURCE

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_anima.h"
#include "tripi_png.h"
#include "test_harness.h"

#define STBI_NO_STDIO
#include "third_party/stb_image.h"

static int verify_png_roundtrip(int w, int h, int ch) {
    size_t n = (size_t)w * (size_t)h * (size_t)ch;
    uint8_t *src = (uint8_t *)malloc(n);
    EXPECT(src != NULL, "OOM allocating src %dx%dx%d", w, h, ch);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < ch; c++) {
                src[((size_t)y * (size_t)w + (size_t)x) * (size_t)ch + (size_t)c] =
                    (uint8_t)((x * 7 + y * 13 + c * 53) & 0xFF);
            }
        }
    }

    uint8_t *png = NULL;
    size_t png_len = 0;
    int rc = tripi_png_encode_mem(src, w, h, ch, &png, &png_len);
    EXPECT(rc == 0 && png != NULL && png_len > 32, "tripi_png_encode_mem failed for %dx%dx%d", w, h, ch);

    /* Verify PNG signature */
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    EXPECT(memcmp(png, sig, 8) == 0, "bad PNG signature");

    int dw = 0, dh = 0, dch = 0;
    unsigned char *dec = stbi_load_from_memory(png, (int)png_len, &dw, &dh, &dch, ch);
    EXPECT(dec != NULL, "stb_image failed to decode PNG (%dx%dx%d): %s", w, h, ch, stbi_failure_reason());
    EXPECT(dw == w && dh == h && dch == ch,
           "PNG dims mismatch: got %dx%dx%d expected %dx%dx%d", dw, dh, dch, w, h, ch);
    EXPECT(memcmp(src, dec, n) == 0, "PNG pixel mismatch for %dx%dx%d", w, h, ch);

    stbi_image_free(dec);
    free(png);
    free(src);
    return 0;
}

int test_anima_png_and_base64(void) {
    /* 1. Base64 round-trip across padding cases */
    const uint8_t bin[256] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        255, 254, 253, 128, 127, 64, 63, 32, 31, 0, 42, 99
    };
    const size_t lens[] = { 0, 1, 2, 3, 4, 5, 17, 28, 256 };
    for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); i++) {
        size_t elen = 0;
        char *b64 = tripi_base64_encode(bin, lens[i], &elen);
        EXPECT(b64 != NULL, "tripi_base64_encode failed for len=%zu", lens[i]);
        EXPECT(elen == strlen(b64), "base64 len mismatch");

        uint8_t *dec = NULL;
        size_t dlen = 0;
        int rc = tripi_base64_decode(b64, elen, &dec, &dlen);
        EXPECT(rc == 0 && dlen == lens[i], "tripi_base64_decode failed for len=%zu", lens[i]);
        if (lens[i] > 0) {
            EXPECT(memcmp(bin, dec, lens[i]) == 0, "base64 round-trip mismatch for len=%zu", lens[i]);
        }
        free(dec);
        free(b64);
    }

    /* Known RFC 4648 vector: "foobar" -> "Zm9vYmFy" */
    size_t elen = 0;
    char *b64 = tripi_base64_encode((const uint8_t *)"foobar", 6, &elen);
    EXPECT(b64 && strcmp(b64, "Zm9vYmFy") == 0, "RFC 4648 vector mismatch: %s", b64 ? b64 : "(null)");
    free(b64);

    /* Reject malformed base64 */
    uint8_t *bad_dec = NULL;
    size_t bad_len = 0;
    EXPECT(tripi_base64_decode("abc", 3, &bad_dec, &bad_len) != 0, "should reject non-multiple-of-4 base64");
    EXPECT(tripi_base64_decode("ab!d", 4, &bad_dec, &bad_len) != 0, "should reject invalid char in base64");

    /* 2. PNG round-trip via stb_image (1ch, 3ch, 4ch, multi-block > 65535B) */
    EXPECT(verify_png_roundtrip(17, 13, 1) == 0, "1ch PNG round-trip failed");
    EXPECT(verify_png_roundtrip(64, 48, 3) == 0, "3ch PNG round-trip failed");
    EXPECT(verify_png_roundtrip(33, 29, 4) == 0, "4ch PNG round-trip failed");
    EXPECT(verify_png_roundtrip(300, 200, 3) == 0, "multi-block 300x200 PNG round-trip failed");

    /* 3. PNG file write */
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/tripi_test_png_%d.png", (int)getpid());
    uint8_t pix[16 * 16 * 3];
    for (size_t i = 0; i < sizeof(pix); i++) pix[i] = (uint8_t)(i * 3u);
    EXPECT(tripi_png_write_file(tmp_path, pix, 16, 16, 3) == 0, "tripi_png_write_file failed");
    EXPECT(path_is_file(tmp_path), "PNG file not created");
    unlink(tmp_path);

    /* 4. Default config sanity */
    TriPiAnimaGenConfig cfg;
    tripi_anima_config_default(&cfg);
    EXPECT(cfg.width == 512 && cfg.height == 512 && cfg.steps == 28, "unexpected default config");
    EXPECT(fabsf(cfg.cfg_scale - 4.5f) < 1e-5f && fabsf(cfg.shift - 3.0f) < 1e-5f, "unexpected cfg/shift");
    return 0;
}

int test_anima_text_and_vae_board(void) {
    char root[512], model_dir[1024];
    resolve_models_root(root, sizeof(root));
    snprintf(model_dir, sizeof(model_dir), "%s/anima-gem-2.9b", root);

    if (!tripi_anima_is_model_dir(model_dir)) {
        g_skip++;
        return 0;
    }

    char err[256] = {0};

    /* 1. Text encoder (Qwen3-0.6B + 6L AnimaLLMAdapter + HF tokenizers) */
    TriPiAnimaTextEncoder *enc = tripi_anima_text_load(model_dir, NULL, 4, err, sizeof(err));
    EXPECT(enc != NULL, "tripi_anima_text_load failed: %s", err);

    const TriPiHfTokenizer *qtok = tripi_anima_text_qwen_tok(enc);
    const TriPiHfTokenizer *ttok = tripi_anima_text_t5_tok(enc);
    EXPECT(tripi_hf_tok_vocab_size(qtok) >= 151643, "unexpected Qwen3 vocab size");
    EXPECT(tripi_hf_tok_vocab_size(ttok) >= 32100, "unexpected T5 vocab size");

    float *embeds = (float *)malloc((size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * TRIPI_ANIMA_TEXT_DIM * sizeof(float));
    EXPECT(embeds != NULL, "OOM allocating embeds");

    /* Empty prompt must produce exact zeros */
    int nt = -1;
    EXPECT(tripi_anima_text_encode(enc, "   ", embeds, &nt, err, sizeof(err)) == 0,
           "empty prompt encode failed: %s", err);
    EXPECT(nt == 0, "expected 0 tokens for blank prompt, got %d", nt);
    for (size_t i = 0; i < (size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * TRIPI_ANIMA_TEXT_DIM; i++) {
        EXPECT(embeds[i] == 0.0f, "expected exact zero for empty prompt at %zu", i);
    }

    /* Non-empty prompt */
    const char *prompt = "masterpiece, best quality, a serene mountain lake at sunset";
    EXPECT(tripi_anima_text_encode(enc, prompt, embeds, &nt, err, sizeof(err)) == 0,
           "prompt encode failed: %s", err);
    EXPECT(nt > 3 && nt < 64, "unexpected T5 token count: %d", nt);

    double energy = 0.0;
    for (size_t i = 0; i < (size_t)nt * TRIPI_ANIMA_TEXT_DIM; i++) {
        EXPECT(isfinite(embeds[i]), "non-finite text embedding at %zu", i);
        energy += (double)embeds[i] * (double)embeds[i];
    }
    EXPECT(energy > 1.0, "text embedding energy unexpectedly small: %f", energy);

    /* Verify zero padding for rows nt..511 */
    for (size_t i = (size_t)nt * TRIPI_ANIMA_TEXT_DIM;
         i < (size_t)TRIPI_ANIMA_TEXT_SEQ_LEN * TRIPI_ANIMA_TEXT_DIM; i++) {
        EXPECT(embeds[i] == 0.0f, "non-zero pad embedding at %zu", i);
    }

    free(embeds);
    tripi_anima_text_free(enc);

    /* 2. Wan 2.1 VAE T=1 2D-collapsed decoder (8x8 latent -> 64x64 RGB) */
    TriPiAnimaVae *vae = tripi_anima_vae_load(model_dir, 4, err, sizeof(err));
    EXPECT(vae != NULL, "tripi_anima_vae_load failed: %s", err);

    const int lh = 8, lw = 8;
    const int oh = lh * 8, ow = lw * 8;
    float *lat = (float *)malloc(16u * (size_t)lh * (size_t)lw * sizeof(float));
    float *rgb_f32 = (float *)malloc(3u * (size_t)oh * (size_t)ow * sizeof(float));
    uint8_t *rgb_u8 = (uint8_t *)malloc(3u * (size_t)oh * (size_t)ow);
    EXPECT(lat && rgb_f32 && rgb_u8, "OOM allocating VAE test buffers");

    for (size_t i = 0; i < 16u * (size_t)lh * (size_t)lw; i++) {
        lat[i] = sinf((float)i * 0.13f) * 0.5f;
    }

    EXPECT(tripi_anima_vae_decode(vae, lat, lh, lw, true, false, rgb_f32, rgb_u8, err, sizeof(err)) == 0,
           "tripi_anima_vae_decode failed: %s", err);

    double sum_abs = 0.0;
    for (size_t i = 0; i < 3u * (size_t)oh * (size_t)ow; i++) {
        EXPECT(isfinite(rgb_f32[i]) && rgb_f32[i] >= -1.0f && rgb_f32[i] <= 1.0f,
               "VAE output out of range at %zu: %f", i, rgb_f32[i]);
        sum_abs += fabs((double)rgb_f32[i]);
    }
    EXPECT(sum_abs > 10.0, "VAE output degenerate (near-zero)");

    /* PNG round-trip on decoded VAE image */
    uint8_t *png = NULL;
    size_t png_len = 0;
    EXPECT(tripi_png_encode_mem(rgb_u8, ow, oh, 3, &png, &png_len) == 0, "VAE PNG encode failed");
    int dw = 0, dh = 0, dch = 0;
    unsigned char *dec = stbi_load_from_memory(png, (int)png_len, &dw, &dh, &dch, 3);
    EXPECT(dec != NULL && dw == ow && dh == oh && dch == 3, "VAE PNG decode failed");
    EXPECT(memcmp(rgb_u8, dec, 3u * (size_t)oh * (size_t)ow) == 0, "VAE PNG pixel mismatch");
    stbi_image_free(dec);
    free(png);

    free(lat);
    free(rgb_f32);
    free(rgb_u8);
    tripi_anima_vae_free(vae);
    return 0;
}
