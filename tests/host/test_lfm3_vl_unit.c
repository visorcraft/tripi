/*
 * test_lfm3_vl_unit.c - Portable host unit tests for LFM3-VL-2B multimodal plumbing:
 *   1. lfm3 vision token resolution (<|vision_start|>=125009, <|image|>=125030, <|vision_end|>=125010)
 *   2. Aspect-ratio-preserving smart grid sizing (tripi_mm_lfm3vl_grid_size: min_pixels=65536, step=32)
 *   3. Vision DSO ABI v2 constant check (TRIPI_VISION_ABI_VERSION)
 *   4. Transposed [9, H] vs [H, 9] gated 3x3 depthwise Conv2d mathematical equivalence
 *
 * Full ARM64 production-kernel parity (tripi_vision_encode with Conv2d + 2:1 GQA 2D RoPE +
 * SwiGLU + pre-merge LN + GELU_ERF MLP) is verified by `lfm3vl_vision_parity` in tripi-test.
 */
#define _GNU_SOURCE
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_affinity.h"
#include "tripi_gguf.h"
#include "tripi_mm.h"
#include "tripi_png.h"
#include "tripi_vision.h"
#include "tripi_v4_families.h"

/* Portable stubs for tripi_v4 helpers referenced by tripi_mm.c */
void tripi_v4_fwht_rows_f32(TriPiRuntime *rt, float *x, int n_rows, int K, int block_size, const float *signs_opt) {
    (void)rt; (void)x; (void)n_rows; (void)K; (void)block_size; (void)signs_opt;
}
void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int type, const int32_t *row_ids, int n_rows, int K, float *out_f32) {
    (void)rt;
    (void)type;
    const float *fsrc = (const float *)src;
    for (int r = 0; r < n_rows; r++) {
        int id = row_ids ? row_ids[r] : r;
        memcpy(out_f32 + (size_t)r * (size_t)K, fsrc + (size_t)id * (size_t)K, (size_t)K * sizeof(float));
    }
}

static void test_lfm3_vision_tokens(void) {
    assert(TRIPI_VISION_ABI_VERSION == 0x00020000u);
    int32_t boi = -1, img = -1, eoi = -1;
    tripi_mm_resolve_vision_tokens("lfm3", NULL, &boi, &img, &eoi);
    assert(boi == 125009);
    assert(img == 125030);
    assert(eoi == 125010);

    /* Ensure other architectures remain unaffected */
    int32_t g_boi = -1, g_img = -1, g_eoi = -1;
    tripi_mm_resolve_vision_tokens("gemma4", NULL, &g_boi, &g_img, &g_eoi);
    assert(g_boi == 255999 && g_img == 258880 && g_eoi == 258882);

    int32_t q_boi = -1, q_img = -1, q_eoi = -1;
    tripi_mm_resolve_vision_tokens("qwen35", NULL, &q_boi, &q_img, &q_eoi);
    assert(q_boi == 248053 && q_img == 248056 && q_eoi == 248054);

    printf("  [PASS] test_lfm3_vision_tokens (boi=%d img=%d eoi=%d)\n", boi, img, eoi);
}

static void test_lfm3vl_grid_sizing(void) {
    int w = 0, h = 0;

    /* 512x512 exact default -> 512x512 (256 tokens) */
    tripi_mm_lfm3vl_grid_size(512, 512, 32, 64, 256, &w, &h);
    assert(w == 512 && h == 512);
    assert((w / 32) * (h / 32) == 256);

    /* 384x384 -> 384x384 (144 tokens, within [64, 256]) */
    tripi_mm_lfm3vl_grid_size(384, 384, 32, 64, 256, &w, &h);
    assert(w == 384 && h == 384);

    /* 16:9 HD 1920x1080 -> scaled down to <= 256 tokens preserving aspect */
    tripi_mm_lfm3vl_grid_size(1920, 1080, 32, 64, 256, &w, &h);
    assert((w % 32) == 0 && (h % 32) == 0);
    assert((w / 32) * (h / 32) <= 256);
    assert((w / 32) * (h / 32) >= 64);
    assert(w > h);
    double ar = (double)w / (double)h;
    assert(ar > 1.55 && ar < 2.00);

    /* Portrait 1080x1920 -> symmetric portrait */
    int pw = 0, ph = 0;
    tripi_mm_lfm3vl_grid_size(1080, 1920, 32, 64, 256, &pw, &ph);
    assert(pw == h && ph == w);

    /* Tiny image 64x64 -> upscaled to meet min_tokens=64 (65536 px = 256x256) */
    tripi_mm_lfm3vl_grid_size(64, 64, 32, 64, 256, &w, &h);
    assert((w % 32) == 0 && (h % 32) == 0);
    assert((w / 32) * (h / 32) >= 64);
    assert((w / 32) * (h / 32) <= 256);
    assert(w == h);

    /* High detail (max_tokens=576 -> 768x768) */
    tripi_mm_lfm3vl_grid_size(1600, 1200, 32, 64, 576, &w, &h);
    assert((w % 32) == 0 && (h % 32) == 0);
    assert((w / 32) * (h / 32) <= 576);
    assert((w / 32) * (h / 32) > 256);

    printf("  [PASS] test_lfm3vl_grid_sizing (512, 384, 16:9, portrait, min_pixels, high)\n");
}

static void test_lfm3vl_conv2d_ref_math(void) {
    /* Verify gated 3x3 depthwise conv2d transpose & zero-padding equivalence */
    const int nx = 4, ny = 4, H = 32;
    const int n_pos = nx * ny;
    float in_proj[16 * 3 * 32];
    float sw_h9[32 * 9];
    float w9_h[9 * 32];
    float gated[16 * 32];
    float out_ref[16 * 32];
    float out_t[16 * 32];

    uint32_t st = 0x13579BDFu;
    for (int i = 0; i < n_pos * 3 * H; i++) {
        st = st * 1664525u + 1013904223u;
        in_proj[i] = ((float)(st & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    for (int i = 0; i < H * 9; i++) {
        st = st * 1664525u + 1013904223u;
        sw_h9[i] = ((float)(st & 0xFFFFu) / 32768.0f) - 1.0f;
    }

    /* Direct reference: [H, 9] layout */
    for (int p = 0; p < n_pos; p++) {
        for (int c = 0; c < H; c++) {
            gated[p * H + c] = in_proj[p * 3 * H + c] * in_proj[p * 3 * H + 2 * H + c];
        }
    }
    for (int py = 0; py < ny; py++) {
        for (int px = 0; px < nx; px++) {
            int p = py * nx + px;
            for (int c = 0; c < H; c++) {
                float acc = 0.0f;
                for (int ky = 0; ky < 3; ky++) {
                    int sy = py + ky - 1;
                    if (sy < 0 || sy >= ny) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        int sx = px + kx - 1;
                        if (sx < 0 || sx >= nx) continue;
                        acc += gated[(sy * nx + sx) * H + c] * sw_h9[c * 9 + ky * 3 + kx];
                    }
                }
                out_ref[p * H + c] = acc * in_proj[p * 3 * H + H + c];
            }
        }
    }

    /* Transposed [9, H] layout (matches vis_lfm3vl_dwconv_task) */
    for (int c = 0; c < H; c++) {
        for (int k = 0; k < 9; k++) w9_h[k * H + c] = sw_h9[c * 9 + k];
    }
    for (int pos = 0; pos < n_pos; pos++) {
        int py = pos / nx, px = pos % nx;
        const float *nbr_g[9], *nbr_w[9];
        int nn = 0;
        for (int ky = 0; ky < 3; ky++) {
            int sy = py + ky - 1;
            if (sy < 0 || sy >= ny) continue;
            for (int kx = 0; kx < 3; kx++) {
                int sx = px + kx - 1;
                if (sx < 0 || sx >= nx) continue;
                nbr_g[nn] = gated + (sy * nx + sx) * H;
                nbr_w[nn] = w9_h + (ky * 3 + kx) * H;
                nn++;
            }
        }
        for (int c = 0; c < H; c++) {
            float acc = 0.0f;
            for (int k = 0; k < nn; k++) acc += nbr_g[k][c] * nbr_w[k][c];
            out_t[pos * H + c] = acc * in_proj[pos * 3 * H + H + c];
        }
    }

    float max_err = 0.0f;
    for (int i = 0; i < n_pos * H; i++) {
        float e = fabsf(out_ref[i] - out_t[i]);
        if (e > max_err) max_err = e;
    }
    assert(max_err < 1e-6f);
    printf("  [PASS] test_lfm3vl_conv2d_ref_math (max_err=%.2e)\n", max_err);
}

static void test_rgba_png_white_compositing(void) {
    /* Cross-engine parity fix 4i: RGBA PNG alpha channels must composite onto opaque white (255,255,255),
     * preventing transparent-background black corruption on Gemma-4 / Qwen / LFM3 ViT encoders. */
    const uint8_t rgba_px[2 * 2 * 4] = {
        0u,   0u,   0u,   0u,    /* fully transparent black -> (255, 255, 255) */
        200u, 100u, 50u,  128u,  /* 50% alpha -> rounded blend with white */
        10u,  20u,  30u,  255u,  /* fully opaque -> preserved verbatim */
        0u,   255u, 0u,   0u     /* fully transparent green -> (255, 255, 255) */
    };
    uint8_t *png_buf = NULL;
    size_t png_len = 0u;
    assert(tripi_png_encode_mem(rgba_px, 2, 2, 4, &png_buf, &png_len) == 0 && png_buf != NULL && png_len > 0u);

    int w = 0, h = 0;
    char err[256] = {0};
    uint8_t *rgb = tripi_mm_decode_rgb8_memory(png_buf, png_len, &w, &h, err, sizeof(err));
    assert(rgb != NULL && w == 2 && h == 2);

    const uint8_t exp_r1 = (uint8_t)((200u * 128u + 255u * 127u + 127u) / 255u);
    const uint8_t exp_g1 = (uint8_t)((100u * 128u + 255u * 127u + 127u) / 255u);
    const uint8_t exp_b1 = (uint8_t)((50u  * 128u + 255u * 127u + 127u) / 255u);
    assert(rgb[0] == 255u && rgb[1] == 255u && rgb[2] == 255u);
    assert(rgb[3] == exp_r1 && rgb[4] == exp_g1 && rgb[5] == exp_b1);
    assert(rgb[6] == 10u && rgb[7] == 20u && rgb[8] == 30u);
    assert(rgb[9] == 255u && rgb[10] == 255u && rgb[11] == 255u);
    tripi_stbi_image_free(rgb);
    free(png_buf);

    /* Opaque 3-channel RGB PNG remains bit-exact through fast path */
    const uint8_t rgb_px[2 * 2 * 3] = {
        1u, 2u, 3u,   40u, 50u, 60u,
        120u, 130u, 140u,  250u, 251u, 252u
    };
    png_buf = NULL;
    png_len = 0u;
    assert(tripi_png_encode_mem(rgb_px, 2, 2, 3, &png_buf, &png_len) == 0 && png_buf != NULL);
    w = 0; h = 0;
    rgb = tripi_mm_decode_rgb8_memory(png_buf, png_len, &w, &h, err, sizeof(err));
    assert(rgb != NULL && w == 2 && h == 2);
    assert(memcmp(rgb, rgb_px, sizeof(rgb_px)) == 0);
    tripi_stbi_image_free(rgb);
    free(png_buf);

    /* Direct in-place helper boundary alphas (0, 1, 127, 128, 254, 255) */
    uint8_t buf[6 * 4] = {
        12u, 34u, 56u, 0u,
        12u, 34u, 56u, 1u,
        12u, 34u, 56u, 127u,
        12u, 34u, 56u, 128u,
        12u, 34u, 56u, 254u,
        12u, 34u, 56u, 255u
    };
    uint8_t alphas[6] = { 0u, 1u, 127u, 128u, 254u, 255u };
    tripi_mm_composite_rgba_white_inplace(buf, 6u);
    for (int i = 0; i < 6; i++) {
        uint32_t a = alphas[i], inv = 255u - a;
        uint8_t er = (uint8_t)((12u * a + 255u * inv + 127u) / 255u);
        uint8_t eg = (uint8_t)((34u * a + 255u * inv + 127u) / 255u);
        uint8_t eb = (uint8_t)((56u * a + 255u * inv + 127u) / 255u);
        assert(buf[i * 3 + 0] == er && buf[i * 3 + 1] == eg && buf[i * 3 + 2] == eb);
    }

    printf("  [PASS] test_rgba_png_white_compositing (4i)\n");
}

static void make_aff_mask(TriPiAffinityMask *m, const int *cpus, int n) {
    memset(m, 0, sizeof(*m));
    for (int i = 0; i < n; i++) tripi_affinity_mask_set(m, cpus[i]);
}

static void test_vision_caller_pin_selection(void) {
    /* Cross-engine parity fixes 4g & 4h: caller pin selection prevents both
     * A520 little-core strands (big_little_valid=1) and A720 worker collisions
     * (e.g. TRIPI_SCHED_PIN_CPU=caller on workers[0]). */
    const int cpu_ids[4] = { 8, 9, 10, 11 };
    TriPiAffinityMask mask;

    /* 1. Caller already pinned exclusively to slot0 (cpu 8) -> no re-pin needed (-1) */
    const int c_slot0[1] = { 8 };
    make_aff_mask(&mask, c_slot0, 1);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 0) == -1);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 1) == -1);

    /* 2. Caller pinned to A720 worker core 9 -> re-pin to slot0 (8) on both big.LITTLE and homogeneous */
    const int c_w1[1] = { 9 };
    make_aff_mask(&mask, c_w1, 1);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 0) == 8);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 1) == 8);

    /* 3. Caller restricted to worker cores {9, 10} (without slot0) -> re-pin to slot0 (8) */
    const int c_w12[2] = { 9, 10 };
    make_aff_mask(&mask, c_w12, 2);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 0) == 8);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 1) == 8);

    /* 4. Caller stranded on A520 cores {2, 3, 4} -> re-pin to slot0 (8) on big.LITTLE */
    const int c_a520[3] = { 2, 3, 4 };
    make_aff_mask(&mask, c_a520, 3);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 1) == 8);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 0) == -1);

    /* 5. Unpinned caller spanning all cores {0..11} -> pin to slot0 (8) on big.LITTLE, leave unpinned on homogeneous */
    const int c_all[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    make_aff_mask(&mask, c_all, 12);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 1) == 8);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 4, &mask, 0) == -1);

    /* 6. Single-threaded vision (nt <= 1) -> never re-pins (-1) */
    make_aff_mask(&mask, c_w1, 1);
    assert(tripi_vision_select_caller_pin_cpu(cpu_ids, 1, &mask, 1) == -1);

    printf("  [PASS] test_vision_caller_pin_selection (4g/4h)\n");
}

int main(void) {
    printf("=== test_lfm3_vl_unit ===\n");
    test_lfm3_vision_tokens();
    test_lfm3vl_grid_sizing();
    test_lfm3vl_conv2d_ref_math();
    test_rgba_png_white_compositing();
    test_vision_caller_pin_selection();
    printf("ALL LFM3-VL UNIT TESTS PASSED\n");
    return 0;
}
