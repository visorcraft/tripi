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
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tripi_gguf.h"
#include "tripi_mm.h"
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

int main(void) {
    printf("=== test_lfm3_vl_unit ===\n");
    test_lfm3_vision_tokens();
    test_lfm3vl_grid_sizing();
    test_lfm3vl_conv2d_ref_math();
    printf("ALL LFM3-VL UNIT TESTS PASSED\n");
    return 0;
}
