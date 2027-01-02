/*
 * test_bonsai2_vision.c - Host unit tests for PrismML Ternary Bonsai 2 (2B/4B/9B)
 *                         vision grid sizing, PrismML inverse Hadamard (bs=512/4096),
 *                         primal vision embedding splicing, and qwen3vl_merger shapes.
 *
 * Links directly against csrc/tripi_mm.c + csrc/tripi_gguf.c with a portable scalar
 * tripi_v4_fwht_rows_f32() implementation so the real production code paths are
 * exercised under ASan + UBSan on x86_64 hosts.
 */
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_gguf.h"
#include "tripi_mm.h"
#include "tripi_v4_families.h"

/* Exact scalar equivalent of tripi_v4_pack.c::tripi_v4_fwht_rows_f32()
 * (radix-4 stages 1-2 + radix-2 stages h=4..bs/2). */
void tripi_v4_fwht_rows_f32(TriPiRuntime *rt, float *x, int n_rows, int K, int block_size, const float *signs_opt) {
    (void)rt;
    assert(block_size > 1 && (block_size & (block_size - 1)) == 0);
    assert((K % block_size) == 0);
    const float inv_s = 1.0f / sqrtf((float)block_size);
    for (int r = 0; r < n_rows; r++) {
        float *row = x + (size_t)r * (size_t)K;
        if (signs_opt) {
            for (int c = 0; c < K; c++) row[c] *= signs_opt[c];
        }
        for (int base = 0; base < K; base += block_size) {
            float *xb = row + base;
            for (int i = 0; i < block_size; i += 4) {
                float a = xb[i + 0], b = xb[i + 1], c = xb[i + 2], d = xb[i + 3];
                float t0 = a + b, t1 = a - b, t2 = c + d, t3 = c - d;
                xb[i + 0] = t0 + t2; xb[i + 1] = t1 + t3;
                xb[i + 2] = t0 - t2; xb[i + 3] = t1 - t3;
            }
            for (int h = 4; h < block_size; h <<= 1) {
                int step = h << 1;
                for (int i = 0; i < block_size; i += step) {
                    for (int j = 0; j < h; j++) {
                        float u = xb[i + j];
                        float v = xb[i + j + h];
                        xb[i + j]     = u + v;
                        xb[i + j + h] = u - v;
                    }
                }
            }
            for (int i = 0; i < block_size; i++) xb[i] *= inv_s;
        }
    }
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

static uint32_t lcg_next(uint32_t *state) {
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

static float lcg_f32(uint32_t *state) {
    return ((float)(lcg_next(state) & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void write_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void write_i32(FILE *f, int32_t v)  { fwrite(&v, 4, 1, f); }
static void write_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void write_str(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    write_u64(f, l);
    fwrite(s, 1, (size_t)l, f);
}

/* Write a minimal valid GGUF v3 file with PrismML Hadamard KV metadata */
static void write_prism_gguf(const char *path, int H, int block_size, const int32_t *signs_i32) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    fwrite("GGUF", 1, 4, f);
    write_u32(f, 3); /* version */
    write_u64(f, 0); /* n_tensors */
    write_u64(f, 5); /* n_kv */

    /* 1. prism.hadamard.block_size (u32) */
    write_str(f, "prism.hadamard.block_size");
    write_u32(f, TRIPI_GGUF_TYPE_UINT32);
    write_u32(f, (uint32_t)block_size);

    /* 2. prism.hadamard.inverse_weight_names (array<str>) */
    write_str(f, "prism.hadamard.inverse_weight_names");
    write_u32(f, TRIPI_GGUF_TYPE_ARRAY);
    write_u32(f, TRIPI_GGUF_TYPE_STRING);
    write_u64(f, 1);
    write_str(f, "token_embd.weight");

    /* 3. prism.hadamard.sign_mode (str) */
    write_str(f, "prism.hadamard.sign_mode");
    write_u32(f, TRIPI_GGUF_TYPE_STRING);
    write_str(f, "explicit");

    /* 4. prism.hadamard.sign_widths (array<i32>) */
    write_str(f, "prism.hadamard.sign_widths");
    write_u32(f, TRIPI_GGUF_TYPE_ARRAY);
    write_u32(f, TRIPI_GGUF_TYPE_INT32);
    write_u64(f, 1);
    write_i32(f, H);

    /* 5. prism.hadamard.sign_values (array<i32>) */
    write_str(f, "prism.hadamard.sign_values");
    write_u32(f, TRIPI_GGUF_TYPE_ARRAY);
    write_u32(f, TRIPI_GGUF_TYPE_INT32);
    write_u64(f, (uint64_t)H);
    fwrite(signs_i32, sizeof(int32_t), (size_t)H, f);

    /* Pad to 32-byte alignment */
    long pos = ftell(f);
    while (pos % 32 != 0) { fputc(0, f); pos++; }
    fclose(f);
}

static void test_qwen3vl_grid_sizing(void) {
    int w = 0, h = 0;

    /* 1. Native 768x768 square -> 768x768 (576 tokens) */
    tripi_mm_qwen3vl_grid_size(768, 768, 32, 576, &w, &h);
    assert(w == 768 && h == 768);
    assert((w / 32) * (h / 32) == 576);

    /* 2. 16:9 1920x1080 landscape -> aspect preserved, <= 576 tokens, multiples of 32 */
    tripi_mm_qwen3vl_grid_size(1920, 1080, 32, 576, &w, &h);
    assert(w % 32 == 0 && h % 32 == 0);
    assert(w > h);
    assert((w / 32) * (h / 32) <= 576);
    double ar_in  = 1920.0 / 1080.0;
    double ar_out = (double)w / (double)h;
    assert(fabs(ar_out - ar_in) / ar_in < 0.08);

    /* 3. 9:16 portrait 1080x1920 -> symmetric portrait */
    int pw = 0, ph = 0;
    tripi_mm_qwen3vl_grid_size(1080, 1920, 32, 576, &pw, &ph);
    assert(pw == h && ph == w);

    /* 4. Small image 200x100 -> not upscaled to 768, stays 192x96 */
    tripi_mm_qwen3vl_grid_size(200, 100, 32, 576, &w, &h);
    assert(w == 192 && h == 96);

    /* 5. Low detail budget (384x384 -> 144 tokens) */
    tripi_mm_qwen3vl_grid_size(1600, 1200, 32, 144, &w, &h);
    assert(w % 32 == 0 && h % 32 == 0);
    assert((w / 32) * (h / 32) <= 144);
    assert(w > h);

    /* 6. Edge case: tiny / invalid dims clamped to >= step */
    tripi_mm_qwen3vl_grid_size(1, 1, 32, 576, &w, &h);
    assert(w == 32 && h == 32);

    printf("  [PASS] test_qwen3vl_grid_sizing (production tripi_mm_qwen3vl_grid_size)\n");
}

static void test_bonsai2_hadamard_and_splice(int H, int block_size, const char *label) {
    const int n_tokens = 8;
    const int img_start = 2;
    const int n_vis = 3;
    uint32_t rng = 0xB05A1200u ^ (uint32_t)H ^ (uint32_t)block_size;

    int32_t *signs_i32 = (int32_t *)malloc((size_t)H * sizeof(int32_t));
    float   *signs_f32 = (float *)malloc((size_t)H * sizeof(float));
    float   *primal_text = (float *)malloc((size_t)n_tokens * (size_t)H * sizeof(float));
    float   *stored_emb  = (float *)malloc((size_t)n_tokens * (size_t)H * sizeof(float));
    float   *vis_embeds  = (float *)malloc((size_t)n_vis * (size_t)H * sizeof(float));
    assert(signs_i32 && signs_f32 && primal_text && stored_emb && vis_embeds);

    for (int c = 0; c < H; c++) {
        signs_i32[c] = (lcg_next(&rng) & 1u) ? 1 : -1;
        signs_f32[c] = (float)signs_i32[c];
    }
    for (int i = 0; i < n_tokens * H; i++) primal_text[i] = lcg_f32(&rng);
    for (int i = 0; i < n_vis * H; i++)    vis_embeds[i]  = 10.0f + lcg_f32(&rng);

    /* Forward PrismML rotation stored in token_embd.weight: y = FWHT(x * signs) */
    memcpy(stored_emb, primal_text, (size_t)n_tokens * (size_t)H * sizeof(float));
    tripi_v4_fwht_rows_f32(NULL, stored_emb, n_tokens, H, block_size, signs_f32);

    /* Build real GGUF with PrismML Hadamard metadata and invoke production helper */
    char path[128];
    snprintf(path, sizeof(path), "/tmp/test_bonsai2_hdmd_%d_%d.gguf", H, block_size);
    write_prism_gguf(path, H, block_size, signs_i32);

    TriPiGguf *g = tripi_gguf_open(path);
    assert(g != NULL);
    int rc = tripi_mm_apply_prism_inverse_hadamard(g, stored_emb, n_tokens, H);
    assert(rc == 1);

    /* Invalid non-divisible H must return -EINVAL cleanly */
    int bad_rc = tripi_mm_apply_prism_inverse_hadamard(g, stored_emb, 1, H + 7);
    assert(bad_rc == -EINVAL);

    tripi_gguf_close(g);
    unlink(path);

    /* Splice primal vision embeddings into [img_start .. img_start + n_vis) */
    for (int v = 0; v < n_vis; v++) {
        memcpy(stored_emb + (size_t)(img_start + v) * (size_t)H,
               vis_embeds + (size_t)v * (size_t)H,
               (size_t)H * sizeof(float));
    }

    float max_text_err = 0.0f;
    for (int r = 0; r < n_tokens; r++) {
        const float *row = stored_emb + (size_t)r * (size_t)H;
        if (r >= img_start && r < img_start + n_vis) {
            const float *vref = vis_embeds + (size_t)(r - img_start) * (size_t)H;
            for (int c = 0; c < H; c++) assert(row[c] == vref[c]);
        } else {
            const float *tref = primal_text + (size_t)r * (size_t)H;
            for (int c = 0; c < H; c++) {
                float e = fabsf(row[c] - tref[c]);
                if (e > max_text_err) max_text_err = e;
            }
        }
    }
    assert(max_text_err < 1e-5f);
    printf("  [PASS] test_bonsai2_hadamard_and_splice (%s: H=%d, bs=%d, max_err=%.2e)\n",
           label, H, block_size, max_text_err);

    /* Verify invalid explicit sign metadata fails BEFORE mutating embs! */
    {
        const char *bad_path = "/tmp/test_bonsai2_bad_signs.gguf";
        FILE *bf = fopen(bad_path, "wb");
        assert(bf != NULL);
        fwrite("GGUF", 1, 4, bf);
        write_u32(bf, 3);
        write_u64(bf, 0);
        write_u64(bf, 3); /* missing sign_widths / sign_values! */
        write_str(bf, "prism.hadamard.block_size");
        write_u32(bf, TRIPI_GGUF_TYPE_UINT32);
        write_u32(bf, (uint32_t)block_size);
        write_str(bf, "prism.hadamard.inverse_weight_names");
        write_u32(bf, TRIPI_GGUF_TYPE_ARRAY);
        write_u32(bf, TRIPI_GGUF_TYPE_STRING);
        write_u64(bf, 1);
        write_str(bf, "token_embd.weight");
        write_str(bf, "prism.hadamard.sign_mode");
        write_u32(bf, TRIPI_GGUF_TYPE_STRING);
        write_str(bf, "explicit");
        long bpos = ftell(bf);
        while (bpos % 32 != 0) { fputc(0, bf); bpos++; }
        fclose(bf);

        float *probe_in  = (float *)malloc((size_t)H * sizeof(float));
        float *probe_ref = (float *)malloc((size_t)H * sizeof(float));
        assert(probe_in && probe_ref);
        memcpy(probe_in,  primal_text, (size_t)H * sizeof(float));
        memcpy(probe_ref, primal_text, (size_t)H * sizeof(float));

        TriPiGguf *bg = tripi_gguf_open(bad_path);
        assert(bg != NULL);
        int brc = tripi_mm_apply_prism_inverse_hadamard(bg, probe_in, 1, H);
        assert(brc == -EINVAL);
        assert(memcmp(probe_in, probe_ref, (size_t)H * sizeof(float)) == 0);
        tripi_gguf_close(bg);
        unlink(bad_path);
        free(probe_in);
        free(probe_ref);
    }

    free(signs_i32);
    free(signs_f32);
    free(primal_text);
    free(stored_emb);
    free(vis_embeds);
}

static void test_qwen3vl_spatial_merge_and_projector_shapes(void) {
    struct {
        const char *name;
        int nl, H, FF, nh, ps, nm, pdim, img_sz;
    } cfgs[3] = {
        { "Bonsai-2-2B", 24, 1024, 4096, 16, 16, 2, 2048, 768 },
        { "Bonsai-2-4B", 24, 1024, 4096, 16, 16, 2, 2560, 768 },
        { "Bonsai-2-9B", 27, 1152, 4304, 16, 16, 2, 4096, 768 },
    };
    for (int i = 0; i < 3; i++) {
        int dh = cfgs[i].H / cfgs[i].nh;
        assert(cfgs[i].H % cfgs[i].nh == 0);
        assert(dh % 4 == 0 && dh <= 256);
        int step = cfgs[i].ps * cfgs[i].nm;
        assert(step == 32);
        assert(cfgs[i].img_sz % step == 0);
        int merged_dim = cfgs[i].nm * cfgs[i].nm * cfgs[i].H;
        assert(merged_dim % 32 == 0);
        assert(cfgs[i].pdim % 32 == 0);
    }

    const int nm = 2, nx = 4, ny = 4, out_x = 2, out_y = 2;
    int seen[16];
    memset(seen, 0, sizeof(seen));
    int ptr = 0;
    for (int ty = 0; ty < out_y; ty++) {
        for (int tx = 0; tx < out_x; tx++) {
            for (int dy = 0; dy < nm; dy++) {
                for (int dx = 0; dx < nm; dx++) {
                    int py = ty * nm + dy;
                    int px = tx * nm + dx;
                    assert(px >= 0 && px < nx && py >= 0 && py < ny);
                    int idx = py * nx + px;
                    assert(seen[idx] == 0);
                    seen[idx] = 1;
                    if (ptr < 4) assert(px < 2 && py < 2);
                    ptr++;
                }
            }
        }
    }
    assert(ptr == 16);
    printf("  [PASS] test_qwen3vl_spatial_merge_and_projector_shapes (2B/4B/9B)\n");
}

/* NDEBUG-proof check for the policy test below (zig cc -O2 defines NDEBUG). */
#define VG_CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); exit(1); } } while (0)

/* Auto Mali ViT fraction policy: BF16 ViT weights on BFMMLA CPUs run CPU-only; explicit
 * fractions (including 0.24 and 0) always pass through unchanged. */
static void test_vis_gpu_frac_auto_policy(void) {
    const int BF16 = 30, Q8_0 = 8, F16 = 1, F32 = 0;
    /* auto */
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(TRIPI_MM_VIS_GPU_FRAC_AUTO, BF16, true) == 0.0f);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(-0.5f, BF16, true) == 0.0f);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(TRIPI_MM_VIS_GPU_FRAC_AUTO, BF16, false) == TRIPI_MM_VIS_GPU_FRAC_DEFAULT);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(TRIPI_MM_VIS_GPU_FRAC_AUTO, Q8_0, true) == TRIPI_MM_VIS_GPU_FRAC_DEFAULT);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(TRIPI_MM_VIS_GPU_FRAC_AUTO, F16, true) == TRIPI_MM_VIS_GPU_FRAC_DEFAULT);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(TRIPI_MM_VIS_GPU_FRAC_AUTO, -1, true) == TRIPI_MM_VIS_GPU_FRAC_DEFAULT);
    VG_CHECK(TRIPI_MM_VIS_GPU_FRAC_DEFAULT == 0.24f);
    /* explicit override is never rewritten */
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(0.24f, BF16, true) == 0.24f);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(0.5f, BF16, true) == 0.5f);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(0.0f, Q8_0, false) == 0.0f);
    VG_CHECK(tripi_mm_resolve_vis_gpu_frac(-0.0f, Q8_0, false) == 0.0f);
    VG_CHECK(!signbit(tripi_mm_resolve_vis_gpu_frac(-0.0f, Q8_0, false)));

    /* non-finite inputs fail closed to 0.0f (never enter auto or propagate NaN/Inf) */
    const float non_finite[] = { (float)NAN, (float)INFINITY, -(float)INFINITY };
    for (size_t i = 0; i < sizeof(non_finite) / sizeof(non_finite[0]); i++) {
        VG_CHECK(tripi_mm_resolve_vis_gpu_frac(non_finite[i], Q8_0, false) == 0.0f);
        VG_CHECK(tripi_mm_resolve_vis_gpu_frac(non_finite[i], Q8_0, true) == 0.0f);
        VG_CHECK(tripi_mm_resolve_vis_gpu_frac(non_finite[i], BF16, true) == 0.0f);
        VG_CHECK(!(isfinite(non_finite[i]) && non_finite[i] < 0.0f));
    }

    /* dominant ViT weight type */
    const int all_bf16[] = { BF16, BF16, BF16, BF16 };
    const int mixed[]    = { F32, BF16, Q8_0, BF16, BF16, Q8_0 };
    const int q8_major[] = { Q8_0, BF16, Q8_0 };
    const int tie[]      = { Q8_0, BF16 };
    VG_CHECK(tripi_mm_dominant_ggml_type(NULL, 0) == -1);
    VG_CHECK(tripi_mm_dominant_ggml_type(all_bf16, 0) == -1);
    VG_CHECK(tripi_mm_dominant_ggml_type(all_bf16, 4) == BF16);
    VG_CHECK(tripi_mm_dominant_ggml_type(mixed, 6) == BF16);
    VG_CHECK(tripi_mm_dominant_ggml_type(q8_major, 3) == Q8_0);
    VG_CHECK(tripi_mm_dominant_ggml_type(tie, 2) == Q8_0);

    /* the host probe is consistent with the build: no BFMMLA kernels means never CPU-only auto */
#ifndef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    VG_CHECK(!tripi_mm_cpu_has_bfmmla());
#endif
    printf("  [OK] auto Mali ViT fraction: BF16+BFMMLA -> CPU-only, else 0.24; explicit override kept\n");
}

int main(void) {
    printf("=== Bonsai 2 (2B/4B/9B) Vision Host Unit Tests ===\n");
    test_qwen3vl_grid_sizing();
    test_bonsai2_hadamard_and_splice(2048, 512,  "Bonsai-2-2B");
    test_bonsai2_hadamard_and_splice(2560, 512,  "Bonsai-2-4B");
    test_bonsai2_hadamard_and_splice(4096, 4096, "Bonsai-2-9B");
    test_bonsai2_hadamard_and_splice(5120, 1024, "Bonsai-2.5-27B");
    test_qwen3vl_spatial_merge_and_projector_shapes();
    test_vis_gpu_frac_auto_policy();
    printf("ALL BONSAI-2 VISION TESTS PASSED\n");
    return 0;
}
