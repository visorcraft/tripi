/*
 * test_minicpmv47_unit.c - Portable host unit tests for MiniCPM-V-4.7-1B support:
 *   1. Vision ABI v3 (0x00030000u), TRIPI_VIS_ARCH_MINICPMV47, TRIPI_NPU_DENSE_FMT_Q8 constants
 *   2. Exact LLaVA-UHD overview + slice geometry planner (tripi_mm_minicpmv_slice_plan)
 *   3. Synthetic minicpmv4_7 mmproj GGUF open & fail-closed validation (16x vit_merger, 4x, corrupt)
 *   4. Multimodal prompt splicing (<image_id>N</image_id><image>...</image> + <slice> rows)
 *   5. Exact Canvas M-RoPE [3, n_prompt] (T, H, W) + rope_delta verification matching PyTorch
 *      (384x384 overview-only delta=-58, 512x512 2x1 sliced delta=-191, and multi-image)
 *   6. TNPU0002 dense-q8 container validation (tripi_npu_dense_validate_buffer)
 */
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tripi_backend_bind.h"
#include "tripi_gguf.h"
#include "tripi_mm.h"
#include "tripi_npu.h"
#include "tripi_tokenizer.h"
#include "tripi_v4_families.h"
#include "tripi_vision.h"

/* Mock libtripi_vision.so + libtripi_vpu.so ops so tripi_mm_open / tripi_mm_encode_rgb8
 * run hermetically on any host without requiring GPU/Vulkan DSOs on disk. */
static int g_mock_vis_calls = 0;
static int mock_vis_encode(const TriPiVisSpec *spec, const float *img_chw,
                           int img_w, int img_h, float *out_embeds, int max_out_tokens) {
    assert(spec != NULL && img_chw != NULL && out_embeds != NULL);
    assert(spec->arch == TRIPI_VIS_ARCH_MINICPMV47);
    int step = spec->patch_size * spec->n_merge;
    assert(step > 0 && (img_w % step) == 0 && (img_h % step) == 0);
    int n_out = (img_w / step) * (img_h / step);
    assert(n_out <= max_out_tokens);
    /* Verify normalized pixels are finite and within [-1.05, 1.05] (mean=0.5, std=0.5) */
    for (int i = 0; i < 3 * img_w * img_h; i += 97) {
        assert(isfinite(img_chw[i]) && img_chw[i] >= -1.05f && img_chw[i] <= 1.05f);
    }
    for (int t = 0; t < n_out; t++) {
        for (int d = 0; d < spec->proj_dim; d++) {
            out_embeds[(size_t)t * (size_t)spec->proj_dim + (size_t)d] =
                (float)(g_mock_vis_calls * 1000 + t) + (float)d * 0.01f;
        }
    }
    g_mock_vis_calls++;
    return n_out;
}
static void mock_rgb8_to_chw_f32(const uint8_t *rgb, int src_w, int src_h, int src_stride,
                                 float *dst_chw, int dst_w, int dst_h,
                                 const float mean[3], const float std[3]) {
    assert(rgb && dst_chw && src_w == dst_w && src_h == dst_h);
    size_t plane = (size_t)dst_w * (size_t)dst_h;
    for (int y = 0; y < dst_h; y++) {
        const uint8_t *row = rgb + (size_t)y * (size_t)src_stride;
        for (int x = 0; x < dst_w; x++) {
            size_t idx = (size_t)y * (size_t)dst_w + (size_t)x;
            for (int c = 0; c < 3; c++) {
                dst_chw[(size_t)c * plane + idx] = ((float)row[x * 3 + c] / 255.0f - mean[c]) / std[c];
            }
        }
    }
}
int tripi_bind_vision_ops(const char *lib_dir_opt, TriPiVisionOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)err; (void)err_cap;
    memset(out, 0, sizeof(*out));
    out->abi_version = TRIPI_VISION_ABI_VERSION;
    out->encode      = mock_vis_encode;
    return 0;
}
int tripi_bind_vpu_ops(const char *lib_dir_opt, TriPiVpuOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)err; (void)err_cap;
    memset(out, 0, sizeof(*out));
    out->abi_version     = 0x00010000u;
    out->rgb8_to_chw_f32 = mock_rgb8_to_chw_f32;
    return 0;
}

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

/* ============================================================================
 * Minimal GGUF v3 synthetic writer for unit tests
 * ============================================================================ */
typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} Buf;

static void buf_grow(Buf *b, size_t need) {
    if (b->len + need <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2u : 4096u;
    while (nc < b->len + need) nc *= 2u;
    uint8_t *p = (uint8_t *)realloc(b->data, nc);
    assert(p != NULL);
    b->data = p;
    b->cap  = nc;
}

static void buf_put(Buf *b, const void *src, size_t n) {
    buf_grow(b, n);
    memcpy(b->data + b->len, src, n);
    b->len += n;
}
static void buf_u8(Buf *b, uint8_t v)   { buf_put(b, &v, 1); }
static void buf_u32(Buf *b, uint32_t v) { buf_put(b, &v, 4); }
static void buf_i32(Buf *b, int32_t v)  { buf_put(b, &v, 4); }
static void buf_u64(Buf *b, uint64_t v) { buf_put(b, &v, 8); }
static void buf_f32(Buf *b, float v)    { buf_put(b, &v, 4); }
static void buf_str(Buf *b, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    buf_u64(b, l);
    buf_put(b, s, (size_t)l);
}
static void buf_align32(Buf *b) {
    size_t rem = b->len & 31u;
    if (rem) {
        uint8_t z[32] = { 0 };
        buf_put(b, z, 32u - rem);
    }
}

static void kv_str(Buf *b, const char *k, const char *v) {
    buf_str(b, k); buf_u32(b, 8u); buf_str(b, v);
}
static void kv_u32(Buf *b, const char *k, uint32_t v) {
    buf_str(b, k); buf_u32(b, 4u); buf_u32(b, v);
}
static void kv_f32(Buf *b, const char *k, float v) {
    buf_str(b, k); buf_u32(b, 6u); buf_f32(b, v);
}
static void kv_bool(Buf *b, const char *k, bool v) {
    buf_str(b, k); buf_u32(b, 7u); buf_u8(b, v ? 1u : 0u);
}
static void kv_i32_arr(Buf *b, const char *k, const int32_t *vals, size_t n) {
    buf_str(b, k); buf_u32(b, 9u); buf_u32(b, 5u); buf_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) buf_i32(b, vals[i]);
}
static void kv_f32_arr(Buf *b, const char *k, const float *vals, size_t n) {
    buf_str(b, k); buf_u32(b, 9u); buf_u32(b, 6u); buf_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) buf_f32(b, vals[i]);
}
static void kv_str_arr(Buf *b, const char *k, const char *const *vals, size_t n) {
    buf_str(b, k); buf_u32(b, 9u); buf_u32(b, 8u); buf_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) buf_str(b, vals[i]);
}

typedef struct {
    char     name[96];
    uint32_t ndims;
    uint64_t dims[4];
    float   *f32;
    size_t   ne;
} SynTensor;

typedef struct {
    SynTensor *items;
    size_t     len;
    size_t     cap;
} SynTensorList;

static void stl_add(SynTensorList *l, const char *name, uint32_t ndims,
                    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3, float fill) {
    if (l->len == l->cap) {
        size_t nc = l->cap ? l->cap * 2u : 64u;
        l->items = (SynTensor *)realloc(l->items, nc * sizeof(SynTensor));
        assert(l->items != NULL);
        l->cap = nc;
    }
    SynTensor *t = &l->items[l->len++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims   = ndims;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = d2;
    t->dims[3] = d3;
    size_t ne = 1u;
    for (uint32_t i = 0; i < ndims; i++) ne *= (size_t)t->dims[i];
    t->ne  = ne;
    t->f32 = (float *)malloc(ne * sizeof(float));
    assert(t->f32 != NULL);
    for (size_t i = 0; i < ne; i++) t->f32[i] = fill;
}

static void stl_free(SynTensorList *l) {
    for (size_t i = 0; i < l->len; i++) free(l->items[i].f32);
    free(l->items);
    memset(l, 0, sizeof(*l));
}

static void write_gguf_file(const char *path, uint64_t n_kv, const Buf *kv_buf, const SynTensorList *tl) {
    Buf hdr = { 0 };
    buf_put(&hdr, "GGUF", 4);
    buf_u32(&hdr, 3u);
    buf_u64(&hdr, (uint64_t)tl->len);
    buf_u64(&hdr, n_kv);
    buf_put(&hdr, kv_buf->data, kv_buf->len);

    uint64_t off = 0;
    for (size_t i = 0; i < tl->len; i++) {
        const SynTensor *t = &tl->items[i];
        buf_str(&hdr, t->name);
        buf_u32(&hdr, t->ndims);
        for (uint32_t d = 0; d < t->ndims; d++) buf_u64(&hdr, t->dims[d]);
        buf_u32(&hdr, 0u); /* F32 */
        buf_u64(&hdr, off);
        size_t nb = t->ne * sizeof(float);
        size_t aligned = (nb + 31u) & ~(size_t)31u;
        off += (uint64_t)aligned;
    }
    buf_align32(&hdr);

    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    assert(fwrite(hdr.data, 1, hdr.len, fp) == hdr.len);
    uint8_t pad[32] = { 0 };
    for (size_t i = 0; i < tl->len; i++) {
        const SynTensor *t = &tl->items[i];
        size_t nb = t->ne * sizeof(float);
        assert(fwrite(t->f32, 1, nb, fp) == nb);
        size_t rem = nb & 31u;
        if (rem) assert(fwrite(pad, 1, 32u - rem, fp) == 32u - rem);
    }
    fclose(fp);
    free(hdr.data);
}

/* ============================================================================
 * 1. ABI & Constants
 * ============================================================================ */
static void test_abi_and_constants(void) {
    assert(TRIPI_VISION_ABI_VERSION == 0x00030000u);
    assert(TRIPI_VIS_ARCH_MINICPMV47 == 6);
    assert(TRIPI_MM_MAX_TILES == 10);
    assert(TRIPI_NPU_DENSE_FMT_Q8 == 2);

    TriPiVisSpec sp;
    memset(&sp, 0, sizeof(sp));
    sp.arch = TRIPI_VIS_ARCH_MINICPMV47;
    sp.vit_merger_insert_layer = 6;
    sp.vit_merger_ff = 17216;
    assert(sp.vit_merger_insert_layer == 6 && sp.vit_merger_ff == 17216);

    printf("  [PASS] test_abi_and_constants (ABI=0x%08x arch=%d q8_fmt=%d)\n",
           TRIPI_VISION_ABI_VERSION, TRIPI_VIS_ARCH_MINICPMV47, TRIPI_NPU_DENSE_FMT_Q8);
}

/* ============================================================================
 * 2. LLaVA-UHD Overview + Slice Geometry Planner
 * ============================================================================ */
static void test_minicpmv47_slice_plan(void) {
    TriPiMinicpmSlicePlan p;

    /* 384x384 -> overview-only 448x448 (8x8 = 64 tokens, matching PyTorch target_sizes=[[32,32]]) */
    tripi_mm_minicpmv_slice_plan(384, 384, 448, 14, 4, 9, true, &p);
    assert(p.overview_w == 448 && p.overview_h == 448);
    assert(p.slice_rows == 0 && p.slice_cols == 0);
    assert(p.refine_w == 0 && p.refine_h == 0);

    /* 512x512 -> overview 448x448 + 2x1 slices each 616x336 (matching PyTorch [[32,32],[24,44],[24,44]]) */
    tripi_mm_minicpmv_slice_plan(512, 512, 448, 14, 4, 9, true, &p);
    assert(p.overview_w == 448 && p.overview_h == 448);
    assert(p.slice_rows == 2 && p.slice_cols == 1);
    assert(p.slice_w == 616 && p.slice_h == 336);
    assert(p.refine_w == 616 && p.refine_h == 672);
    int n_tok_512 = (p.overview_w / 56) * (p.overview_h / 56)
                  + p.slice_rows * p.slice_cols * (p.slice_w / 56) * (p.slice_h / 56);
    assert(n_tok_512 == 64 + 66 + 66);

    /* 1920x1080 landscape vs 1080x1920 portrait transpose symmetry */
    TriPiMinicpmSlicePlan pl, pp;
    tripi_mm_minicpmv_slice_plan(1920, 1080, 448, 14, 4, 9, true, &pl);
    tripi_mm_minicpmv_slice_plan(1080, 1920, 448, 14, 4, 9, true, &pp);
    assert(pl.overview_w > pl.overview_h);
    assert((pl.overview_w % 56) == 0 && (pl.overview_h % 56) == 0);
    assert(pl.slice_rows > 0 && pl.slice_cols > 0);
    assert(pl.slice_rows * pl.slice_cols <= 9);
    assert((pl.slice_w % 56) == 0 && (pl.slice_h % 56) == 0);
    assert(pp.overview_w == pl.overview_h && pp.overview_h == pl.overview_w);
    assert(pp.slice_rows == pl.slice_cols && pp.slice_cols == pl.slice_rows);
    assert(pp.slice_w == pl.slice_h && pp.slice_h == pl.slice_w);

    /* 2048x2048 large square -> <= 9 slices */
    tripi_mm_minicpmv_slice_plan(2048, 2048, 448, 14, 4, 9, true, &p);
    assert(p.slice_rows > 0 && p.slice_cols > 0 && p.slice_rows * p.slice_cols <= 9);
    assert((p.slice_w % 56) == 0 && (p.slice_h % 56) == 0);

    /* slice_mode = false -> always overview-only */
    tripi_mm_minicpmv_slice_plan(1920, 1080, 448, 14, 4, 9, false, &p);
    assert(p.slice_rows == 0 && p.slice_cols == 0);
    assert((p.overview_w % 56) == 0 && (p.overview_h % 56) == 0);

    /* 4x mode (merge_factor = 2 -> step = 28) */
    tripi_mm_minicpmv_slice_plan(512, 512, 448, 14, 2, 9, true, &p);
    assert((p.overview_w % 28) == 0 && (p.overview_h % 28) == 0);
    assert(p.slice_rows > 0 && (p.slice_w % 28) == 0 && (p.slice_h % 28) == 0);

    printf("  [PASS] test_minicpmv47_slice_plan (384, 512, 1080p/portrait, 2048, noslice, 4x)\n");
}

/* ============================================================================
 * 3. Synthetic minicpmv4_7 mmproj Open & Fail-Closed Validation
 * ============================================================================ */
static void build_syn_mmproj(const char *path, int scale_factor, bool use_mm02,
                             bool drop_vit_merger_up, bool bad_mm_down) {
    const int H = 32, FF = 64, nh = 4, nl = 2, ps = 14, pdim = 16;
    const int vm_ff = 64;
    const float mean3[3] = { 0.5f, 0.5f, 0.5f };
    const float std3[3]  = { 0.5f, 0.5f, 0.5f };
    const int32_t wa[1]  = { 0 };

    Buf kv = { 0 };
    uint64_t n_kv = 0;
    kv_str(&kv, "general.architecture", "clip"); n_kv++;
    kv_bool(&kv, "clip.has_vision_encoder", true); n_kv++;
    kv_str(&kv, "clip.projector_type", "minicpmv4_7"); n_kv++;
    kv_bool(&kv, "clip.use_gelu", true); n_kv++;
    kv_u32(&kv, "clip.vision.image_size", 448u); n_kv++;
    kv_u32(&kv, "clip.vision.patch_size", (uint32_t)ps); n_kv++;
    kv_u32(&kv, "clip.vision.embedding_length", (uint32_t)H); n_kv++;
    kv_u32(&kv, "clip.vision.feed_forward_length", (uint32_t)FF); n_kv++;
    kv_u32(&kv, "clip.vision.projection_dim", (uint32_t)pdim); n_kv++;
    kv_u32(&kv, "clip.vision.block_count", (uint32_t)nl); n_kv++;
    kv_u32(&kv, "clip.vision.attention.head_count", (uint32_t)nh); n_kv++;
    kv_f32(&kv, "clip.vision.attention.layer_norm_epsilon", 1e-6f); n_kv++;
    kv_u32(&kv, "clip.vision.projector.scale_factor", (uint32_t)scale_factor); n_kv++;
    kv_u32(&kv, "clip.vision.max_slice_nums", 9u); n_kv++;
    kv_i32_arr(&kv, "clip.vision.wa_layer_indexes", wa, 1); n_kv++;
    kv_f32_arr(&kv, "clip.vision.image_mean", mean3, 3); n_kv++;
    kv_f32_arr(&kv, "clip.vision.image_std", std3, 3); n_kv++;

    SynTensorList tl = { 0 };
    stl_add(&tl, "v.patch_embd.weight", 4, ps, ps, 3, H, 0.01f);
    stl_add(&tl, "v.patch_embd.bias", 1, H, 0, 0, 0, 0.0f);
    stl_add(&tl, "v.position_embd.weight", 2, H, 16, 0, 0, 0.0f);
    for (int l = 0; l < nl; l++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", l);    stl_add(&tl, nm, 1, H, 0, 0, 0, 1.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.bias", l);      stl_add(&tl, nm, 1, H, 0, 0, 0, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", l);    stl_add(&tl, nm, 1, H, 0, 0, 0, 1.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.bias", l);      stl_add(&tl, nm, 1, H, 0, 0, 0, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_q.weight", l); stl_add(&tl, nm, 2, H, H, 0, 0, 0.01f);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_k.weight", l); stl_add(&tl, nm, 2, H, H, 0, 0, 0.01f);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_v.weight", l); stl_add(&tl, nm, 2, H, H, 0, 0, 0.01f);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", l); stl_add(&tl, nm, 2, H, H, 0, 0, 0.01f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", l);   stl_add(&tl, nm, 2, H, FF, 0, 0, 0.01f);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", l); stl_add(&tl, nm, 2, FF, H, 0, 0, 0.01f);
    }
    stl_add(&tl, "v.post_ln.weight", 1, H, 0, 0, 0, 1.0f);
    stl_add(&tl, "v.post_ln.bias", 1, H, 0, 0, 0, 0.0f);

    if (scale_factor == 4) {
        stl_add(&tl, "v.vit_merger.ln1.weight", 1, H, 0, 0, 0, 1.0f);
        stl_add(&tl, "v.vit_merger.ln1.bias", 1, H, 0, 0, 0, 0.0f);
        stl_add(&tl, "v.vit_merger.attn_q.weight", 2, H, H, 0, 0, 0.01f);
        stl_add(&tl, "v.vit_merger.attn_k.weight", 2, H, H, 0, 0, 0.01f);
        stl_add(&tl, "v.vit_merger.attn_v.weight", 2, H, H, 0, 0, 0.01f);
        stl_add(&tl, "v.vit_merger.attn_out.weight", 2, H, H, 0, 0, 0.01f);
        stl_add(&tl, "v.vit_merger.ds_ln.weight", 1, 4 * H, 0, 0, 0, 1.0f);
        stl_add(&tl, "v.vit_merger.ds_ln.bias", 1, 4 * H, 0, 0, 0, 0.0f);
        if (!drop_vit_merger_up) {
            stl_add(&tl, "v.vit_merger.ds_ffn_up.weight", 2, 4 * H, vm_ff, 0, 0, 0.01f);
            stl_add(&tl, "v.vit_merger.ds_ffn_up.bias", 1, vm_ff, 0, 0, 0, 0.0f);
        }
        stl_add(&tl, "v.vit_merger.ds_ffn_down.weight", 2, vm_ff, H, 0, 0, 0.01f);
        stl_add(&tl, "v.vit_merger.ds_ffn_down.bias", 1, H, 0, 0, 0, 0.0f);
    }

    stl_add(&tl, "mm.input_norm.weight", 1, 4 * H, 0, 0, 0, 1.0f);
    stl_add(&tl, "mm.input_norm.bias", 1, 4 * H, 0, 0, 0, 0.0f);
    const char *n_up = use_mm02 ? "mm.0.weight" : "mm.up.weight";
    const char *n_dn = use_mm02 ? "mm.2.weight" : "mm.down.weight";
    stl_add(&tl, n_up, 2, 4 * H, 4 * H, 0, 0, 0.01f);
    stl_add(&tl, n_dn, 2, 4 * H, bad_mm_down ? (pdim + 4) : pdim, 0, 0, 0.01f);

    write_gguf_file(path, n_kv, &kv, &tl);
    free(kv.data);
    stl_free(&tl);
}

static void test_mmproj_open_and_validate(const char *tmp_dir) {
    char p16[256], p4[256], pbad1[256], pbad2[256], err[256];
    snprintf(p16,   sizeof(p16),   "%s/mc_16x.gguf", tmp_dir);
    snprintf(p4,    sizeof(p4),    "%s/mc_4x.gguf", tmp_dir);
    snprintf(pbad1, sizeof(pbad1), "%s/mc_bad_vm.gguf", tmp_dir);
    snprintf(pbad2, sizeof(pbad2), "%s/mc_bad_mm.gguf", tmp_dir);

    build_syn_mmproj(p16,   4, false, false, false);
    build_syn_mmproj(p4,    2, true,  false, false);
    build_syn_mmproj(pbad1, 4, false, true,  false);
    build_syn_mmproj(pbad2, 4, false, false, true);

    /* Valid 16x + exercise multi-tile encode (384x384 overview-only + 512x512 sliced + cache hit) */
    err[0] = '\0';
    TriPiMmContext *mm = tripi_mm_open(p16, NULL, NULL, 0, NULL, 1, 0.0f, 1, 0, err, sizeof(err));
    assert(mm != NULL);
    TriPiMmInfo info;
    tripi_mm_info(mm, &info);
    assert(info.arch == TRIPI_VIS_ARCH_MINICPMV47);
    assert(info.n_merge == 4);
    assert(info.max_slice_nums == 9);
    assert(info.proj_dim == 16);
    assert(strcmp(info.proj_type, "minicpmv4_7") == 0);

    /* 384x384 P6 PPM via tripi_mm_encode_image_bytes -> overview-only 448x448 -> 1 tile, 64 tokens + cache hit */
    size_t rgb384_sz = 384u * 384u * 3u;
    char ppm_hdr[32];
    int ppm_hlen = snprintf(ppm_hdr, sizeof(ppm_hdr), "P6\n384 384\n255\n");
    uint8_t *ppm384 = (uint8_t *)malloc((size_t)ppm_hlen + rgb384_sz);
    assert(ppm384 != NULL);
    memcpy(ppm384, ppm_hdr, (size_t)ppm_hlen);
    for (size_t i = 0; i < rgb384_sz; i++) ppm384[(size_t)ppm_hlen + i] = (uint8_t)((i * 37u) & 0xFFu);
    TriPiMmEncodeResult r384;
    g_mock_vis_calls = 0;
    assert(tripi_mm_encode_image_bytes(mm, ppm384, (size_t)ppm_hlen + rgb384_sz, 0, 0, &r384, err, sizeof(err)) == 0);
    assert(r384.n_tokens == 64 && r384.n_tiles == 1 && r384.slice_rows == 0 && r384.slice_cols == 0);
    assert(r384.tile_grid_h[0] == 8 && r384.tile_grid_w[0] == 8 && g_mock_vis_calls == 1);
    assert(!r384.cache_hit);
    tripi_mm_encode_result_free(&r384);

    /* Repeat 384x384 -> cache hit with preserved tile metadata */
    assert(tripi_mm_encode_image_bytes(mm, ppm384, (size_t)ppm_hlen + rgb384_sz, 0, 0, &r384, err, sizeof(err)) == 0);
    assert(r384.cache_hit && r384.n_tokens == 64 && r384.n_tiles == 1 && g_mock_vis_calls == 1);
    assert(r384.tile_grid_h[0] == 8 && r384.tile_grid_w[0] == 8);
    tripi_mm_encode_result_free(&r384);
    free(ppm384);

    /* 512x512 RGB8 -> 448x448 overview + 2x1 616x336 slices -> 3 tiles, 196 tokens */
    uint8_t *rgb512 = (uint8_t *)malloc(512u * 512u * 3u);
    assert(rgb512 != NULL);
    for (size_t i = 0; i < 512u * 512u * 3u; i++) rgb512[i] = (uint8_t)((i * 53u) & 0xFFu);
    TriPiMmEncodeResult r512;
    g_mock_vis_calls = 0;
    assert(tripi_mm_encode_rgb8(mm, rgb512, 512, 512, 512 * 3, 0, 0, &r512, err, sizeof(err)) == 0);
    assert(r512.n_tokens == 196 && r512.n_tiles == 3 && r512.slice_rows == 2 && r512.slice_cols == 1);
    assert(r512.tile_tok_counts[0] == 64 && r512.tile_grid_h[0] == 8 && r512.tile_grid_w[0] == 8);
    assert(r512.tile_tok_counts[1] == 66 && r512.tile_grid_h[1] == 6 && r512.tile_grid_w[1] == 11);
    assert(r512.tile_tok_counts[2] == 66 && r512.tile_grid_h[2] == 6 && r512.tile_grid_w[2] == 11);
    assert(g_mock_vis_calls == 3);
    tripi_mm_encode_result_free(&r512);
    free(rgb512);
    tripi_mm_close(mm);

    /* Valid 4x with mm.0/mm.2 fallback */
    err[0] = '\0';
    mm = tripi_mm_open(p4, NULL, NULL, 0, NULL, 1, 0.0f, 1, 0, err, sizeof(err));
    assert(mm != NULL);
    tripi_mm_info(mm, &info);
    assert(info.arch == TRIPI_VIS_ARCH_MINICPMV47);
    assert(info.n_merge == 2);
    tripi_mm_close(mm);

    /* Fail closed: missing vit_merger ds_ffn_up */
    err[0] = '\0';
    mm = tripi_mm_open(pbad1, NULL, NULL, 0, NULL, 1, 0.0f, 1, 0, err, sizeof(err));
    assert(mm == NULL && err[0] != '\0');

    /* Fail closed: mismatched mm.down output dim */
    err[0] = '\0';
    mm = tripi_mm_open(pbad2, NULL, NULL, 0, NULL, 1, 0.0f, 1, 0, err, sizeof(err));
    assert(mm == NULL && err[0] != '\0');

    printf("  [PASS] test_mmproj_open_and_validate (16x, 4x mm.0/2, missing vit_merger, bad mm.down)\n");
}

/* ============================================================================
 * 4 & 5. Token Splicing + Exact Canvas M-RoPE Verification
 * ============================================================================ */
static void build_syn_tok_gguf(const char *path, int H) {
    /* Minimal GPT-2 byte-level vocabulary (single-byte normal tokens + MiniCPM-V-4.7 special tokens) */
    static const char *const vocab[] = {
        "<|im_start|>",   /* 0 */
        "u",              /* 1 */
        "Ċ",              /* 2 = '\n' in GPT-2 byte BPE */
        "<image_id>",     /* 3 */
        "0",              /* 4 */
        "1",              /* 5 */
        "</image_id>",    /* 6 */
        "<image>",        /* 7 */
        "<|image_pad|>",  /* 8 */
        "</image>",       /* 9 */
        "<slice>",        /* 10 */
        "</slice>",       /* 11 */
        "<|video_pad|>",  /* 12 */
        "A",              /* 13 */
        "B",              /* 14 */
        "a",              /* 15 */
        "<|im_end|>",     /* 16 */
        "<think>",        /* 17 */
        "</think>",       /* 18 */
    };
    static const int32_t ttypes[] = {
        3, 1, 1, 3, 1, 1, 3, 3, 3, 3, 3, 3, 3,
        1, 1, 1, 3, 3, 3
    };
    const size_t V = sizeof(vocab) / sizeof(vocab[0]);

    Buf kv = { 0 };
    uint64_t n_kv = 0;
    kv_str(&kv, "general.architecture", "qwen35"); n_kv++;
    kv_str(&kv, "tokenizer.ggml.model", "gpt2"); n_kv++;
    kv_str_arr(&kv, "tokenizer.ggml.tokens", vocab, V); n_kv++;
    kv_i32_arr(&kv, "tokenizer.ggml.token_type", ttypes, V); n_kv++;
    kv_u32(&kv, "tokenizer.ggml.eos_token_id", 16u); n_kv++;

    SynTensorList tl = { 0 };
    stl_add(&tl, "token_embd.weight", 2, (uint64_t)H, (uint64_t)V, 0, 0, 0.0f);
    for (size_t r = 0; r < V; r++) {
        for (int j = 0; j < H; j++) tl.items[0].f32[r * (size_t)H + (size_t)j] = (float)(r + 1u);
    }

    write_gguf_file(path, n_kv, &kv, &tl);
    free(kv.data);
    stl_free(&tl);
}

static void test_splice_and_canvas_mrope(const char *tmp_dir) {
    const int H = 16;
    char gpath[256];
    snprintf(gpath, sizeof(gpath), "%s/mc_tok.gguf", tmp_dir);
    build_syn_tok_gguf(gpath, H);

    TriPiGguf *g = tripi_gguf_open(gpath);
    assert(g != NULL);
    TriPiTokenizer *tok = tripi_tok_from_gguf(g);
    assert(tok != NULL);

    /* ---- Case A: 384x384 overview-only (8x8 = 64 visual tokens) ---- */
    {
        TriPiMmPrepared prep;
        memset(&prep, 0, sizeof(prep));
        prep.has_media = true;
        prep.vis_arch  = TRIPI_VIS_ARCH_MINICPMV47;
        prep.n_items   = 1;
        prep.proj_dim  = H;
        prep.n_vis_tokens = 64;
        snprintf(prep.markers[0], sizeof(prep.markers[0]), "<<<TRIPI_MM_ITEM_0>>>");
        prep.item_n_frames[0] = 1;
        prep.item_tok_counts[0][0] = 64;
        prep.item_slice_rows[0] = 0;
        prep.item_slice_cols[0] = 0;
        prep.item_n_tiles[0] = 1;
        prep.item_tile_tok_counts[0][0] = 64;
        prep.item_tile_grid_h[0][0] = 8;
        prep.item_tile_grid_w[0][0] = 8;
        prep.vis_embeds = (float *)malloc(64u * (size_t)H * sizeof(float));
        assert(prep.vis_embeds != NULL);
        for (int i = 0; i < 64 * H; i++) prep.vis_embeds[i] = 100.0f + (float)(i / H);

        /* Verify count_item_tokens matches spliced count: <image_id> 0 </image_id> <image> 64*pad </image> = 69 */
        int32_t item_cnt = tripi_mm_count_item_tokens(tok, &prep, 0, 0);
        assert(item_cnt == 69);

        const char *rendered =
            "<|im_start|>u\n<<<TRIPI_MM_ITEM_0>>>\n"
            "A<|im_end|>\n<|im_start|>a\n<think>\n\n</think>\n\n";
        int32_t *ids = NULL;
        float   *embs = NULL;
        int32_t  n_tok = 0;
        char     err[256] = { 0 };
        int rc = tripi_mm_splice_prompt("qwen35", g, tok, rendered, strlen(rendered),
                                        &prep, H, 1024, &ids, &embs, &n_tok, err, sizeof(err));
        assert(rc == 0);
        /* 3 prefix + 69 image + 1 '\n' + 1 'A' + 11 suffix = 85 tokens */
        assert(n_tok == 85);
        assert(ids[3] == 3 && ids[4] == 4 && ids[5] == 6 && ids[6] == 7);
        assert(ids[7] == 8 && ids[70] == 8 && ids[71] == 9 && ids[72] == 2 && ids[73] == 13);
        /* Verify soft visual embeddings spliced at indices 7..70 and text embeddings outside */
        assert(fabsf(embs[7 * H] - 100.0f) < 1e-6f);
        assert(fabsf(embs[70 * H] - 163.0f) < 1e-6f);
        assert(fabsf(embs[6 * H] - 8.0f) < 1e-6f);  /* token 7 (<image>) has row value 8.0 */
        assert(fabsf(embs[71 * H] - 10.0f) < 1e-6f); /* token 9 (</image>) has row value 10.0 */

        int32_t *mpos = NULL;
        int32_t  delta = 0;
        rc = tripi_mm_compute_canvas_mrope(tok, &prep, ids, n_tok, &mpos, &delta);
        assert(rc == 0 && mpos != NULL);
        const int32_t *pt = mpos;
        const int32_t *ph = mpos + n_tok;
        const int32_t *pw = mpos + 2 * n_tok;

        /* Exact match against PyTorch shapes_384_ref.json! */
        for (int i = 0; i <= 5; i++) assert(pt[i] == i && ph[i] == i && pw[i] == i);
        assert(pt[6] == 6 && ph[6] == 5 && pw[6] == 5);       /* <image> halo */
        assert(pt[7] == 6 && ph[7] == 6 && pw[7] == 6);       /* pad(0,0) */
        assert(pt[70] == 6 && ph[70] == 13 && pw[70] == 13);  /* pad(7,7) */
        assert(pt[71] == 6 && ph[71] == 14 && pw[71] == 14);  /* </image> far corner */
        assert(pt[72] == 6 && ph[72] == 6 && pw[72] == 6);    /* trailing \n inside frame span */
        assert(pt[73] == 15 && ph[73] == 15 && pw[73] == 15); /* "A" starts at 6+8+1 = 15 */
        assert(delta == -58);                                  /* Exact PyTorch rope_delta = -58! */

        free(mpos);
        free(ids);
        free(embs);
        free(prep.vis_embeds);
    }

    /* ---- Case B: 512x512 sliced (8x8 overview + 2x1 slices each 6x11=66 -> 196 visual tokens) ---- */
    {
        TriPiMmPrepared prep;
        memset(&prep, 0, sizeof(prep));
        prep.has_media = true;
        prep.vis_arch  = TRIPI_VIS_ARCH_MINICPMV47;
        prep.n_items   = 1;
        prep.proj_dim  = H;
        prep.n_vis_tokens = 196;
        snprintf(prep.markers[0], sizeof(prep.markers[0]), "<<<TRIPI_MM_ITEM_0>>>");
        prep.item_n_frames[0] = 1;
        prep.item_tok_counts[0][0] = 196;
        prep.item_slice_rows[0] = 2;
        prep.item_slice_cols[0] = 1;
        prep.item_n_tiles[0] = 3;
        prep.item_tile_tok_counts[0][0] = 64; prep.item_tile_grid_h[0][0] = 8; prep.item_tile_grid_w[0][0] = 8;
        prep.item_tile_tok_counts[0][1] = 66; prep.item_tile_grid_h[0][1] = 6; prep.item_tile_grid_w[0][1] = 11;
        prep.item_tile_tok_counts[0][2] = 66; prep.item_tile_grid_h[0][2] = 6; prep.item_tile_grid_w[0][2] = 11;
        prep.vis_embeds = (float *)calloc(196u * (size_t)H, sizeof(float));
        assert(prep.vis_embeds != NULL);

        /* 3 id + 1+64+1 overview + (1+66+1) + 1 '\n' + (1+66+1) = 206 tokens */
        assert(tripi_mm_count_item_tokens(tok, &prep, 0, 0) == 206);

        const char *rendered =
            "<|im_start|>u\n<<<TRIPI_MM_ITEM_0>>>\n"
            "A<|im_end|>\n<|im_start|>a\n<think>\n\n</think>\n\n";
        int32_t *ids = NULL;
        float   *embs = NULL;
        int32_t  n_tok = 0;
        char     err[256] = { 0 };
        int rc = tripi_mm_splice_prompt("qwen35", g, tok, rendered, strlen(rendered),
                                        &prep, H, 1024, &ids, &embs, &n_tok, err, sizeof(err));
        assert(rc == 0);
        assert(n_tok == 3 + 206 + 1 + 1 + 11);

        int32_t *mpos = NULL;
        int32_t  delta = 0;
        rc = tripi_mm_compute_canvas_mrope(tok, &prep, ids, n_tok, &mpos, &delta);
        assert(rc == 0 && mpos != NULL);
        const int32_t *pt = mpos;
        const int32_t *ph = mpos + n_tok;
        const int32_t *pw = mpos + 2 * n_tok;

        /* Exact match against PyTorch mascot_512_ref.json! */
        assert(pt[6] == 6 && ph[6] == 5 && pw[6] == 5);         /* <image> halo */
        assert(pt[7] == 6 && ph[7] == 6 && pw[7] == 6);         /* stretched thumb(0,0) */
        assert(pt[70] == 6 && ph[70] == 17 && pw[70] == 16);    /* stretched thumb(7,7) -> 6+11, 6+10 */
        assert(pt[71] == 6 && ph[71] == 18 && pw[71] == 17);    /* </image> -> 6+12, 6+11 */
        assert(pt[72] == 6 && ph[72] == 6 && pw[72] == 6);      /* slice0 <slice> */
        assert(pt[138] == 6 && ph[138] == 11 && pw[138] == 16); /* slice0 last pad */
        assert(pt[139] == 6 && ph[139] == 11 && pw[139] == 16); /* slice0 </slice> */
        assert(pt[140] == 6 && ph[140] == 11 && pw[140] == 17); /* inter-row \n right-edge pin */
        assert(pt[141] == 6 && ph[141] == 12 && pw[141] == 6);  /* slice1 <slice> */
        assert(pt[207] == 6 && ph[207] == 17 && pw[207] == 16); /* slice1 last pad */
        assert(pt[208] == 6 && ph[208] == 17 && pw[208] == 16); /* slice1 </slice> */
        assert(pt[209] == 6 && ph[209] == 6 && pw[209] == 6);   /* trailing \n inside frame span */
        assert(pt[210] == 19 && ph[210] == 19 && pw[210] == 19);/* "A" starts at 6+12+1 = 19 */
        assert(delta == -191);                                   /* Exact PyTorch rope_delta = -191! */

        free(mpos);
        free(ids);
        free(embs);
        free(prep.vis_embeds);
    }

    /* ---- Case C: Multi-image prompt (2 overview-only images) ---- */
    {
        TriPiMmPrepared prep;
        memset(&prep, 0, sizeof(prep));
        prep.has_media = true;
        prep.vis_arch  = TRIPI_VIS_ARCH_MINICPMV47;
        prep.n_items   = 2;
        prep.proj_dim  = H;
        prep.n_vis_tokens = 128;
        for (int m = 0; m < 2; m++) {
            snprintf(prep.markers[m], sizeof(prep.markers[m]), "<<<TRIPI_MM_ITEM_%d>>>", m);
            prep.item_n_frames[m] = 1;
            prep.item_tok_counts[m][0] = 64;
            prep.item_n_tiles[m] = 1;
            prep.item_tile_tok_counts[m][0] = 64;
            prep.item_tile_grid_h[m][0] = 8;
            prep.item_tile_grid_w[m][0] = 8;
        }
        prep.vis_embeds = (float *)calloc(128u * (size_t)H, sizeof(float));
        assert(prep.vis_embeds != NULL);

        const char *rendered = "<<<TRIPI_MM_ITEM_0>>>A<<<TRIPI_MM_ITEM_1>>>B";
        int32_t *ids = NULL;
        float   *embs = NULL;
        int32_t  n_tok = 0;
        char     err[256] = { 0 };
        int rc = tripi_mm_splice_prompt("qwen35", g, tok, rendered, strlen(rendered),
                                        &prep, H, 1024, &ids, &embs, &n_tok, err, sizeof(err));
        assert(rc == 0);
        assert(n_tok == 69 + 1 + 69 + 1);
        /* First image has id "0" (tok 4), second image has id "1" (tok 5) */
        assert(ids[0] == 3 && ids[1] == 4 && ids[2] == 6);
        assert(ids[70] == 3 && ids[71] == 5 && ids[72] == 6);

        int32_t *mpos = NULL;
        int32_t  delta = 0;
        rc = tripi_mm_compute_canvas_mrope(tok, &prep, ids, n_tok, &mpos, &delta);
        assert(rc == 0 && mpos != NULL);
        /* Image 0: origin=3, canvas=8x8 -> next pos 3+8+1=12; "A" -> 12; <image_id>1</image_id> -> 13,14,15;
         * Image 1: origin=16, canvas=8x8 -> next pos 16+8+1=25; "B" -> 25; max_p=25 -> delta=25+1-140=-114 */
        assert(mpos[69] == 12);
        assert(mpos[139] == 25);
        assert(delta == 25 + 1 - n_tok);

        free(mpos);
        free(ids);
        free(embs);
        free(prep.vis_embeds);
    }

    tripi_tok_free(tok);
    tripi_gguf_close(g);
    printf("  [PASS] test_splice_and_canvas_mrope (384 delta=-58, 512 delta=-191, multi-image)\n");
}

/* ============================================================================
 * 6. TNPU0002 dense-q8 Container Validation (H=1024, FF=3584, ff_npu=3584)
 * ============================================================================ */
static void test_npu_dense_q8_validator(void) {
    /* Minimal valid TNPU0002 buffer with fmt = TRIPI_NPU_DENSE_FMT_Q8 and ff_npu=3584 (3584%48==32) */
    TriPiDenseBundleHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, TRIPI_NPU_DENSE_MAGIC, 8);
    h.version      = 1u;
    h.header_bytes = sizeof(TriPiDenseBundleHeader);
    h.nl           = 24;
    h.H            = 1024;
    h.FF           = 3584;
    h.ff_npu       = 3584;
    h.attn_npu     = 2048;
    h.wo_npu       = 1024;
    h.wo_k         = 2048;
    h.fmt          = TRIPI_NPU_DENSE_FMT_Q8;
    h.wo_min_m     = 1;
    h.flags        = TRIPI_NPU_DENSE_FLAG_SWIGLU_UPJ_V2;
    h.S_gu         = 4096;
    h.S_dn         = 4096;
    h.S_ap         = 4096;
    h.S_wo         = 4096;
    h.off_gu       = 0;
    h.off_dn       = 8192;
    h.off_ap       = 12288;
    h.off_wo       = 16384;
    h.pack_bytes   = 20480;
    h.n_bufs       = 2;
    h.n_relocs     = 0;
    h.n_geoms      = 1;
    h.n_graphs     = 1;
    h.n_jobs       = 1;
    h.bid_gm       = -1;
    h.bid_h_in     = 0;
    h.preload_tcb_bid = -1;

    TriPiNpuBufDesc bufs[2];
    memset(bufs, 0, sizeof(bufs));
    bufs[0].nbytes = 4096; /* h_in + y_out */
    bufs[1].nbytes = 4096; /* TCB buffer */
    bufs[1].init_len = 512;
    bufs[1].init_off = 0;

    TriPiDenseGeomDesc geom;
    memset(&geom, 0, sizeof(geom));
    geom.real_m     = 1;
    geom.phys_m     = 1;
    geom.nrb        = 1;
    geom.attn_npu_m = 2048;
    geom.wo_enabled = 1;
    geom.bid_y_out  = 0;
    geom.bid_a_out  = 0;
    geom.bid_wo_out = 0;

    TriPiDenseGraphDesc gr;
    memset(&gr, 0, sizeof(gr));
    gr.phase     = TRIPI_NPU_DENSE_PHASE_FFN;
    gr.par       = 0;
    gr.real_m    = 1;
    gr.job_first = 0;
    gr.n_jobs    = 1;

    TriPiNpuJobDesc job;
    memset(&job, 0, sizeof(job));
    job.tcb_bid = 1;
    job.tcb_off = 0;
    job.ntasks  = 1;

    uint64_t cur = sizeof(h);
    h.off_bufs   = cur; cur += sizeof(bufs);
    h.off_relocs = cur;
    h.off_geoms  = cur; cur += sizeof(geom);
    h.off_graphs = cur; cur += sizeof(gr);
    h.off_jobs   = cur; cur += sizeof(job);
    h.off_payload = cur;
    size_t total = (size_t)cur + 512u;

    uint8_t *blob = (uint8_t *)calloc(1u, total);
    assert(blob != NULL);
    memcpy(blob, &h, sizeof(h));
    memcpy(blob + h.off_bufs, bufs, sizeof(bufs));
    memcpy(blob + h.off_geoms, &geom, sizeof(geom));
    memcpy(blob + h.off_graphs, &gr, sizeof(gr));
    memcpy(blob + h.off_jobs, &job, sizeof(job));

    TriPiDenseBundleHeader parsed;
    char err[256] = { 0 };
    int rc = tripi_npu_dense_validate_buffer(blob, total, &parsed, err, sizeof(err));
    assert(rc == 0);
    assert(parsed.fmt == TRIPI_NPU_DENSE_FMT_Q8);
    assert(parsed.ff_npu == 3584 && parsed.attn_npu == 2048);

    /* Reject stale bundle missing SWIGLU_UPJ_V2 when ff_npu % 48 != 0 */
    TriPiDenseBundleHeader bad_flags = h;
    bad_flags.flags = 0;
    memcpy(blob, &bad_flags, sizeof(bad_flags));
    rc = tripi_npu_dense_validate_buffer(blob, total, NULL, err, sizeof(err));
    assert(rc == -5);

    /* Reject unknown fmt code */
    TriPiDenseBundleHeader bad_fmt = h;
    bad_fmt.fmt = 99;
    memcpy(blob, &bad_fmt, sizeof(bad_fmt));
    rc = tripi_npu_dense_validate_buffer(blob, total, NULL, err, sizeof(err));
    assert(rc == -4);

    free(blob);
    printf("  [PASS] test_npu_dense_q8_validator (TNPU0002 Q8 accept, stale-flags/bad-fmt reject)\n");
}

int main(void) {
    char tmp_dir[] = "/tmp/tripi_minicpmv47_unit_XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);

    printf("Running MiniCPM-V-4.7-1B portable host unit tests...\n");
    test_abi_and_constants();
    test_minicpmv47_slice_plan();
    test_mmproj_open_and_validate(tmp_dir);
    test_splice_and_canvas_mrope(tmp_dir);
    test_npu_dense_q8_validator();

    /* Clean temporary files */
    char cmd[512];
    const char *files[] = { "mc_16x.gguf", "mc_4x.gguf", "mc_bad_vm.gguf", "mc_bad_mm.gguf", "mc_tok.gguf" };
    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
        snprintf(cmd, sizeof(cmd), "%s/%s", tmp_dir, files[i]);
        unlink(cmd);
    }
    rmdir(tmp_dir);

    printf("ALL MiniCPM-V-4.7-1B host unit tests PASSED.\n");
    return 0;
}
