/*
 * test_gemma4_vit_opt_unit.c - Host unit & parity tests for Gemma-4 multi-slot
 *                              batch optimizations, incremental dirty-row KV save,
 *                              exact shared-prefix skip, batched PLE/HEAD, GPU head
 *                              accounting, and Zhouyi V3 OpenCL C kernel emitters.
 *
 * Links directly against real production csrc/tripi_gemma4.c, csrc/tripi_g4_kernels.c,
 * csrc/tripi_executor.c, csrc/tripi_gguf.c, csrc/tripi_json.c, csrc/tripi_mkkv.c,
 * and csrc/tripi_paths.c with an exact stateful in-memory mock NPU/CIX engine so all
 * real production code paths run under ASan+UBSan+LSan and TSan.
 */
#define _GNU_SOURCE
#undef NDEBUG

#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tripi_backend_bind.h"
#include "tripi_g4_kernels.h"
#include "tripi_gemma4.h"
#include "tripi_gguf.h"
#include "tripi_mkkv.h"
#include "tripi_npu.h"
#include "tripi_v4_families.h"

/* ============================================================================
 * Portable Float16 Helpers (for exact mock NPU KV rows & MKKV compatibility)
 * ============================================================================ */
static uint16_t f32_to_f16_rne(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t  e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t rm = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
    if (rm == 0x400u) { rm = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7C00u); }
    return (uint16_t)(s | ((uint32_t)e << 10) | rm);
}

static float f16_to_f32_ref(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static void *test_aligned64_calloc(size_t nbytes) {
    if (nbytes == 0) nbytes = 64;
    size_t a = (nbytes + 63u) & ~(size_t)63u;
    void *p = NULL;
    int rc = posix_memalign(&p, 64, a);
    assert(rc == 0 && p != NULL);
    memset(p, 0, a);
    return p;
}

/* ============================================================================
 * Minimal Portable Stubs for V4 Dequant & V3 Compiler/SB (used by kernels/g4)
 * ============================================================================ */
int tripi_v4_row_type_supported(int ggml_type, int K) {
    return ((ggml_type == 0 || ggml_type == 8) && K > 0 && (K % 32) == 0) ? 1 : 0;
}

void tripi_v4_dequant_rows_f32(TriPiRuntime *rt, const uint8_t *src, int ggml_type,
                               const int32_t *row_ids, int n_rows, int K, float *out_f32) {
    (void)rt;
    if (ggml_type == 0) {
        const float *fsrc = (const float *)src;
        for (int r = 0; r < n_rows; r++) {
            int id = row_ids ? row_ids[r] : r;
            memcpy(out_f32 + (size_t)r * (size_t)K, fsrc + (size_t)id * (size_t)K, (size_t)K * sizeof(float));
        }
        return;
    }
    assert(ggml_type == 8);
    const size_t rb = (size_t)(K / 32) * 34u;
    for (int r = 0; r < n_rows; r++) {
        int id = row_ids ? row_ids[r] : r;
        const uint8_t *row = src + (size_t)id * rb;
        float *dst = out_f32 + (size_t)r * (size_t)K;
        for (int b = 0; b < K / 32; b++) {
            uint16_t sh = 0;
            memcpy(&sh, row + (size_t)b * 34u, 2);
            float sc = f16_to_f32_ref(sh);
            const int8_t *qs = (const int8_t *)(row + (size_t)b * 34u + 2u);
            for (int j = 0; j < 32; j++) dst[b * 32 + j] = (float)qs[j] * sc;
        }
    }
}

int tripi_v4_dequant_rows_to_q8(TriPiRuntime *rt, const uint8_t *src, int ggml_type,
                                const int32_t *row_ids, int n_rows, int K,
                                int8_t *out_wq, uint16_t *out_ws) {
    float *tmp = (float *)malloc((size_t)n_rows * (size_t)K * sizeof(float));
    if (!tmp) return -1;
    tripi_v4_dequant_rows_f32(rt, src, ggml_type, row_ids, n_rows, K, tmp);
    for (int r = 0; r < n_rows; r++) {
        for (int b = 0; b < K / 32; b++) {
            const float *xb = tmp + (size_t)r * (size_t)K + (size_t)b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(xb[j]);
                if (a > amax) amax = a;
            }
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            out_ws[(size_t)r * (size_t)(K / 32) + (size_t)b] = f32_to_f16_rne(sc);
            int8_t *qb = out_wq + (size_t)r * (size_t)K + (size_t)b * 32u;
            for (int j = 0; j < 32; j++) {
                int qi = (int)lrintf(xb[j] * inv);
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                qb[j] = (int8_t)qi;
            }
        }
    }
    free(tmp);
    return 0;
}

/* Captured OpenCL C source from tripi_g4_kernels.c */
static char   *g_captured_cl   = NULL;
static size_t  g_captured_len  = 0;
static int     g_last_ndesc    = 0;
static TriPiV3DescSpec g_last_descs[32];

void tripi_v3_sb_init(TriPiV3Sb *sb, size_t init_cap) {
    sb->cap = init_cap > 256 ? init_cap : 256;
    sb->data = (char *)malloc(sb->cap);
    assert(sb->data != NULL);
    sb->data[0] = '\0';
    sb->len = 0;
    sb->oom = false;
}

void tripi_v3_sb_free(TriPiV3Sb *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
}

static void sb_grow(TriPiV3Sb *sb, size_t add) {
    if (sb->len + add + 1 <= sb->cap) return;
    size_t ncap = sb->cap * 2;
    while (ncap < sb->len + add + 1) ncap *= 2;
    char *nd = (char *)realloc(sb->data, ncap);
    assert(nd != NULL);
    sb->data = nd;
    sb->cap = ncap;
}

void tripi_v3_sb_puts(TriPiV3Sb *sb, const char *s) {
    size_t l = strlen(s);
    sb_grow(sb, l);
    memcpy(sb->data + sb->len, s, l + 1);
    sb->len += l;
}

void tripi_v3_sb_printf(TriPiV3Sb *sb, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    assert(n >= 0);
    sb_grow(sb, (size_t)n);
    vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap2);
    va_end(ap2);
    sb->len += (size_t)n;
}

int tripi_v3_desc_slots(const TriPiV3DescSpec *specs, int n_specs,
                        uint8_t **out_buf, size_t *out_bytes) {
    if (!specs || n_specs <= 0 || !out_buf || !out_bytes) return -1;
    g_last_ndesc = n_specs;
    for (int i = 0; i < n_specs && i < 32; i++) g_last_descs[i] = specs[i];
    *out_bytes = (size_t)n_specs * 64u;
    *out_buf = (uint8_t *)calloc((size_t)n_specs, 64u);
    return *out_buf ? 0 : -1;
}

int tripi_v3_compile_cl(const char *cl_src, TriPiV3Image *out_img, char *err_buf, size_t err_cap) {
    (void)err_buf;
    (void)err_cap;
    free(g_captured_cl);
    g_captured_len = strlen(cl_src);
    g_captured_cl = (char *)malloc(g_captured_len + 1u);
    assert(g_captured_cl != NULL);
    memcpy(g_captured_cl, cl_src, g_captured_len + 1u);
    if (out_img) {
        memset(out_img, 0, sizeof(*out_img));
        out_img->text = (uint8_t *)calloc(1, 16);
        out_img->text_len = 16;
    }
    return 0;
}

void tripi_v3_image_free(TriPiV3Image *img) {
    if (!img) return;
    free(img->text);
    free(img->rodata);
    memset(img, 0, sizeof(*img));
}

/* ============================================================================
 * Exact Stateful Mock Zhouyi V3 NPU + Mock CIX Ops for Gemma-4 Runner Tests
 * ============================================================================ */
typedef struct {
    int      nl;
    int      own_lim;
    int      H;
    int      PLE;
    int      vocab;
    int      nkv;
    int      hd_swa;
    int      hd_glob;
    int      local_ring;
    int      global_ring;
    int      global_sinks;
    int      global_win;
    int      ple_rows;
    bool     split_head;
    bool     force_gpu_head_fault;
    const float *emb_f32;
    const float *out_norm_f32;
} MockG4Cfg;

static MockG4Cfg g_mock_cfg;

/* Telemetry counters (atomic so parallel KV transfer under TSan is race-free!) */
static _Atomic uint64_t g_cnt_inval_bytes    = 0;
static _Atomic uint64_t g_cnt_clean_bytes    = 0;
static _Atomic uint64_t g_cnt_kv_inval_bytes = 0;
static _Atomic uint64_t g_cnt_kv_clean_bytes = 0;
static _Atomic uint64_t g_cnt_ple_calls      = 0;
static _Atomic uint64_t g_cnt_body_calls     = 0;
static _Atomic uint64_t g_cnt_head_calls     = 0;
static _Atomic uint64_t g_cnt_head_m4        = 0;
static _Atomic uint64_t g_cnt_ple_m4         = 0;

typedef struct { uintptr_t lo; uintptr_t hi; } MockAddrRange;
static MockAddrRange g_kv_ranges[TRIPI_NPU_G4_MAX_KV_LAYERS * 2];
static int           g_n_kv_ranges = 0;

static bool mock_is_kv_ptr(const void *ptr) {
    uintptr_t a = (uintptr_t)ptr;
    for (int i = 0; i < g_n_kv_ranges; i++) {
        if (a >= g_kv_ranges[i].lo && a < g_kv_ranges[i].hi) return true;
    }
    return false;
}

static void mock_reset_counters(void) {
    atomic_store(&g_cnt_inval_bytes,    0);
    atomic_store(&g_cnt_clean_bytes,    0);
    atomic_store(&g_cnt_kv_inval_bytes, 0);
    atomic_store(&g_cnt_kv_clean_bytes, 0);
    atomic_store(&g_cnt_ple_calls,      0);
    atomic_store(&g_cnt_body_calls,     0);
    atomic_store(&g_cnt_head_calls,     0);
    atomic_store(&g_cnt_head_m4,        0);
    atomic_store(&g_cnt_ple_m4,         0);
}

struct TriPiNpuGemma4 {
    TriPiNpuG4Info info;
    int32_t        kv_min_pos[TRIPI_NPU_G4_MAX_KV_LAYERS];
    int32_t        rope_shift;
    int32_t        doc_bias_len;
    uint64_t       jobs;
    bool           quarantined;
    TriPiG4ChainStepDesc head_steps[13];
};

static int32_t mock_kv_row(int32_t pos, int32_t ring, int32_t sink) {
    if (sink > 0 && sink < ring) {
        if (pos < sink) return pos;
        return sink + (pos - sink) % (ring - sink);
    }
    return pos % ring;
}

static bool mock_is_swa(const TriPiNpuG4Info *in, int l) {
    return ((in->swa_mask >> l) & 1ULL) != 0ULL;
}

TriPiNpuGemma4 *tripi_npu_g4_open_file(const char *npu_cache_dir, const char *bundle_name,
                                       char *err_buf, size_t err_cap) {
    (void)npu_cache_dir;
    (void)bundle_name;
    (void)err_buf;
    (void)err_cap;
    TriPiNpuGemma4 *n = (TriPiNpuGemma4 *)calloc(1, sizeof(TriPiNpuGemma4));
    assert(n != NULL);
    TriPiNpuG4Info *in = &n->info;
    in->nl                  = g_mock_cfg.nl;
    in->H                   = g_mock_cfg.H;
    in->PLE                 = g_mock_cfg.PLE;
    in->vocab               = g_mock_cfg.vocab;
    in->kv_is_f16           = 1;
    in->NH                  = 4;
    in->NKV                 = g_mock_cfg.nkv;
    in->FF                  = g_mock_cfg.H * 2;
    in->own_lim             = g_mock_cfg.own_lim;
    in->swa_stride          = 4;
    in->w_swa               = g_mock_cfg.local_ring - 4;
    in->hd_swa              = g_mock_cfg.hd_swa;
    in->hd_glob             = g_mock_cfg.hd_glob;
    in->max_ctx             = g_mock_cfg.global_ring;
    in->final_logit_softcap = 30.0f;
    /* Layer 3 (index 3) is global; layers 0,1,2 are SWA; remaining layers share KV */
    in->swa_mask = 0ULL;
    for (int l = 0; l < in->nl; l++) {
        if ((l % 4) != 3) in->swa_mask |= (1ULL << l);
    }
    in->global_kv_window = g_mock_cfg.global_win;
    in->global_kv_sinks  = g_mock_cfg.global_sinks;
    in->local_kv_ring    = g_mock_cfg.local_ring;
    in->global_kv_ring   = g_mock_cfg.global_ring;
    in->n_kv_layers      = in->own_lim;
    in->n_aux_layers     = 2;
    in->aux_layers[0]    = 1;
    in->aux_layers[1]    = in->nl - 1;
    in->tmax_rope        = 4096;
    in->max_m            = 12;
    in->ple_rows         = g_mock_cfg.ple_rows;
    in->is_split         = g_mock_cfg.split_head ? 1 : 0;
    in->head_n_npu       = g_mock_cfg.split_head ? (in->vocab / 2) : in->vocab;
    in->rope_theta_local  = 10000.0f;
    in->rope_theta_global = 1000000.0f;

    in->va_x_in      = test_aligned64_calloc(48u * (size_t)in->H * sizeof(float));
    in->va_ple_in    = test_aligned64_calloc((size_t)in->nl * (size_t)in->ple_rows * (size_t)in->PLE * sizeof(float));
    in->va_ple_tok   = test_aligned64_calloc(48u * (size_t)in->nl * (size_t)in->PLE * sizeof(float));
    in->va_posb      = test_aligned64_calloc((size_t)(TRIPI_NPU_G4_POSB_WORDS + in->global_kv_ring) * sizeof(int32_t));
    in->va_h_out     = test_aligned64_calloc(48u * (size_t)in->H * sizeof(float));
    in->va_x_l14     = test_aligned64_calloc(48u * (size_t)in->H * sizeof(float));
    in->va_req_lines = test_aligned64_calloc(12u * 64u);
    in->va_ack_word  = test_aligned64_calloc(64u);
    in->va_head_out  = test_aligned64_calloc(12u * 12u * 4u * sizeof(float));
    for (int a = 0; a < in->n_aux_layers; a++) {
        in->va_aux[a] = test_aligned64_calloc(48u * (size_t)in->H * sizeof(float));
    }
    g_n_kv_ranges = 0;
    for (int l = 0; l < in->own_lim; l++) {
        bool swa = mock_is_swa(in, l);
        int ring = swa ? in->local_kv_ring : in->global_kv_ring;
        int hd   = swa ? in->hd_swa : in->hd_glob;
        size_t bytes = (size_t)ring * (size_t)in->NKV * (size_t)hd * sizeof(uint16_t);
        in->va_kv_k[l] = test_aligned64_calloc(bytes);
        in->va_kv_v[l] = test_aligned64_calloc(bytes);
        g_kv_ranges[g_n_kv_ranges++] = (MockAddrRange){ (uintptr_t)in->va_kv_k[l], (uintptr_t)in->va_kv_k[l] + bytes };
        g_kv_ranges[g_n_kv_ranges++] = (MockAddrRange){ (uintptr_t)in->va_kv_v[l], (uintptr_t)in->va_kv_v[l] + bytes };
    }

    for (int m = 1; m <= 12; m++) {
        memset(&n->head_steps[m], 0, sizeof(n->head_steps[m]));
        n->head_steps[m].kind = 7;
        n->head_steps[m].fmt  = 0;
        n->head_steps[m].K    = in->H;
        n->head_steps[m].n0   = in->head_n_npu;
        n->head_steps[m].N_cpu = in->vocab - in->head_n_npu;
        n->head_steps[m].gpu_n0 = 0;
        n->head_steps[m].gpu_N  = 0;
    }
    return n;
}

TriPiNpuGemma4 *tripi_npu_g4_open(const char *dir, char *e, size_t c) {
    return tripi_npu_g4_open_file(dir, "tripi_gemma4.tnpu", e, c);
}

void tripi_npu_g4_close(TriPiNpuGemma4 *n) {
    if (!n) return;
    free(n->info.va_x_in);
    free(n->info.va_ple_in);
    free(n->info.va_ple_tok);
    free(n->info.va_posb);
    free(n->info.va_h_out);
    free(n->info.va_x_l14);
    free(n->info.va_req_lines);
    free(n->info.va_ack_word);
    free(n->info.va_head_out);
    for (int a = 0; a < n->info.n_aux_layers; a++) free(n->info.va_aux[a]);
    for (int l = 0; l < n->info.own_lim; l++) {
        free(n->info.va_kv_k[l]);
        free(n->info.va_kv_v[l]);
    }
    free(n);
}

void tripi_npu_g4_info(const TriPiNpuGemma4 *n, TriPiNpuG4Info *out) { *out = n->info; }
void tripi_npu_g4_stats(const TriPiNpuGemma4 *n, TriPiNpuMoeStats *out) {
    memset(out, 0, sizeof(*out));
    out->jobs_submitted = n->jobs;
    out->jobs_completed = n->jobs;
}
void tripi_npu_g4_reset_stats(TriPiNpuGemma4 *n) { n->jobs = 0; }
int tripi_npu_g4_has_graph(const TriPiNpuGemma4 *n, int kind, int real_m) {
    (void)n;
    if (kind == TRIPI_G4_GRAPH_CONT_L14_34) return real_m == 1;
    if (kind == TRIPI_G4_GRAPH_HEAD)        return (real_m == 1 || real_m == 4 || real_m == 8 || real_m == 12);
    return (real_m == 1 || real_m == 4 || real_m == 8 || real_m == 12);
}
int tripi_npu_g4_get_chain_steps(const TriPiNpuGemma4 *n, int kind, int real_m,
                                 const TriPiG4ChainStepDesc **out_steps) {
    if (kind == TRIPI_G4_GRAPH_HEAD && n->info.is_split && real_m >= 1 && real_m <= 12) {
        *out_steps = &n->head_steps[real_m];
        return 1;
    }
    *out_steps = NULL;
    return 0;
}
void *tripi_npu_g4_buf_va(const TriPiNpuGemma4 *n, int32_t bid, uint64_t *out_bytes) {
    (void)n; (void)bid;
    if (out_bytes) *out_bytes = 0;
    return NULL;
}
int tripi_npu_g4_is_quarantined(const TriPiNpuGemma4 *n) { return n->quarantined ? 1 : 0; }
int tripi_npu_g4_last_error(const TriPiNpuGemma4 *n) { return n->quarantined ? -1 : 0; }
int tripi_npu_g4_has_kv_min_pos(const TriPiNpuGemma4 *n) { (void)n; return 1; }
void tripi_npu_g4_set_kv_min_pos(TriPiNpuGemma4 *n, const int32_t *kv_min_pos, int n_layers) {
    for (int l = 0; l < n_layers && l < TRIPI_NPU_G4_MAX_KV_LAYERS; l++) {
        n->kv_min_pos[l] = kv_min_pos[l];
    }
}
int tripi_npu_g4_has_attn_sculpt(const TriPiNpuGemma4 *n) { (void)n; return 1; }
int tripi_npu_g4_set_attn_sculpt(TriPiNpuGemma4 *n, int32_t rope_shift,
                                 const float *doc_bias, int32_t doc_bias_len) {
    (void)doc_bias;
    n->rope_shift = rope_shift;
    n->doc_bias_len = doc_bias_len;
    return 0;
}
void tripi_npu_g4_clear_attn_sculpt(TriPiNpuGemma4 *n) {
    n->rope_shift = 0;
    n->doc_bias_len = 0;
}

static void mock_compute_rmsnorm(const float *x, const float *w, int H, float *out) {
    float ss = 0.0f;
    for (int i = 0; i < H; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)H + 1e-6f);
    for (int i = 0; i < H; i++) out[i] = x[i] * inv * w[i];
}

int tripi_npu_g4_run_graph(TriPiNpuGemma4 *n, int kind, int real_m,
                           uint32_t pos, uint32_t seq_len, uint32_t kv_ring_pos,
                           const uint8_t *block_mask_opt, size_t block_mask_bytes,
                           double *out_exec_s) {
    (void)seq_len; (void)kv_ring_pos; (void)block_mask_opt; (void)block_mask_bytes;
    if (out_exec_s) *out_exec_s = 0.0001;
    n->jobs++;

    const TriPiNpuG4Info *in = &n->info;
    const int H = in->H, PLE = in->PLE, NL = in->nl;
    float *va_x   = (float *)in->va_x_in;
    float *va_ple = (float *)in->va_ple_in;
    float *va_pt  = (float *)in->va_ple_tok;
    float *va_h   = (float *)in->va_h_out;
    float *va_xl  = (float *)in->va_x_l14;

    if (kind == TRIPI_G4_GRAPH_PLE || kind == TRIPI_G4_GRAPH_PLE_KV) {
        atomic_fetch_add(&g_cnt_ple_calls, 1);
        if (real_m >= 4) atomic_fetch_add(&g_cnt_ple_m4, 1);
        int lim = (kind == TRIPI_G4_GRAPH_PLE_KV) ? in->own_lim : NL;
        for (int l = 0; l < lim; l++) {
            for (int r = 0; r < real_m; r++) {
                const float *xr  = va_x + (size_t)r * (size_t)H;
                const float *ptr = va_pt + ((size_t)r * (size_t)NL + (size_t)l) * (size_t)PLE;
                float *dst       = va_ple + ((size_t)l * (size_t)in->ple_rows + (size_t)r) * (size_t)PLE;
                for (int j = 0; j < PLE; j++) {
                    dst[j] = 0.5f * (ptr[j] + xr[(j + l * 7) % H] * 0.25f);
                }
            }
        }
        return 0;
    }

    if (kind == TRIPI_G4_GRAPH_FULL_35L || kind == TRIPI_G4_GRAPH_KV_ONLY_15L || kind == TRIPI_G4_GRAPH_CONT_L14_34) {
        atomic_fetch_add(&g_cnt_body_calls, 1);
        int l_start = (kind == TRIPI_G4_GRAPH_CONT_L14_34) ? (in->own_lim - 1) : 0;
        int l_end   = (kind == TRIPI_G4_GRAPH_KV_ONLY_15L) ? in->own_lim : NL;

        float *cur = (float *)malloc((size_t)real_m * (size_t)H * sizeof(float));
        assert(cur != NULL);
        memcpy(cur, va_x, (size_t)real_m * (size_t)H * sizeof(float));

        /* Emulate NPU ping-pong clobbering of va_x_in (just like real TNPU0003!). */
        if (kind == TRIPI_G4_GRAPH_FULL_35L) {
            for (int i = 0; i < real_m * H; i++) va_x[i] = -999.0f;
        }

        for (int l = l_start; l < l_end; l++) {
            bool is_owner = (l < in->own_lim);
            int src_l = is_owner ? l : (mock_is_swa(in, l) ? (in->own_lim - 2) : (in->own_lim - 1));
            bool swa  = mock_is_swa(in, src_l);
            int ring  = swa ? in->local_kv_ring : in->global_kv_ring;
            int sink  = swa ? 0 : in->global_kv_sinks;
            int hd    = swa ? in->hd_swa : in->hd_glob;
            uint16_t *kc = (uint16_t *)in->va_kv_k[src_l];
            uint16_t *vc = (uint16_t *)in->va_kv_v[src_l];

            /* Write K/V for ALL real_m rows (including padding!) unless CONT skipping KV write */
            if (is_owner && !(kind == TRIPI_G4_GRAPH_CONT_L14_34 && l == in->own_lim - 1)) {
                for (int r = 0; r < real_m; r++) {
                    int32_t kv_p = (int32_t)pos + r;
                    int32_t row  = mock_kv_row(kv_p, ring, sink);
                    uint16_t *kr = kc + (size_t)row * (size_t)in->NKV * (size_t)hd;
                    uint16_t *vr = vc + (size_t)row * (size_t)in->NKV * (size_t)hd;
                    const float *xr = cur + (size_t)r * (size_t)H;
                    float pos_phase = sinf((float)(kv_p + 1) * 0.13f + (float)(l + 1) * 0.37f);
                    for (int h = 0; h < in->NKV; h++) {
                        for (int d = 0; d < hd; d++) {
                            float kv = xr[(d + h * 11 + l * 3) % H] * 0.5f + pos_phase * 0.1f;
                            float vv = xr[(d + h * 17 + l * 5 + 1) % H] * 0.5f - pos_phase * 0.05f;
                            kr[h * hd + d] = f32_to_f16_rne(kv);
                            vr[h * hd + d] = f32_to_f16_rne(vv);
                        }
                    }
                }
            }

            if (kind == TRIPI_G4_GRAPH_KV_ONLY_15L && l == in->own_lim - 1) {
                break;
            }

            /* Attend strictly over visible history [lo .. pos+r] + combine PLE[l, r] */
            for (int r = 0; r < real_m; r++) {
                int32_t cur_p = (int32_t)pos + r;
                int32_t lo = 0;
                if (swa) {
                    lo = (cur_p >= in->w_swa) ? (cur_p - in->w_swa + 1) : 0;
                } else if (cur_p >= in->global_kv_window) {
                    lo = cur_p - (in->global_kv_window - in->global_kv_sinks) + 1;
                }
                int32_t minp = n->kv_min_pos[src_l];
                if (minp > lo) lo = minp;

                double acc_k = 0.0, acc_v = 0.0;
                int cnt = 0;
                /* Include permanent global sinks [minp .. sink) when window passed sink */
                if (!swa && sink > 0 && lo > sink && minp < sink) {
                    for (int32_t t = minp; t < sink; t++) {
                        int32_t row = mock_kv_row(t, ring, sink);
                        const uint16_t *kr = kc + (size_t)row * (size_t)in->NKV * (size_t)hd;
                        const uint16_t *vr = vc + (size_t)row * (size_t)in->NKV * (size_t)hd;
                        double w = 1.0 / (double)(1 + (cur_p - t));
                        acc_k += (double)f16_to_f32_ref(kr[cnt % hd]) * w;
                        acc_v += (double)f16_to_f32_ref(vr[(cnt + 3) % hd]) * w;
                        cnt++;
                    }
                }
                for (int32_t t = lo; t <= cur_p; t++) {
                    int32_t row = mock_kv_row(t, ring, sink);
                    const uint16_t *kr = kc + (size_t)row * (size_t)in->NKV * (size_t)hd;
                    const uint16_t *vr = vc + (size_t)row * (size_t)in->NKV * (size_t)hd;
                    double w = 1.0 / (double)(1 + (cur_p - t));
                    acc_k += (double)f16_to_f32_ref(kr[(t + l) % hd]) * w;
                    acc_v += (double)f16_to_f32_ref(vr[(t * 3 + l) % hd]) * w;
                    cnt++;
                }

                const float *ple_r = va_ple + ((size_t)l * (size_t)in->ple_rows + (size_t)r) * (size_t)PLE;
                float *xr = cur + (size_t)r * (size_t)H;
                float mix_k = (float)acc_k * 0.125f;
                float mix_v = (float)acc_v * 0.125f;
                for (int j = 0; j < H; j++) {
                    float pv = ple_r[j % PLE] * 0.2f;
                    xr[j] = xr[j] * 0.7f + ((j & 1) ? mix_v : mix_k) + pv;
                }
            }

            if (kind == TRIPI_G4_GRAPH_KV_ONLY_15L && l == in->own_lim - 2) {
                memcpy(va_xl, cur, (size_t)real_m * (size_t)H * sizeof(float));
            }
            if (kind == TRIPI_G4_GRAPH_FULL_35L) {
                for (int a = 0; a < in->n_aux_layers; a++) {
                    if (in->aux_layers[a] == l) {
                        memcpy(in->va_aux[a], cur, (size_t)real_m * (size_t)H * sizeof(float));
                    }
                }
            }
        }
        if (kind != TRIPI_G4_GRAPH_KV_ONLY_15L) {
            memcpy(va_h, cur, (size_t)real_m * (size_t)H * sizeof(float));
        }
        free(cur);
        return 0;
    }

    if (kind == TRIPI_G4_GRAPH_HEAD) {
        atomic_fetch_add(&g_cnt_head_calls, 1);
        if (real_m >= 4) atomic_fetch_add(&g_cnt_head_m4, 1);
        float *ho = (float *)in->va_head_out;
        int n_npu = in->head_n_npu;
        float *hn = (float *)malloc((size_t)H * sizeof(float));
        assert(hn != NULL);
        for (int m = 0; m < real_m; m++) {
            mock_compute_rmsnorm(va_h + (size_t)m * (size_t)H, g_mock_cfg.out_norm_f32, H, hn);
            for (int t = 0; t < 12; t++) {
                int v0 = (t * n_npu) / 12;
                int v1 = ((t + 1) * n_npu) / 12;
                float best_v = -3.0e38f;
                int best_id = v0;
                for (int v = v0; v < v1; v++) {
                    const float *ew = g_mock_cfg.emb_f32 + (size_t)v * (size_t)H;
                    float dot = 0.0f;
                    for (int k = 0; k < H; k++) dot += ew[k] * hn[k];
                    if (dot > best_v) { best_v = dot; best_id = v; }
                }
                float *p = ho + ((size_t)t * (size_t)real_m + (size_t)m) * 4u;
                p[0] = best_v;
                p[1] = (float)best_id;
                p[2] = 0.0f;
                p[3] = 0.0f;
            }
        }
        free(hn);
        return 0;
    }
    return -1;
}

/* Mock CIX Ops (counts exact cache-inval and cache-clean bytes + handles split head!) */
static TriPiHeadSplit g_mock_cix_splits[13];
static int            g_mock_cix_H = 0;
static float          g_mock_cix_h_copy[12 * 256];
static float          g_mock_cix_norm_copy[256];

static int  mock_cix_init_pool(int n, const int *cpus) { (void)n; (void)cpus; return 0; }
static void mock_cix_shutdown(void) {}
static void mock_cix_clean(void *ptr, size_t nbytes) {
    atomic_fetch_add(&g_cnt_clean_bytes, (uint64_t)nbytes);
    if (mock_is_kv_ptr(ptr)) atomic_fetch_add(&g_cnt_kv_clean_bytes, (uint64_t)nbytes);
}
static void mock_cix_inval(void *ptr, size_t nbytes) {
    atomic_fetch_add(&g_cnt_inval_bytes, (uint64_t)nbytes);
    if (mock_is_kv_ptr(ptr)) atomic_fetch_add(&g_cnt_kv_inval_bytes, (uint64_t)nbytes);
}
static void mock_cix_rebase_f16(uintptr_t kva, uintptr_t vva, int nkv, int hd, int ring,
                                int sink, int pos, int keep, const float *cv, const float *sv) {
    /* Exact mock ring rebase: relocate [pos-keep .. pos) into [sink .. sink+keep) with cos/sin scaling. */
    uint16_t *kd = (uint16_t *)kva;
    uint16_t *vd = (uint16_t *)vva;
    size_t re = (size_t)nkv * (size_t)hd;
    uint16_t *tk = (uint16_t *)malloc((size_t)keep * re * sizeof(uint16_t));
    uint16_t *tv = (uint16_t *)malloc((size_t)keep * re * sizeof(uint16_t));
    assert(tk && tv);
    for (int i = 0; i < keep; i++) {
        int32_t old_r = mock_kv_row(pos - keep + i, ring, sink);
        for (int h = 0; h < nkv; h++) {
            for (int d = 0; d < hd; d++) {
                float kf = f16_to_f32_ref(kd[(size_t)old_r * re + (size_t)h * (size_t)hd + (size_t)d]);
                float c0 = cv[d % 64];
                float s0 = sv[d % 64];
                tk[(size_t)i * re + (size_t)h * (size_t)hd + (size_t)d] = f32_to_f16_rne(kf * c0 + 0.01f * s0);
                tv[(size_t)i * re + (size_t)h * (size_t)hd + (size_t)d] =
                    vd[(size_t)old_r * re + (size_t)h * (size_t)hd + (size_t)d];
            }
        }
    }
    for (int i = 0; i < keep; i++) {
        int32_t new_r = (sink + i) % ring;
        memcpy(kd + (size_t)new_r * re, tk + (size_t)i * re, re * sizeof(uint16_t));
        memcpy(vd + (size_t)new_r * re, tv + (size_t)i * re, re * sizeof(uint16_t));
    }
    free(tk);
    free(tv);
}
static int mock_cix_chain_arm(const TriPiChainStep *s, int ns, volatile int32_t *r, volatile int32_t *a, int nt) {
    (void)s; (void)ns; (void)r; (void)a; (void)nt; return 0;
}
static void mock_cix_chain_cancel(void) {}
static int mock_cix_chain_wait(TriPiChainStats *st) { memset(st, 0, sizeof(*st)); return 0; }
static int mock_cix_head_init_fmt(const char *sd, int H, uint32_t goff, uint32_t gN,
                                  const int8_t *gwq, const uint16_t *gws,
                                  uint32_t coff, uint32_t cN, const int8_t *cwq, const uint16_t *cws,
                                  const TriPiHeadSplit sp[13], int fmt) {
    (void)sd; (void)goff; (void)gN; (void)gwq; (void)gws;
    (void)coff; (void)cN; (void)cwq; (void)cws; (void)fmt;
    g_mock_cix_H = H;
    memcpy(g_mock_cix_splits, sp, sizeof(g_mock_cix_splits));
    return 0;
}
static void mock_cix_head_launch(const float *h, const float *on, float eps, int m) {
    (void)eps;
    memcpy(g_mock_cix_h_copy, h, (size_t)m * (size_t)g_mock_cix_H * sizeof(float));
    memcpy(g_mock_cix_norm_copy, on, (size_t)g_mock_cix_H * sizeof(float));
}
static void mock_cix_head_wait(int m, float *gmax, int32_t *gid, float *cmax, int32_t *cid,
                               double *gms, double *cms) {
    if (gms) *gms = 0.01;
    if (cms) *cms = 0.01;
    const int H = g_mock_cix_H;
    const TriPiHeadSplit *sp = &g_mock_cix_splits[m];
    float hn[256];
    for (int r = 0; r < m; r++) {
        mock_compute_rmsnorm(g_mock_cix_h_copy + (size_t)r * (size_t)H, g_mock_cix_norm_copy, H, hn);
        if (sp->gpu_N > 0 && !g_mock_cfg.force_gpu_head_fault) {
            float bv = -3.0e38f;
            int bi = (int)sp->gpu_row_off;
            for (uint32_t i = 0; i < sp->gpu_N; i++) {
                int v = (int)(sp->gpu_row_off + i);
                const float *ew = g_mock_cfg.emb_f32 + (size_t)v * (size_t)H;
                float dot = 0.0f;
                for (int k = 0; k < H; k++) dot += ew[k] * hn[k];
                if (dot > bv) { bv = dot; bi = v; }
            }
            gmax[r] = bv;
            gid[r]  = bi;
        } else {
            gmax[r] = -3.0e38f;
            gid[r]  = -1;
        }
        if (sp->cpu_N > 0) {
            float bv = -3.0e38f;
            int bi = (int)sp->cpu_row_off;
            for (uint32_t i = 0; i < sp->cpu_N; i++) {
                int v = (int)(sp->cpu_row_off + i);
                const float *ew = g_mock_cfg.emb_f32 + (size_t)v * (size_t)H;
                float dot = 0.0f;
                for (int k = 0; k < H; k++) dot += ew[k] * hn[k];
                if (dot > bv) { bv = dot; bi = v; }
            }
            cmax[r] = bv;
            cid[r]  = bi;
        } else {
            cmax[r] = -3.0e38f;
            cid[r]  = -1;
        }
    }
}

int tripi_bind_cix_ops(const char *lib_dir_opt, TriPiCixOps *out, char *err, size_t err_cap) {
    (void)lib_dir_opt; (void)err; (void)err_cap;
    memset(out, 0, sizeof(*out));
    out->init_pool         = mock_cix_init_pool;
    out->shutdown          = mock_cix_shutdown;
    out->clean             = mock_cix_clean;
    out->inval             = mock_cix_inval;
    out->kv_rebase_rope_f16 = mock_cix_rebase_f16;
    out->chain_arm         = mock_cix_chain_arm;
    out->chain_cancel      = mock_cix_chain_cancel;
    out->chain_wait        = mock_cix_chain_wait;
    out->head_init_fmt     = mock_cix_head_init_fmt;
    out->head_launch       = mock_cix_head_launch;
    out->head_wait         = mock_cix_head_wait;
    return 0;
}

/* ============================================================================
 * Minimal Valid GGUF Fixture Builder
 * ============================================================================ */
static void w_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void w_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w_str(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    w_u64(f, l);
    fwrite(s, 1, (size_t)l, f);
}

static void write_mock_gemma4_gguf(const char *path, int nl, int H, int PLE, int vocab,
                                   const float *emb, const float *ple_tok, const float *out_norm) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    fwrite("GGUF", 1, 4, f);
    w_u32(f, 3); /* version */
    w_u64(f, 3); /* n_tensors */
    w_u64(f, 0); /* n_kv */

    uint64_t off0 = 0;
    uint64_t sz0  = (uint64_t)vocab * (uint64_t)H * sizeof(float);
    uint64_t off1 = (sz0 + 31u) & ~(uint64_t)31u;
    uint64_t sz1  = (uint64_t)vocab * (uint64_t)(nl * PLE) * sizeof(float);
    uint64_t off2 = (off1 + sz1 + 31u) & ~(uint64_t)31u;
    uint64_t sz2  = (uint64_t)H * sizeof(float);

    /* Tensor 0: token_embd.weight [H, vocab] F32 */
    w_str(f, "token_embd.weight");
    w_u32(f, 2); w_u64(f, (uint64_t)H); w_u64(f, (uint64_t)vocab);
    w_u32(f, 0); w_u64(f, off0);

    /* Tensor 1: per_layer_token_embd.weight [nl*PLE, vocab] F32 */
    w_str(f, "per_layer_token_embd.weight");
    w_u32(f, 2); w_u64(f, (uint64_t)(nl * PLE)); w_u64(f, (uint64_t)vocab);
    w_u32(f, 0); w_u64(f, off1);

    /* Tensor 2: output_norm.weight [H] F32 */
    w_str(f, "output_norm.weight");
    w_u32(f, 1); w_u64(f, (uint64_t)H);
    w_u32(f, 0); w_u64(f, off2);

    long pos = ftell(f);
    while ((pos % 32) != 0) { fputc(0, f); pos++; }
    long data_start = pos;

    fwrite(emb, 1, (size_t)sz0, f);
    while ((uint64_t)(ftell(f) - data_start) < off1) fputc(0, f);
    fwrite(ple_tok, 1, (size_t)sz1, f);
    while ((uint64_t)(ftell(f) - data_start) < off2) fputc(0, f);
    fwrite(out_norm, 1, (size_t)sz2, f);
    fclose(f);
}

/* ============================================================================
 * Suite 1: Exhaustive Ring/Sink Dirty-Span Verification (Real Production Helper!)
 * ============================================================================ */
extern int tripi_g4_test_kv_dirty_spans(int32_t pos_start, int32_t pos_end, int32_t ring, int32_t sink,
                                        int32_t out_lo[2], int32_t out_hi[2]);

static void test_suite1_dirty_spans(void) {
    printf("[Suite 1] Exhaustive KV ring/sink dirty-span mapping (production g4_kv_dirty_spans)...\n");
    const struct { int ring; int sink; int max_p; } cases[] = {
        { 16, 0, 50 },
        { 24, 4, 70 },
        { 64, 8, 140 },
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        int ring = cases[ci].ring, sink = cases[ci].sink, max_p = cases[ci].max_p;
        uint8_t expected[128], actual[128];
        for (int p0 = 0; p0 <= max_p; p0++) {
            for (int p1 = p0; p1 <= max_p; p1++) {
                memset(expected, 0, (size_t)ring);
                memset(actual,   0, (size_t)ring);
                for (int p = p0; p < p1; p++) expected[mock_kv_row(p, ring, sink)] = 1;
                int lo[2], hi[2];
                int ns = tripi_g4_test_kv_dirty_spans(p0, p1, ring, sink, lo, hi);
                assert(ns >= 0 && ns <= 2);
                for (int s = 0; s < ns; s++) {
                    assert(lo[s] >= 0 && hi[s] > lo[s] && hi[s] <= ring);
                    if (s == 1) assert(lo[1] > hi[0]);
                    for (int r = lo[s]; r < hi[s]; r++) actual[r] = 1;
                }
                assert(memcmp(expected, actual, (size_t)ring) == 0);
            }
        }
    }
    /* Negative pos_start must conservatively cover full ring [0, ring). */
    int lo[2], hi[2];
    assert(tripi_g4_test_kv_dirty_spans(-3, 5, 16, 4, lo, hi) == 1 && lo[0] == 0 && hi[0] == 16);
    printf("  PASS: exhaustive SWA & Global ring/sink dirty spans\n");
}

/* ============================================================================
 * Suite 2: Gemma-4 Runner B=4 / B=2 / B=8 Parity, Shared Prefix, MKKV, DSpark
 * ============================================================================ */
static void test_suite2_gemma4_batch_and_kv(const char *gguf_path, const char *cache_dir) {
    printf("[Suite 2] Gemma-4 multi-slot B=4/B=2/B=8 parity, incremental KV, shared-prefix, MKKV, DSpark, rebase...\n");

    TriPiGguf *gguf = tripi_gguf_open(gguf_path);
    assert(gguf != NULL);
    const int H = g_mock_cfg.H;

    /* 2a: B=4 distinct mixed-length prompts (3, 7, 11, 15) + 20 decode steps crossing local_ring=16 & global_ring=32! */
    const int prompts[4][15] = {
        { 5, 19, 42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        { 11, 23, 37, 51, 67, 89, 101, 0, 0, 0, 0, 0, 0, 0, 0 },
        { 3, 14, 15, 92, 65, 35, 89, 79, 32, 38, 46, 0, 0, 0, 0 },
        { 7, 13, 29, 31, 41, 43, 47, 53, 59, 61, 71, 73, 83, 97, 103 },
    };
    const int plen[4] = { 3, 7, 11, 15 };
    const int n_steps = 20;

    int32_t ref_toks[4][21];
    float  *ref_h = (float *)calloc(4u * 21u * (size_t)H, sizeof(float));
    assert(ref_h != NULL);

    /* Run 4 completely isolated B=1 reference runners */
    unsetenv("TRIPI_G4_BATCH_HEAD");
    unsetenv("TRIPI_G4_BATCH_PLE");
    unsetenv("TRIPI_G4_KV_THREADS");
    unsetenv("TRIPI_G4_GPU_HEAD_ROWS");
    for (int s = 0; s < 4; s++) {
        char err[256] = {0};
        TriPiGemma4Runner *ref = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(ref != NULL);
        int sid0 = 0, p0 = 0, pl = plen[s];
        int32_t t0 = -1;
        assert(tripi_gemma4_batch_forward(ref, 1, &sid0, &p0, &pl, prompts[s], 0, &t0,
                                          ref_h + ((size_t)s * 21u + 0u) * (size_t)H) == 0);
        ref_toks[s][0] = t0;
        p0 = pl;
        int one = 1;
        for (int st = 0; st < n_steps; st++) {
            int32_t nt = -1;
            int32_t cur = ref_toks[s][st];
            assert(tripi_gemma4_batch_forward(ref, 1, &sid0, &p0, &one, &cur, 0, &nt,
                                              ref_h + ((size_t)s * 21u + (size_t)(st + 1)) * (size_t)H) == 0);
            ref_toks[s][st + 1] = nt;
            p0 += 1;
        }
        tripi_gemma4_close(ref);
    }

    /* Run the same 4 prompts in a single runner with B=4 batch_forward (batched PLE + batched HEAD + incremental save) */
    {
        char err[256] = {0};
        TriPiGemma4Runner *bat = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(bat != NULL);

        int sids[4] = { 0, 1, 2, 3 };
        int pos0[4] = { 0, 0, 0, 0 };
        int32_t flat_p[64];
        int fp = 0;
        for (int s = 0; s < 4; s++) {
            for (int i = 0; i < plen[s]; i++) flat_p[fp++] = prompts[s][i];
        }
        int32_t cur_toks[4] = { -1, -1, -1, -1 };
        float   h_out[4 * 256];
        assert(tripi_gemma4_batch_forward(bat, 4, sids, pos0, plen, flat_p, 0, cur_toks, h_out) == 0);
        for (int s = 0; s < 4; s++) {
            assert(cur_toks[s] == ref_toks[s][0]);
            assert(memcmp(h_out + (size_t)s * (size_t)H,
                          ref_h + ((size_t)s * 21u + 0u) * (size_t)H,
                          (size_t)H * sizeof(float)) == 0);
            pos0[s] = plen[s];
        }

        /* Measure steady-state decode telemetry across all 20 steps */
        mock_reset_counters();
        int ones[4] = { 1, 1, 1, 1 };
        for (int st = 0; st < n_steps; st++) {
            int32_t next_toks[4] = { -1, -1, -1, -1 };
            assert(tripi_gemma4_batch_forward(bat, 4, sids, pos0, ones, cur_toks, 0, next_toks, h_out) == 0);
            for (int s = 0; s < 4; s++) {
                if (next_toks[s] != ref_toks[s][st + 1]) {
                    fprintf(stderr, "FAIL B=4 step=%d slot=%d got=%d want=%d\n",
                            st, s, next_toks[s], ref_toks[s][st + 1]);
                    abort();
                }
                assert(memcmp(h_out + (size_t)s * (size_t)H,
                              ref_h + ((size_t)s * 21u + (size_t)(st + 1)) * (size_t)H,
                              (size_t)H * sizeof(float)) == 0);
                cur_toks[s] = next_toks[s];
                pos0[s] += 1;
            }
        }

        uint64_t ple_calls   = atomic_load(&g_cnt_ple_calls);
        uint64_t ple_m4      = atomic_load(&g_cnt_ple_m4);
        uint64_t head_calls  = atomic_load(&g_cnt_head_calls);
        uint64_t head_m4     = atomic_load(&g_cnt_head_m4);
        uint64_t body_calls  = atomic_load(&g_cnt_body_calls);
        uint64_t kv_inval_b  = atomic_load(&g_cnt_kv_inval_bytes);
        printf("  B=4 20-step stats: ple=%llu (m4=%llu) head=%llu (m4=%llu) body=%llu kv_inval_bytes=%llu\n",
               (unsigned long long)ple_calls, (unsigned long long)ple_m4,
               (unsigned long long)head_calls, (unsigned long long)head_m4,
               (unsigned long long)body_calls, (unsigned long long)kv_inval_b);
        assert(ple_calls == (uint64_t)n_steps);      /* 1 batched PLE(M=4) per iter instead of 4! */
        assert(ple_m4 == (uint64_t)n_steps);
        assert(head_calls == (uint64_t)n_steps);     /* 1 batched HEAD(M=4) per iter instead of 4! */
        assert(head_m4 == (uint64_t)n_steps);
        assert(body_calls == (uint64_t)(n_steps * 4));
        /* Incremental dirty-row save + resident-first ordering:
         * 1 row across own_lim layers = (3*16 + 1*32) * 2 planes * 2B = 320 B per save.
         * 3 switches/iter * 20 iters = 60 saves * 320 B = 19200 B (vs ~450000 B full-KV save = >95% reduction!).
         * Note step 0 has 1 initial full save of slot 3 (active after prefill with padded chunk) + 59 incremental saves. */
        assert(kv_inval_b > 0ULL && kv_inval_b < 40000ULL);

        /* Also verify bit-exact parity when BATCH_PLE=0 / BATCH_HEAD=0 */
        setenv("TRIPI_G4_BATCH_PLE", "0", 1);
        setenv("TRIPI_G4_BATCH_HEAD", "0", 1);
        TriPiGemma4Runner *legacy = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(legacy != NULL);
        int lpos[4] = { 0, 0, 0, 0 };
        int32_t lcur[4] = { -1, -1, -1, -1 };
        assert(tripi_gemma4_batch_forward(legacy, 4, sids, lpos, plen, flat_p, 0, lcur, NULL) == 0);
        for (int s = 0; s < 4; s++) { assert(lcur[s] == ref_toks[s][0]); lpos[s] = plen[s]; }
        for (int st = 0; st < 8; st++) {
            int32_t lnext[4] = { -1, -1, -1, -1 };
            assert(tripi_gemma4_batch_forward(legacy, 4, sids, lpos, ones, lcur, 0, lnext, NULL) == 0);
            for (int s = 0; s < 4; s++) {
                assert(lnext[s] == ref_toks[s][st + 1]);
                lcur[s] = lnext[s];
                lpos[s]++;
            }
        }
        tripi_gemma4_close(legacy);
        unsetenv("TRIPI_G4_BATCH_PLE");
        unsetenv("TRIPI_G4_BATCH_HEAD");

        /* 2d: Slot eviction, reuse at pos0=0, duplicate slot_ids, and fail-closed bad pos0 */
        assert(tripi_gemma4_slot_free(bat, 2) == 0);
        int bad_sids[2] = { 0, 1 };
        int bad_pos[2]  = { pos0[0], pos0[1] + 5 };
        int bad_len[2]  = { 1, 1 };
        int32_t bad_in[2] = { cur_toks[0], cur_toks[1] };
        int32_t bad_out[2] = { -1, -1 };
        assert(tripi_gemma4_batch_forward(bat, 2, bad_sids, bad_pos, bad_len, bad_in, 0, bad_out, NULL) == -1);
        /* Verify fail-closed did NOT mutate slot 0's position! */
        assert(tripi_gemma4_slot_load_live(bat, 0) == 0);
        assert(tripi_gemma4_phys_pos(bat) == pos0[0]);

        /* Reuse freed slot 2 from pos0=0 alongside active slot 0 */
        int mix_sids[2] = { 2, 0 };
        int mix_pos[2]  = { 0, pos0[0] };
        int mix_len[2]  = { 3, 1 };
        int32_t mix_in[4] = { 5, 19, 42, cur_toks[0] };
        int32_t mix_out[2] = { -1, -1 };
        assert(tripi_gemma4_batch_forward(bat, 2, mix_sids, mix_pos, mix_len, mix_in, 0, mix_out, NULL) == 0);
        assert(mix_out[0] == ref_toks[0][0]); /* slot 2 re-prefilled prompt 0 -> exact match! */

        /* Duplicate slot_ids with bad second pos0 MUST fail closed BEFORE mutating slot 2! */
        int bad_dup_sids[2] = { 2, 2 };
        int bad_dup_pos[2]  = { 3, 5 };
        int bad_dup_len[2]  = { 1, 1 };
        int32_t bad_dup_in[2]  = { ref_toks[0][0], ref_toks[0][1] };
        int32_t bad_dup_out[2] = { -1, -1 };
        assert(tripi_gemma4_batch_forward(bat, 2, bad_dup_sids, bad_dup_pos, bad_dup_len, bad_dup_in, 0, bad_dup_out, NULL) == -1);
        assert(tripi_gemma4_slot_load_live(bat, 2) == 0);
        assert(tripi_gemma4_phys_pos(bat) == 3);

        /* Duplicate slot_ids in one batch (same slot 2 advancing pos 3 -> 4 -> 5) */
        int dup_sids[2] = { 2, 2 };
        int dup_pos[2]  = { 3, 4 };
        int dup_len[2]  = { 1, 1 };
        int32_t dup_in[2] = { ref_toks[0][0], ref_toks[0][1] };
        int32_t dup_out[2] = { -1, -1 };
        assert(tripi_gemma4_batch_forward(bat, 2, dup_sids, dup_pos, dup_len, dup_in, 0, dup_out, NULL) == 0);
        assert(dup_out[0] == ref_toks[0][1]);
        assert(dup_out[1] == ref_toks[0][2]);

        tripi_gemma4_close(bat);
    }

    /* 2c: slot_copy shared-prefix skip verification (before AND across SWA ring wrap!) */
    {
        const int32_t shared_p[12] = { 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 };
        const int32_t diverge[4]   = { 1, 2, 3, 4 };
        int32_t ref_fork[4][11];
        for (int s = 0; s < 4; s++) {
            char err[256] = {0};
            TriPiGemma4Runner *ref = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
            assert(ref != NULL);
            int32_t t0 = -1;
            assert(tripi_gemma4_prefill(ref, shared_p, 12, true, false, 0, NULL, NULL, NULL, &t0) == 0);
            int32_t cur = diverge[s];
            for (int st = 0; st < 11; st++) {
                int32_t nt = -1;
                assert(tripi_gemma4_step(ref, cur, false, NULL, NULL, &nt) == 0);
                ref_fork[s][st] = nt;
                cur = nt;
            }
            tripi_gemma4_close(ref);
        }

        char err[256] = {0};
        TriPiGemma4Runner *fk = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(fk != NULL);
        int32_t t0 = -1;
        assert(tripi_gemma4_slot_load_live(fk, 0) == 0);
        assert(tripi_gemma4_prefill(fk, shared_p, 12, true, false, 0, NULL, NULL, NULL, &t0) == 0);
        assert(tripi_gemma4_slot_copy(fk, 1, 0) == 0);
        assert(tripi_gemma4_slot_copy(fk, 2, 0) == 0);
        assert(tripi_gemma4_slot_copy(fk, 3, 0) == 0);

        mock_reset_counters();
        int sids[4] = { 0, 1, 2, 3 };
        int pos0[4] = { 12, 12, 12, 12 };
        int ones[4] = { 1, 1, 1, 1 };
        int32_t cur[4] = { diverge[0], diverge[1], diverge[2], diverge[3] };
        uint64_t kv_clean_step0 = 0;
        for (int st = 0; st < 10; st++) {
            int32_t nt[4] = { -1, -1, -1, -1 };
            assert(tripi_gemma4_batch_forward(fk, 4, sids, pos0, ones, cur, 0, nt, NULL) == 0);
            if (st == 0) kv_clean_step0 = atomic_load(&g_cnt_kv_clean_bytes);
            for (int s = 0; s < 4; s++) {
                assert(nt[s] == ref_fork[s][st]);
                cur[s] = nt[s];
                pos0[s]++;
            }
        }
        /* At step 0, ALL 12 shared prefix rows are skipped on all 3 slot loads -> EXACTLY 0 KV load bytes! */
        printf("  slot_copy 4-way fork 10-step (across SWA wrap) PASS; step0 kv_clean_bytes=%llu\n",
               (unsigned long long)kv_clean_step0);
        assert(kv_clean_step0 == 0ULL);

        /* Also verify B=8 batched decode chunks PLE(M=4)x2 + HEAD(M=4)x2 with bit-exact parity! */
        assert(tripi_gemma4_slot_copy(fk, 4, 0) == 0);
        assert(tripi_gemma4_slot_copy(fk, 5, 1) == 0);
        assert(tripi_gemma4_slot_copy(fk, 6, 2) == 0);
        assert(tripi_gemma4_slot_copy(fk, 7, 3) == 0);
        int s8[8]   = { 0, 1, 2, 3, 4, 5, 6, 7 };
        int p8[8]   = { pos0[0], pos0[1], pos0[2], pos0[3], pos0[0], pos0[1], pos0[2], pos0[3] };
        int l8[8]   = { 1, 1, 1, 1, 1, 1, 1, 1 };
        int32_t in8[8]  = { cur[0], cur[1], cur[2], cur[3], cur[0], cur[1], cur[2], cur[3] };
        int32_t out8[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
        mock_reset_counters();
        assert(tripi_gemma4_batch_forward(fk, 8, s8, p8, l8, in8, 0, out8, NULL) == 0);
        for (int s = 0; s < 4; s++) {
            assert(out8[s] == ref_fork[s][10]);
            assert(out8[s + 4] == ref_fork[s][10]);
        }
        assert(atomic_load(&g_cnt_ple_calls)  == 2ULL && atomic_load(&g_cnt_ple_m4) == 2ULL);
        assert(atomic_load(&g_cnt_head_calls) == 1ULL); /* {1,4,12} mock dispatches 1x HEAD(M=12) for B=8! */
        printf("  B=8 batched decode (2x PLE M=4 + 1x HEAD M=12) parity PASS\n");
        tripi_gemma4_close(fk);
    }

    /* 2e: MKKV v2 injection + slot save/load/copy + B=2 parity */
    {
        char err[256] = {0};
        TriPiGemma4Runner *cap_r = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(cap_r != NULL);
        const int32_t mp[8] = { 2, 4, 6, 8, 10, 12, 14, 16 };
        assert(tripi_gemma4_prefill(cap_r, mp, 8, false, false, 0, NULL, NULL, NULL, NULL) == 0);

        uint8_t lq[1] = { 1u }; /* MKKV v2 wire quant ID 1 = BF16 */
        uint8_t *blob = NULL;
        size_t blob_len = 0;
        assert(tripi_gemma4_capture_mkkv_v2(cap_r, TRIPI_MKKV_SCOPE_GENERIC_GLOBAL, lq, 8,
                                            &blob, &blob_len, err, sizeof(err)) == 0);
        assert(blob != NULL && blob_len > 0);
        tripi_gemma4_close(cap_r);

        /* Reference B=1 MKKV decode */
        TriPiGemma4Runner *mref = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(mref != NULL);
        assert(tripi_gemma4_inject_mkkv_v2(mref, blob, blob_len, 0, NULL, err, sizeof(err)) == 0);
        int32_t mt1 = -1, mt2 = -1;
        assert(tripi_gemma4_step(mref, 21, false, NULL, NULL, &mt1) == 0);
        assert(tripi_gemma4_step(mref, mt1, false, NULL, NULL, &mt2) == 0);
        tripi_gemma4_close(mref);

        /* Multi-slot MKKV save -> copy -> B=2 batch_forward */
        TriPiGemma4Runner *mbat = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(mbat != NULL);
        assert(tripi_gemma4_inject_mkkv_v2(mbat, blob, blob_len, 0, NULL, err, sizeof(err)) == 0);
        assert(tripi_gemma4_slot_save_live(mbat, 0) == 0);
        assert(tripi_gemma4_slot_copy(mbat, 1, 0) == 0);
        int sids[2] = { 0, 1 };
        int pos0[2] = { 8, 8 };
        int ones[2] = { 1, 1 };
        int32_t in1[2] = { 21, 21 };
        int32_t out1[2] = { -1, -1 };
        assert(tripi_gemma4_batch_forward(mbat, 2, sids, pos0, ones, in1, 0, out1, NULL) == 0);
        assert(out1[0] == mt1 && out1[1] == mt1);
        pos0[0] = 9; pos0[1] = 9;
        int32_t out2[2] = { -1, -1 };
        assert(tripi_gemma4_batch_forward(mbat, 2, sids, pos0, ones, out1, 0, out2, NULL) == 0);
        assert(out2[0] == mt2 && out2[1] == mt2);
        tripi_gemma4_close(mbat);
        free(blob);
        printf("  MKKV v2 inject + slot save/copy + B=2 parity PASS\n");
    }

    /* 2f: DSpark verify_batch + partial commit_pos + RoPE rebase across slot switches */
    {
        char err[256] = {0};
        TriPiGemma4Runner *r = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(r != NULL);
        assert(tripi_gemma4_slot_load_live(r, 0) == 0);
        const int32_t p0[6] = { 1, 3, 5, 7, 9, 11 };
        assert(tripi_gemma4_prefill(r, p0, 6, false, false, 0, NULL, NULL, NULL, NULL) == 0);
        int32_t draft[3] = { 13, 15, 17 };
        int32_t ver_out[3] = { -1, -1, -1 };
        assert(tripi_gemma4_verify_batch(r, draft, 3, ver_out, NULL, NULL) == 0);
        tripi_gemma4_commit_pos(r, 2); /* partial commit of 2 out of 3 (padded to gm=4)! */
        assert(tripi_gemma4_phys_pos(r) == 8);
        /* Switch to slot 1 and back to slot 0; verify slot 0's KV survived cleanly */
        assert(tripi_gemma4_slot_load_live(r, 1) == 0);
        const int32_t p1[4] = { 2, 4, 6, 8 };
        assert(tripi_gemma4_prefill(r, p1, 4, false, false, 0, NULL, NULL, NULL, NULL) == 0);
        assert(tripi_gemma4_slot_load_live(r, 0) == 0);
        assert(tripi_gemma4_phys_pos(r) == 8);
        int32_t nt_slot = -1;
        assert(tripi_gemma4_step(r, 25, false, NULL, NULL, &nt_slot) == 0);

        /* Compare against isolated runner doing exact same sequence */
        TriPiGemma4Runner *ref = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(ref != NULL);
        assert(tripi_gemma4_prefill(ref, p0, 6, false, false, 0, NULL, NULL, NULL, NULL) == 0);
        assert(tripi_gemma4_verify_batch(ref, draft, 3, ver_out, NULL, NULL) == 0);
        tripi_gemma4_commit_pos(ref, 2);
        int32_t nt_ref = -1;
        assert(tripi_gemma4_step(ref, 25, false, NULL, NULL, &nt_ref) == 0);
        assert(nt_slot == nt_ref);

        /* Trigger RoPE rebase mid-slot, switch away and back, verify parity! */
        tripi_gemma4_set_rebase_limit(r, 100);
        tripi_gemma4_set_rebase_limit(ref, 100);
        for (int i = 0; i < 60; i++) {
            int32_t a = -1, b = -1;
            int32_t tok = (i * 7 + 3) % g_mock_cfg.vocab;
            assert(tripi_gemma4_step(r, tok, false, NULL, NULL, &a) == 0);
            assert(tripi_gemma4_step(ref, tok, false, NULL, NULL, &b) == 0);
            assert(a == b);
            if (i == 52) {
                assert(tripi_gemma4_slot_load_live(r, 1) == 0);
                assert(tripi_gemma4_slot_load_live(r, 0) == 0);
            }
        }
        assert(tripi_gemma4_rebase_count(r) > 0);
        assert(tripi_gemma4_rebase_count(r) == tripi_gemma4_rebase_count(ref));
        tripi_gemma4_close(r);
        tripi_gemma4_close(ref);
        printf("  DSpark verify_batch + partial commit_pos + RoPE rebase across slot switch PASS\n");
    }

    /* 2g: Parallel KV transfer (> 256 KiB blob under TSan & ASan) */
    {
        MockG4Cfg saved = g_mock_cfg;
        g_mock_cfg.local_ring   = 256;
        g_mock_cfg.global_ring  = 1024;
        g_mock_cfg.global_win   = 960;
        g_mock_cfg.global_sinks = 16;
        g_mock_cfg.hd_swa       = 128;
        g_mock_cfg.hd_glob      = 256;
        setenv("TRIPI_G4_KV_THREADS", "4", 1);

        char err[256] = {0};
        TriPiGemma4Runner *pr = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(pr != NULL);
        int32_t big_p[220];
        for (int i = 0; i < 220; i++) big_p[i] = (i * 13 + 5) % g_mock_cfg.vocab;
        assert(tripi_gemma4_slot_load_live(pr, 0) == 0);
        assert(tripi_gemma4_prefill(pr, big_p, 220, false, false, 0, NULL, NULL, NULL, NULL) == 0);
        /* Slot 0 active KV > 256 KiB -> exercises multi-threaded g4_kv_transfer_parallel! */
        assert(tripi_gemma4_slot_save_live(pr, 0) == 0);
        assert(tripi_gemma4_slot_load_live(pr, 1) == 0);
        assert(tripi_gemma4_prefill(pr, big_p, 180, false, false, 0, NULL, NULL, NULL, NULL) == 0);
        assert(tripi_gemma4_slot_load_live(pr, 0) == 0);
        int32_t pt = -1;
        assert(tripi_gemma4_step(pr, 7, false, NULL, NULL, &pt) == 0);

        TriPiGemma4Runner *pref = tripi_gemma4_open(cache_dir, gguf, NULL, false, err, sizeof(err));
        assert(pref != NULL);
        assert(tripi_gemma4_prefill(pref, big_p, 220, false, false, 0, NULL, NULL, NULL, NULL) == 0);
        int32_t rt = -1;
        assert(tripi_gemma4_step(pref, 7, false, NULL, NULL, &rt) == 0);
        assert(pt == rt);

        tripi_gemma4_close(pr);
        tripi_gemma4_close(pref);
        unsetenv("TRIPI_G4_KV_THREADS");
        g_mock_cfg = saved;
        printf("  Parallel 4-thread KV transfer (>256 KiB) bit-exact parity PASS\n");
    }

    /* 2h: GPU head dispatch accounting + TRIPI_G4_GPU_HEAD_ROWS + GPU fault fallback */
    {
        MockG4Cfg saved = g_mock_cfg;
        g_mock_cfg.split_head = true;
        g_mock_cfg.force_gpu_head_fault = false;
        setenv("TRIPI_G4_GPU_HEAD_ROWS", "64", 1);

        char err[256] = {0};
        TriPiGemma4Runner *gr = tripi_gemma4_open(cache_dir, gguf, NULL, true, err, sizeof(err));
        assert(gr != NULL);
        TriPiGemma4Info gi;
        tripi_gemma4_info(gr, &gi);
        assert(gi.has_gpu_head == true);

        int32_t t_ok = -1;
        assert(tripi_gemma4_step(gr, 5, false, NULL, NULL, &t_ok) == 0);
        TriPiGemma4Stats gs;
        tripi_gemma4_stats(gr, &gs);
        assert(gs.gpu_head_dispatches == 1u);

        /* Now inject GPU head fault: must fall back to full CPU vocab scan AND NOT increment gpu_head_dispatches! */
        tripi_gemma4_reset(gr);
        tripi_gemma4_reset_stats(gr);
        g_mock_cfg.force_gpu_head_fault = true;
        int32_t t_fb = -1;
        assert(tripi_gemma4_step(gr, 5, false, NULL, NULL, &t_fb) == 0);
        tripi_gemma4_stats(gr, &gs);
        assert(gs.gpu_head_dispatches == 0u);
        assert(t_fb == t_ok);

        tripi_gemma4_close(gr);
        unsetenv("TRIPI_G4_GPU_HEAD_ROWS");
        g_mock_cfg = saved;
        printf("  GPU head dispatch accounting + TRIPI_G4_GPU_HEAD_ROWS + fault fallback PASS\n");
    }

    free(ref_h);
    tripi_gguf_close(gguf);
}

/* ============================================================================
 * Suite 3: Zhouyi V3 OpenCL C Kernel Emitters (csrc/tripi_g4_kernels.c)
 * ============================================================================ */
static void test_suite3_g4_kernels(void) {
    printf("[Suite 3] Zhouyi V3 OpenCL C kernel emitters (ple_mix, kvd, part, comb)...\n");
    char err[256] = {0};

    /* 3a: ple_mix32d double-buffering for M=1,4 and single-buffered for M=8,12,24,48 */
    const int ple_ms[6] = { 1, 4, 8, 12, 24, 48 };
    for (int i = 0; i < 6; i++) {
        int m = ple_ms[i];
        int nrb = (m <= 12) ? 1 : (m / 12);
        TriPiV3Image img;
        uint8_t *desc = NULL;
        size_t dlen = 0;
        assert(tripi_g4_emit_ple_mix_cl(35, 256, 1536, nrb, 1e-6f, m, 48, 35,
                                        &img, &desc, &dlen, err, sizeof(err)) == 0);
        assert(g_captured_cl != NULL);
        assert(strstr(g_captured_cl, "F8(v0, v1)") != NULL);
        assert(strstr(g_captured_cl, "hsum8(acc8)") != NULL);
        if (m <= 4) {
            assert(strstr(g_captured_cl, "if (1) bp ^= 1;") != NULL);
        } else {
            assert(strstr(g_captured_cl, "if (0) bp ^= 1;") != NULL);
        }
        tripi_v3_image_free(&img);
        free(desc);
    }

    /* 3b: gattn_kvd_f16 mode==2 multi-seq (m<=12 guarded) + disabled on m>12 + overlapped drain */
    for (int is_glob = 0; is_glob < 2; is_glob++) {
        int hd   = is_glob ? 512 : 256;
        int ring = is_glob ? 4096 : 576;
        int sink = is_glob ? 64 : 0;
        TriPiV3Image img;
        uint8_t *desc = NULL;
        size_t dlen = 0;
        assert(tripi_g4_emit_gattn_kvd_f16_cl(1, hd, 1e-6f, 4, hd * 2, is_glob != 0, ring, sink,
                                              &img, &desc, &dlen, err, sizeof(err)) == 0);
        assert(strstr(g_captured_cl, "(mode == 2) ? idx[2 + t]") != NULL);
        assert(strstr(g_captured_cl, "if (mode == 2 && kv_pos < 0) continue;") != NULL);
        assert(strstr(g_captured_cl, "idx[50 + t] * slot_stride") != NULL);
        assert(strstr(g_captured_cl, "if (has_drain) DMA_WAIT(1);") != NULL);
        tripi_v3_image_free(&img);
        free(desc);

        /* For m > 12 (e.g., m=24), mode==2 MUST NOT index idx[14] or idx[50+t] (no POSB collision/OOB)! */
        assert(tripi_g4_emit_gattn_kvd_f16_cl(1, hd, 1e-6f, 24, hd * 2, is_glob != 0, ring, sink,
                                              &img, &desc, &dlen, err, sizeof(err)) == 0);
        assert(strstr(g_captured_cl, "idx[50") == NULL);
        assert(strstr(g_captured_cl, "idx[14]") == NULL);
        tripi_v3_image_free(&img);
        free(desc);
    }

    /* 3c & 3d: gattn_part_f16 + gattn_comb_f16 across E2B & E4B geometries */
    const struct { int nh; int nkv; int hd; int m; int win; int ring; int sink; } attn_cases[] = {
        { 8, 1, 256,  1,  512,  576,  0 },
        { 8, 1, 256,  4,  512,  576,  0 },
        { 8, 1, 256,  8,  512,  576,  0 },
        { 8, 1, 256, 12,  512,  576,  0 },
        { 8, 1, 256, 24,  512,  576,  0 },
        { 8, 1, 256, 48,  512,  576,  0 },
        { 8, 1, 512,  1, 3584, 4096, 64 },
        { 8, 1, 512,  4, 3584, 4096, 64 },
        { 8, 1, 512,  8, 3584, 4096, 64 },
        { 8, 1, 512, 12, 3584, 4096, 64 },
        { 8, 1, 512, 24, 3584, 4096, 64 },
        { 8, 1, 512, 48, 3584, 4096, 64 },
    };
    for (size_t i = 0; i < sizeof(attn_cases) / sizeof(attn_cases[0]); i++) {
        TriPiG4AttnCfg cfg;
        assert(tripi_g4_attn_cfg(attn_cases[i].nh, attn_cases[i].nkv,
                                 attn_cases[i].hd, attn_cases[i].m, &cfg) == 0);
        TriPiV3Image img;
        uint8_t *desc = NULL;
        size_t dlen = 0;
        assert(tripi_g4_emit_gattn_part_f16_cl(attn_cases[i].nh, attn_cases[i].nkv,
                                               attn_cases[i].hd, 1e-6f, attn_cases[i].m,
                                               attn_cases[i].nh * attn_cases[i].hd,
                                               attn_cases[i].win, attn_cases[i].ring, attn_cases[i].sink,
                                               &img, &desc, &dlen, err, sizeof(err)) == 0);
        /* Verify bt+4 descriptors (including compact ml-only drain) + n_blks alignment + early exit + safe mode==2 gating */
        assert(g_last_ndesc == cfg.bt + 4);
        assert(g_last_descs[cfg.bt + 3].size == (uint32_t)(cfg.mr * cfg.hg * 8));
        assert(strstr(g_captured_cl, "int n_blks =") != NULL);
        if (attn_cases[i].m <= 12 && cfg.mr == 1) {
            assert(strstr(g_captured_cl, "int bseq = (mode == 2);") != NULL);
            assert(strstr(g_captured_cl, "if (bseq && pos_u < 0)") != NULL);
        } else {
            assert(strstr(g_captured_cl, "int bseq = 0;") != NULL);
            assert(strstr(g_captured_cl, "idx[50") == NULL);
            assert(strstr(g_captured_cl, "idx[14]") == NULL);
        }
        /* Empty-partition early exit MUST precede qnw DMA load */
        const char *p_exit = strstr(g_captured_cl, "continue;");
        const char *p_qnw  = strstr(g_captured_cl, "(int)qnw");
        assert(p_exit != NULL && p_qnw != NULL && p_exit < p_qnw);
        tripi_v3_image_free(&img);
        free(desc);

        /* Verify gattn_comb_f16 specialization & double-buffering */
        assert(tripi_g4_emit_gattn_comb_f16_cl(attn_cases[i].nh, attn_cases[i].nkv,
                                               attn_cases[i].hd, attn_cases[i].m,
                                               &img, &desc, &dlen, err, sizeof(err)) == 0);
        /* All E2B/E4B geometries must fit double-buffered LSRAM! */
        assert(strstr(g_captured_cl, "int unext = u + 12;") != NULL);
        if (cfg.p == 1) {
            assert(strstr(g_captured_cl, "exp2_d4") == NULL);
        } else {
            assert(strstr(g_captured_cl, "else if (na == 1)") != NULL);
            assert(strstr(g_captured_cl, "float8 ev = exp2_d4((float8){d0, d1, d2, d3, d4, d5, d6, d7});") != NULL);
        }
        tripi_v3_image_free(&img);
        free(desc);
    }

    free(g_captured_cl);
    g_captured_cl = NULL;
    printf("  PASS: all 12 E2B/E4B attention + 6 PLE kernel emitters verified\n");
}

int main(void) {
    test_suite1_dirty_spans();

    /* Build deterministic GGUF fixture in /tmp */
    const int nl = 6, own_lim = 4, H = 64, PLE = 32, vocab = 256;
    float *emb      = (float *)malloc((size_t)vocab * (size_t)H * sizeof(float));
    float *ple_tok  = (float *)malloc((size_t)vocab * (size_t)(nl * PLE) * sizeof(float));
    float *out_norm = (float *)malloc((size_t)H * sizeof(float));
    assert(emb && ple_tok && out_norm);

    uint32_t st = 0x12345678u;
    for (int i = 0; i < vocab * H; i++) {
        st = st * 1664525u + 1013904223u;
        emb[i] = ((float)(st & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }
    for (int i = 0; i < vocab * nl * PLE; i++) {
        st = st * 1664525u + 1013904223u;
        ple_tok[i] = ((float)(st & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    }
    for (int i = 0; i < H; i++) out_norm[i] = 0.8f + 0.005f * (float)i;

    char tmpdir[] = "/tmp/tripi_g4_opt_unit_XXXXXX";
    assert(mkdtemp(tmpdir) != NULL);
    char gguf_path[512];
    snprintf(gguf_path, sizeof(gguf_path), "%s/mock_gemma4.gguf", tmpdir);
    write_mock_gemma4_gguf(gguf_path, nl, H, PLE, vocab, emb, ple_tok, out_norm);

    memset(&g_mock_cfg, 0, sizeof(g_mock_cfg));
    g_mock_cfg.nl           = nl;
    g_mock_cfg.own_lim      = own_lim;
    g_mock_cfg.H            = H;
    g_mock_cfg.PLE          = PLE;
    g_mock_cfg.vocab        = vocab;
    g_mock_cfg.nkv          = 1;
    g_mock_cfg.hd_swa       = 16;
    g_mock_cfg.hd_glob      = 32;
    g_mock_cfg.local_ring   = 16;
    g_mock_cfg.global_ring  = 32;
    g_mock_cfg.global_sinks = 4;
    g_mock_cfg.global_win   = 28;
    g_mock_cfg.ple_rows     = 12;
    g_mock_cfg.emb_f32      = emb;
    g_mock_cfg.out_norm_f32 = out_norm;

    test_suite2_gemma4_batch_and_kv(gguf_path, tmpdir);
    test_suite3_g4_kernels();

    unlink(gguf_path);
    rmdir(tmpdir);
    free(emb);
    free(ple_tok);
    free(out_norm);

    printf("ALL GEMMA-4 OPT UNIT TESTS PASSED!\n");
    return 0;
}
