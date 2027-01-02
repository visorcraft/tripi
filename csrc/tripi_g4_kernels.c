/*
 * tripi_g4_kernels.c - Pure-C Zhouyi V3 OpenCL C Kernel Generators for Gemma-4 E2B (TNPU0003).
 */
#define _GNU_SOURCE

#include "tripi_g4_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *V3_CL_PRELUDE_HEAD =
    "typedef float float8 __attribute__((__vector_size__(32)));\n"
    "typedef int int8v __attribute__((__vector_size__(32)));\n"
    "typedef short short16 __attribute__((__vector_size__(32)));\n"
    "typedef char char32 __attribute__((__vector_size__(32)));\n"
    "typedef bool bool8 __attribute__((ext_vector_type(8)));\n"
    "typedef float float4 __attribute__((__vector_size__(16)));\n"
    "typedef half half8 __attribute__((__vector_size__(16)));\n"
    "typedef half half16 __attribute__((__vector_size__(32)));\n"
    "typedef half half4 __attribute__((__vector_size__(8)));\n"
    "#define ALL ((bool8)(1))\n"
    "#define VMAX(a, b) __builtin_aipu_max_tfp32_tfp32_pw((a), (a), (b), ALL)\n"
    "#define VMIN(a, b) __builtin_aipu_min_tfp32_tfp32_pw((a), (a), (b), ALL)\n"
    "#define VRCP(x)    __builtin_aipu_rcp_tfp32_pw((x), (x), ALL)\n"
    "#define VRSQRT(x)  __builtin_aipu_rsqrt_tfp32_pw((x), (x), ALL)\n"
    "#define VRINT(x)   __builtin_aipu_rint_tfp32_pw((x), (x), ALL)\n"
    "#define VF(n)      __builtin_aipu_cvt_tfp32_tw(n)\n"
    "#define VI(x)      __builtin_aipu_cvt_tw_tfp32(x)\n"
    "#define VSCAL2(x, n) __builtin_aipu_scal2_tfp32_tfp32_pw((x), (x), (n), ALL)\n"
    "#define BC(v)      ((float8){(v), (v), (v), (v), (v), (v), (v), (v)})\n"
    "#define CVT16(lo, hi) __builtin_aipu_cvtd_tfp16_tfp32_tfp32((lo), (hi))\n"
    "#define F8(a, b) __builtin_shufflevector((a), (b), 0, 1, 2, 3, 4, 5, 6, 7)\n";

static const char *G4_CL_PRELUDE_Z =
    "#define ZL(a, b) __builtin_shufflevector((a), (b), 0, 8, 1, 9, 2, 10, 3, 11)\n"
    "#define ZH(a, b) __builtin_shufflevector((a), (b), 4, 12, 5, 13, 6, 14, 7, 15)\n";

static const char *V3_CL_PRELUDE_DMA =
    "#define LSRAM_BASE 0xFA000000\n"
    "#define LSF(off) ((__global float*)(LSRAM_BASE + (off)))\n"
    "#define LSH(off) ((__global half*)(LSRAM_BASE + (off)))\n"
    "#define DMA_FILL(flag, desc, ls_off, ext)  __builtin_aipu_dma_inter(0, (flag) * 257, 0, 4, 0, 1, 0, (desc), LSRAM_BASE + (ls_off), (ext))\n"
    "#define DMA_DRAIN(flag, desc, ls_off, ext) __builtin_aipu_dma_inter(0, (flag) * 257, 0, 4, 0, 0, 0, (desc), LSRAM_BASE + (ls_off), (ext))\n"
    "#define DMA_WAIT(flag) __builtin_aipu_wfe_inter(~(1 << (flag)), 1)\n"
    "#define DMA_WAIT_ALL() __builtin_aipu_wfe_inter(0, 2)\n"
    "#define DESC(d, i) ((int)(d) + 64 * (i))\n"
    "#define ROWS2(a, b) ((float8){(a), (a), (a), (a), (b), (b), (b), (b)})\n"
    "#define NOUNROLL _Pragma(\"clang loop unroll(disable)\")\n";

static const char *G4_CL_PRELUDE_REDUCE =
    "static inline __attribute__((always_inline)) float hsum8(float8 v) {\n"
    "  return v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];\n"
    "}\n"
    "static inline __attribute__((always_inline)) float hmax8(float8 v) {\n"
    "  float m = v[0];\n"
    "  m = v[1] > m ? v[1] : m; m = v[2] > m ? v[2] : m; m = v[3] > m ? v[3] : m;\n"
    "  m = v[4] > m ? v[4] : m; m = v[5] > m ? v[5] : m; m = v[6] > m ? v[6] : m; m = v[7] > m ? v[7] : m;\n"
    "  return m;\n"
    "}\n";

static const char *V3_CL_EXP2_D4 =
    "static inline __attribute__((always_inline)) float8 exp2_d4(float8 t) {\n"
    "  t = VMAX(t, BC(-126.0f)); t = VMIN(t, BC(126.0f));\n"
    "  float8 k = VRINT(t); float8 f = t - k;\n"
    "  float8 p = BC(9.618129e-3f);\n"
    "  p = p * f + BC(5.550411e-2f); p = p * f + BC(2.402265e-1f);\n"
    "  p = p * f + BC(6.931472e-1f); p = p * f + BC(1.0f);\n"
    "  return VSCAL2(p, VI(k));\n"
    "}\n";

static const char *G4_CL_GELU =
    "static inline __attribute__((always_inline)) float8 gl(float8 u, float8 q) {\n"
    "  float8 z = u + BC(0.044715f) * u * u * u;\n"
    "  float8 e = exp2_d4(BC(-2.302208198546288f) * z);\n"
    "  return u * VRCP(BC(1.0f) + e) * q;\n"
    "}\n";

void tripi_v3_cl_append_prelude(TriPiV3Sb *sb, bool with_g4_ext) {
    tripi_v3_sb_puts(sb, V3_CL_PRELUDE_HEAD);
    if (with_g4_ext) tripi_v3_sb_puts(sb, G4_CL_PRELUDE_Z);
    tripi_v3_sb_puts(sb, V3_CL_PRELUDE_DMA);
    if (with_g4_ext) tripi_v3_sb_puts(sb, G4_CL_PRELUDE_REDUCE);
}

void tripi_v3_cl_append_exp2_d4(TriPiV3Sb *sb) {
    tripi_v3_sb_puts(sb, V3_CL_EXP2_D4);
}

void tripi_v3_cl_append_rms_a32f_compact_raw_body(TriPiV3Sb *sb, int nsl, int x0,
                                                  int xs, int o0, int ob, int iqr) {
    tripi_v3_sb_printf(sb,
        "  if (core_id < %d) {\n"
        "    int nk = (%d - core_id + 11) / 12;\n"
        "    { int s_ = core_id; DMA_FILL(0, DESC(desc, 0), %d, (int)(x + s_ * 128)); }\n"
        "    NOUNROLL for (int k = 0; k < nk; k++) {\n"
        "      int p = k & 1;\n"
        "      if (k + 1 < nk) {\n"
        "        int s_ = core_id + (k + 1) * 12;\n"
        "        if (p == 0) DMA_FILL(1, DESC(desc, 0), %d, (int)(x + s_ * 128));\n"
        "        else        DMA_FILL(0, DESC(desc, 0), %d, (int)(x + s_ * 128));\n"
        "      }\n"
        "      if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);\n"
        "      if (k >= 2) { if (p == 0) DMA_WAIT(2); else DMA_WAIT(3); }\n"
        "      __global float* X = LSF(%d) + p * %d;\n"
        "      __global half*  O = LSH(%d) + p * %d;\n"
        "      NOUNROLL for (int i = 0; i < %d; i++) {\n"
        "        __global float* x0 = X + (4 * i) * 128;\n"
        "        NOUNROLL for (int kq = 0; kq < 32; kq++) {\n"
        "          float8 t01 = F8(*(__global float4*)(x0 + 4 * kq), *(__global float4*)(x0 + 128 + 4 * kq));\n"
        "          float8 t23 = F8(*(__global float4*)(x0 + 256 + 4 * kq), *(__global float4*)(x0 + 384 + 4 * kq));\n"
        "          *(__global half16*)(O + (kq * %d + i) * 16) = CVT16(t01, t23);\n"
        "        }\n"
        "      }\n"
        "      int sl = core_id + k * 12;\n"
        "      if (p == 0) DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + sl * %d));\n"
        "      else        DMA_DRAIN(3, DESC(desc, 2), %d, (int)(out + sl * %d));\n"
        "    }\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n",
        nsl, nsl, x0, x0 + xs, x0, x0, xs / 4, o0, ob / 2, iqr, iqr,
        o0, 512 * iqr, o0 + ob, 512 * iqr);
}

void tripi_v3_cl_append_gated_act_a32d_compact_body(TriPiV3Sb *sb, const char *act_fn,
                                                    int nch, int up_j, int npr, int gb,
                                                    int out0, int ob, int iqr) {
    tripi_v3_sb_printf(sb,
        "  if (core_id < %d) {\n"
        "    int nk = (%d - core_id + 11) / 12;\n"
        "    { int j0_ = 4 * core_id, ju_ = j0_ + %d;\n"
        "      DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + (j0_ / 3) * %d));\n"
        "      DMA_FILL(2, DESC(desc, 0), %d, (int)(ct + (ju_ / 3) * %d)); }\n"
        "    for (int k = 0; k < nk; k++) {\n"
        "      int p = k & 1;\n"
        "      if (k >= 2) { if (p == 0) DMA_WAIT(3); else DMA_WAIT(2); }\n"
        "      if (k + 1 < nk) {\n"
        "        int j0_ = 4 * (core_id + (k + 1) * 12), ju_ = j0_ + %d;\n"
        "        if (p == 0) { DMA_FILL(1, DESC(desc, 0), %d, (int)(ct + (j0_ / 3) * %d)); DMA_FILL(3, DESC(desc, 0), %d, (int)(ct + (ju_ / 3) * %d)); }\n"
        "        else        { DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + (j0_ / 3) * %d)); DMA_FILL(2, DESC(desc, 0), %d, (int)(ct + (ju_ / 3) * %d)); }\n"
        "      }\n"
        "      if (p == 0) { DMA_WAIT(0); DMA_WAIT(2); } else { DMA_WAIT(1); DMA_WAIT(3); }\n"
        "      if (k >= 1) {\n"
        "        if (p == 0) DMA_DRAIN(2, DESC(desc, 1), %d, (int)(out + (core_id + (k - 1) * 12) * %d));\n"
        "        else        DMA_DRAIN(3, DESC(desc, 1), %d, (int)(out + (core_id + (k - 1) * 12) * %d));\n"
        "      }\n"
        "      __global float* G = LSF(p * %d); __global float* U = G + %d; __global half* O = LSH(%d + p * %d);\n"
        "      int j0 = 4 * (core_id + k * 12), ju0 = j0 + %d;\n"
        "      for (int jj = 0; jj < 4; jj++) {\n"
        "        int j = j0 + jj, ju = ju0 + jj;\n"
        "        __global float* g = G + ((j / 3 - j0 / 3) * %d + j %% 3) * %d;\n"
        "        __global float* q = U + ((ju / 3 - ju0 / 3) * %d + ju %% 3) * %d;\n"
        "        for (int i = 0; i < %d; i++) for (int cq = 0; cq < 4; cq++) {\n"
        "          __global float* gg = g + i * 64 + cq * 16; __global float* qq = q + i * 64 + cq * 16;\n"
        "          float8 t01 = %s(*(__global float8*)(gg), *(__global float8*)(qq));\n"
        "          float8 t23 = %s(*(__global float8*)(gg + 8), *(__global float8*)(qq + 8));\n"
        "          *(__global half16*)(O + ((4 * jj + cq) * %d + i) * 16) = CVT16(t01, t23);\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "    if ((nk - 1) & 1) DMA_DRAIN(1, DESC(desc, 1), %d, (int)(out + (core_id + (nk - 1) * 12) * %d));\n"
        "    else              DMA_DRAIN(0, DESC(desc, 1), %d, (int)(out + (core_id + (nk - 1) * 12) * %d));\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n",
        nch, nch, up_j, npr * 192, gb, npr * 192,
        up_j, 2 * gb, npr * 192, 3 * gb, npr * 192, npr * 192, gb, npr * 192,
        out0 + ob, 256 * iqr, out0, 256 * iqr,
        2 * gb, gb / 4, out0, ob, up_j,
        npr, 64 * iqr, npr, 64 * iqr, iqr, act_fn, act_fn, iqr,
        out0 + ob, 256 * iqr, out0, 256 * iqr);
}

static void sb_append_g4_prelude(TriPiV3Sb *sb) {
    tripi_v3_cl_append_prelude(sb, true);
}

static void sb_append_g4_exp_gelu(TriPiV3Sb *sb) {
    tripi_v3_cl_append_exp2_d4(sb);
    tripi_v3_sb_puts(sb, G4_CL_GELU);
}

static const char *G4_CL_FMA16 =
    "static inline __attribute__((always_inline)) float8 FMAE(float8 acc, half16 a, half16 b) {\n"
    "  __asm__ volatile(\"{ fmae %0.fp32, %1.fp16, %2.fp16, p7.w }\" : \"+t\"(acc) : \"t\"(a), \"t\"(b));\n"
    "  return acc;\n"
    "}\n"
    "static inline __attribute__((always_inline)) float8 FMAO(float8 acc, half16 a, half16 b) {\n"
    "  __asm__ volatile(\"{ fmao %0.fp32, %1.fp16, %2.fp16, p7.w }\" : \"+t\"(acc) : \"t\"(a), \"t\"(b));\n"
    "  return acc;\n"
    "}\n";

static void sb_append_norm_rope(TriPiV3Sb *sb, int hd, float eps) {
    int half = hd / 2;
    double inv_hd = 1.0 / (double)hd;
    tripi_v3_sb_printf(sb,
        "static inline __attribute__((always_inline)) void norm_rope(__global float* restrict dst, __global float* restrict src, __global float* restrict w, __global float* restrict cs) {\n"
        "  float8 acc = BC(0.0f);\n"
        "  for (int i = 0; i < %d; i += 8) { float8 v = *(__global float8*)(src + i); acc += v * v; }\n"
        "  float8 inv = BC(1.0f / __builtin_sqrtf(hsum8(acc) * %.10ef + %.10ef));\n"
        "  if (w) { for (int i = 0; i < %d; i += 8) *(__global float8*)(dst + i) = *(__global float8*)(src + i) * inv * *(__global float8*)(w + i); }\n"
        "  else   { for (int i = 0; i < %d; i += 8) *(__global float8*)(dst + i) = *(__global float8*)(src + i) * inv; }\n"
        "  if (cs) for (int i = 0; i < %d; i += 8) {\n"
        "    float8 a = *(__global float8*)(dst + i), b = *(__global float8*)(dst + %d + i);\n"
        "    float8 c = *(__global float8*)(cs + i), s = *(__global float8*)(cs + %d + i);\n"
        "    *(__global float8*)(dst + i) = a * c - b * s;\n"
        "    *(__global float8*)(dst + %d + i) = b * c + a * s;\n"
        "  }\n"
        "}\n",
        hd, inv_hd, (double)eps, hd, hd, half, half, half, half);
}

static int ga_block(int mr, int hg, int hd) {
    return mr * hg * hd + ((2 * mr * hg + 15) / 16) * 16;
}

int tripi_g4_attn_cfg(int nh, int nkv, int hd, int m, TriPiG4AttnCfg *out) {
    if (!out || nh <= 0 || nkv <= 0 || (nh % nkv) != 0 || hd <= 0 || m <= 0) return -1;
    int g = nh / nkv;
    /* Optimal 32 KiB LSRAM (HG, MR, BT, P) tiling matching fast-hist 2x2 QK+PV2 + ALT_KV:
     * - HD=256: HG=8, MR=1, BT=8 across ALL M (full 8-token SIMD fast-hist, 2x fewer KV DRAM reads).
     * - HD=512, M=8: ALT_KV 2-buffer HG=8, MR=1, BT=2, P=3 (eliminates BT=1 cliff, 100% 12-core waves!).
     * - HD=512, M!=8: 4-buffer HG=4, MR=1, BT=4 (full 4-token fast-hist, zero DMA stalls). */
    if (hd == 512 && g >= 8 && m == 8) {
        int mr = 1, hg = 8, bt = 2;
        int qs_b = mr * hg * hd * 2;
        int blk  = ga_block(mr, hg, hd);
        int tail = qs_b + blk * 4;
        if (tail + 3 * hd * 4 <= 32704 && tail + 2 * bt * hd * 2 <= 32704) {
            out->hg = hg; out->bt = bt; out->p = 3; out->mr = mr;
            out->blk_floats  = blk;
            out->part_floats = 3 * (nkv * (g / hg) * (m / mr)) * blk;
            return 0;
        }
    }
    int pref_hg = (hd == 256 && g >= 8) ? 8 : ((g >= 4 && (g % 4 == 0)) ? 4 : ((g >= 2 && (g % 2 == 0)) ? 2 : 1));
    int pref_min_bt = 4;

    static const int bts[6] = { 8, 6, 4, 3, 2, 1 };
    for (int pass = 0; pass < 2; pass++) {
        int min_bt = (pass == 0) ? pref_min_bt : 1;
        for (int hg = (pass == 0 ? pref_hg : g); hg >= 1; hg--) {
            if (g % hg != 0) continue;
            if (pass == 0 && hg > pref_hg) continue;
            int mr = 1;
            int qs_b = mr * hg * hd * 2;
            int blk  = ga_block(mr, hg, hd);
            int tail = qs_b + blk * 4;
            if (tail + 3 * hd * 4 > 32704) continue;
            for (int bi = 0; bi < 6; bi++) {
                int bt = bts[bi];
                if (bt < min_bt) continue;
                if (tail + 4 * bt * hd * 2 > 32704) continue;
                int nu = nkv * (g / hg) * (m / mr);
                int p = 1;
                if (nu < 12) {
                    if ((12 % nu) == 0) p = 12 / nu;
                    else if (nu == 8)   p = 3;
                    else                p = 12 / nu;
                }
                int comb_ls = p * hd * 4 + hd * 4 + p * 8;
                if (comb_ls > 32704) continue;
                out->hg = hg;
                out->bt = bt;
                out->p  = p;
                out->mr = mr;
                out->blk_floats  = blk;
                out->part_floats = p * nu * blk;
                return 0;
            }
        }
    }
    return -1;
}

static const char *G4_FOLD_REQ_ARGS = ", __global int* restrict reqw, __global int* restrict rdesc";
static const char *G4_FOLD_REQ_TAIL =
    "  { __global volatile int* rq_ = (__global volatile int*)LSF(0); rq_[0] = 1;\n"
    "    DMA_DRAIN(0, DESC(rdesc, 0), 0, (int)(reqw + core_id * 16)); }\n"
    "  DMA_WAIT_ALL();\n";

int tripi_g4_emit_cpu_ack_cl(TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap) {
    TriPiV3DescSpec ds[1] = { { 64u, 0, 0, 0 } };
    if (tripi_v3_desc_slots(ds, 1, out_desc, out_desc_len) != 0) return -1;
    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 2048);
    sb_append_g4_prelude(&sb);
    tripi_v3_sb_puts(&sb,
        "__kernel void cpu_ack(__global int* restrict out, __global int* restrict desc, const int core_id) {\n"
        "  if (core_id == 0) {\n"
        "    __global volatile int* w = (__global volatile int*)LSF(0); int v = 0;\n"
        "    for (int n = 0; n < 4194304 && v != 1; n++) {\n"
        "      DMA_FILL(0, DESC(desc, 0), 0, (int)out); DMA_WAIT(0); v = w[0];\n"
        "    }\n"
        "    w[0] = 0; DMA_DRAIN(0, DESC(desc, 0), 0, (int)out);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n");
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_rms_rec_cl(int c, int real, float eps,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap) {
    if (c <= 0 || (c % 16) != 0 || real < 1 || real > 48 || c * 4 + 64 > 32704) return -1;
    int h2 = c / 2;
    TriPiV3DescSpec ds[2] = { { (uint32_t)(c * 2), 0, 0, 0 }, { 64u, 0, 0, 0 } };
    if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 4096);
    sb_append_g4_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void rms_rec(__global float* restrict rec, __global float* restrict x, __global int* restrict desc, const int core_id) {\n"
        "  for (int r = core_id; r < %d; r += 12) {\n"
        "    __global float* xr = x + r * %d;\n"
        "    DMA_FILL(0, DESC(desc, 0), 0, (int)xr);\n"
        "    DMA_FILL(1, DESC(desc, 0), %d, (int)(xr + %d));\n"
        "    __global float* b = LSF(0); float8 acc = BC(0.0f);\n"
        "    DMA_WAIT(0);\n"
        "    NOUNROLL for (int k = 0; k < %d; k += 8) { float8 v = *(__global float8*)(b + k); acc += v * v; }\n"
        "    DMA_WAIT(1);\n"
        "    NOUNROLL for (int k = %d; k < %d; k += 8) { float8 v = *(__global float8*)(b + k); acc += v * v; }\n"
        "    __global float* o = LSF(%d);\n"
        "    o[0] = 1.0f / __builtin_sqrtf(hsum8(acc) * %.10ef + %.10ef);\n"
        "    DMA_DRAIN(2, DESC(desc, 1), %d, (int)(rec + r * 16));\n"
        "    DMA_WAIT(2);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        real, c, h2 * 4, h2, h2, h2, c, c * 4, 1.0 / (double)c, (double)eps, c * 4);
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_rms_a32f_cl(int c, int real, bool norm,
                              TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                              char *err, size_t err_cap) {
    return tripi_g4_emit_rms_a32f_ex_cl(c, real, 2, 32, norm, false, out_img, out_desc, out_desc_len, err, err_cap);
}

int tripi_g4_emit_rms_a32f_ex_cl(int c, int real, int nrb, int ks, bool norm, bool fold_req,
                                 TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                 char *err, size_t err_cap) {
    const char *req_args = fold_req ? G4_FOLD_REQ_ARGS : "";
    const char *req_tail = fold_req ? G4_FOLD_REQ_TAIL : "";
    if (real > 12) {
        if (real != 12 * nrb || (nrb != 2 && nrb != 4) || (ks != 8 && ks != 32)) return -1;
        int slice_k = 4 * ks;
        if (c <= 0 || (c % slice_k) != 0) return -1;
        int nsl = c / slice_k;
        int x0  = real * 64;
        int xb  = 12 * slice_k * 4;
        int w0  = x0 + xb;
        int wb  = norm ? (slice_k * 4) : 0;
        int o0  = w0 + wb;
        int ob  = ks * 96;
        if (o0 + ob > 32704) return -1;

        TriPiV3DescSpec ds[4] = {
            { (uint32_t)xb, (uint32_t)(slice_k * 4), (uint32_t)(c * 4), (uint32_t)(slice_k * 4) },
            { (uint32_t)(slice_k * 4), 0, 0, 0 },
            { (uint32_t)ob, 0, 0, 0 },
            { (uint32_t)(real * 64), 0, 0, 0 },
        };
        if (tripi_v3_desc_slots(ds, 4, out_desc, out_desc_len) != 0) return -1;

        TriPiV3Sb sb;
        tripi_v3_sb_init(&sb, 8192);
        sb_append_g4_prelude(&sb);
        if (norm) {
            tripi_v3_sb_printf(&sb,
                "__kernel void rms_a32f_nrb_norm(__global half* restrict out, __global float* restrict x, __global float* restrict w1, __global float* restrict rec, __global int* restrict desc%s, const int core_id) {\n"
                "  DMA_FILL(2, DESC(desc, 3), 0, (int)rec); DMA_WAIT(2);\n"
                "  __global float* R_ = LSF(0); __global float* X = LSF(%d); __global float* W = LSF(%d); __global half* O = LSH(%d);\n"
                "  for (int sl = core_id; sl < %d; sl += 12) {\n"
                "    DMA_FILL(1, DESC(desc, 1), %d, (int)(w1 + sl * %d)); DMA_WAIT(1);\n"
                "    for (int rb = 0; rb < %d; rb++) {\n"
                "      DMA_FILL(0, DESC(desc, 0), %d, (int)(x + rb * 12 * %d + sl * %d)); DMA_WAIT(0);\n"
                "      NOUNROLL for (int i = 0; i < 3; i++) {\n"
                "        int r0 = rb * 12 + 4 * i;\n"
                "        __global float* xp = X + (4 * i) * %d;\n"
                "        float8 i01 = ROWS2(R_[16 * r0], R_[16 * (r0 + 1)]), i23 = ROWS2(R_[16 * (r0 + 2)], R_[16 * (r0 + 3)]);\n"
                "        NOUNROLL for (int kq = 0; kq < %d; kq++) {\n"
                "          float4 w4 = *(__global float4*)(W + 4 * kq); float8 w8 = F8(w4, w4);\n"
                "          float8 t01 = F8(*(__global float4*)(xp + 4 * kq), *(__global float4*)(xp + %d + 4 * kq)) * i01 * w8;\n"
                "          float8 t23 = F8(*(__global float4*)(xp + %d + 4 * kq), *(__global float4*)(xp + %d + 4 * kq)) * i23 * w8;\n"
                "          *(__global half16*)(O + (kq * 3 + i) * 16) = CVT16(t01, t23);\n"
                "        }\n"
                "      }\n"
                "      DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + (sl * %d + rb) * %d)); DMA_WAIT(2);\n"
                "    }\n"
                "  }\n"
                "  DMA_WAIT_ALL();\n"
                "%s"
                "}\n",
                req_args, x0, w0, o0, nsl, w0, slice_k, nrb, x0, c, slice_k, slice_k, ks,
                slice_k, 2 * slice_k, 3 * slice_k, o0, nrb, ks * 48, req_tail);
        } else {
            tripi_v3_sb_printf(&sb,
                "__kernel void rms_a32f_nrb_raw(__global half* restrict out, __global float* restrict x, __global int* restrict desc%s, const int core_id) {\n"
                "  __global float* X = LSF(%d); __global half* O = LSH(%d);\n"
                "  for (int sl = core_id; sl < %d; sl += 12) {\n"
                "    for (int rb = 0; rb < %d; rb++) {\n"
                "      DMA_FILL(0, DESC(desc, 0), %d, (int)(x + rb * 12 * %d + sl * %d)); DMA_WAIT(0);\n"
                "      NOUNROLL for (int i = 0; i < 3; i++) {\n"
                "        __global float* xp = X + (4 * i) * %d;\n"
                "        NOUNROLL for (int kq = 0; kq < %d; kq++) {\n"
                "          float8 t01 = F8(*(__global float4*)(xp + 4 * kq), *(__global float4*)(xp + %d + 4 * kq));\n"
                "          float8 t23 = F8(*(__global float4*)(xp + %d + 4 * kq), *(__global float4*)(xp + %d + 4 * kq));\n"
                "          *(__global half16*)(O + (kq * 3 + i) * 16) = CVT16(t01, t23);\n"
                "        }\n"
                "      }\n"
                "      DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + (sl * %d + rb) * %d)); DMA_WAIT(2);\n"
                "    }\n"
                "  }\n"
                "  DMA_WAIT_ALL();\n"
                "%s"
                "}\n",
                req_args, x0, o0, nsl, nrb, x0, c, slice_k, slice_k, ks,
                slice_k, 2 * slice_k, 3 * slice_k, o0, nrb, ks * 48, req_tail);
        }
        int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
        tripi_v3_sb_free(&sb);
        return rc;
    }

    if (c <= 0 || (c % 128) != 0 || real < 1 || real > 12) return -1;
    int nsl = c / 128;
    int iqr = (real + 3) / 4;
    int xb  = 4 * iqr * 512;
    int wb  = norm ? 512 : 0;
    int xs  = xb + wb;
    int ob  = 1024 * iqr;
    int x0  = 1024;
    int o0  = x0 + 2 * xs;
    if (o0 + 2 * ob > 32704) return -1;

    TriPiV3DescSpec ds[4] = {
        { (uint32_t)(4 * iqr * 128 * 4), 512u, (uint32_t)(c * 4), 512u },
        { 512u, 0, 0, 0 },
        { (uint32_t)(1024 * iqr), 0, 0, 0 },
        { (uint32_t)(real * 64), 0, 0, 0 },
    };
    if (tripi_v3_desc_slots(ds, 4, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 8192);
    sb_append_g4_prelude(&sb);
    if (norm) {
        tripi_v3_sb_printf(&sb,
            "__kernel void rms_a32f_norm(__global half* restrict out, __global float* restrict x, __global float* restrict w1, __global float* restrict rec, __global int* restrict desc%s, const int core_id) {\n"
            "  if (core_id < %d) {\n"
            "    int nk = (%d - core_id + 11) / 12;\n"
            "    float inv[12];\n"
            "    DMA_FILL(2, DESC(desc, 3), 0, (int)rec); DMA_WAIT(2);\n"
            "    __global float* R_ = LSF(0);\n"
            "    NOUNROLL for (int r = 0; r < %d; r++) inv[r] = r < %d ? R_[16 * r] : 0.0f;\n"
            "    { int s_ = core_id; DMA_FILL(0, DESC(desc, 0), %d, (int)(x + s_ * 128)); DMA_FILL(0, DESC(desc, 1), %d, (int)(w1 + s_ * 128)); }\n"
            "    NOUNROLL for (int k = 0; k < nk; k++) {\n"
            "      int p = k & 1;\n"
            "      if (k + 1 < nk) {\n"
            "        int s_ = core_id + (k + 1) * 12;\n"
            "        if (p == 0) { DMA_FILL(1, DESC(desc, 0), %d, (int)(x + s_ * 128)); DMA_FILL(1, DESC(desc, 1), %d, (int)(w1 + s_ * 128)); }\n"
            "        else        { DMA_FILL(0, DESC(desc, 0), %d, (int)(x + s_ * 128)); DMA_FILL(0, DESC(desc, 1), %d, (int)(w1 + s_ * 128)); }\n"
            "      }\n"
            "      if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);\n"
            "      if (k >= 2) { if (p == 0) DMA_WAIT(2); else DMA_WAIT(3); }\n"
            "      __global float* X = LSF(%d) + p * %d;\n"
            "      __global float* W = X + %d;\n"
            "      __global half*  O = LSH(%d) + p * %d;\n"
            "      NOUNROLL for (int i = 0; i < %d; i++) {\n"
            "        __global float* x0 = X + (4 * i) * 128;\n"
            "        float8 i01 = ROWS2(inv[4 * i], inv[4 * i + 1]), i23 = ROWS2(inv[4 * i + 2], inv[4 * i + 3]);\n"
            "        NOUNROLL for (int kq = 0; kq < 32; kq++) {\n"
            "          float4 w4 = *(__global float4*)(W + 4 * kq); float8 w8 = F8(w4, w4);\n"
            "          float8 t01 = F8(*(__global float4*)(x0 + 4 * kq), *(__global float4*)(x0 + 128 + 4 * kq)) * i01 * w8;\n"
            "          float8 t23 = F8(*(__global float4*)(x0 + 256 + 4 * kq), *(__global float4*)(x0 + 384 + 4 * kq)) * i23 * w8;\n"
            "          *(__global half16*)(O + (kq * %d + i) * 16) = CVT16(t01, t23);\n"
            "        }\n"
            "      }\n"
            "      int sl = core_id + k * 12;\n"
            "      if (p == 0) DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + sl * %d));\n"
            "      else        DMA_DRAIN(3, DESC(desc, 2), %d, (int)(out + sl * %d));\n"
            "    }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "%s"
            "}\n",
            req_args, nsl, nsl, 4 * iqr, real, x0, x0 + xb,
            x0 + xs, x0 + xs + xb, x0, x0 + xb,
            x0, xs / 4, xb / 4, o0, ob / 2, iqr, iqr,
            o0, 512 * iqr, o0 + ob, 512 * iqr, req_tail);
    } else {
        tripi_v3_sb_printf(&sb,
            "__kernel void rms_a32f_raw(__global half* restrict out, __global float* restrict x, __global int* restrict desc%s, const int core_id) {\n",
            req_args);
        tripi_v3_cl_append_rms_a32f_compact_raw_body(&sb, nsl, x0, xs, o0, ob, iqr);
        tripi_v3_sb_printf(&sb, "%s}\n", req_tail);
    }
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_pnres_cl(int c, int nrb, int real, float eps,
                           TriPiV3Image *out_pnss, TriPiV3Image *out_pnap,
                           uint8_t **out_desc, size_t *out_desc_len,
                           char *err, size_t err_cap) {
    if (real > 12) {
        if (c <= 0 || (c % 16) != 0 || real != 12 * nrb || (nrb != 2 && nrb != 4)) return -1;
        int ng = (c + 47) / 48;
        int tl = 48 * ng - c;
        int tw = 48 - tl;
        int cb = 2304;
        int xo = cb;
        int so = xo + 12 * 48 * 4;
        int wo = so + 12 * 64;
        if (wo + 48 * 4 > 32704) return -1;
        TriPiV3DescSpec ds[6] = {
            { 2304u, 0, 0, 0 },
            { (uint32_t)(12 * 48 * 4), (uint32_t)(48 * 4), (uint32_t)(c * 4), (uint32_t)(48 * 4) },
            { 12u * 64u, 0, 0, 0 },
            { 48u * 4u, 0, 0, 0 },
            { (uint32_t)(12 * tw * 4), (uint32_t)(tw * 4), (uint32_t)(c * 4), (uint32_t)(tw * 4) },
            { (uint32_t)(tw * 4), 0, 0, 0 },
        };
        if (tripi_v3_desc_slots(ds, tl ? 6 : 4, out_desc, out_desc_len) != 0) return -1;

        char tail_cond[64] = "";
        if (tl) snprintf(tail_cond, sizeof(tail_cond), "if (g * 48 + s * 16 < %d) ", c);

        TriPiV3Sb sb;
        tripi_v3_sb_init(&sb, 6144);
        sb_append_g4_prelude(&sb);
        tripi_v3_sb_printf(&sb,
            "__kernel void pnss_nrb(__global float* restrict ss, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n"
            "  int g0 = core_id * %d / 12, g1 = (core_id + 1) * %d / 12;\n"
            "  NOUNROLL for (int rb = 0; rb < %d; rb++) {\n"
            "    float8 a0 = BC(0.0f), a1 = BC(0.0f), a2 = BC(0.0f), a3 = BC(0.0f), a4 = BC(0.0f), a5 = BC(0.0f);\n"
            "    NOUNROLL for (int g = g0; g < g1; g++) {\n"
            "      DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + g * %d + rb * 576)); DMA_WAIT(0);\n"
            "      NOUNROLL for (int s = 0; s < 3; s++) %s{\n"
            "        __global float* q = LSF(0) + s * 192;\n"
            "        NOUNROLL for (int jt = 0; jt < 4; jt++) {\n"
            "          __global float* p0 = q + jt * 16;\n"
            "          float8 v0 = *(__global float8*)(p0 +   0); a0 += v0 * v0;\n"
            "          float8 v1 = *(__global float8*)(p0 +   8); a1 += v1 * v1;\n"
            "          float8 v2 = *(__global float8*)(p0 +  64); a2 += v2 * v2;\n"
            "          float8 v3 = *(__global float8*)(p0 +  72); a3 += v3 * v3;\n"
            "          float8 v4 = *(__global float8*)(p0 + 128); a4 += v4 * v4;\n"
            "          float8 v5 = *(__global float8*)(p0 + 136); a5 += v5 * v5;\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    __global float* so = ss + (rb * 12 + core_id) * 16;\n"
            "    *(__global float4*)(so +  0) = (float4){ a0[0]+a0[1]+a0[2]+a0[3], a0[4]+a0[5]+a0[6]+a0[7], a1[0]+a1[1]+a1[2]+a1[3], a1[4]+a1[5]+a1[6]+a1[7] };\n"
            "    *(__global float4*)(so +  4) = (float4){ a2[0]+a2[1]+a2[2]+a2[3], a2[4]+a2[5]+a2[6]+a2[7], a3[0]+a3[1]+a3[2]+a3[3], a3[4]+a3[5]+a3[6]+a3[7] };\n"
            "    *(__global float4*)(so +  8) = (float4){ a4[0]+a4[1]+a4[2]+a4[3], a4[4]+a4[5]+a4[6]+a4[7], a5[0]+a5[1]+a5[2]+a5[3], a5[4]+a5[5]+a5[6]+a5[7] };\n"
            "    *(__global float4*)(so + 12) = (float4){ 0.0f, 0.0f, 0.0f, 0.0f };\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            ng, ng, nrb, nrb * 576, tail_cond);
        int rc = tripi_v3_compile_cl(sb.data, out_pnss, err, err_cap);
        tripi_v3_sb_free(&sb);
        if (rc != 0) return rc;

        tripi_v3_sb_init(&sb, 8192);
        sb_append_g4_prelude(&sb);
        if (tl) {
            tripi_v3_sb_printf(&sb,
                "__kernel void pnap_nrb(__global float* restrict out, __global float* restrict x, __global float* restrict ct, __global float* restrict wv, __global float* restrict ss, __global int* restrict desc, const int core_id) {\n"
                "  float sc = wv[%d]; float4 s4 = (float4){sc, sc, sc, sc};\n"
                "  __global float* C = LSF(0); __global float* X = LSF(%d); __global float* S = LSF(%d); __global float* Wl = LSF(%d);\n"
                "  NOUNROLL for (int rb = 0; rb < %d; rb++) {\n"
                "    float inv[12];\n"
                "    DMA_FILL(2, DESC(desc, 2), %d, (int)(ss + rb * 192)); DMA_WAIT(2);\n"
                "    NOUNROLL for (int r = 0; r < 12; r++) {\n"
                "      float sm = 0.0f; for (int t = 0; t < 12; t++) sm += S[t * 16 + r];\n"
                "      inv[r] = 1.0f / __builtin_sqrtf(sm * %.10ef + %.10ef);\n"
                "    }\n"
                "    NOUNROLL for (int g = core_id; g < %d; g += 12) {\n"
                "      if (g == %d) {\n"
                "        DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + g * %d + rb * 576));\n"
                "        DMA_FILL(1, DESC(desc, 4), %d, (int)(x + rb * 12 * %d + g * 48));\n"
                "        DMA_FILL(3, DESC(desc, 5), %d, (int)(wv + g * 48));\n"
                "        DMA_WAIT(0); DMA_WAIT(1); DMA_WAIT(3);\n"
                "        NOUNROLL for (int k = 0; k < %d; k += 4) {\n"
                "          __global float* q = C + (k / 16) * 192 + ((k %% 16) / 4) * 16;\n"
                "          float4 w4 = *(__global float4*)(Wl + k);\n"
                "          NOUNROLL for (int r = 0; r < 12; r++) {\n"
                "            float4 iv = (float4){inv[r], inv[r], inv[r], inv[r]};\n"
                "            *(__global float4*)(X + r * %d + k) = (*(__global float4*)(X + r * %d + k) + *(__global float4*)(q + (r / 4) * 64 + (r %% 4) * 4) * iv * w4) * s4;\n"
                "          }\n"
                "        }\n"
                "        DMA_DRAIN(3, DESC(desc, 4), %d, (int)(out + rb * 12 * %d + g * 48)); DMA_WAIT(3);\n"
                "      } else {\n"
                "        DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + g * %d + rb * 576));\n"
                "        DMA_FILL(1, DESC(desc, 1), %d, (int)(x + rb * 12 * %d + g * 48));\n"
                "        DMA_FILL(3, DESC(desc, 3), %d, (int)(wv + g * 48));\n"
                "        DMA_WAIT(0); DMA_WAIT(1); DMA_WAIT(3);\n"
                "        NOUNROLL for (int k = 0; k < 48; k += 4) {\n"
                "          __global float* q = C + (k / 16) * 192 + ((k %% 16) / 4) * 16;\n"
                "          float4 w4 = *(__global float4*)(Wl + k);\n"
                "          NOUNROLL for (int r = 0; r < 12; r++) {\n"
                "            float4 iv = (float4){inv[r], inv[r], inv[r], inv[r]};\n"
                "            *(__global float4*)(X + r * 48 + k) = (*(__global float4*)(X + r * 48 + k) + *(__global float4*)(q + (r / 4) * 64 + (r %% 4) * 4) * iv * w4) * s4;\n"
                "          }\n"
                "        }\n"
                "        DMA_DRAIN(3, DESC(desc, 1), %d, (int)(out + rb * 12 * %d + g * 48)); DMA_WAIT(3);\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  DMA_WAIT_ALL();\n"
                "}\n",
                c, xo, so, wo, nrb, so, 1.0 / (double)c, (double)eps, ng, ng - 1,
                nrb * 576, xo, c, wo, tw, tw, tw, xo, c,
                nrb * 576, xo, c, wo, xo, c);
        } else {
            tripi_v3_sb_printf(&sb,
                "__kernel void pnap_nrb(__global float* restrict out, __global float* restrict x, __global float* restrict ct, __global float* restrict wv, __global float* restrict ss, __global int* restrict desc, const int core_id) {\n"
                "  float sc = wv[%d]; float4 s4 = (float4){sc, sc, sc, sc};\n"
                "  __global float* C = LSF(0); __global float* X = LSF(%d); __global float* S = LSF(%d); __global float* Wl = LSF(%d);\n"
                "  NOUNROLL for (int rb = 0; rb < %d; rb++) {\n"
                "    float inv[12];\n"
                "    DMA_FILL(2, DESC(desc, 2), %d, (int)(ss + rb * 192)); DMA_WAIT(2);\n"
                "    NOUNROLL for (int r = 0; r < 12; r++) {\n"
                "      float sm = 0.0f; for (int t = 0; t < 12; t++) sm += S[t * 16 + r];\n"
                "      inv[r] = 1.0f / __builtin_sqrtf(sm * %.10ef + %.10ef);\n"
                "    }\n"
                "    NOUNROLL for (int g = core_id; g < %d; g += 12) {\n"
                "      DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + g * %d + rb * 576));\n"
                "      DMA_FILL(1, DESC(desc, 1), %d, (int)(x + rb * 12 * %d + g * 48));\n"
                "      DMA_FILL(3, DESC(desc, 3), %d, (int)(wv + g * 48));\n"
                "      DMA_WAIT(0); DMA_WAIT(1); DMA_WAIT(3);\n"
                "      NOUNROLL for (int k = 0; k < 48; k += 4) {\n"
                "        __global float* q = C + (k / 16) * 192 + ((k %% 16) / 4) * 16;\n"
                "        float4 w4 = *(__global float4*)(Wl + k);\n"
                "        NOUNROLL for (int r = 0; r < 12; r++) {\n"
                "          float4 iv = (float4){inv[r], inv[r], inv[r], inv[r]};\n"
                "          *(__global float4*)(X + r * 48 + k) = (*(__global float4*)(X + r * 48 + k) + *(__global float4*)(q + (r / 4) * 64 + (r %% 4) * 4) * iv * w4) * s4;\n"
                "        }\n"
                "      }\n"
                "      DMA_DRAIN(3, DESC(desc, 1), %d, (int)(out + rb * 12 * %d + g * 48)); DMA_WAIT(3);\n"
                "    }\n"
                "  }\n"
                "  DMA_WAIT_ALL();\n"
                "}\n",
                c, xo, so, wo, nrb, so, 1.0 / (double)c, (double)eps, ng, nrb * 576, xo, c, wo, xo, c);
        }
        rc = tripi_v3_compile_cl(sb.data, out_pnap, err, err_cap);
        tripi_v3_sb_free(&sb);
        return rc;
    }

    if (c <= 0 || (c % 16) != 0 || nrb != 2 || real < 1 || real > 12) return -1;
    int ng  = (c + 47) / 48;
    int gm  = (ng + 11) / 12;
    int iqr = (real + 3) / 4;
    int pb  = 256 * iqr;
    int tl  = 48 * ng - c;
    int gu  = 1;
    for (int g = 1; g <= gm; g++) {
        int need = ((g - 1) * 3 * nrb + 3) * pb + real * g * 48 * 4 + 12 * 64 + g * 48 * 4;
        if (need <= 32704) gu = g;
    }
    int nu   = (ng + gu - 1) / gu;
    if (nu < 12) nu = 12;
    int cmax = (gm > gu) ? gm : gu;
    int x0   = cmax;
    int xt   = x0 + gu;
    int ss   = xt + (tl ? gu : 0);
    int w0   = ss + 1;
    int wt   = w0 + gu;
    int n_ds = wt + (tl ? gu : 0);
    TriPiV3DescSpec *ds = (TriPiV3DescSpec *)calloc((size_t)n_ds, sizeof(TriPiV3DescSpec));
    if (!ds) return -1;
    for (int g = 1; g <= cmax; g++) {
        ds[g - 1] = (TriPiV3DescSpec){ (uint32_t)(((g - 1) * 3 * nrb + 3) * pb), (uint32_t)pb, 768u, (uint32_t)pb };
    }
    for (int g = 1; g <= gu; g++) {
        ds[x0 + g - 1] = (TriPiV3DescSpec){ (uint32_t)(real * g * 48 * 4), (uint32_t)(g * 48 * 4), (uint32_t)(c * 4), (uint32_t)(g * 48 * 4) };
        if (tl) {
            int tw = g * 48 - tl;
            ds[xt + g - 1] = (TriPiV3DescSpec){ (uint32_t)(real * tw * 4), (uint32_t)(tw * 4), (uint32_t)(c * 4), (uint32_t)(tw * 4) };
        }
        ds[w0 + g - 1] = (TriPiV3DescSpec){ (uint32_t)(g * 48 * 4), 0, 0, 0 };
        if (tl) ds[wt + g - 1] = (TriPiV3DescSpec){ (uint32_t)((g * 48 - tl) * 4), 0, 0, 0 };
    }
    ds[ss] = (TriPiV3DescSpec){ 12u * 64u, 0, 0, 0 };
    int drc = tripi_v3_desc_slots(ds, n_ds, out_desc, out_desc_len);
    free(ds);
    if (drc != 0) return -1;

    int f_stride = pb / 4;
    /* 1. pnss */
    char tail_cond[64] = "";
    if (tl) snprintf(tail_cond, sizeof(tail_cond), "if ((g0 + gg) * 48 + s * 16 < %d) ", c);
    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 6144);
    sb_append_g4_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void pnss(__global float* restrict ss, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n"
        "  int g0 = core_id * %d / 12, g1 = (core_id + 1) * %d / 12, gn = g1 - g0;\n"
        "  float4 acc[%d]; for (int r = 0; r < %d; r++) acc[r] = (float4){0.0f, 0.0f, 0.0f, 0.0f};\n"
        "  if (gn > 0) {\n"
        "    DMA_FILL(0, DESC(desc, gn - 1), 0, (int)(ct + g0 * %d)); DMA_WAIT(0);\n"
        "    NOUNROLL for (int gg = 0; gg < gn; gg++) NOUNROLL for (int s = 0; s < 3; s++) %s{\n"
        "      __global float* q = LSF(0) + (gg * %d + s) * %d;\n"
        "      NOUNROLL for (int jt = 0; jt < 4; jt++) for (int r = 0; r < %d; r++) {\n"
        "        float4 v = *(__global float4*)(q + (r / 4) * 64 + jt * 16 + (r %% 4) * 4); acc[r] += v * v;\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  float o[16];\n"
        "  for (int r = 0; r < 16; r++) o[r] = (r < %d) ? (acc[r][0] + acc[r][1] + acc[r][2] + acc[r][3]) : 0.0f;\n"
        "  for (int r = 0; r < 16; r += 4) *(__global float4*)(ss + core_id * 16 + r) = (float4){o[r], o[r+1], o[r+2], o[r+3]};\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        ng, ng, real, real, 3 * nrb * 192,
        tail_cond,
        3 * nrb, f_stride, real, real);
    int rc = tripi_v3_compile_cl(sb.data, out_pnss, err, err_cap);
    tripi_v3_sb_free(&sb);
    if (rc != 0) return rc;

    /* 2. pnap */
    int cb = ((gu - 1) * 3 * nrb + 3) * pb;
    int xo = cb;
    int so = xo + real * gu * 48 * 4;
    int wo = so + 12 * 64;
    char xd_expr[64], wd_expr[64];
    if (tl) {
        snprintf(xd_expr, sizeof(xd_expr), "tail ? (%d + gn - 1) : (%d + gn - 1)", xt, x0);
        snprintf(wd_expr, sizeof(wd_expr), "tail ? (%d + gn - 1) : (%d + gn - 1)", wt, w0);
    } else {
        snprintf(xd_expr, sizeof(xd_expr), "%d + gn - 1", x0);
        snprintf(wd_expr, sizeof(wd_expr), "%d + gn - 1", w0);
    }
    tripi_v3_sb_init(&sb, 8192);
    sb_append_g4_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void pnap(__global float* restrict out, __global float* restrict x, __global float* restrict ct, __global float* restrict wv, __global float* restrict ss, __global int* restrict desc, const int core_id) {\n"
        "  float inv[%d]; int have = 0;\n"
        "  float sc = wv[%d]; float4 s4 = (float4){sc, sc, sc, sc};\n"
        "  for (int u = core_id; u < %d; u += 12) {\n"
        "    int g0 = u * %d / %d, g1 = (u + 1) * %d / %d, gn = g1 - g0;\n"
        "    int tail = (g1 == %d);\n"
        "    int W = gn * 48 - (tail ? %d : 0);\n"
        "    if (gn > 0) {\n"
        "      int xd = %s;\n"
        "      int wd = %s;\n"
        "      DMA_FILL(0, DESC(desc, gn - 1), 0, (int)(ct + g0 * %d));\n"
        "      DMA_FILL(1, DESC(desc, xd), %d, (int)(x + g0 * 48));\n"
        "      if (!have) DMA_FILL(2, DESC(desc, %d), %d, (int)ss);\n"
        "      DMA_FILL(3, DESC(desc, wd), %d, (int)(wv + g0 * 48));\n"
        "      if (!have) {\n"
        "        DMA_WAIT(2); __global float* S = LSF(%d);\n"
        "        for (int r = 0; r < %d; r++) {\n"
        "          float sm = 0.0f; for (int t = 0; t < 12; t++) sm += S[t * 16 + r];\n"
        "          inv[r] = 1.0f / __builtin_sqrtf(sm * %.10ef + %.10ef);\n"
        "        }\n"
        "        have = 1;\n"
        "      }\n"
        "      DMA_WAIT(0); DMA_WAIT(1); DMA_WAIT(3);\n"
        "      __global float* C = LSF(0); __global float* X = LSF(%d); __global float* Wl = LSF(%d);\n"
        "      for (int k = 0; k < W; k += 4) {\n"
        "        __global float* q = C + ((k / 48) * %d + (k %% 48) / 16) * %d + ((k %% 16) / 4) * 16;\n"
        "        float4 w4 = *(__global float4*)(Wl + k);\n"
        "        for (int r = 0; r < %d; r++) {\n"
        "          float4 iv = (float4){inv[r], inv[r], inv[r], inv[r]};\n"
        "          *(__global float4*)(X + r * W + k) = (*(__global float4*)(X + r * W + k) + *(__global float4*)(q + (r / 4) * 64 + (r %% 4) * 4) * iv * w4) * s4;\n"
        "        }\n"
        "      }\n"
        "      DMA_DRAIN(3, DESC(desc, xd), %d, (int)(out + g0 * 48)); DMA_WAIT(3);\n"
        "    }\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        real, c, nu, ng, nu, ng, nu, ng, tl,
        xd_expr, wd_expr,
        3 * nrb * 192, xo, ss, so, wo, so, real, 1.0 / (double)c, (double)eps,
        xo, wo, 3 * nrb, f_stride, real, xo);
    rc = tripi_v3_compile_cl(sb.data, out_pnap, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_geglu_cl(int m_dim, int nrb, int real,
                           TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                           char *err, size_t err_cap) {
    return tripi_g4_emit_geglu_ex_cl(m_dim, nrb, real, 32, false, out_img, out_desc, out_desc_len, err, err_cap);
}

int tripi_g4_emit_geglu_ex_cl(int m_dim, int nrb, int real, int ks, bool fold_req,
                              TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                              char *err, size_t err_cap) {
    const char *req_args = fold_req ? G4_FOLD_REQ_ARGS : "";
    const char *req_tail = fold_req ? G4_FOLD_REQ_TAIL : "";
    if (real > 12) {
        if (real != 12 * nrb || (nrb != 2 && nrb != 4) || (ks != 8 && ks != 32)) return -1;
        int slice_k = 4 * ks;
        if (m_dim <= 0 || (m_dim % slice_k) != 0) return -1;
        int nsl = m_dim / slice_k;
        int max_g = (slice_k + 47) / 48 + 1; /* 2 for ks=8, 4 for ks=32 */
        int gb = max_g * 2304;
        int u0 = gb;
        int o0 = 2 * gb;
        int ob = ks * 96;
        if (o0 + ob > 32704) return -1;
        TriPiV3DescSpec ds[5];
        for (int g = 0; g < 4; g++) {
            ds[g] = (TriPiV3DescSpec){ (uint32_t)((g + 1) * 2304), 2304u, (uint32_t)(nrb * 2304), 2304u };
        }
        ds[4] = (TriPiV3DescSpec){ (uint32_t)ob, 0, 0, 0 };
        if (tripi_v3_desc_slots(ds, 5, out_desc, out_desc_len) != 0) return -1;

        TriPiV3Sb sb;
        tripi_v3_sb_init(&sb, 6144);
        sb_append_g4_prelude(&sb);
        sb_append_g4_exp_gelu(&sb);
        tripi_v3_sb_printf(&sb,
            "__kernel void geglu_nrb(__global half* restrict out, __global float* restrict ct, __global int* restrict desc%s, const int core_id) {\n"
            "  __global float* G = LSF(0); __global float* U = LSF(%d); __global half* O = LSH(%d);\n"
            "  for (int sl = core_id; sl < %d; sl += 12) {\n"
            "    int col0 = sl * %d, colu0 = %d + col0;\n"
            "    int ga = col0 / 48, gb_ = (col0 + %d) / 48, gn = gb_ - ga + 1;\n"
            "    int gua = colu0 / 48, gub = (colu0 + %d) / 48, gnu = gub - gua + 1;\n"
            "    for (int rb = 0; rb < %d; rb++) {\n"
            "      DMA_FILL(0, DESC(desc, gn - 1), 0, (int)(ct + ga * %d + rb * 576));\n"
            "      DMA_FILL(1, DESC(desc, gnu - 1), %d, (int)(ct + gua * %d + rb * 576));\n"
            "      DMA_WAIT(0); DMA_WAIT(1);\n"
            "      for (int kq = 0; kq < %d; kq++) {\n"
            "        int col = col0 + 4 * kq, colu = colu0 + 4 * kq;\n"
            "        __global float* gp = G + ((col / 48 - ga) * 3 + (col %% 48) / 16) * 192 + ((col %% 16) / 4) * 16;\n"
            "        __global float* up = U + ((colu / 48 - gua) * 3 + (colu %% 48) / 16) * 192 + ((colu %% 16) / 4) * 16;\n"
            "        for (int i = 0; i < 3; i++) {\n"
            "          float8 t01 = gl(*(__global float8*)(gp + i * 64), *(__global float8*)(up + i * 64));\n"
            "          float8 t23 = gl(*(__global float8*)(gp + i * 64 + 8), *(__global float8*)(up + i * 64 + 8));\n"
            "          *(__global half16*)(O + (kq * 3 + i) * 16) = CVT16(t01, t23);\n"
            "        }\n"
            "      }\n"
            "      DMA_DRAIN(2, DESC(desc, 4), %d, (int)(out + (sl * %d + rb) * %d)); DMA_WAIT(2);\n"
            "    }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "%s"
            "}\n",
            req_args, u0, o0, nsl, slice_k, m_dim, slice_k - 1, slice_k - 1, nrb,
            nrb * 576, u0, nrb * 576, ks, o0, nrb, ks * 48, req_tail);
        int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
        tripi_v3_sb_free(&sb);
        return rc;
    }

    if (m_dim <= 0 || (m_dim % 64) != 0 || real < 1 || real > 12 || nrb != 2) return -1;
    int iqr  = (real + 3) / 4;
    int nch  = m_dim / 64;
    int npr  = 3 * nrb;
    int pb   = 256 * iqr;
    int gb   = (npr + 3) * pb;
    int ob   = 512 * iqr;
    int out0 = 4 * gb;
    TriPiV3DescSpec ds[2] = {
        { (uint32_t)gb, (uint32_t)pb, 768u, (uint32_t)pb },
        { (uint32_t)ob, 0, 0, 0 },
    };
    if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 8192);
    sb_append_g4_prelude(&sb);
    sb_append_g4_exp_gelu(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void geglu_a32d(__global half* restrict out, __global float* restrict ct, __global int* restrict desc%s, const int core_id) {\n",
        req_args);
    tripi_v3_cl_append_gated_act_a32d_compact_body(&sb, "gl", nch, m_dim / 16, npr, gb, out0, ob, iqr);
    tripi_v3_sb_printf(&sb, "%s}\n", req_tail);
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_gmul_cl(int m_dim, int nrb, int real,
                          TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                          char *err, size_t err_cap) {
    return tripi_g4_emit_gmul_ex_cl(m_dim, nrb, real, 32, false, out_img, out_desc, out_desc_len, err, err_cap);
}

int tripi_g4_emit_gmul_ex_cl(int m_dim, int nrb, int real, int ks, bool fold_req,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap) {
    const char *req_args = fold_req ? G4_FOLD_REQ_ARGS : "";
    const char *req_tail = fold_req ? G4_FOLD_REQ_TAIL : "";
    if (real > 12) {
        if (real != 12 * nrb || (nrb != 2 && nrb != 4) || (ks != 8 && ks != 32)) return -1;
        int slice_k = 4 * ks;
        if (m_dim <= 0 || (m_dim % slice_k) != 0) return -1;
        int nsl = m_dim / slice_k;
        int max_g = (slice_k + 47) / 48 + 1;
        int cb = max_g * 2304;
        int po = cb;
        int ao = po + 12 * slice_k * 4;
        int ob = ks * 96;
        if (ao + ob > 32704) return -1;
        TriPiV3DescSpec ds[6];
        for (int g = 0; g < 4; g++) {
            ds[g] = (TriPiV3DescSpec){ (uint32_t)((g + 1) * 2304), 2304u, (uint32_t)(nrb * 2304), 2304u };
        }
        ds[4] = (TriPiV3DescSpec){ (uint32_t)(12 * slice_k * 4), (uint32_t)(slice_k * 4), (uint32_t)(m_dim * 4), (uint32_t)(slice_k * 4) };
        ds[5] = (TriPiV3DescSpec){ (uint32_t)ob, 0, 0, 0 };
        if (tripi_v3_desc_slots(ds, 6, out_desc, out_desc_len) != 0) return -1;

        TriPiV3Sb sb;
        tripi_v3_sb_init(&sb, 6144);
        sb_append_g4_prelude(&sb);
        sb_append_g4_exp_gelu(&sb);
        tripi_v3_sb_printf(&sb,
            "__kernel void gmul_nrb(__global half* restrict out, __global float* restrict ct, __global float* restrict pl, __global int* restrict pidx, __global int* restrict desc%s, const int core_id) {\n"
            "  pl += pidx[0];\n"
            "  __global float* C = LSF(0); __global float* P = LSF(%d); __global half* A = LSH(%d);\n"
            "  for (int sl = core_id; sl < %d; sl += 12) {\n"
            "    int col0 = sl * %d, ga = col0 / 48, gb = (col0 + %d) / 48, gn = gb - ga + 1;\n"
            "    for (int rb = 0; rb < %d; rb++) {\n"
            "      DMA_FILL(0, DESC(desc, gn - 1), 0, (int)(ct + ga * %d + rb * 576));\n"
            "      DMA_FILL(1, DESC(desc, 4), %d, (int)(pl + rb * 12 * %d + col0));\n"
            "      DMA_WAIT(0); DMA_WAIT(1);\n"
            "      for (int kq = 0; kq < %d; kq++) {\n"
            "        int col = col0 + 4 * kq;\n"
            "        __global float* g = C + ((col / 48 - ga) * 3 + (col %% 48) / 16) * 192 + ((col %% 16) / 4) * 16;\n"
            "        for (int i = 0; i < 3; i++) {\n"
            "          __global float* Pi = P + (4 * i) * %d;\n"
            "          float8 p01 = F8(*(__global float4*)(Pi + 4 * kq), *(__global float4*)(Pi + %d + 4 * kq));\n"
            "          float8 p23 = F8(*(__global float4*)(Pi + %d + 4 * kq), *(__global float4*)(Pi + %d + 4 * kq));\n"
            "          float8 t01 = gl(*(__global float8*)(g + i * 64), p01), t23 = gl(*(__global float8*)(g + i * 64 + 8), p23);\n"
            "          *(__global half16*)(A + (kq * 3 + i) * 16) = CVT16(t01, t23);\n"
            "        }\n"
            "      }\n"
            "      DMA_DRAIN(2, DESC(desc, 5), %d, (int)(out + (sl * %d + rb) * %d)); DMA_WAIT(2);\n"
            "    }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "%s"
            "}\n",
            req_args, po, ao, nsl, slice_k, slice_k - 1, nrb, nrb * 576, po, m_dim, ks,
            slice_k, slice_k, 2 * slice_k, 3 * slice_k, ao, nrb, ks * 48, req_tail);
        int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
        tripi_v3_sb_free(&sb);
        return rc;
    }

    if (m_dim <= 0 || (m_dim % 128) != 0 || real < 1 || real > 12 || nrb != 2) return -1;
    int nsl = m_dim / 128;
    int iqr = (real + 3) / 4;
    int pb  = 256 * iqr;
    int f_s = pb / 4;
    int cb  = (3 * 3 * nrb + 3) * pb;
    int po  = cb;
    int ao  = po + 4 * iqr * 128 * 4;
    if (ao + 1024 * iqr > 32704) return -1;

    TriPiV3DescSpec ds[6];
    for (int g = 0; g < 4; g++) {
        ds[g] = (TriPiV3DescSpec){ (uint32_t)((g * 3 * nrb + 3) * pb), (uint32_t)pb, 768u, (uint32_t)pb };
    }
    ds[4] = (TriPiV3DescSpec){ (uint32_t)(4 * iqr * 128 * 4), 512u, (uint32_t)(m_dim * 4), 512u };
    ds[5] = (TriPiV3DescSpec){ (uint32_t)(1024 * iqr), 0, 0, 0 };
    if (tripi_v3_desc_slots(ds, 6, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 6144);
    sb_append_g4_prelude(&sb);
    sb_append_g4_exp_gelu(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void gmul_a32d(__global half* restrict out, __global float* restrict ct, __global float* restrict pl, __global int* restrict pidx, __global int* restrict desc%s, const int core_id) {\n"
        "  pl += pidx[0];\n"
        "  for (int sl = core_id; sl < %d; sl += 12) {\n"
        "    int ga = sl * 128 / 48, gb = (sl * 128 + 127) / 48;\n"
        "    DMA_FILL(0, DESC(desc, gb - ga), 0, (int)(ct + ga * %d));\n"
        "    DMA_FILL(1, DESC(desc, 4), %d, (int)(pl + sl * 128)); DMA_WAIT(0); DMA_WAIT(1);\n"
        "    __global float* P = LSF(%d); __global half* A = LSH(%d);\n"
        "    for (int i = 0; i < %d; i++) for (int kq = 0; kq < 32; kq++) {\n"
        "      int col = sl * 128 + 4 * kq;\n"
        "      __global float* g = LSF(0) + ((col / 48 - ga) * %d + (col %% 48) / 16) * %d + i * 64 + ((col %% 16) / 4) * 16;\n"
        "      __global float* Pi = P + i * 512;\n"
        "      float8 p01 = F8(*(__global float4*)(Pi + 4 * kq), *(__global float4*)(Pi + 128 + 4 * kq));\n"
        "      float8 p23 = F8(*(__global float4*)(Pi + 256 + 4 * kq), *(__global float4*)(Pi + 384 + 4 * kq));\n"
        "      float8 t01 = gl(*(__global float8*)(g), p01), t23 = gl(*(__global float8*)(g + 8), p23);\n"
        "      *(__global half16*)(A + (kq * %d + i) * 16) = CVT16(t01, t23);\n"
        "    }\n"
        "    DMA_DRAIN(2, DESC(desc, 5), %d, (int)(out + sl * %d)); DMA_WAIT(2);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "%s"
        "}\n",
        req_args, nsl, 3 * nrb * 192, po, po, ao, iqr, 3 * nrb, f_s, iqr, ao, 512 * iqr, req_tail);
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_ple_mix_cl(int nl, int p_dim, int h_dim, int nrb, float eps, int real, int prow, int nl_out,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap) {
    if (p_dim != 256 || real < 1 || real > prow) return -1;
    int rm = (real <= 12) ? real : 12;
    int rb_cnt = (real <= 12) ? 1 : nrb;
    if (real > 12 && real != 12 * nrb) return -1;
    int nl_eff = (nl_out > 0 && nl_out <= nl) ? nl_out : nl;
    int N = nl * p_dim;
    int w0 = 0;
    int c0 = p_dim * 4;
    int t0 = c0 + 7 * 2304;
    int t_stride = rm * p_dim * 4;
    bool db_t = (t0 + 2 * t_stride + p_dim * 4 <= 32704);
    int v0 = t0 + (db_t ? (2 * t_stride) : t_stride);
    if (v0 + p_dim * 4 > 32704) return -1;

    TriPiV3DescSpec ds[10];
    for (int g = 0; g < 7; g++) {
        ds[g] = (TriPiV3DescSpec){ (uint32_t)((g + 1) * 2304), 2304u, (uint32_t)(2304 * nrb), 2304u };
    }
    ds[7] = (TriPiV3DescSpec){ (uint32_t)(p_dim * 4), 0, 0, 0 };
    ds[8] = (TriPiV3DescSpec){ (uint32_t)(rm * p_dim * 4), (uint32_t)(p_dim * 4), (uint32_t)(N * 4), (uint32_t)(p_dim * 4) };
    ds[9] = (TriPiV3DescSpec){ (uint32_t)(rm * p_dim * 4), 0, 0, 0 };
    if (tripi_v3_desc_slots(ds, 10, out_desc, out_desc_len) != 0) return -1;

    double sq = 1.0 / sqrt((double)h_dim);
    double inv_sq2 = 1.0 / sqrt(2.0);
    double inv_ph = 1.0 / ((double)p_dim * (double)h_dim);

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 6144);
    sb_append_g4_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void ple_mix32d(__global float* restrict out, __global float* restrict ct, __global float* restrict tok, __global float* restrict w, __global int* restrict desc, const int core_id) {\n"
        "  DMA_FILL(3, DESC(desc, 7), %d, (int)w); DMA_WAIT(3);\n"
        "  __global float* Wl = LSF(%d); __global float* C = LSF(%d); __global float* Vr = LSF(%d);\n"
        "  float8 h8 = BC(%.10ef);\n"
        "  int bp = 0, has_drain = 0;\n"
        "  for (int l = core_id; l < %d; l += 12) {\n"
        "    int col0 = l * %d, ga = col0 / 48, gb = (col0 + %d) / 48, gn = gb - ga + 1;\n"
        "    int sg0 = (col0 / 48 - ga) * 3 + (col0 %% 48) / 16, jt0 = (col0 %% 16) / 4;\n"
        "    for (int rb = 0; rb < %d; rb++) {\n"
        "      int toff = %d + bp * %d;\n"
        "      if (!%d && has_drain) DMA_WAIT(2);\n"
        "      DMA_FILL(0, DESC(desc, gn - 1), %d, (int)(ct + ga * %d + rb * 576));\n"
        "      DMA_FILL(1, DESC(desc, 8), toff, (int)(tok + rb * 12 * %d + col0));\n"
        "      DMA_WAIT(0); DMA_WAIT(1);\n"
        "      __global float* T = LSF(toff);\n"
        "      for (int r = 0; r < %d; r++) {\n"
        "        int roff = (r >> 2) * 64 + (r & 3) * 4;\n"
        "        float8 acc8 = BC(0.0f);\n"
        "        int sg = sg0, jt = jt0;\n"
        "        for (int j = 0; j < %d; j += 8) {\n"
        "          float4 v0 = *(__global float4*)(C + sg * 192 + jt * 16 + roff);\n"
        "          if (++jt == 4) { jt = 0; sg++; }\n"
        "          float4 v1 = *(__global float4*)(C + sg * 192 + jt * 16 + roff);\n"
        "          if (++jt == 4) { jt = 0; sg++; }\n"
        "          float8 v8 = F8(v0, v1);\n"
        "          *(__global float8*)(Vr + j) = v8; acc8 += v8 * v8;\n"
        "        }\n"
        "        float inv = %.10ef / __builtin_sqrtf(hsum8(acc8) * %.10ef + %.10ef);\n"
        "        float8 iv8 = BC(inv); __global float* Tr = T + r * %d;\n"
        "        for (int j = 0; j < %d; j += 8) {\n"
        "          *(__global float8*)(Tr + j) = (*(__global float8*)(Vr + j) * iv8 * *(__global float8*)(Wl + j) + *(__global float8*)(Tr + j)) * h8;\n"
        "        }\n"
        "      }\n"
        "      if (%d && has_drain) DMA_WAIT(2);\n"
        "      DMA_DRAIN(2, DESC(desc, 9), toff, (int)(out + l * %d + rb * 12 * %d));\n"
        "      has_drain = 1;\n"
        "      if (%d) bp ^= 1;\n"
        "    }\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        w0, w0, c0, v0, inv_sq2, nl_eff, p_dim, p_dim - 1, rb_cnt,
        t0, db_t ? t_stride : 0, db_t ? 1 : 0,
        c0, nrb * 576, N, rm, p_dim, sq, inv_ph, (double)eps, p_dim, p_dim,
        db_t ? 1 : 0, prow * p_dim, p_dim, db_t ? 1 : 0);
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_rows32d_cl(int c, int nrb, int real, int goff,
                             TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                             char *err, size_t err_cap) {
    if (c <= 0 || (c % 4) != 0 || real < 1) return -1;
    int rm = (real <= 12) ? real : 12;
    int rb_cnt = (real <= 12) ? 1 : nrb;
    if (real > 12 && real != 12 * nrb) return -1;
    const int rdg = 3;
    int ngr  = (c + 47) / 48;
    int nu   = (ngr + rdg - 1) / rdg;
    int gt   = ngr - (nu - 1) * rdg;
    int W    = 48 * rdg;
    int tail = c - (nu - 1) * W;
    int cb   = rdg * 2304;
    if (cb + rm * W * 4 > 32704) return -1;

    TriPiV3DescSpec ds[4] = {
        { (uint32_t)(rdg * 2304), 2304u, (uint32_t)(2304 * nrb), 2304u },
        { (uint32_t)(gt * 2304),  2304u, (uint32_t)(2304 * nrb), 2304u },
        { (uint32_t)(rm * W * 4),    (uint32_t)(W * 4),    (uint32_t)(c * 4), (uint32_t)(W * 4) },
        { (uint32_t)(rm * tail * 4), (uint32_t)(tail * 4), (uint32_t)(c * 4), (uint32_t)(tail * 4) },
    };
    if (tripi_v3_desc_slots(ds, 4, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 4096);
    sb_append_g4_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void rows32d_g4(__global float* restrict out, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n"
        "  ct += %d;\n"
        "  __global float* C = LSF(0); __global float* X = LSF(%d);\n"
        "  for (int u = core_id; u < %d; u += 12) {\n"
        "    int w = (u == %d) ? %d : %d;\n"
        "    for (int rb = 0; rb < %d; rb++) {\n"
        "      if (u == %d) DMA_FILL(0, DESC(desc, 1), 0, (int)(ct + u * %d + rb * 576));\n"
        "      else         DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + u * %d + rb * 576));\n"
        "      DMA_WAIT(0);\n"
        "      for (int r = 0; r < %d; r++) for (int k = 0; k < w; k += 4)\n"
        "        *(__global float4*)(X + r * w + k) = *(__global float4*)(C + (k / 48) * 576 + ((k %% 48) / 16) * 192 + (r / 4) * 64 + ((k %% 16) / 4) * 16 + (r %% 4) * 4);\n"
        "      if (u == %d) DMA_DRAIN(2, DESC(desc, 3), %d, (int)(out + rb * 12 * %d + u * %d));\n"
        "      else         DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + rb * 12 * %d + u * %d));\n"
        "      DMA_WAIT(2);\n"
        "    }\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        goff * nrb * 576, cb, nu, nu - 1, tail, W, rb_cnt, nu - 1, rdg * nrb * 576, rdg * nrb * 576,
        rm, nu - 1, cb, c, W, cb, c, W);
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_gattn_kvd_f16_cl(int nkv, int hd, float eps, int m, int kr,
                                   bool vsame, int ring, int sink,
                                   TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                   char *err, size_t err_cap) {
    if (hd <= 0 || (hd % 16) != 0 || m <= 0 || nkv <= 0) return -1;
    int out1 = kr * 4;
    int out2 = out1 + hd * 4;
    if (out2 + hd * 2 > 32704) return -1;
    TriPiV3DescSpec ds[2] = { { (uint32_t)(kr * 4), 0, 0, 0 }, { (uint32_t)(hd * 2), 0, 0, 0 } };
    if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) return -1;

    char row_expr[128];
    if (sink > 0) {
        int rrec = ring - sink;
        snprintf(row_expr, sizeof(row_expr), "((kv_pos) < %d ? (kv_pos) : (%d + ((kv_pos) - %d) %% %d))",
                 sink, sink, sink, rrec);
    } else if (ring > 0) {
        snprintf(row_expr, sizeof(row_expr), "((kv_pos) %% %d)", ring);
    } else {
        snprintf(row_expr, sizeof(row_expr), "(kv_pos)");
    }

    const bool allow_bseq = (m <= 12);
    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 6144);
    sb_append_g4_prelude(&sb);
    sb_append_norm_rope(&sb, hd, eps);
    if (allow_bseq) {
        tripi_v3_sb_printf(&sb,
            "__kernel void gattn_kvd_f16(__global half* restrict Kc, __global half* restrict Vc, __global float* restrict kv_rows, __global float* restrict knw, __global float* restrict cs, __global int* restrict idx, __global int* restrict desc, const int core_id) {\n"
            "  int pos0 = idx[0]; int mode = idx[1]; int rope_shift = idx[48];\n"
            "  if (rope_shift < 0) rope_shift = 0;\n"
            "  int slot_stride = (mode == 2) ? idx[14] : 0;\n"
            "  int has_drain = 0;\n"
            "  for (int u = core_id; u < %d; u += 12) {\n"
            "    int t = u / %d, h = (u / 2) %% %d, isv = u & 1;\n"
            "    int kv_pos = (mode == 2) ? idx[2 + t] : (pos0 + t);\n"
            "    if (mode == 2 && kv_pos < 0) continue;\n"
            "    int rope_pos = (mode == 2) ? (kv_pos + rope_shift) : (pos0 + rope_shift + (mode == 1 ? (idx[2 + t] >> 16) : t));\n"
            "    DMA_FILL(0, DESC(desc, 0), 0, (int)(kv_rows + t * %d)); DMA_WAIT(0);\n"
            "    __global float* src = LSF(0) + (isv ? %d : 0) + h * %d;\n"
            "    __global float* dst = LSF(%d);\n"
            "    if (isv) norm_rope(dst, src, (__global float*)0, (__global float*)0);\n"
            "    else     norm_rope(dst, src, knw, cs + rope_pos * %d);\n"
            "    if (has_drain) DMA_WAIT(1);\n"
            "    __global half* dsth = LSH(%d);\n"
            "    for (int i = 0; i < %d; i += 16) *(__global half16*)(dsth + i) = CVT16(*(__global float8*)(dst + i), *(__global float8*)(dst + i + 8));\n"
            "    int slot_base = (mode == 2) ? (idx[50 + t] * slot_stride) : 0;\n"
            "    int slot = slot_base + %s;\n"
            "    DMA_DRAIN(1, DESC(desc, 1), %d, (int)((isv ? Vc : Kc) + (slot * %d + h) * %d));\n"
            "    has_drain = 1;\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            m * nkv * 2, nkv * 2, nkv, kr, vsame ? 0 : (nkv * hd), hd, out1, hd, out2, hd,
            row_expr, out2, nkv, hd);
    } else {
        tripi_v3_sb_printf(&sb,
            "__kernel void gattn_kvd_f16(__global half* restrict Kc, __global half* restrict Vc, __global float* restrict kv_rows, __global float* restrict knw, __global float* restrict cs, __global int* restrict idx, __global int* restrict desc, const int core_id) {\n"
            "  int pos0 = idx[0]; int mode = idx[1]; int rope_shift = idx[48];\n"
            "  if (rope_shift < 0) rope_shift = 0;\n"
            "  int has_drain = 0;\n"
            "  for (int u = core_id; u < %d; u += 12) {\n"
            "    int t = u / %d, h = (u / 2) %% %d, isv = u & 1;\n"
            "    int kv_pos = pos0 + t;\n"
            "    int rope_pos = pos0 + rope_shift + (mode == 1 ? (idx[2 + t] >> 16) : t);\n"
            "    DMA_FILL(0, DESC(desc, 0), 0, (int)(kv_rows + t * %d)); DMA_WAIT(0);\n"
            "    __global float* src = LSF(0) + (isv ? %d : 0) + h * %d;\n"
            "    __global float* dst = LSF(%d);\n"
            "    if (isv) norm_rope(dst, src, (__global float*)0, (__global float*)0);\n"
            "    else     norm_rope(dst, src, knw, cs + rope_pos * %d);\n"
            "    if (has_drain) DMA_WAIT(1);\n"
            "    __global half* dsth = LSH(%d);\n"
            "    for (int i = 0; i < %d; i += 16) *(__global half16*)(dsth + i) = CVT16(*(__global float8*)(dst + i), *(__global float8*)(dst + i + 8));\n"
            "    int slot = %s;\n"
            "    DMA_DRAIN(1, DESC(desc, 1), %d, (int)((isv ? Vc : Kc) + (slot * %d + h) * %d));\n"
            "    has_drain = 1;\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            m * nkv * 2, nkv * 2, nkv, kr, vsame ? 0 : (nkv * hd), hd, out1, hd, out2, hd,
            row_expr, out2, nkv, hd);
    }
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_gattn_part_f16_cl(int nh, int nkv, int hd, float eps, int m, int qr,
                                    int win, int ring, int sink,
                                    TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                    char *err, size_t err_cap) {
    TriPiG4AttnCfg cfg;
    if (tripi_g4_attn_cfg(nh, nkv, hd, m, &cfg) != 0) return -1;
    int hg = cfg.hg, bt = cfg.bt, p = cfg.p, mr = cfg.mr;
    int g = nh / nkv, nhg = g / hg, nrg = m / mr;
    int nu = nkv * nhg * nrg * p;
    int blk = cfg.blk_floats;

    int qs = 0;
    int os = mr * hg * hd * 2;
    int ml = os + mr * hg * hd * 4;
    int tail = os + blk * 4;
    int cso = tail;
    int qno = cso + hd * 4;
    int tmp = qno + hd * 4;
    bool use_alt_kv = (hd == 512 && mr == 1 && hg == 8 && m == 8 && bt == 2);
    int kb  = tail;
    int vb  = use_alt_kv ? (kb + bt * hd * 2) : (kb + 2 * bt * hd * 2);
    if (tmp + hd * 4 > 32704) return -1;
    if (use_alt_kv ? (vb + bt * hd * 2 > 32704) : (vb + 2 * bt * hd * 2 > 32704)) return -1;

    TriPiV3DescSpec *ds = (TriPiV3DescSpec *)calloc((size_t)(bt + 4), sizeof(TriPiV3DescSpec));
    if (!ds) return -1;
    for (int b = 0; b < bt; b++) {
        ds[b] = (TriPiV3DescSpec){ (uint32_t)((b + 1) * hd * 2), (uint32_t)(hd * 2), (uint32_t)(nkv * hd * 2), (uint32_t)(hd * 2) };
    }
    ds[bt]     = (TriPiV3DescSpec){ (uint32_t)(hg * hd * 4), 0, 0, 0 };
    ds[bt + 1] = (TriPiV3DescSpec){ (uint32_t)(hd * 4), 0, 0, 0 };
    ds[bt + 2] = (TriPiV3DescSpec){ (uint32_t)(blk * 4), 0, 0, 0 };
    ds[bt + 3] = (TriPiV3DescSpec){ (uint32_t)(mr * hg * 8), 0, 0, 0 };
    int drc = tripi_v3_desc_slots(ds, bt + 4, out_desc, out_desc_len);
    free(ds);
    if (drc != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 16384);
    sb_append_g4_prelude(&sb);
    sb_append_g4_exp_gelu(&sb);
    tripi_v3_sb_puts(&sb, G4_CL_FMA16);
    sb_append_norm_rope(&sb, hd, eps);

    if (sink > 0) {
        int rrec = ring - sink;
        int wrec = win - sink;
        tripi_v3_sb_printf(&sb,
            "static inline __attribute__((always_inline)) int _g4_row(int t) { return t < %d ? t : (%d + (t - %d) %% %d); }\n"
            "static inline __attribute__((always_inline)) int _g4_lo(int pos, int r) { return (pos + r >= %d) ? (pos + r - %d) : 0; }\n"
            "static inline __attribute__((always_inline)) int _g4_blen(int t, int t1) {\n"
            "  int b = (%d < t1 - t) ? %d : (t1 - t);\n"
            "  int w = (t < %d) ? (%d - t) : (%d - ((t - %d) %% %d));\n"
            "  return b < w ? b : w;\n"
            "}\n",
            sink, sink, sink, rrec, win, wrec - 1, bt, bt, sink, ring, rrec, sink, rrec);
    } else if (ring > 0) {
        tripi_v3_sb_printf(&sb,
            "static inline __attribute__((always_inline)) int _g4_row(int t) { return t %% %d; }\n"
            "static inline __attribute__((always_inline)) int _g4_lo(int pos, int r) { int v = pos + r - %d; return v > 0 ? v : 0; }\n"
            "static inline __attribute__((always_inline)) int _g4_blen(int t, int t1) {\n"
            "  int b = (%d < t1 - t) ? %d : (t1 - t);\n"
            "  int w = %d - (t %% %d);\n"
            "  return b < w ? b : w;\n"
            "}\n",
            ring, (win > 0 ? win - 1 : 100000000), bt, bt, ring, ring);
    } else {
        char lo_expr[96];
        if (win > 0) snprintf(lo_expr, sizeof(lo_expr), "((pos + r - %d > 0) ? (pos + r - %d) : 0)", win - 1, win - 1);
        else snprintf(lo_expr, sizeof(lo_expr), "0");
        tripi_v3_sb_printf(&sb,
            "static inline __attribute__((always_inline)) int _g4_row(int t) { return t; }\n"
            "static inline __attribute__((always_inline)) int _g4_lo(int pos, int r) { return %s; }\n"
            "static inline __attribute__((always_inline)) int _g4_blen(int t, int t1) { return (%d < t1 - t) ? %d : (t1 - t); }\n",
            lo_expr, bt, bt);
    }

    const char *bias_decl = (sink > 0)
        ? "  int bias_len = idx[49]; if (bias_len < 0) bias_len = 0;\n"
          "  __global float* doc_bias = (__global float*)(idx + 64);\n"
        : "";
    char fh_bias_load[256] = "";
    const char *fh_bias_add = "";
    const char *sl_bias_load = "";
    if (sink > 0) {
        snprintf(fh_bias_load, sizeof(fh_bias_load),
            "          int has_b = (bias_len > 0 && t < bias_len);\n"
            "          float8 b8 = BC(0.0f);\n"
            "          if (has_b) { for (int bj_i = 0; bj_i < %d; bj_i++) { int btt = t + bj_i; if (btt < bias_len) b8[bj_i] = doc_bias[btt]; } }\n",
            bt);
        fh_bias_add  = "            if (has_b) { s8a += b8; s8b += b8; }\n";
        sl_bias_load = "            int has_bj = (bias_len > 0 && tt < bias_len); float bj = has_bj ? doc_bias[tt] : 0.0f;\n";
    }

    const bool allow_bseq = (m <= 12 && mr == 1);
    if (allow_bseq) {
        tripi_v3_sb_printf(&sb,
            "__kernel void gattn_part_f16(__global float* restrict part, __global float* restrict q_rows, __global half* restrict Kc, __global half* restrict Vc, __global float* restrict qnw, __global float* restrict cs, __global int* restrict idx, __global int* restrict desc, const int kv_src, const int core_id) {\n"
            "  int pos = idx[0]; int mode = idx[1]; int tree = (mode == 1); int bseq = (mode == 2); int min_pos = idx[16 + kv_src];\n"
            "  int rope_shift = idx[48];\n"
            "  int slot_stride = bseq ? idx[14] : 0;\n"
            "  if (min_pos < 0) min_pos = 0;\n"
            "  if (rope_shift < 0) rope_shift = 0;\n"
            "%s"
            "  __global half* qs = LSH(%d); __global float* os = LSF(%d); __global float* ml = LSF(%d);\n"
            "  for (int u = core_id; u < %d; u += 12) {\n"
            "    int kh = u / %d, hg = (u / %d) %% %d, rg = (u / %d) %% %d, c = u %% %d;\n"
            "    int h0 = kh * %d + hg * %d, r0 = rg * %d;\n"
            "    int pos_u = bseq ? idx[2 + r0] : pos;\n"
            "    int r0_u  = bseq ? 0 : r0;\n"
            "    if (bseq && pos_u < 0) {\n"
            "      for (int i = 0; i < %d; i++) { ml[2 * i] = -3.0e38f; ml[2 * i + 1] = 0.0f; }\n"
            "      DMA_DRAIN(2, DESC(desc, %d), %d, (int)(part + (u / %d + c * %d) * %d + %d));\n"
            "      if (u + 12 < %d) DMA_WAIT(2);\n"
            "      continue;\n"
            "    }\n"
            "    int slot_off = bseq ? (idx[50 + r0] * slot_stride * %d) : 0;\n"
            "    __global half* Kc_u = Kc + slot_off;\n"
            "    __global half* Vc_u = Vc + slot_off;\n",
            bias_decl,
            qs, os, ml, nu, nhg * nrg * p, nrg * p, nhg, p, nrg, p, g, hg, mr,
            mr * hg, bt + 3, ml, p, nkv * nhg * nrg, blk, mr * hg * hd, nu,
            nkv * hd);
    } else {
        tripi_v3_sb_printf(&sb,
            "__kernel void gattn_part_f16(__global float* restrict part, __global float* restrict q_rows, __global half* restrict Kc, __global half* restrict Vc, __global float* restrict qnw, __global float* restrict cs, __global int* restrict idx, __global int* restrict desc, const int kv_src, const int core_id) {\n"
            "  int pos = idx[0]; int mode = idx[1]; int tree = (mode == 1); int bseq = 0; int min_pos = idx[16 + kv_src];\n"
            "  int rope_shift = idx[48];\n"
            "  if (min_pos < 0) min_pos = 0;\n"
            "  if (rope_shift < 0) rope_shift = 0;\n"
            "%s"
            "  __global half* qs = LSH(%d); __global float* os = LSF(%d); __global float* ml = LSF(%d);\n"
            "  for (int u = core_id; u < %d; u += 12) {\n"
            "    int kh = u / %d, hg = (u / %d) %% %d, rg = (u / %d) %% %d, c = u %% %d;\n"
            "    int h0 = kh * %d + hg * %d, r0 = rg * %d;\n"
            "    int pos_u = pos;\n"
            "    int r0_u  = r0;\n"
            "    __global half* Kc_u = Kc;\n"
            "    __global half* Vc_u = Vc;\n",
            bias_decl,
            qs, os, ml, nu, nhg * nrg * p, nrg * p, nhg, p, nrg, p, g, hg, mr);
    }

    if (sink > 0) {
        tripi_v3_sb_printf(&sb,
            "    int lo_raw = _g4_lo(pos_u, (tree || bseq) ? 0 : r0_u);\n"
            "    int sink_eff = (lo_raw > %d && min_pos < %d) ? %d : 0;\n"
            "    int lo = (lo_raw > %d) ? lo_raw : 0;\n"
            "    if (min_pos > lo) lo = min_pos;\n"
            "    int T = pos_u + r0_u + %d - lo;\n"
            "    if (T < 0) T = 0;\n"
            "    int n_blks = (T + %d) / %d;\n"
            "    int main_t0 = lo + (c * n_blks / %d) * %d;\n"
            "    int main_t1 = lo + ((c + 1) * n_blks / %d) * %d;\n"
            "    if (main_t0 > lo + T) main_t0 = lo + T;\n"
            "    if (main_t1 > lo + T) main_t1 = lo + T;\n"
            "    int sink_t0 = 0, sink_t1 = 0;\n"
            "    if (sink_eff > min_pos) {\n"
            "      int s_blks = (sink_eff - min_pos + %d) / %d;\n"
            "      sink_t0 = min_pos + (c * s_blks / %d) * %d;\n"
            "      sink_t1 = min_pos + ((c + 1) * s_blks / %d) * %d;\n"
            "      if (sink_t0 > sink_eff) sink_t0 = sink_eff;\n"
            "      if (sink_t1 > sink_eff) sink_t1 = sink_eff;\n"
            "    }\n"
            "    if (main_t0 >= main_t1 && sink_t0 >= sink_t1) {\n"
            "      for (int i = 0; i < %d; i++) { ml[2 * i] = -3.0e38f; ml[2 * i + 1] = 0.0f; }\n"
            "      DMA_DRAIN(2, DESC(desc, %d), %d, (int)(part + (u / %d + c * %d) * %d + %d));\n"
            "      if (u + 12 < %d) DMA_WAIT(2);\n"
            "      continue;\n"
            "    }\n",
            sink, sink, sink, sink, mr, bt - 1, bt, p, bt, p, bt, bt - 1, bt, p, bt, p, bt,
            mr * hg, bt + 3, ml, p, nkv * nhg * nrg, blk, mr * hg * hd, nu);
    } else {
        tripi_v3_sb_printf(&sb,
            "    int lo = _g4_lo(pos_u, (tree || bseq) ? 0 : r0_u);\n"
            "    if (min_pos > lo) lo = min_pos;\n"
            "    int T = pos_u + r0_u + %d - lo;\n"
            "    if (T < 0) T = 0;\n"
            "    int n_blks = (T + %d) / %d;\n"
            "    int t0 = lo + (c * n_blks / %d) * %d;\n"
            "    int t1 = lo + ((c + 1) * n_blks / %d) * %d;\n"
            "    if (t0 > lo + T) t0 = lo + T;\n"
            "    if (t1 > lo + T) t1 = lo + T;\n"
            "    if (t0 >= t1) {\n"
            "      for (int i = 0; i < %d; i++) { ml[2 * i] = -3.0e38f; ml[2 * i + 1] = 0.0f; }\n"
            "      DMA_DRAIN(2, DESC(desc, %d), %d, (int)(part + (u / %d + c * %d) * %d + %d));\n"
            "      if (u + 12 < %d) DMA_WAIT(2);\n"
            "      continue;\n"
            "    }\n",
            mr, bt - 1, bt, p, bt, p, bt,
            mr * hg, bt + 3, ml, p, nkv * nhg * nrg, blk, mr * hg * hd, nu);
    }

    tripi_v3_sb_printf(&sb,
        "    DMA_FILL(3, DESC(desc, %d), %d, (int)qnw); DMA_WAIT(3);\n"
        "    for (int r = 0; r < %d; r++) {\n"
        "      int r_off = bseq ? r : (tree ? (idx[2 + r0 + r] >> 16) : (r0 + r));\n"
        "      DMA_FILL(2, DESC(desc, %d), %d + r * %d, (int)(q_rows + (r0 + r) * %d + h0 * %d));\n"
        "      DMA_FILL(3, DESC(desc, %d), %d, (int)(cs + (pos_u + rope_shift + r_off) * %d)); DMA_WAIT(2); DMA_WAIT(3);\n"
        "      for (int h = 0; h < %d; h++) {\n"
        "        norm_rope(LSF(%d), os + (r * %d + h) * %d, LSF(%d), LSF(%d));\n"
        "        __global half* qd = qs + (r * %d + h) * %d;\n"
        "        for (int e = 0; e < %d; e += 16) *(__global half16*)(qd + e) = CVT16(*(__global float8*)(LSF(%d) + e), *(__global float8*)(LSF(%d) + e + 8));\n"
        "      }\n"
        "    }\n"
        "    float mx[%d], sm[%d];\n"
        "    for (int i = 0; i < %d; i++) { mx[i] = -3.0e38f; sm[i] = 0.0f; }\n"
        "    for (int i = 0; i < %d; i += 8) *(__global float8*)(os + i) = BC(0.0f);\n",
        bt + 1, qno, mr, bt, os, hg * hd * 4, qr, hd, bt + 1, cso, hd,
        hg, tmp, hg, hd, qno, cso, hg, hd, hd, tmp, tmp,
        mr * hg, mr * hg, mr * hg, mr * hg * hd);

    if (sink > 0) {
        tripi_v3_sb_puts(&sb,
            "    for (int seg_ = 0; seg_ < 2; seg_++) {\n"
            "      int t0 = (seg_ == 0) ? sink_t0 : main_t0;\n"
            "      int t1 = (seg_ == 0) ? sink_t1 : main_t1;\n"
            "      if (t0 >= t1) continue;\n");
    } else {
        tripi_v3_sb_puts(&sb,
            "    for (int seg_ = 0; seg_ < 1; seg_++) {\n"
            "      if (t0 >= t1) continue;\n");
    }

    char skip_cond[96];
    char fh_cond[160];
    if (sink > 0) {
        snprintf(skip_cond, sizeof(skip_cond), "tt < min_pos || (tt >= %d && tt < lr)", sink);
        snprintf(fh_cond, sizeof(fh_cond), "(bl == %d && t >= min_pos && (t >= lr0 || tn <= %d) && tn <= pos_u)", bt, sink);
    } else {
        snprintf(skip_cond, sizeof(skip_cond), "tt < lr");
        snprintf(fh_cond, sizeof(fh_cond), "(bl == %d && t >= lr0 && tn <= pos_u)", bt);
    }
    bool use_fast_hist = (mr == 1 && (hg % 2) == 0 && bt >= 2 && (bt % 2) == 0);

    if (use_alt_kv) {
        /* 2-Buffer Alternating K/V Pipeline (eliminates BT=1 cliff on HD=512 M=8!) */
        tripi_v3_sb_printf(&sb,
            "      int t = t0;\n"
            "      { int bl_ = _g4_blen(t, t1);\n"
            "        DMA_FILL(0, DESC(desc, bl_ - 1), %d, (int)(Kc_u + _g4_row(t) * %d + kh * %d)); }\n"
            "      while (t < t1) {\n"
            "        int bl = _g4_blen(t, t1), tn = t + bl;\n"
            "        DMA_FILL(1, DESC(desc, bl - 1), %d, (int)(Vc_u + _g4_row(t) * %d + kh * %d));\n"
            "        DMA_WAIT(0);\n"
            "        __global half* kbuf = LSH(%d); __global half* vbuf = LSH(%d);\n"
            "        int r_ent0 = tree ? idx[2 + r0] : 0;\n"
            "        int r_off0 = bseq ? 0 : (tree ? (r_ent0 >> 16) : r0_u);\n"
            "        int r_msk0 = r_ent0 & 0xFFFF;\n"
            "        int lr0 = _g4_lo(pos_u, r_off0); if (min_pos > lr0) lr0 = min_pos; int hr0 = pos_u + r0_u;\n"
            "        float8 s8a_all[%d], s8b_all[%d];\n"
            "        int j_lo = 0, j_hi = bl;\n"
            "        if %s {\n"
            "%s"
            "          for (int h = 0; h < %d; h += 2) {\n"
            "            __global half* qa = qs + h * %d; __global half* qb = qa + %d;\n"
            "            float8 s8a = BC(-3.0e38f), s8b = BC(-3.0e38f);\n"
            "            for (int j = 0; j < %d; j += 2) {\n"
            "              __global half* k0p = kbuf + j * %d; __global half* k1p = k0p + %d;\n"
            "              float8 a0 = BC(0.0f), a1 = BC(0.0f), b0 = BC(0.0f), b1 = BC(0.0f);\n"
            "              float8 c0 = BC(0.0f), c1 = BC(0.0f), d0 = BC(0.0f), d1 = BC(0.0f);\n"
            "              for (int e = 0; e < %d; e += 16) {\n"
            "                half16 qa0 = *(__global half16*)(qa + e), qb0 = *(__global half16*)(qb + e);\n"
            "                half16 k0 = *(__global half16*)(k0p + e), k1 = *(__global half16*)(k1p + e);\n"
            "                a0 = FMAE(a0, qa0, k0); a1 = FMAO(a1, qa0, k0); b0 = FMAE(b0, qb0, k0); b1 = FMAO(b1, qb0, k0);\n"
            "                c0 = FMAE(c0, qa0, k1); c1 = FMAO(c1, qa0, k1); d0 = FMAE(d0, qb0, k1); d1 = FMAO(d1, qb0, k1);\n"
            "              }\n"
            "              s8a[j] = hsum8(a0 + a1); s8b[j] = hsum8(b0 + b1);\n"
            "              s8a[j + 1] = hsum8(c0 + c1); s8b[j + 1] = hsum8(d0 + d1);\n"
            "            }\n"
            "%s"
            "            s8a_all[h >> 1] = s8a; s8b_all[h >> 1] = s8b;\n"
            "          }\n"
            "        } else {\n"
            "          j_lo = bl; j_hi = 0;\n"
            "          for (int h = 0; h < %d; h += 2) { s8a_all[h >> 1] = BC(-3.0e38f); s8b_all[h >> 1] = BC(-3.0e38f); }\n"
            "          for (int j = 0; j < bl; j++) {\n"
            "            int tt = t + j;\n"
            "            int lr = lr0, hr = hr0;\n"
            "            if ((%s) || tt > hr) continue;\n"
            "            if (tree && tt >= pos && !((r_msk0 >> (tt - pos)) & 1)) continue;\n"
            "            if (j < j_lo) j_lo = j; j_hi = j + 1;\n"
            "%s"
            "            __global half* kp = kbuf + j * %d;\n"
            "            for (int h = 0; h < %d; h += 2) {\n"
            "              __global half* qa = qs + h * %d; __global half* qb = qa + %d;\n"
            "              float8 a0 = BC(0.0f), a1 = BC(0.0f), b0 = BC(0.0f), b1 = BC(0.0f);\n"
            "              for (int e = 0; e < %d; e += 32) {\n"
            "                half16 k0 = *(__global half16*)(kp + e), k1 = *(__global half16*)(kp + e + 16);\n"
            "                half16 qa0 = *(__global half16*)(qa + e), qa1 = *(__global half16*)(qa + e + 16);\n"
            "                half16 qb0 = *(__global half16*)(qb + e), qb1 = *(__global half16*)(qb + e + 16);\n"
            "                a0 = FMAE(a0, qa0, k0); a1 = FMAO(a1, qa0, k0); b0 = FMAE(b0, qb0, k0); b1 = FMAO(b1, qb0, k0);\n"
            "                a0 = FMAE(a0, qa1, k1); a1 = FMAO(a1, qa1, k1); b0 = FMAE(b0, qb1, k1); b1 = FMAO(b1, qb1, k1);\n"
            "              }\n"
            "              %s\n"
            "            }\n"
            "          }\n"
            "        }\n"
            "        if (tn < t1) {\n"
            "          int bl_ = _g4_blen(tn, t1);\n"
            "          DMA_FILL(0, DESC(desc, bl_ - 1), %d, (int)(Kc_u + _g4_row(tn) * %d + kh * %d));\n"
            "        }\n"
            "        DMA_WAIT(1);\n"
            "        if (j_lo < j_hi) {\n"
            "          for (int h = 0; h < %d; h += 2) {\n"
            "            int ia = h, ib = h + 1;\n"
            "            float8 s8a = s8a_all[h >> 1], s8b = s8b_all[h >> 1];\n"
            "            float bma = hmax8(s8a), bmb = hmax8(s8b);\n"
            "            int do_sca = (bma > mx[ia]), do_scb = (bmb > mx[ib]);\n"
            "            float sca = 1.0f, scb = 1.0f;\n"
            "            if (do_sca) { sca = exp2_d4(BC((mx[ia] - bma) * 1.4426950408889634f))[0]; sm[ia] *= sca; mx[ia] = bma; }\n"
            "            if (do_scb) { scb = exp2_d4(BC((mx[ib] - bmb) * 1.4426950408889634f))[0]; sm[ib] *= scb; mx[ib] = bmb; }\n"
            "            float8 pra = exp2_d4((s8a - BC(mx[ia])) * BC(1.4426950408889634f));\n"
            "            float8 prb = exp2_d4((s8b - BC(mx[ib])) * BC(1.4426950408889634f));\n"
            "            half16 pva[%d], pvb[%d];\n"
            "            for (int j = j_lo; j < j_hi; j++) {\n"
            "              float pja = (s8a[j] > -1.0e37f) ? pra[j] : 0.0f;\n"
            "              float pjb = (s8b[j] > -1.0e37f) ? prb[j] : 0.0f;\n"
            "              sm[ia] += pja; sm[ib] += pjb;\n"
            "              float8 ba = BC(pja), bb = BC(pjb);\n"
            "              pva[j] = CVT16(ba, ba); pvb[j] = CVT16(bb, bb);\n"
            "            }\n"
            "            __global float* oa = os + ia * %d; __global float* ob = os + ib * %d;\n"
            "            if (do_sca || do_scb) {\n"
            "              float8 vfa = BC(sca), vfb = BC(scb);\n"
            "              for (int e = 0; e < %d; e += 32) {\n"
            "                float8 a0 = *(__global float8*)(oa + e) * vfa, a1 = *(__global float8*)(oa + e + 8) * vfa;\n"
            "                float8 a2 = *(__global float8*)(oa + e + 16) * vfa, a3 = *(__global float8*)(oa + e + 24) * vfa;\n"
            "                float8 b0 = *(__global float8*)(ob + e) * vfb, b1 = *(__global float8*)(ob + e + 8) * vfb;\n"
            "                float8 b2 = *(__global float8*)(ob + e + 16) * vfb, b3 = *(__global float8*)(ob + e + 24) * vfb;\n"
            "                for (int j = j_lo; j < j_hi; j++) {\n"
            "                  __global half* vp = vbuf + j * %d + e;\n"
            "                  half16 v0 = *(__global half16*)(vp), v1 = *(__global half16*)(vp + 16);\n"
            "                  a0 = FMAE(a0, pva[j], v0); a1 = FMAO(a1, pva[j], v0); a2 = FMAE(a2, pva[j], v1); a3 = FMAO(a3, pva[j], v1);\n"
            "                  b0 = FMAE(b0, pvb[j], v0); b1 = FMAO(b1, pvb[j], v0); b2 = FMAE(b2, pvb[j], v1); b3 = FMAO(b3, pvb[j], v1);\n"
            "                }\n"
            "                *(__global float8*)(oa + e) = a0; *(__global float8*)(oa + e + 8) = a1;\n"
            "                *(__global float8*)(oa + e + 16) = a2; *(__global float8*)(oa + e + 24) = a3;\n"
            "                *(__global float8*)(ob + e) = b0; *(__global float8*)(ob + e + 8) = b1;\n"
            "                *(__global float8*)(ob + e + 16) = b2; *(__global float8*)(ob + e + 24) = b3;\n"
            "              }\n"
            "            } else {\n"
            "              for (int e = 0; e < %d; e += 32) {\n"
            "                float8 a0 = *(__global float8*)(oa + e), a1 = *(__global float8*)(oa + e + 8);\n"
            "                float8 a2 = *(__global float8*)(oa + e + 16), a3 = *(__global float8*)(oa + e + 24);\n"
            "                float8 b0 = *(__global float8*)(ob + e), b1 = *(__global float8*)(ob + e + 8);\n"
            "                float8 b2 = *(__global float8*)(ob + e + 16), b3 = *(__global float8*)(ob + e + 24);\n"
            "                for (int j = j_lo; j < j_hi; j++) {\n"
            "                  __global half* vp = vbuf + j * %d + e;\n"
            "                  half16 v0 = *(__global half16*)(vp), v1 = *(__global half16*)(vp + 16);\n"
            "                  a0 = FMAE(a0, pva[j], v0); a1 = FMAO(a1, pva[j], v0); a2 = FMAE(a2, pva[j], v1); a3 = FMAO(a3, pva[j], v1);\n"
            "                  b0 = FMAE(b0, pvb[j], v0); b1 = FMAO(b1, pvb[j], v0); b2 = FMAE(b2, pvb[j], v1); b3 = FMAO(b3, pvb[j], v1);\n"
            "                }\n"
            "                *(__global float8*)(oa + e) = a0; *(__global float8*)(oa + e + 8) = a1;\n"
            "                *(__global float8*)(oa + e + 16) = a2; *(__global float8*)(oa + e + 24) = a3;\n"
            "                *(__global float8*)(ob + e) = b0; *(__global float8*)(ob + e + 8) = b1;\n"
            "                *(__global float8*)(ob + e + 16) = b2; *(__global float8*)(ob + e + 24) = b3;\n"
            "              }\n"
            "            }\n"
            "          }\n"
            "        }\n"
            "        t = tn;\n"
            "      }\n"
            "    }\n",
            kb, nkv * hd, hd, vb, nkv * hd, hd, kb, vb, hg / 2, hg / 2, fh_cond,
            fh_bias_load,
            hg, hd, hd, bt, hd, hd, hd,
            fh_bias_add,
            hg, skip_cond, sl_bias_load, hd, hg, hd, hd, hd,
            (sink > 0)
                ? "float sa_v = hsum8(a0 + a1), sb_v = hsum8(b0 + b1); if (has_bj) { sa_v += bj; sb_v += bj; } s8a_all[h >> 1][j] = sa_v; s8b_all[h >> 1][j] = sb_v;"
                : "s8a_all[h >> 1][j] = hsum8(a0 + a1); s8b_all[h >> 1][j] = hsum8(b0 + b1);",
            kb, nkv * hd, hd,
            hg, bt, bt, hd, hd, hd, hd, hd, hd);
    } else {
        tripi_v3_sb_printf(&sb,
            "      int t = t0, bp = 0;\n"
            "      { int bl_ = _g4_blen(t, t1);\n"
            "        DMA_FILL(0, DESC(desc, bl_ - 1), %d, (int)(Kc_u + _g4_row(t) * %d + kh * %d));\n"
            "        DMA_FILL(2, DESC(desc, bl_ - 1), %d, (int)(Vc_u + _g4_row(t) * %d + kh * %d)); }\n"
            "      while (t < t1) {\n"
            "        int bl = _g4_blen(t, t1), tn = t + bl;\n"
            "        if (tn < t1) {\n"
            "          int bl_ = _g4_blen(tn, t1);\n"
            "          if (bp == 0) { DMA_FILL(1, DESC(desc, bl_ - 1), %d, (int)(Kc_u + _g4_row(tn) * %d + kh * %d)); DMA_FILL(3, DESC(desc, bl_ - 1), %d, (int)(Vc_u + _g4_row(tn) * %d + kh * %d)); }\n"
            "          else         { DMA_FILL(0, DESC(desc, bl_ - 1), %d, (int)(Kc_u + _g4_row(tn) * %d + kh * %d)); DMA_FILL(2, DESC(desc, bl_ - 1), %d, (int)(Vc_u + _g4_row(tn) * %d + kh * %d)); }\n"
            "        }\n"
            "        if (bp == 0) { DMA_WAIT(0); DMA_WAIT(2); } else { DMA_WAIT(1); DMA_WAIT(3); }\n"
            "        __global half* kbuf = LSH(%d + bp * %d); __global half* vbuf = LSH(%d + bp * %d);\n",
            kb, nkv * hd, hd, vb, nkv * hd, hd,
            kb + bt * hd * 2, nkv * hd, hd, vb + bt * hd * 2, nkv * hd, hd,
            kb, nkv * hd, hd, vb, nkv * hd, hd,
            kb, bt * hd * 2, vb, bt * hd * 2);

        if (use_fast_hist) {
            /* Branchless 2x2 QK + PV2 fast-history inner loop (compile-time unrolled BT!) */
            tripi_v3_sb_printf(&sb,
                "        int r_ent0 = tree ? idx[2 + r0] : 0;\n"
                "        int r_off0 = bseq ? 0 : (tree ? (r_ent0 >> 16) : r0_u);\n"
                "        int lr0 = _g4_lo(pos_u, r_off0); if (min_pos > lr0) lr0 = min_pos;\n"
                "        if %s {\n"
                "%s"
                "          for (int h = 0; h < %d; h += 2) {\n"
                "            __global half* qa = qs + h * %d; __global half* qb = qa + %d;\n"
                "            float8 s8a = BC(-3.0e38f), s8b = BC(-3.0e38f);\n"
                "            for (int j = 0; j < %d; j += 2) {\n"
                "              __global half* k0p = kbuf + j * %d; __global half* k1p = k0p + %d;\n"
                "              float8 a0 = BC(0.0f), a1 = BC(0.0f), b0 = BC(0.0f), b1 = BC(0.0f);\n"
                "              float8 c0 = BC(0.0f), c1 = BC(0.0f), d0 = BC(0.0f), d1 = BC(0.0f);\n"
                "              for (int e = 0; e < %d; e += 16) {\n"
                "                half16 qa0 = *(__global half16*)(qa + e), qb0 = *(__global half16*)(qb + e);\n"
                "                half16 k0 = *(__global half16*)(k0p + e), k1 = *(__global half16*)(k1p + e);\n"
                "                a0 = FMAE(a0, qa0, k0); a1 = FMAO(a1, qa0, k0); b0 = FMAE(b0, qb0, k0); b1 = FMAO(b1, qb0, k0);\n"
                "                c0 = FMAE(c0, qa0, k1); c1 = FMAO(c1, qa0, k1); d0 = FMAE(d0, qb0, k1); d1 = FMAO(d1, qb0, k1);\n"
                "              }\n"
                "              s8a[j] = hsum8(a0 + a1); s8b[j] = hsum8(b0 + b1);\n"
                "              s8a[j + 1] = hsum8(c0 + c1); s8b[j + 1] = hsum8(d0 + d1);\n"
                "            }\n"
                "%s"
                "            int ia = h, ib = h + 1;\n"
                "            float bma = hmax8(s8a), bmb = hmax8(s8b);\n"
                "            int do_sca = (bma > mx[ia]), do_scb = (bmb > mx[ib]);\n"
                "            float sca = 1.0f, scb = 1.0f;\n"
                "            if (do_sca) { sca = exp2_d4(BC((mx[ia] - bma) * 1.4426950408889634f))[0]; sm[ia] *= sca; mx[ia] = bma; }\n"
                "            if (do_scb) { scb = exp2_d4(BC((mx[ib] - bmb) * 1.4426950408889634f))[0]; sm[ib] *= scb; mx[ib] = bmb; }\n"
                "            float8 pra = exp2_d4((s8a - BC(mx[ia])) * BC(1.4426950408889634f));\n"
                "            float8 prb = exp2_d4((s8b - BC(mx[ib])) * BC(1.4426950408889634f));\n"
                "            half16 pva[%d], pvb[%d];\n"
                "            for (int j = 0; j < %d; j++) {\n"
                "              float pja = pra[j], pjb = prb[j];\n"
                "              sm[ia] += pja; sm[ib] += pjb;\n"
                "              float8 ba = BC(pja), bb = BC(pjb);\n"
                "              pva[j] = CVT16(ba, ba); pvb[j] = CVT16(bb, bb);\n"
                "            }\n"
                "            __global float* oa = os + ia * %d; __global float* ob = os + ib * %d;\n"
                "            if (do_sca || do_scb) {\n"
                "              float8 vfa = BC(sca), vfb = BC(scb);\n"
                "              for (int e = 0; e < %d; e += 32) {\n"
                "                float8 a0 = *(__global float8*)(oa + e) * vfa, a1 = *(__global float8*)(oa + e + 8) * vfa;\n"
                "                float8 a2 = *(__global float8*)(oa + e + 16) * vfa, a3 = *(__global float8*)(oa + e + 24) * vfa;\n"
                "                float8 b0 = *(__global float8*)(ob + e) * vfb, b1 = *(__global float8*)(ob + e + 8) * vfb;\n"
                "                float8 b2 = *(__global float8*)(ob + e + 16) * vfb, b3 = *(__global float8*)(ob + e + 24) * vfb;\n"
                "                for (int j = 0; j < %d; j++) {\n"
                "                  __global half* vp = vbuf + j * %d + e;\n"
                "                  half16 v0 = *(__global half16*)(vp), v1 = *(__global half16*)(vp + 16);\n"
                "                  a0 = FMAE(a0, pva[j], v0); a1 = FMAO(a1, pva[j], v0); a2 = FMAE(a2, pva[j], v1); a3 = FMAO(a3, pva[j], v1);\n"
                "                  b0 = FMAE(b0, pvb[j], v0); b1 = FMAO(b1, pvb[j], v0); b2 = FMAE(b2, pvb[j], v1); b3 = FMAO(b3, pvb[j], v1);\n"
                "                }\n"
                "                *(__global float8*)(oa + e) = a0; *(__global float8*)(oa + e + 8) = a1;\n"
                "                *(__global float8*)(oa + e + 16) = a2; *(__global float8*)(oa + e + 24) = a3;\n"
                "                *(__global float8*)(ob + e) = b0; *(__global float8*)(ob + e + 8) = b1;\n"
                "                *(__global float8*)(ob + e + 16) = b2; *(__global float8*)(ob + e + 24) = b3;\n"
                "              }\n"
                "            } else {\n"
                "              for (int e = 0; e < %d; e += 32) {\n"
                "                float8 a0 = *(__global float8*)(oa + e), a1 = *(__global float8*)(oa + e + 8);\n"
                "                float8 a2 = *(__global float8*)(oa + e + 16), a3 = *(__global float8*)(oa + e + 24);\n"
                "                float8 b0 = *(__global float8*)(ob + e), b1 = *(__global float8*)(ob + e + 8);\n"
                "                float8 b2 = *(__global float8*)(ob + e + 16), b3 = *(__global float8*)(ob + e + 24);\n"
                "                for (int j = 0; j < %d; j++) {\n"
                "                  __global half* vp = vbuf + j * %d + e;\n"
                "                  half16 v0 = *(__global half16*)(vp), v1 = *(__global half16*)(vp + 16);\n"
                "                  a0 = FMAE(a0, pva[j], v0); a1 = FMAO(a1, pva[j], v0); a2 = FMAE(a2, pva[j], v1); a3 = FMAO(a3, pva[j], v1);\n"
                "                  b0 = FMAE(b0, pvb[j], v0); b1 = FMAO(b1, pvb[j], v0); b2 = FMAE(b2, pvb[j], v1); b3 = FMAO(b3, pvb[j], v1);\n"
                "                }\n"
                "                *(__global float8*)(oa + e) = a0; *(__global float8*)(oa + e + 8) = a1;\n"
                "                *(__global float8*)(oa + e + 16) = a2; *(__global float8*)(oa + e + 24) = a3;\n"
                "                *(__global float8*)(ob + e) = b0; *(__global float8*)(ob + e + 8) = b1;\n"
                "                *(__global float8*)(ob + e + 16) = b2; *(__global float8*)(ob + e + 24) = b3;\n"
                "              }\n"
                "            }\n"
                "          }\n"
                "        } else {\n",
                fh_cond, fh_bias_load, hg, hd, hd, bt, hd, hd, hd, fh_bias_add, bt, bt, bt, hd, hd, hd, bt, hd, hd, bt, hd);
        }

        tripi_v3_sb_printf(&sb,
            "        for (int r = 0; r < %d; r++) {\n"
            "          int r_ent = tree ? idx[2 + r0 + r] : 0;\n"
            "          int r_off = bseq ? r : (tree ? (r_ent >> 16) : (r0_u + r));\n"
            "          int r_msk = r_ent & 0xFFFF;\n"
            "          int lr = _g4_lo(pos_u, r_off); if (min_pos > lr) lr = min_pos; int hr = pos_u + r0_u + r;\n"
            "          float8 s8[%d];\n"
            "          for (int h = 0; h < %d; h++) s8[h] = BC(-3.0e38f);\n"
            "          int j_lo = bl, j_hi = 0;\n"
            "          for (int j = 0; j < bl; j++) {\n"
            "            int tt = t + j;\n"
            "            if ((%s) || tt > hr) continue;\n"
            "            if (tree && tt >= pos && !((r_msk >> (tt - pos)) & 1)) continue;\n"
            "            if (j < j_lo) j_lo = j;\n"
            "            j_hi = j + 1;\n"
            "%s"
            "            __global half* kp = kbuf + j * %d;\n"
            "            for (int h = 0; h < %d; h += 2) {\n"
            "              __global half* qa = qs + (r * %d + h) * %d; __global half* qb = qa + %d;\n"
            "              float8 a0 = BC(0.0f), a1 = BC(0.0f), b0 = BC(0.0f), b1 = BC(0.0f);\n"
            "              for (int e = 0; e < %d; e += 32) {\n"
            "                half16 k0 = *(__global half16*)(kp + e), k1 = *(__global half16*)(kp + e + 16);\n"
            "                half16 qa0 = *(__global half16*)(qa + e), qa1 = *(__global half16*)(qa + e + 16);\n"
            "                half16 qb0 = *(__global half16*)(qb + e), qb1 = *(__global half16*)(qb + e + 16);\n"
            "                a0 = FMAE(a0, qa0, k0); a1 = FMAO(a1, qa0, k0); b0 = FMAE(b0, qb0, k0); b1 = FMAO(b1, qb0, k0);\n"
            "                a0 = FMAE(a0, qa1, k1); a1 = FMAO(a1, qa1, k1); b0 = FMAE(b0, qb1, k1); b1 = FMAO(b1, qb1, k1);\n"
            "              }\n"
            "              %s\n"
            "            }\n"
            "          }\n"
            "          if (j_lo >= j_hi) continue;\n"
            "          for (int h = 0; h < %d; h += 2) {\n"
            "            int ia = r * %d + h, ib = ia + 1;\n"
            "            float bma = hmax8(s8[h]), bmb = hmax8(s8[h + 1]);\n"
            "            float sca = 1.0f, scb = 1.0f;\n"
            "            if (bma > mx[ia]) { sca = exp2_d4(BC((mx[ia] - bma) * 1.4426950408889634f))[0]; sm[ia] *= sca; mx[ia] = bma; }\n"
            "            if (bmb > mx[ib]) { scb = exp2_d4(BC((mx[ib] - bmb) * 1.4426950408889634f))[0]; sm[ib] *= scb; mx[ib] = bmb; }\n"
            "            float8 pra = exp2_d4((s8[h]     - BC(mx[ia])) * BC(1.4426950408889634f));\n"
            "            float8 prb = exp2_d4((s8[h + 1] - BC(mx[ib])) * BC(1.4426950408889634f));\n"
            "            half16 pva[%d], pvb[%d];\n"
            "            for (int j = j_lo; j < j_hi; j++) {\n"
            "              float pja = (s8[h][j]     > -1.0e37f) ? pra[j] : 0.0f;\n"
            "              float pjb = (s8[h + 1][j] > -1.0e37f) ? prb[j] : 0.0f;\n"
            "              sm[ia] += pja; sm[ib] += pjb;\n"
            "              float8 ba = BC(pja), bb = BC(pjb);\n"
            "              pva[j] = CVT16(ba, ba); pvb[j] = CVT16(bb, bb);\n"
            "            }\n"
            "            __global float* oa = os + ia * %d; __global float* ob = os + ib * %d;\n"
            "            float8 vfa = BC(sca), vfb = BC(scb);\n"
            "            for (int e = 0; e < %d; e += 32) {\n"
            "              float8 a0 = *(__global float8*)(oa + e) * vfa, a1 = *(__global float8*)(oa + e + 8) * vfa;\n"
            "              float8 a2 = *(__global float8*)(oa + e + 16) * vfa, a3 = *(__global float8*)(oa + e + 24) * vfa;\n"
            "              float8 b0 = *(__global float8*)(ob + e) * vfb, b1 = *(__global float8*)(ob + e + 8) * vfb;\n"
            "              float8 b2 = *(__global float8*)(ob + e + 16) * vfb, b3 = *(__global float8*)(ob + e + 24) * vfb;\n"
            "              for (int j = j_lo; j < j_hi; j++) {\n"
            "                __global half* vp = vbuf + j * %d + e;\n"
            "                half16 v0 = *(__global half16*)(vp), v1 = *(__global half16*)(vp + 16);\n"
            "                a0 = FMAE(a0, pva[j], v0); a1 = FMAO(a1, pva[j], v0); a2 = FMAE(a2, pva[j], v1); a3 = FMAO(a3, pva[j], v1);\n"
            "                b0 = FMAE(b0, pvb[j], v0); b1 = FMAO(b1, pvb[j], v0); b2 = FMAE(b2, pvb[j], v1); b3 = FMAO(b3, pvb[j], v1);\n"
            "              }\n"
            "              *(__global float8*)(oa + e) = a0; *(__global float8*)(oa + e + 8) = a1;\n"
            "              *(__global float8*)(oa + e + 16) = a2; *(__global float8*)(oa + e + 24) = a3;\n"
            "              *(__global float8*)(ob + e) = b0; *(__global float8*)(ob + e + 8) = b1;\n"
            "              *(__global float8*)(ob + e + 16) = b2; *(__global float8*)(ob + e + 24) = b3;\n"
            "            }\n"
            "          }\n"
            "        }\n"
            "%s"
            "        t = tn; bp ^= 1;\n"
            "      }\n"
            "    }\n",
            mr, hg, hg, skip_cond, sl_bias_load, hd, hg, hg, hd, hd, hd,
            (sink > 0)
                ? "float sa_v = hsum8(a0 + a1), sb_v = hsum8(b0 + b1); if (has_bj) { sa_v += bj; sb_v += bj; } s8[h][j] = sa_v; s8[h + 1][j] = sb_v;"
                : "s8[h][j] = hsum8(a0 + a1); s8[h + 1][j] = hsum8(b0 + b1);",
            hg, hg, bt, bt, hd, hd, hd, hd,
            use_fast_hist ? "        }\n" : "");
    }

    tripi_v3_sb_printf(&sb,
        "    for (int i = 0; i < %d; i++) {\n"
        "      __global float* o = os + i * %d;\n"
        "      for (int e = 0; e < %d; e += 16) {\n"
        "        float8 ev = *(__global float8*)(o + e), od = *(__global float8*)(o + e + 8);\n"
        "        *(__global float8*)(o + e) = ZL(ev, od); *(__global float8*)(o + e + 8) = ZH(ev, od);\n"
        "      }\n"
        "      ml[2 * i] = mx[i]; ml[2 * i + 1] = sm[i];\n"
        "    }\n"
        "    DMA_DRAIN(2, DESC(desc, %d), %d, (int)(part + (u / %d + c * %d) * %d));\n"
        "    if (u + 12 < %d) DMA_WAIT(2);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        mr * hg, hd, hd, bt + 2, os, p, nkv * nhg * nrg, blk, nu);

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_gattn_comb_f16_cl(int nh, int nkv, int hd, int m,
                                    TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                    char *err, size_t err_cap) {
    TriPiG4AttnCfg cfg;
    if (tripi_g4_attn_cfg(nh, nkv, hd, m, &cfg) != 0) return -1;
    int hg = cfg.hg, p = cfg.p, mr = cfg.mr, blk = cfg.blk_floats;
    if (p < 1 || p > 16) return -1;
    int g = nh / nkv, nhg = g / hg, nrg = m / mr;
    uint32_t sp = (uint32_t)(nkv * nhg * nrg * blk * 4);
    int ob0 = p * hd * 4;
    int mb0 = ob0 + hd * 4;
    int slot_b = (mb0 + p * 8 + 31) & ~31;
    if (mb0 + p * 8 > 32704) return -1;
    bool use_db = (2 * slot_b <= 32704);
    int total_u = m * nh;

    TriPiV3DescSpec ds[3] = {
        { (uint32_t)(p * hd * 4), (uint32_t)(hd * 4), sp, (uint32_t)(hd * 4) },
        { (uint32_t)(p * 8), (p > 1 ? 8u : 0u), (p > 1 ? sp : 0u), (p > 1 ? 8u : 0u) },
        { (uint32_t)(hd * 4), 0, 0, 0 },
    };
    if (tripi_v3_desc_slots(ds, 3, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 8192);
    sb_append_g4_prelude(&sb);
    if (p > 1) sb_append_g4_exp_gelu(&sb);

    if (use_db) {
        tripi_v3_sb_printf(&sb,
            "__kernel void gattn_comb_f16(__global float* restrict o_rows, __global float* restrict part, __global int* restrict desc, const int core_id) {\n"
            "  if (core_id < %d) {\n"
            "    int bp = 0, has_drain = 0;\n"
            "    {\n"
            "      int r_ = core_id / %d, h_ = core_id %% %d;\n"
            "      int un_ = ((h_ / %d) * %d + (h_ %% %d) / %d) * %d + r_ / %d;\n"
            "      int i_ = (r_ %% %d) * %d + h_ %% %d;\n"
            "      __global float* base_ = part + un_ * %d;\n"
            "      DMA_FILL(0, DESC(desc, 0), 0, (int)(base_ + i_ * %d));\n"
            "      DMA_FILL(1, DESC(desc, 1), %d, (int)(base_ + %d + 2 * i_));\n"
            "    }\n"
            "    for (int u = core_id; u < %d; u += 12) {\n"
            "      int r = u / %d, h = u %% %d;\n"
            "      DMA_WAIT(0); DMA_WAIT(1);\n"
            "      int unext = u + 12;\n"
            "      if (unext < %d) {\n"
            "        int nbo = (bp ^ 1) * %d;\n"
            "        int rn = unext / %d, hn = unext %% %d;\n"
            "        int unn = ((hn / %d) * %d + (hn %% %d) / %d) * %d + rn / %d;\n"
            "        int in_ = (rn %% %d) * %d + hn %% %d;\n"
            "        __global float* basen = part + unn * %d;\n"
            "        DMA_FILL(0, DESC(desc, 0), nbo, (int)(basen + in_ * %d));\n"
            "        DMA_FILL(1, DESC(desc, 1), nbo + %d, (int)(basen + %d + 2 * in_));\n"
            "      }\n"
            "      int bo = bp * %d;\n"
            "      __global float* pp = LSF(bo); __global float* ob = LSF(bo + %d); __global float* mm = LSF(bo + %d);\n",
            total_u, nh, nh, g, nhg, g, hg, nrg, mr, mr, hg, hg, blk, hd, mb0, mr * hg * hd,
            total_u, nh, nh,
            total_u, slot_b, nh, nh, g, nhg, g, hg, nrg, mr, mr, hg, hg, blk, hd, mb0, mr * hg * hd,
            slot_b, ob0, mb0);
    } else {
        tripi_v3_sb_printf(&sb,
            "__kernel void gattn_comb_f16(__global float* restrict o_rows, __global float* restrict part, __global int* restrict desc, const int core_id) {\n"
            "  int has_drain = 0;\n"
            "  for (int u = core_id; u < %d; u += 12) {\n"
            "    int r = u / %d, h = u %% %d;\n"
            "    int un = ((h / %d) * %d + (h %% %d) / %d) * %d + r / %d;\n"
            "    int i = (r %% %d) * %d + h %% %d;\n"
            "    __global float* base = part + un * %d;\n"
            "    DMA_FILL(0, DESC(desc, 0), 0, (int)(base + i * %d));\n"
            "    DMA_FILL(1, DESC(desc, 1), %d, (int)(base + %d + 2 * i));\n"
            "    DMA_WAIT(0); DMA_WAIT(1);\n"
            "    if (has_drain) DMA_WAIT(2);\n"
            "    __global float* pp = LSF(0); __global float* ob = LSF(%d); __global float* mm = LSF(%d);\n",
            total_u, nh, nh, g, nhg, g, hg, nrg, mr, mr, hg, hg, blk, hd, mb0, mr * hg * hd, ob0, mb0);
    }

    if (p == 1) {
        tripi_v3_sb_printf(&sb,
            "      if (mm[1] > 0.0f) {\n"
            "        float8 inv = BC(1.0f / mm[1]);\n"
            "        for (int e = 0; e < %d; e += 8) *(__global float8*)(ob + e) = *(__global float8*)(pp + e) * inv;\n"
            "      } else {\n"
            "        for (int e = 0; e < %d; e += 8) *(__global float8*)(ob + e) = BC(0.0f);\n"
            "      }\n",
            hd, hd);
    } else {
        tripi_v3_sb_printf(&sb,
            "      int ac[16]; int na = 0; float mx = -3.0e38f;\n"
            "      for (int c = 0; c < %d; c++) {\n"
            "        float sc = mm[2 * c + 1];\n"
            "        if (sc > 0.0f) {\n"
            "          float mc = mm[2 * c];\n"
            "          if (mc > mx) mx = mc;\n"
            "          ac[na++] = c;\n"
            "        }\n"
            "      }\n"
            "      if (na == 0) {\n"
            "        for (int e = 0; e < %d; e += 8) *(__global float8*)(ob + e) = BC(0.0f);\n"
            "      } else if (na == 1) {\n"
            "        int c0 = ac[0];\n"
            "        float8 inv = BC(1.0f / mm[2 * c0 + 1]);\n"
            "        __global float* p0 = pp + c0 * %d;\n"
            "        for (int e = 0; e < %d; e += 8) *(__global float8*)(ob + e) = *(__global float8*)(p0 + e) * inv;\n"
            "      } else {\n"
            "        float ws[16]; float l = 0.0f;\n"
            "        for (int k0 = 0; k0 < na; k0 += 8) {\n"
            "          int kn = (na - k0 < 8) ? (na - k0) : 8;\n"
            "          float d0 = (kn > 0) ? (mm[2 * ac[k0 + 0]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float d1 = (kn > 1) ? (mm[2 * ac[k0 + 1]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float d2 = (kn > 2) ? (mm[2 * ac[k0 + 2]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float d3 = (kn > 3) ? (mm[2 * ac[k0 + 3]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float d4 = (kn > 4) ? (mm[2 * ac[k0 + 4]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float d5 = (kn > 5) ? (mm[2 * ac[k0 + 5]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float d6 = (kn > 6) ? (mm[2 * ac[k0 + 6]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float d7 = (kn > 7) ? (mm[2 * ac[k0 + 7]] - mx) * 1.4426950408889634f : -126.0f;\n"
            "          float8 ev = exp2_d4((float8){d0, d1, d2, d3, d4, d5, d6, d7});\n"
            "          float ea[8] = { ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7] };\n"
            "          for (int j = 0; j < kn; j++) {\n"
            "            float wj = ea[j];\n"
            "            ws[k0 + j] = wj;\n"
            "            l += wj * mm[2 * ac[k0 + j] + 1];\n"
            "          }\n"
            "        }\n"
            "        float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
            "        for (int k = 0; k < na; k++) ws[k] *= inv;\n"
            "        for (int e = 0; e < %d; e += 8) {\n"
            "          float8 o = BC(ws[0]) * *(__global float8*)(pp + ac[0] * %d + e);\n"
            "          for (int k = 1; k < na; k++) o += BC(ws[k]) * *(__global float8*)(pp + ac[k] * %d + e);\n"
            "          *(__global float8*)(ob + e) = o;\n"
            "        }\n"
            "      }\n",
            p, hd, hd, hd, hd, hd, hd);
    }

    if (use_db) {
        tripi_v3_sb_printf(&sb,
            "      if (has_drain) DMA_WAIT(2);\n"
            "      DMA_DRAIN(2, DESC(desc, 2), bo + %d, (int)(o_rows + r * %d + h * %d));\n"
            "      has_drain = 1; bp ^= 1;\n"
            "    }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            ob0, nh * hd, hd);
    } else {
        tripi_v3_sb_printf(&sb,
            "    DMA_DRAIN(2, DESC(desc, 2), %d, (int)(o_rows + r * %d + h * %d));\n"
            "    has_drain = 1;\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            ob0, nh * hd, hd);
    }

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_head_top_cl(int nc, int nrb, int m,
                              TriPiV3Image *out_img, char *err, size_t err_cap) {
    if (nc <= 0 || nrb <= 0 || m < 1 || m > 12) return -1;
    int n8 = (nc + 7) / 8;
    int tail = nc % 8;
    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 4096);
    sb_append_g4_prelude(&sb);
    sb_append_g4_exp_gelu(&sb);
    tripi_v3_sb_printf(&sb,
        "#define CTA(c) ((((c) / 48) * %d + ((c) %% 48) / 16) * 192 + (((c) %% 16) / 4) * 16)\n"
        "__kernel void head_top(__global float* restrict out, __global float* restrict ct, const int core_id) {\n"
        "  int u0 = core_id * %d / 12, u1 = (core_id + 1) * %d / 12;\n"
        "  for (int r = 0; r < %d; r++) {\n"
        "    int ro = (r / 4) * 64 + (r %% 4) * 4; float mx = -3.0e38f; int am = 0;\n"
        "    for (int u = u0; u < u1; u++) {\n"
        "      int c = 8 * u; __global float* p = ct + CTA(c) + ro;\n"
        "      float8 v = F8(*(__global float4*)p, *(__global float4*)(p + 16));\n"
        "      if (%d && u == %d) { for (int j = %d; j < 8; j++) v[j] = -3.0e38f; }\n"
        "      float vm = hmax8(v);\n"
        "      if (vm > mx) {\n"
        "        for (int j = 0; j < 8; j++) { if (v[j] == vm) { am = c + j; break; } }\n"
        "        mx = vm;\n"
        "      }\n"
        "    }\n"
        "    __global float* o = out + (core_id * %d + r) * 4;\n"
        "    o[0] = mx; o[1] = (float)am; o[2] = 0.0f; o[3] = 0.0f;\n"
        "  }\n"
        "}\n",
        nrb * 3, n8, n8, m, tail ? 1 : 0, n8 - 1, tail, m);
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

int tripi_g4_emit_copy_f32_cl(int n_floats,
                              TriPiV3Image *out_img, char *err, size_t err_cap) {
    if (n_floats <= 0 || (n_floats % 4) != 0) return -1;
    int n4 = n_floats / 4;
    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 2048);
    sb_append_g4_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void copy_f32(__global float* restrict dst, __global float* restrict src, const int core_id) {\n"
        "  int u0 = core_id * %d / 12, u1 = (core_id + 1) * %d / 12;\n"
        "  for (int u = u0; u < u1; u++) *(__global float4*)(dst + 4 * u) = *(__global float4*)(src + 4 * u);\n"
        "}\n", n4, n4);
    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}
