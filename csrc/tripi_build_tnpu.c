/*
 * tripi_build_tnpu.c - Pure-C Offline Zhouyi V3 .tnpu Graph Bundle Builder (Zero Python!).
 *
 * Compiles OpenCL C + VLIW Zhouyi V3 kernels in-process via libaiputoolchain.so
 * and writes validated TNPU0001 (MoE), TNPU0002 (Dense-27B), and TNPU0003 (Gemma-4)
 * binary graph bundles ready for zero-warmup Direct-C /dev/aipu replay.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * W3c Opt-in Small-M (M=1..4) NPU GEMM Geometry Planner
 *
 * Default (TRIPI_NPU_SMALL_M unset/0): bit-exact legacy layout (nrb=2, phys_m=24,
 * cs_bytes=4608 for all compact M=1..12 including M=5..8).
 * Opt-in (TRIPI_NPU_SMALL_M=1 or --small-m): tight single-row-block layout
 * (nrb=1, phys_m=12, iqr=1, rows_g=m, cs_bytes=2304) exclusively for M=1..4,
 * halving intermediate C-tile & output scratch buffers while keeping M=5..12
 * and M>=24 100% identical to default.
 * ============================================================================ */
typedef struct {
    bool     compact;
    bool     small_m_active;
    int      nrb;
    int      phys_m;
    int      iqr;
    int      rows_g;
    uint64_t cs_bytes;
} TriPiTnpuGeomPlan;

static bool tripi_tnpu_small_m_enabled(void) {
    const char *v = getenv("TRIPI_NPU_SMALL_M");
    if (!v || !v[0]) return false;
    return (strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "on") == 0);
}

static int tripi_tnpu_select_geom_plan(int m, bool small_m_opt, TriPiTnpuGeomPlan *out) {
    if (!out || m <= 0 || (m > 12 && (m % 24) != 0)) return -EINVAL;
    memset(out, 0, sizeof(*out));
    out->compact = (m <= 12);
    if (out->compact) {
        out->small_m_active = (small_m_opt && m <= 4);
        out->nrb    = out->small_m_active ? 1 : 2;
        out->phys_m = out->small_m_active ? 12 : 24;
        out->iqr    = (m + 3) / 4;
        out->rows_g = m;
    } else {
        out->small_m_active = false;
        out->nrb    = m / 12;
        out->phys_m = m;
        out->iqr    = 3;
        out->rows_g = 0;
    }
    out->cs_bytes = (uint64_t)out->nrb * 576ULL * 4ULL;
    return 0;
}

#ifndef TRIPI_BUILD_TNPU_TEST_ONLY

#include "tripi_g4_kernels.h"
#include "tripi_gguf.h"
#include "tripi_hash.h"
#include "tripi_json.h"
#include "tripi_npu.h"
#include "tripi_anima_npu.h"
#include "tripi_v3_asm.h"
#include "tripi_version.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * Shared Zhouyi V3 OpenCL C Vector/DMA Prelude (exact match to vec_f16.py & qwen38_kernels.py)
 * ============================================================================ */
static const char *V3_CL_SW =
    "static inline __attribute__((always_inline)) float8 sw(float8 u, float8 q) {\n"
    "  float8 e = exp2_d4(BC(-1.4426950408889634f) * u);\n"
    "  return u * VRCP(BC(1.0f) + e) * q;\n"
    "}\n";

static void sb_append_v3_prelude(TriPiV3Sb *sb) {
    tripi_v3_cl_append_prelude(sb, false);
}

static void sb_append_v3_exp_sw(TriPiV3Sb *sb) {
    tripi_v3_cl_append_exp2_d4(sb);
    tripi_v3_sb_puts(sb, V3_CL_SW);
}

static const char *V3_CL_H8X2 =
    "#define EXTE(a, b) __builtin_aipu_exte_tfp32_tfp32((a), (b))\n"
    "#define EXTO(a, b) __builtin_aipu_exto_tfp32_tfp32((a), (b))\n"
    "#define EXTL(a, b) __builtin_aipu_extl_tfp32_tfp32((a), (b))\n"
    "#define EXTH(a, b) __builtin_aipu_exth_tfp32_tfp32((a), (b))\n"
    "static inline __attribute__((always_inline)) void h8x2(__global float8* p) {\n"
    "  float8 v = p[0], w = p[1];\n"
    "  float8 e = EXTE(v, w), o = EXTO(v, w); float8 s = e + o, d = e - o;\n"
    "  e = EXTE(s, d); o = EXTO(s, d); s = e + o; d = e - o;\n"
    "  e = EXTE(s, d); o = EXTO(s, d); s = e + o; d = e - o;\n"
    "  p[0] = EXTE(s, d); p[1] = EXTO(s, d);\n"
    "}\n";

/* ============================================================================
 * Dense-27B OpenCL C Kernel Generators (compact M<=12 & full-layout M=24,48)
 * ============================================================================ */
static int emit_rms_pack_cl(int c, int nrb, int real, bool compact, int ks,
                            TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                            char *err, size_t err_cap) {
    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 8192);
    sb_append_v3_prelude(&sb);

    if (compact) {
        int nsl = c / 128;
        int iqr = (real + 3) / 4;
        int xb = 4 * iqr * 512;
        int xs = xb;
        int ob = 1024 * iqr;
        int x0 = 1024;
        int o0 = x0 + 2 * xs;
        TriPiV3DescSpec ds[5] = {
            { (uint32_t)(4 * iqr * 128 * 4), 512u, (uint32_t)(c * 4), 512u },
            { 512u, 0, 0, 0 },
            { (uint32_t)(1024 * iqr), 0, 0, 0 },
            { (uint32_t)(real * 64), 0, 0, 0 },
            { (uint32_t)(real * 256 * 4), 1024u, (uint32_t)(c * 4), 1024u },
        };
        if (tripi_v3_desc_slots(ds, 5, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
        tripi_v3_sb_puts(&sb,
            "__kernel void rms_a32f(__global half* restrict out, __global float* restrict x, __global float* restrict w1, __global int* restrict desc, const int core_id) {\n"
            "  (void)w1;\n");
        tripi_v3_cl_append_rms_a32f_compact_raw_body(&sb, nsl, x0, xs, o0, ob, iqr);
        tripi_v3_sb_puts(&sb, "}\n");
    } else if (ks == 8) {
        int slice_k = 32;
        int nsl = c / slice_k;
        int x0  = real * 64;
        int xb  = 12 * slice_k * 4;
        int o0  = x0 + xb;
        int ob  = ks * 96; /* 768 bytes */
        TriPiV3DescSpec ds[4] = {
            { (uint32_t)xb, (uint32_t)(slice_k * 4), (uint32_t)(c * 4), (uint32_t)(slice_k * 4) },
            { (uint32_t)(slice_k * 4), 0, 0, 0 },
            { (uint32_t)ob, 0, 0, 0 },
            { (uint32_t)(real * 64), 0, 0, 0 },
        };
        if (tripi_v3_desc_slots(ds, 4, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
        tripi_v3_sb_printf(&sb,
            "__kernel void rms_a32f_nrb_k8(__global half* restrict out, __global float* restrict x, __global float* restrict w1, __global int* restrict desc, const int core_id) {\n"
            "  (void)w1;\n"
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
            "}\n",
            x0, o0, nsl, nrb, x0, c, slice_k, slice_k, ks,
            slice_k, 2 * slice_k, 3 * slice_k, o0, nrb, ks * 48);
    } else {
        int nsl = c / 128;
        int nu  = nrb * nsl;
        int x0  = real * 64;
        int xs  = 12 * 128 * 4;
        int o0  = x0 + 2 * xs;
        int ob  = 3072;
        TriPiV3DescSpec ds[4] = {
            { (uint32_t)(12 * 128 * 4), 512u, (uint32_t)(c * 4), 512u },
            { 512u, 0, 0, 0 },
            { 3072u, 0, 0, 0 },
            { (uint32_t)(real * 64), 0, 0, 0 },
        };
        if (tripi_v3_desc_slots(ds, 4, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
        tripi_v3_sb_printf(&sb,
            "__kernel void rms_a32f_nrb(__global half* restrict out, __global float* restrict x, __global float* restrict w1, __global int* restrict desc, const int core_id) {\n"
            "  (void)w1;\n"
            "  if (core_id < %d) {\n"
            "    int nk = (%d - core_id + 11) / 12;\n"
            "    { int u_ = core_id; int rb_ = u_ / %d, sl_ = u_ %% %d; DMA_FILL(0, DESC(desc, 0), %d, (int)(x + rb_ * %d + sl_ * 128)); }\n"
            "    NOUNROLL for (int k = 0; k < nk; k++) {\n"
            "      int p = k & 1;\n"
            "      if (k + 1 < nk) {\n"
            "        int u_ = core_id + (k + 1) * 12; int rb_ = u_ / %d, sl_ = u_ %% %d;\n"
            "        if (p == 0) DMA_FILL(1, DESC(desc, 0), %d, (int)(x + rb_ * %d + sl_ * 128));\n"
            "        else        DMA_FILL(0, DESC(desc, 0), %d, (int)(x + rb_ * %d + sl_ * 128));\n"
            "      }\n"
            "      if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);\n"
            "      if (k >= 2) { if (p == 0) DMA_WAIT(2); else DMA_WAIT(3); }\n"
            "      int u = core_id + k * 12; int rb = u / %d, sl = u %% %d;\n"
            "      __global float* X = LSF(%d) + p * %d;\n"
            "      __global half*  O = LSH(%d) + p * %d;\n"
            "      NOUNROLL for (int i = 0; i < 3; i++) {\n"
            "        __global float* x0 = X + (4 * i) * 128;\n"
            "        NOUNROLL for (int kq = 0; kq < 32; kq++) {\n"
            "          float8 t01 = F8(*(__global float4*)(x0 + 4 * kq), *(__global float4*)(x0 + 128 + 4 * kq));\n"
            "          float8 t23 = F8(*(__global float4*)(x0 + 256 + 4 * kq), *(__global float4*)(x0 + 384 + 4 * kq));\n"
            "          *(__global half16*)(O + (kq * 3 + i) * 16) = CVT16(t01, t23);\n"
            "        }\n"
            "      }\n"
            "      int dst_off = ((sl * %d + rb) * 32) * 48;\n"
            "      if (p == 0) DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + dst_off));\n"
            "      else        DMA_DRAIN(3, DESC(desc, 2), %d, (int)(out + dst_off));\n"
            "    }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            nu, nu, nsl, nsl, x0, 12 * c,
            nsl, nsl, x0 + xs, 12 * c, x0, 12 * c,
            nsl, nsl, x0, xs / 4, o0, ob / 2, nrb, o0, o0 + ob);
    }

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    if (rc != 0) {
        free(*out_desc);
        *out_desc = NULL;
        *out_desc_len = 0;
    }
    return rc;
}

static void sb_append_had_sw_block_body(TriPiV3Sb *sb, int up_off) {
    tripi_v3_sb_printf(sb,
        "          if (p == 0) { DMA_FILL(1, DESC(desc, 0), 17920, (int)(x + off)); DMA_FILL(3, DESC(desc, 0), 18688, (int)(x + off + %d)); }\n"
        "          else        { DMA_FILL(0, DESC(desc, 0), 16384, (int)(x + off)); DMA_FILL(2, DESC(desc, 0), 17152, (int)(x + off + %d)); }\n"
        "        }\n"
        "        if (p == 0) { DMA_WAIT(0); DMA_WAIT(2); } else { DMA_WAIT(1); DMA_WAIT(3); }\n"
        "        __global float8* G = (__global float8*)LSF(16384 + p * 1536);\n"
        "        __global float8* U = G + 24;\n"
        "        int d = (g0 + j) * 48 - base;\n"
        "        int lo = d < 0 ? -d : 0;\n"
        "        int hi = d + 48 > 1024 ? 1024 - d : 48;\n"
        "        for (int a = lo; a < hi; a += 8) {\n"
        "          int t = a / 2, k = d + a;\n"
        "          float8 v0 = sw(G[t], U[t]); float8 v1 = sw(G[t+1], U[t+1]);\n"
        "          float8 w0 = sw(G[t+2], U[t+2]); float8 w1 = sw(G[t+3], U[t+3]);\n"
        "          *(__global float8*)(L + k)        = EXTL(v0, w0);\n"
        "          *(__global float8*)(L + 1024 + k) = EXTH(v0, w0);\n"
        "          *(__global float8*)(L + 2048 + k) = EXTL(v1, w1);\n"
        "          *(__global float8*)(L + 3072 + k) = EXTH(v1, w1);\n"
        "        }\n"
        "      }\n"
        "      for (int r = 0; r < 4; ++r) {\n"
        "        __global float8* R = (__global float8*)(L + r * 1024);\n"
        "        for (int k = 0; k < 128; k += 2) h8x2(R + k);\n"
        "        for (int h = 1; h < 64; h *= 4)\n"
        "          for (int j = 0; j < 128; j += 4 * h)\n"
        "            for (int k = j; k < j + h; ++k) {\n"
        "              float8 a = R[k], v = R[k+h], w = R[k+2*h], z = R[k+3*h];\n"
        "              float8 s = a+v, t = a-v, y = w+z, f = w-z;\n"
        "              R[k]=s+y; R[k+h]=t+f; R[k+2*h]=s-y; R[k+3*h]=t-f;\n"
        "            }\n"
        "        for (int k = 0; k < 64; ++k) { float8 a = R[k], v = R[k+64]; R[k] = a+v; R[k+64] = a-v; }\n"
        "      }\n"
        "      for (int k = 0; k < 1024; k += 8) {\n"
        "        float8 a = *(__global float8*)(L + k), v = *(__global float8*)(L + 1024 + k);\n"
        "        float8 w = *(__global float8*)(L + 2048 + k), z = *(__global float8*)(L + 3072 + k);\n"
        "        *(__global half16*)(O + 4 * k)      = CVT16(EXTL(a, v), EXTL(w, z));\n"
        "        *(__global half16*)(O + 4 * k + 16) = CVT16(EXTH(a, v), EXTH(w, z));\n"
        "      }\n",
        up_off, up_off);
}

static int emit_swiglu_cl(int m_dim, int nrb, int real, bool compact, bool down_hadamard, int ks,
                          TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                          char *err, size_t err_cap) {
    if (down_hadamard && ks == 8) {
        snprintf(err, err_cap, "down_hadamard is unsupported with dense-q8 (ks=8)");
        return -1;
    }
    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 12288);
    sb_append_v3_prelude(&sb);
    sb_append_v3_exp_sw(&sb);

    if (down_hadamard) {
        tripi_v3_sb_puts(&sb, V3_CL_H8X2);
        int nb    = m_dim / 1024;
        int ng_gu = (m_dim + 47) / 48;
        int up_off = ng_gu * nrb * 576;
        if (compact) {
            int iqr = (real + 3) / 4;
            TriPiV3DescSpec ds[2] = {
                { 768u, 256u, 768u, 256u },
                { 1024u, (iqr == 1) ? 0u : 32u, (iqr == 1) ? 0u : (uint32_t)(32 * iqr), (iqr == 1) ? 0u : 32u },
            };
            if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
            tripi_v3_sb_printf(&sb,
                "__kernel void had_sw_a32d_compact(__global half* restrict out, __global float* restrict x, __global int* restrict desc, const int core_id) {\n"
                "  __global float* L = LSF(0);\n"
                "  __global half*  O = LSH(19456);\n"
                "  for (int b = core_id; b < %d; b += 12) {\n"
                "    int base = b * 1024, g0 = base / 48;\n"
                "    for (int i = 0; i < %d; ++i) {\n"
                "      { int off = g0 * %d + i * 64; DMA_FILL(0, DESC(desc, 0), 16384, (int)(x + off)); DMA_FILL(2, DESC(desc, 0), 17152, (int)(x + off + %d)); }\n"
                "      for (int j = 0; j < 22; ++j) {\n"
                "        int p = j & 1;\n"
                "        if (j < 21) {\n"
                "          int off = (g0 + j + 1) * %d + i * 64;\n",
                nb, iqr, nrb * 576, up_off, nrb * 576);
            sb_append_had_sw_block_body(&sb, up_off);
            tripi_v3_sb_printf(&sb,
                "      for (int s = 0; s < 8; ++s) {\n"
                "        int dst = (8 * b + s) * %d + i * 16;\n"
                "        DMA_DRAIN(3, DESC(desc, 1), 19456 + s * 1024, (int)(out + dst));\n"
                "        DMA_WAIT(3);\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  DMA_WAIT_ALL();\n"
                "}\n",
                512 * iqr);
        } else {
            TriPiV3DescSpec ds[2] = {
                { 768u, 256u, 768u, 256u },
                { 1024u, 32u, 96u, 32u },
            };
            if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
            int tot_u = nrb * nb;
            tripi_v3_sb_printf(&sb,
                "__kernel void had_sw_a32d_nrb(__global half* restrict out, __global float* restrict x, __global int* restrict desc, const int core_id) {\n"
                "  __global float* L = LSF(0);\n"
                "  __global half*  O = LSH(19456);\n"
                "  for (int u = core_id; u < %d; u += 12) {\n"
                "    int rb = u / %d, b = u %% %d;\n"
                "    int base = b * 1024, g0 = base / 48;\n"
                "    for (int i = 0; i < 3; ++i) {\n"
                "      { int off = (g0 * %d + rb) * 576 + i * 64; DMA_FILL(0, DESC(desc, 0), 16384, (int)(x + off)); DMA_FILL(2, DESC(desc, 0), 17152, (int)(x + off + %d)); }\n"
                "      for (int j = 0; j < 22; ++j) {\n"
                "        int p = j & 1;\n"
                "        if (j < 21) {\n"
                "          int off = ((g0 + j + 1) * %d + rb) * 576 + i * 64;\n",
                tot_u, nb, nb, nrb, up_off, nrb);
            sb_append_had_sw_block_body(&sb, up_off);
            tripi_v3_sb_printf(&sb,
                "      for (int s = 0; s < 8; ++s) {\n"
                "        int dst = ((8 * b + s) * %d + rb) * 1536 + i * 16;\n"
                "        DMA_DRAIN(3, DESC(desc, 1), 19456 + s * 1024, (int)(out + dst));\n"
                "        DMA_WAIT(3);\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "  DMA_WAIT_ALL();\n"
                "}\n",
                nrb);
        }
    } else if (compact) {
        int iqr   = (real + 3) / 4;
        int nch   = m_dim / 64;
        int up_j  = 3 * ((m_dim + 47) / 48);
        int npr   = 3 * nrb;
        int pb    = 256 * iqr;
        int gb    = (npr + 3) * pb;
        int ob    = 512 * iqr;
        int out0  = 4 * gb;
        TriPiV3DescSpec ds[2] = {
            { (uint32_t)gb, (uint32_t)pb, 768u, (uint32_t)pb },
            { (uint32_t)ob, 0, 0, 0 },
        };
        if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
        tripi_v3_sb_puts(&sb,
            "__kernel void swiglu_a32d(__global half* restrict out, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n");
        tripi_v3_cl_append_gated_act_a32d_compact_body(&sb, "sw", nch, up_j, npr, gb, out0, ob, iqr);
        tripi_v3_sb_puts(&sb, "}\n");
    } else if (ks == 8) {
        int slice_k = 32;
        int nsl     = m_dim / slice_k;
        int ng_gu   = (m_dim + 47) / 48;
        int gb      = 2 * 2304;
        int u0      = gb;
        int o0      = 2 * gb;
        int ob      = ks * 96; /* 768 bytes */
        TriPiV3DescSpec ds[3] = {
            { 2304u, 2304u, (uint32_t)(nrb * 2304), 2304u },
            { 4608u, 2304u, (uint32_t)(nrb * 2304), 2304u },
            { (uint32_t)ob, 0, 0, 0 },
        };
        if (tripi_v3_desc_slots(ds, 3, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
        tripi_v3_sb_printf(&sb,
            "__kernel void swiglu_a32d_nrb_k8(__global half* restrict out, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n"
            "  __global float* G = LSF(0); __global float* U = LSF(%d); __global half* O = LSH(%d);\n"
            "  for (int sl = core_id; sl < %d; sl += 12) {\n"
            "    int col0 = sl * %d;\n"
            "    int ga = col0 / 48, gb_ = (col0 + %d) / 48, gn = gb_ - ga + 1;\n"
            "    int gua = %d + ga;\n"
            "    for (int rb = 0; rb < %d; rb++) {\n"
            "      DMA_FILL(0, DESC(desc, gn - 1), 0, (int)(ct + (ga * %d + rb) * 576));\n"
            "      DMA_FILL(1, DESC(desc, gn - 1), %d, (int)(ct + (gua * %d + rb) * 576));\n"
            "      DMA_WAIT(0); DMA_WAIT(1);\n"
            "      for (int kq = 0; kq < %d; kq++) {\n"
            "        int col = col0 + 4 * kq;\n"
            "        int off = ((col / 48 - ga) * 3 + (col %% 48) / 16) * 192 + ((col %% 16) / 4) * 16;\n"
            "        __global float* gp = G + off;\n"
            "        __global float* up = U + off;\n"
            "        for (int i = 0; i < 3; i++) {\n"
            "          float8 t01 = sw(*(__global float8*)(gp + i * 64), *(__global float8*)(up + i * 64));\n"
            "          float8 t23 = sw(*(__global float8*)(gp + i * 64 + 8), *(__global float8*)(up + i * 64 + 8));\n"
            "          *(__global half16*)(O + (kq * 3 + i) * 16) = CVT16(t01, t23);\n"
            "        }\n"
            "      }\n"
            "      DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + (sl * %d + rb) * %d)); DMA_WAIT(2);\n"
            "    }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            u0, o0, nsl, slice_k, slice_k - 1, ng_gu, nrb,
            nrb, u0, nrb, ks, o0, nrb, ks * 48);
    } else {
        int nch  = m_dim / 64;
        int up_j = 3 * ((m_dim + 47) / 48);
        int nu   = nrb * nch;
        int gb   = 2 * 2304;
        int ob   = 1536;
        int out0 = 4 * gb;
        TriPiV3DescSpec ds[2] = {
            { (uint32_t)gb, 2304u, (uint32_t)(2304 * nrb), 2304u },
            { (uint32_t)ob, 0, 0, 0 },
        };
        if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) { tripi_v3_sb_free(&sb); return -1; }
        tripi_v3_sb_printf(&sb,
            "__kernel void swiglu_a32d_nrb(__global half* restrict out, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n"
            "  if (core_id < %d) {\n"
            "    int nk = (%d - core_id + 11) / 12;\n"
            "    { int u_ = core_id; int rb_ = u_ / %d, c_ = u_ %% %d; int j0_ = 4 * c_, ju_ = j0_ + %d;\n"
            "      DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + ((j0_ / 3) * %d + rb_) * 576));\n"
            "      DMA_FILL(2, DESC(desc, 0), %d, (int)(ct + ((ju_ / 3) * %d + rb_) * 576)); }\n"
            "    for (int k = 0; k < nk; k++) {\n"
            "      int p = k & 1;\n"
            "      if (k >= 2) { if (p == 0) DMA_WAIT(3); else DMA_WAIT(2); }\n"
            "      if (k + 1 < nk) {\n"
            "        int u_ = core_id + (k + 1) * 12; int rb_ = u_ / %d, c_ = u_ %% %d; int j0_ = 4 * c_, ju_ = j0_ + %d;\n"
            "        if (p == 0) { DMA_FILL(1, DESC(desc, 0), %d, (int)(ct + ((j0_ / 3) * %d + rb_) * 576)); DMA_FILL(3, DESC(desc, 0), %d, (int)(ct + ((ju_ / 3) * %d + rb_) * 576)); }\n"
            "        else        { DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + ((j0_ / 3) * %d + rb_) * 576)); DMA_FILL(2, DESC(desc, 0), %d, (int)(ct + ((ju_ / 3) * %d + rb_) * 576)); }\n"
            "      }\n"
            "      if (p == 0) { DMA_WAIT(0); DMA_WAIT(2); } else { DMA_WAIT(1); DMA_WAIT(3); }\n"
            "      if (k >= 1) {\n"
            "        int u_ = core_id + (k - 1) * 12; int rb_ = u_ / %d, c_ = u_ %% %d; int sl_ = c_ >> 1, hf_ = c_ & 1;\n"
            "        if (p == 0) DMA_DRAIN(2, DESC(desc, 1), %d, (int)(out + ((sl_ * %d + rb_) * 32 + hf_ * 16) * 48));\n"
            "        else        DMA_DRAIN(3, DESC(desc, 1), %d, (int)(out + ((sl_ * %d + rb_) * 32 + hf_ * 16) * 48));\n"
            "      }\n"
            "      __global float* G = LSF(p * %d); __global float* U = G + %d; __global half* O = LSH(%d + p * %d);\n"
            "      int u = core_id + k * 12; int c_ = u %% %d; int j0 = 4 * c_, ju0 = j0 + %d;\n"
            "      __global float* g = G + (j0 %% 3) * 192; __global float* q = U + (ju0 %% 3) * 192;\n"
            "      for (int jj = 0; jj < 4; jj++, g += 192, q += 192) {\n"
            "        for (int i = 0; i < 3; i++) for (int cq = 0; cq < 4; cq++) {\n"
            "          __global float* gg = g + i * 64 + cq * 16; __global float* qq = q + i * 64 + cq * 16;\n"
            "          float8 t01 = sw(*(__global float8*)(gg), *(__global float8*)(qq));\n"
            "          float8 t23 = sw(*(__global float8*)(gg + 8), *(__global float8*)(qq + 8));\n"
            "          *(__global half16*)(O + ((4 * jj + cq) * 3 + i) * 16) = CVT16(t01, t23);\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    { int u_ = core_id + (nk - 1) * 12; int rb_ = u_ / %d, c_ = u_ %% %d; int sl_ = c_ >> 1, hf_ = c_ & 1;\n"
            "      if ((nk - 1) & 1) DMA_DRAIN(1, DESC(desc, 1), %d, (int)(out + ((sl_ * %d + rb_) * 32 + hf_ * 16) * 48));\n"
            "      else              DMA_DRAIN(0, DESC(desc, 1), %d, (int)(out + ((sl_ * %d + rb_) * 32 + hf_ * 16) * 48)); }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            nu, nu, nch, nch, up_j, nrb, gb, nrb,
            nch, nch, up_j, 2 * gb, nrb, 3 * gb, nrb, nrb, gb, nrb,
            nch, nch, out0 + ob, nrb, out0, nrb,
            2 * gb, gb / 4, out0, ob, nch, up_j,
            nch, nch, out0 + ob, nrb, out0, nrb);
    }

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    if (rc != 0) {
        free(*out_desc);
        *out_desc = NULL;
        *out_desc_len = 0;
    }
    return rc;
}

static int emit_rows_unpack_cl(int c, int nrb, int real, bool compact,
                               TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                               char *err, size_t err_cap) {
    const int rdg = 3;
    int ngr  = (c + 47) / 48;
    int nu   = (ngr + rdg - 1) / rdg;
    int gt   = ngr - (nu - 1) * rdg;
    int W    = 48 * rdg;
    int tail = c - (nu - 1) * W;
    int desc_real = compact ? real : 12;

    TriPiV3DescSpec ds[4] = {
        { (uint32_t)(rdg * 2304), 2304u, (uint32_t)(2304 * nrb), 2304u },
        { (uint32_t)(gt * 2304),  2304u, (uint32_t)(2304 * nrb), 2304u },
        { (uint32_t)(desc_real * W * 4),    (uint32_t)(W * 4),    (uint32_t)(c * 4), (uint32_t)(W * 4) },
        { (uint32_t)(desc_real * tail * 4), (uint32_t)(tail * 4), (uint32_t)(c * 4), (uint32_t)(tail * 4) },
    };
    if (tripi_v3_desc_slots(ds, 4, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 8192);
    sb_append_v3_prelude(&sb);
    if (compact) {
        int cb = rdg * 2304;
        tripi_v3_sb_printf(&sb,
            "__kernel void rows32d(__global float* restrict out, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n"
            "  __global float* C = LSF(0); __global float* X = LSF(%d);\n"
            "  for (int u = core_id; u < %d; u += 12) {\n"
            "    int w = (u == %d) ? %d : %d;\n"
            "    if (u == %d) DMA_FILL(0, DESC(desc, 1), 0, (int)(ct + u * %d));\n"
            "    else         DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + u * %d));\n"
            "    DMA_WAIT(0);\n"
            "    for (int r = 0; r < %d; r++) for (int k = 0; k < w; k += 4)\n"
            "      *(__global float4*)(X + r * w + k) = *(__global float4*)(C + (k / 48) * 576 + ((k %% 48) / 16) * 192 + (r / 4) * 64 + ((k %% 16) / 4) * 16 + (r %% 4) * 4);\n"
            "    if (u == %d) DMA_DRAIN(2, DESC(desc, 3), %d, (int)(out + u * %d));\n"
            "    else         DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + u * %d));\n"
            "    DMA_WAIT(2);\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            cb, nu, nu - 1, tail, W, nu - 1, rdg * nrb * 576, rdg * nrb * 576,
            real, nu - 1, cb, W, cb, W);
    } else {
        int tot_u  = nrb * nu;
        int tail_g = (tail + 47) / 48;
        int cb = rdg * 2304;
        int xb = 12 * W * 4;
        int xbase = 2 * cb;
        tripi_v3_sb_printf(&sb,
            "__kernel void rows32d_nrb(__global float* restrict out, __global float* restrict ct, __global int* restrict desc, const int core_id) {\n"
            "  if (core_id < %d) {\n"
            "    int nk = (%d - core_id + 11) / 12;\n"
            "    { int u_ = core_id; int rb_ = u_ / %d, cu_ = u_ %% %d;\n"
            "      if (cu_ == %d) DMA_FILL(0, DESC(desc, 1), 0, (int)(ct + (cu_ * %d + rb_) * 576));\n"
            "      else           DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + (cu_ * %d + rb_) * 576)); }\n"
            "    NOUNROLL for (int k = 0; k < nk; k++) {\n"
            "      int p = k & 1;\n"
            "      if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);\n"
            "      if (k + 1 < nk) {\n"
            "        int u_ = core_id + (k + 1) * 12; int rb_ = u_ / %d, cu_ = u_ %% %d;\n"
            "        if (p == 0) { if (cu_ == %d) DMA_FILL(1, DESC(desc, 1), %d, (int)(ct + (cu_ * %d + rb_) * 576)); else DMA_FILL(1, DESC(desc, 0), %d, (int)(ct + (cu_ * %d + rb_) * 576)); }\n"
            "        else        { if (cu_ == %d) DMA_FILL(0, DESC(desc, 1), 0, (int)(ct + (cu_ * %d + rb_) * 576)); else DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + (cu_ * %d + rb_) * 576)); }\n"
            "      }\n"
            "      if (k >= 2) { if (p == 0) DMA_WAIT(2); else DMA_WAIT(3); }\n"
            "      int u = core_id + k * 12; int cu = u %% %d;\n"
            "      __global float* C = LSF(0) + p * %d;\n"
            "      __global float* X = LSF(%d) + p * %d;\n"
            "      if (cu == %d) {\n"
            "        for (int r = 0; r < 12; r++) {\n"
            "          __global float* Xr = X + r * %d; int roff = (r / 4) * 64 + (r %% 4) * 4; int col = 0;\n"
            "          for (int gg = 0; gg < %d; gg++) for (int st = 0; st < 3; st++) {\n"
            "            __global float* q0 = C + (gg * 3 + st) * 192 + roff;\n"
            "            for (int jt = 0; jt < 4 && col < %d; jt++, col += 4) *(__global float4*)(Xr + col) = *(__global float4*)(q0 + jt * 16);\n"
            "          }\n"
            "        }\n"
            "      } else {\n"
            "        for (int r = 0; r < 12; r++) {\n"
            "          __global float* Xr = X + r * %d; int roff = (r / 4) * 64 + (r %% 4) * 4; int col = 0;\n"
            "          for (int gg = 0; gg < %d; gg++) for (int st = 0; st < 3; st++) {\n"
            "            __global float* q0 = C + (gg * 3 + st) * 192 + roff;\n"
            "            for (int jt = 0; jt < 4; jt++, col += 4) *(__global float4*)(Xr + col) = *(__global float4*)(q0 + jt * 16);\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "      { int rb_ = u / %d;\n"
            "        if (p == 0) { if (cu == %d) DMA_DRAIN(2, DESC(desc, 3), %d, (int)(out + rb_ * %d + cu * %d)); else DMA_DRAIN(2, DESC(desc, 2), %d, (int)(out + rb_ * %d + cu * %d)); }\n"
            "        else        { if (cu == %d) DMA_DRAIN(3, DESC(desc, 3), %d, (int)(out + rb_ * %d + cu * %d)); else DMA_DRAIN(3, DESC(desc, 2), %d, (int)(out + rb_ * %d + cu * %d)); } }\n"
            "    }\n"
            "  }\n"
            "  DMA_WAIT_ALL();\n"
            "}\n",
            tot_u, tot_u, nu, nu, nu - 1, rdg * nrb, rdg * nrb,
            nu, nu, nu - 1, cb, rdg * nrb, cb, rdg * nrb, nu - 1, rdg * nrb, rdg * nrb,
            nu, cb / 4, xbase, xb / 4, nu - 1, tail, tail_g, tail, W, rdg,
            nu, nu - 1, xbase, 12 * c, W, xbase, 12 * c, W,
            nu - 1, xbase + xb, 12 * c, W, xbase + xb, 12 * c, W);
    }

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    if (rc != 0) {
        free(*out_desc);
        *out_desc = NULL;
        *out_desc_len = 0;
    }
    return rc;
}

/* ============================================================================
 * Dense-27B TNPU0002 Builder (--mode dense27b --cache <dir>)
 * ============================================================================ */
static uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1ULL) & ~(a - 1ULL); }

static int write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        done += (size_t)w;
    }
    return 0;
}

static int build_dense27b_tnpu(const char *cache_dir, const int *geom_list, int n_geoms, bool use_gm) {
    char meta_path[1024];
    snprintf(meta_path, sizeof(meta_path), "%s/meta.json", cache_dir);
    FILE *fp = fopen(meta_path, "rb");
    if (!fp) { fprintf(stderr, "tripi-build-tnpu: cannot open %s\n", meta_path); return -1; }
    fseek(fp, 0, SEEK_END); long msz = ftell(fp); rewind(fp);
    char *mbuf = (char *)malloc((size_t)msz + 1);
    if (!mbuf || fread(mbuf, 1, (size_t)msz, fp) != (size_t)msz) { fclose(fp); free(mbuf); return -1; }
    fclose(fp);
    mbuf[msz] = '\0';

    TriPiJson *root = tripi_json_parse(mbuf, (size_t)msz);
    free(mbuf);
    if (!root) { fprintf(stderr, "tripi-build-tnpu: failed to parse %s\n", meta_path); return -1; }

    int64_t nl64       = tripi_json_get_i64(root, "nl", 0);
    int64_t H64        = tripi_json_get_i64(root, "H", 0);
    int64_t FF64       = tripi_json_get_i64(root, "FF", 0);
    int64_t ff_npu64   = tripi_json_get_i64(root, "ff_npu", 0);
    int64_t attn_npu64 = tripi_json_get_i64(root, "attn_npu", 0);
    int64_t gdn_z64    = tripi_json_get_i64(root, "gdn_z", (H64 >= 5120) ? 6144 : 0);
    int64_t wo_npu64   = tripi_json_get_i64(root, "wo_npu", 0);
    int64_t wo_k64     = tripi_json_get_i64(root, "wo_k", 0);
    int64_t ng_gu64    = tripi_json_get_i64(root, "ng_gu", 0);
    int64_t ng_dn64    = tripi_json_get_i64(root, "ng_dn", 0);
    int64_t ng_ap64    = tripi_json_get_i64(root, "ng_ap", 0);
    int64_t ng_wo64    = tripi_json_get_i64(root, "ng_wo", 0);
    int64_t S_gu64     = tripi_json_get_i64(root, "S_gu", 0);
    int64_t S_dn64     = tripi_json_get_i64(root, "S_dn", 0);
    int64_t S_ap64     = tripi_json_get_i64(root, "S_ap", 0);
    int64_t S_wo64     = tripi_json_get_i64(root, "S_wo", 0);
    bool down_had      = tripi_json_get_bool(root, "down_hadamard", false);
    int64_t had_bs64   = tripi_json_get_i64(root, "hadamard_bs", 0);
    const char *fstr   = tripi_json_get_str(root, "fmt", "q4t");
    const char *tstr   = tripi_json_get_str(root, "tscale", "f16");
    const char *astr   = tripi_json_get_str(root, "arch", "");
    bool is_tern       = (strcmp(fstr, "tern") == 0);
    bool is_q4t        = (strcmp(fstr, "q4t") == 0);
    bool is_q8         = (strcmp(fstr, "q8") == 0);
    bool is_f16_sc     = (strcmp(tstr, "f16") == 0);
    char fstr_copy[16], tstr_copy[16], astr_copy[32];
    snprintf(fstr_copy, sizeof(fstr_copy), "%s", fstr);
    snprintf(tstr_copy, sizeof(tstr_copy), "%s", tstr);
    snprintf(astr_copy, sizeof(astr_copy), "%s", astr ? astr : "");
    TriPiV3GemmFmt gfmt = is_tern ? TRIPI_V3_GEMM_TERN : (is_q8 ? TRIPI_V3_GEMM_Q8 : TRIPI_V3_GEMM_Q4T);
    const int gemm_ks   = is_q8 ? 8 : 32;
    const int slice_k   = 4 * gemm_ks;
    tripi_json_free(root);
    fstr = fstr_copy;
    int64_t attn_min = (strcmp(astr_copy, "flung") == 0 || strcmp(astr_copy, "nanbeige") == 0 || H64 <= 2048) ? 48 : 4096;

    if (!is_tern && !is_q4t && !is_q8) {
        fprintf(stderr, "tripi-build-tnpu: unsupported Dense-27B fmt='%s' in %s/meta.json (expected 'q4t', 'q8', or 'tern')\n",
                fstr, cache_dir);
        return -1;
    }
    if (!is_f16_sc) {
        fprintf(stderr, "tripi-build-tnpu: Dense-27B TNPU0002 VLIW kernels require tscale=f16 (meta.json has tscale='%s'); "
                        "repack with --tscale f16 (the default)\n", tstr_copy);
        return -1;
    }
    if (is_q8 && down_had) {
        fprintf(stderr, "tripi-build-tnpu: down_hadamard is unsupported with Dense-27B fmt='q8'\n");
        return -1;
    }
    if (nl64 <= 0 || nl64 > 1024 ||
        H64 <= 0 || H64 > 1048576 || (H64 % 128) != 0 ||
        FF64 <= 0 || FF64 > 1048576 || ff_npu64 <= 0 || ff_npu64 > FF64 || (ff_npu64 % 128) != 0 ||
        S_gu64 <= 0 || S_dn64 <= 0 || S_ap64 < 0 || S_wo64 < 0 ||
        ng_gu64 < 0 || ng_gu64 > 65536 || ng_dn64 < 0 || ng_dn64 > 65536 ||
        ng_ap64 < 0 || ng_ap64 > 65536 || ng_wo64 < 0 || ng_wo64 > 65536 ||
        (attn_npu64 < 0 || (attn_npu64 > 0 && (attn_npu64 < attn_min || attn_npu64 > 1048576 || (attn_npu64 % 16) != 0))) ||
        (wo_k64 < 0 || wo_k64 > 1048576) ||
        (wo_npu64 < 0 || (wo_npu64 > 0 && (wo_npu64 > H64 || (wo_npu64 % 16) != 0 || wo_k64 <= 0 || (wo_k64 % 128) != 0))) ||
        (had_bs64 < 0 || had_bs64 > 65536) ||
        (down_had && (had_bs64 != 1024 || (ff_npu64 % 1024) != 0))) {
        fprintf(stderr, "tripi-build-tnpu: invalid meta.json in %s (nl=%lld H=%lld FF=%lld ff_npu=%lld attn_npu=%lld wo_npu=%lld wo_k=%lld had=%d bs=%lld)\n",
                cache_dir, (long long)nl64, (long long)H64, (long long)FF64, (long long)ff_npu64,
                (long long)attn_npu64, (long long)wo_npu64, (long long)wo_k64, down_had ? 1 : 0, (long long)had_bs64);
        return -1;
    }
    int nl       = (int)nl64;
    int H        = (int)H64;
    int FF       = (int)FF64;
    int ff_npu   = (int)ff_npu64;
    int attn_npu = (int)attn_npu64;
    int wo_npu   = (int)wo_npu64;
    int wo_k     = (wo_npu > 0) ? (int)wo_k64 : 0;
    int had_bs   = down_had ? (int)had_bs64 : 0;
    int ng_gu    = (int)ng_gu64;
    int ng_dn    = (int)ng_dn64;
    int ng_ap    = (int)ng_ap64;
    int ng_wo    = (int)ng_wo64;
    uint64_t S_gu = (uint64_t)S_gu64;
    uint64_t S_dn = (uint64_t)S_dn64;
    uint64_t S_ap = (uint64_t)S_ap64;
    uint64_t S_wo = (uint64_t)S_wo64;
    int exp_ng_gu = (ff_npu + 47) / 48;
    int exp_ng_dn = (H + 47) / 48;
    int exp_ng_ap = (attn_npu > 0) ? ((attn_npu + 47) / 48) : 0;
    int exp_ng_wo = (wo_npu > 0)   ? ((wo_npu + 47) / 48)   : 0;
    if (ng_gu != exp_ng_gu || ng_dn != exp_ng_dn || ng_ap != exp_ng_ap || ng_wo != exp_ng_wo) {
        fprintf(stderr,
                "tripi-build-tnpu: Dense-27B group count mismatch in %s/meta.json "
                "(ng_gu=%d/%d ng_dn=%d/%d ng_ap=%d/%d ng_wo=%d/%d)\n",
                cache_dir, ng_gu, exp_ng_gu, ng_dn, exp_ng_dn, ng_ap, exp_ng_ap, ng_wo, exp_ng_wo);
        return -1;
    }
    uint64_t exp_S_gu = (uint64_t)exp_ng_gu * (uint64_t)tripi_v3_gemm_b_group_bytes(gfmt, gemm_ks, 3, H / slice_k);
    uint64_t exp_S_dn = (uint64_t)exp_ng_dn * (uint64_t)tripi_v3_gemm_b_group_bytes(gfmt, gemm_ks, 3, ff_npu / slice_k);
    uint64_t exp_S_ap = (attn_npu > 0) ? ((uint64_t)exp_ng_ap * (uint64_t)tripi_v3_gemm_b_group_bytes(gfmt, gemm_ks, 3, H / slice_k)) : 0ULL;
    uint64_t exp_S_wo = (wo_npu > 0)   ? ((uint64_t)exp_ng_wo * (uint64_t)tripi_v3_gemm_b_group_bytes(gfmt, gemm_ks, 3, wo_k / slice_k)) : 0ULL;
    if (S_gu != exp_S_gu || S_dn != exp_S_dn ||
        (attn_npu > 0 && S_ap != exp_S_ap) || (wo_npu > 0 && S_wo != exp_S_wo)) {
        fprintf(stderr,
                "tripi-build-tnpu: Dense-27B stream byte mismatch in %s/meta.json for fmt=%s tscale=%s "
                "(S_gu=%llu/%llu S_dn=%llu/%llu S_ap=%llu/%llu S_wo=%llu/%llu)\n",
                cache_dir, fstr, tstr_copy,
                (unsigned long long)S_gu, (unsigned long long)exp_S_gu,
                (unsigned long long)S_dn, (unsigned long long)exp_S_dn,
                (unsigned long long)S_ap, (unsigned long long)exp_S_ap,
                (unsigned long long)S_wo, (unsigned long long)exp_S_wo);
        return -1;
    }

    /* Exact 2 MiB-aligned ping-pong slot layout (matching dense27b_hetero.py) */
    const uint64_t CHUNK = 2ULL << 20;
    uint64_t off_gu = 0;
    uint64_t off_dn = align_up_u64(2ULL * S_gu + 16ULL, CHUNK);
    uint64_t cur_end = off_dn + S_dn + 16ULL;
    uint64_t off_ap = 0, off_wo = 0;
    if (attn_npu > 0 && S_ap > 0) { off_ap = align_up_u64(cur_end, CHUNK); cur_end = off_ap + S_ap + 16ULL; }
    if (wo_npu   > 0 && S_wo > 0) { off_wo = align_up_u64(cur_end, CHUNK); cur_end = off_wo + S_wo + 16ULL; }
    uint64_t pack_bytes = align_up_u64(cur_end, CHUNK);
    int wo_min_m = 24;

    char err[256];
    err[0] = '\0';
    if (tripi_v3_self_test(err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-build-tnpu: toolchain self-test failed: %s\n", err);
        return -1;
    }

    TriPiV3Bundle *b = tripi_v3_bundle_create(use_gm, err, sizeof(err));
    if (!b) { fprintf(stderr, "tripi-build-tnpu: bundle_create failed: %s\n", err); return -1; }

    int max_m = 24;
    for (int i = 0; i < n_geoms; i++) if (geom_list[i] > max_m) max_m = geom_list[i];
    int hin_stride = (H > wo_k) ? H : wo_k;
    int32_t bid_h_in = tripi_v3_bundle_add_buf(b, (uint64_t)max_m * (uint64_t)hin_stride * 4ULL,
                                               TRIPI_V3_MM_REUSE, 0, NULL, 0);

    TriPiDenseGeomDesc gdescs[TRIPI_NPU_MAX_GEOMS];
    TriPiDenseGraphDesc graphs[TRIPI_NPU_MAX_GEOMS * 6];
    uint32_t n_graphs = 0;
    memset(gdescs, 0, sizeof(gdescs));

    const bool small_m_opt = tripi_tnpu_small_m_enabled();
    fprintf(stderr, "[tripi-build-tnpu] Building TNPU0002 (%s, fmt=%s, %dL, H=%d, ff_npu=%d, attn_npu=%d, wo_npu=%d, %d geoms%s)...\n",
            cache_dir, fstr, nl, H, ff_npu, attn_npu, wo_npu, n_geoms,
            small_m_opt ? ", small_m=1" : "");

    for (int gi = 0; gi < n_geoms; gi++) {
        int m = geom_list[gi];
        TriPiTnpuGeomPlan gp;
        if (tripi_tnpu_select_geom_plan(m, small_m_opt, &gp) != 0) {
            fprintf(stderr, "tripi-build-tnpu: invalid Dense-27B geom M=%d (must be 1..12 or a positive multiple of 24)\n", m);
            tripi_v3_bundle_destroy(b);
            return -1;
        }
        bool compact = gp.compact;
        int nrb      = gp.nrb;
        int phys_m   = gp.phys_m;
        int iqr      = gp.iqr;
        int rows_g   = gp.rows_g;

        int an_m = 0, ng_ap_m = 0;
        if (attn_npu > 0 && ng_ap > 0) {
            /* Only truncate attn_npu to 6144 at M<24 when 6144 is the exact full GDN gate width (gdn_z==6144).
             * For smaller GDN gate widths (e.g., 9B gdn_z=4096), truncating L*_attn.bin shifts qkv tail rows! */
            bool can_trunc_6144 = (m < 24 && attn_npu > 6144 && gdn_z64 == 6144 && (attn_npu % 48 == 0));
            an_m    = can_trunc_6144 ? 6144 : attn_npu;
            ng_ap_m = can_trunc_6144 ? 128 : ng_ap;
        }
        bool has_wo = (wo_npu > 0 && ng_wo > 0 && m >= wo_min_m);

        uint64_t cs_bytes = gp.cs_bytes;
        uint64_t a_h_bytes  = (uint64_t)(H / 128)      * (compact ? (uint64_t)(1024 * iqr) : (uint64_t)(nrb * 3072));
        uint64_t a_ff_bytes = (uint64_t)(ff_npu / 128) * (compact ? (uint64_t)(1024 * iqr) : (uint64_t)(nrb * 3072));

        int32_t bid_a_gu  = tripi_v3_bundle_add_buf(b, a_h_bytes,  TRIPI_V3_MM_REUSE, 0, NULL, 0);
        int32_t bid_a_dn  = tripi_v3_bundle_add_buf(b, a_ff_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        int32_t bid_ct_gu = tripi_v3_bundle_add_buf(b, (uint64_t)(2 * ng_gu) * cs_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        int32_t bid_ct_dn = tripi_v3_bundle_add_buf(b, (uint64_t)ng_dn * cs_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        int32_t bid_y_out = tripi_v3_bundle_add_buf(b, (uint64_t)phys_m * (uint64_t)H * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        int32_t bid_ct_ap = (an_m > 0) ? tripi_v3_bundle_add_buf(b, (uint64_t)ng_ap_m * cs_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0) : -1;
        int32_t bid_a_out = (an_m > 0) ? tripi_v3_bundle_add_buf(b, (uint64_t)phys_m * (uint64_t)an_m * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0) : -1;
        int32_t bid_a_wo  = has_wo ? tripi_v3_bundle_add_buf(b, (uint64_t)(wo_k / 128) * (uint64_t)(nrb * 3072), TRIPI_V3_MM_REUSE, 0, NULL, 0) : -1;
        int32_t bid_ct_wo = has_wo ? tripi_v3_bundle_add_buf(b, (uint64_t)ng_wo * cs_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0) : -1;
        int32_t bid_wo_out = has_wo ? tripi_v3_bundle_add_buf(b, (uint64_t)phys_m * (uint64_t)wo_npu * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0) : -1;

        gdescs[gi].real_m     = m;
        gdescs[gi].phys_m     = phys_m;
        gdescs[gi].nrb        = nrb;
        gdescs[gi].attn_npu_m = an_m;
        gdescs[gi].wo_enabled = has_wo ? 1 : 0;
        gdescs[gi].bid_y_out  = bid_y_out;
        gdescs[gi].bid_a_out  = bid_a_out;
        gdescs[gi].bid_wo_out = bid_wo_out;

        /* Compile kernels for geometry m */
        TriPiV3Image img_rms_h = {0}, img_sw = {0}, img_un_h = {0}, img_gemm = {0};
        uint8_t *d_rms_h = NULL, *d_sw = NULL, *d_un_h = NULL, *d_gemm = NULL;
        size_t dl_rms_h = 0, dl_sw = 0, dl_un_h = 0, dl_gemm = 0;

        if (emit_rms_pack_cl(H, nrb, m, compact, gemm_ks, &img_rms_h, &d_rms_h, &dl_rms_h, err, sizeof(err)) != 0 ||
            emit_swiglu_cl(ff_npu, nrb, m, compact, down_had, gemm_ks, &img_sw, &d_sw, &dl_sw, err, sizeof(err)) != 0 ||
            emit_rows_unpack_cl(H, nrb, m, compact, &img_un_h, &d_un_h, &dl_un_h, err, sizeof(err)) != 0 ||
            tripi_v3_build_gemm_gs(gfmt, gemm_ks, 3, nrb, rows_g, (uint32_t)cs_bytes, true, &img_gemm, err, sizeof(err)) != 0 ||
            tripi_v3_gemm_gs_descs(gfmt, gemm_ks, 3, rows_g, true, &d_gemm, &dl_gemm) != 0) {
            fprintf(stderr, "tripi-build-tnpu: compile M=%d failed: %s\n", m, err);
            tripi_v3_image_free(&img_rms_h); tripi_v3_image_free(&img_sw);
            tripi_v3_image_free(&img_un_h);  tripi_v3_image_free(&img_gemm);
            free(d_rms_h); free(d_sw); free(d_un_h); free(d_gemm);
            tripi_v3_bundle_destroy(b);
            return -1;
        }

        int32_t iid_rms_h = tripi_v3_bundle_add_image(b, &img_rms_h, false);
        int32_t iid_sw    = tripi_v3_bundle_add_image(b, &img_sw,    false);
        int32_t iid_un_h  = tripi_v3_bundle_add_image(b, &img_un_h,  false);
        int32_t iid_gemm  = tripi_v3_bundle_add_image(b, &img_gemm,  false);
        int32_t bid_d_rmsh = tripi_v3_bundle_add_buf(b, dl_rms_h, TRIPI_V3_MM_REUSE, 0, d_rms_h, dl_rms_h);
        int32_t bid_d_sw   = tripi_v3_bundle_add_buf(b, dl_sw,    TRIPI_V3_MM_REUSE, 0, d_sw,    dl_sw);
        int32_t bid_d_unh  = tripi_v3_bundle_add_buf(b, dl_un_h,  TRIPI_V3_MM_REUSE, 0, d_un_h,  dl_un_h);
        int32_t bid_d_gemm = tripi_v3_bundle_add_buf(b, dl_gemm,  TRIPI_V3_MM_REUSE, 0, d_gemm,  dl_gemm);
        tripi_v3_image_free(&img_rms_h); tripi_v3_image_free(&img_sw);
        tripi_v3_image_free(&img_un_h);  tripi_v3_image_free(&img_gemm);
        free(d_rms_h); free(d_sw); free(d_un_h); free(d_gemm);

        int32_t iid_un_ap = -1, bid_d_unap = -1;
        if (an_m > 0) {
            TriPiV3Image img_un_ap = {0}; uint8_t *d_un_ap = NULL; size_t dl_un_ap = 0;
            if (emit_rows_unpack_cl(an_m, nrb, m, compact, &img_un_ap, &d_un_ap, &dl_un_ap, err, sizeof(err)) != 0) {
                fprintf(stderr, "tripi-build-tnpu: compile attn unpack M=%d failed: %s\n", m, err);
                tripi_v3_image_free(&img_un_ap); free(d_un_ap);
                tripi_v3_bundle_destroy(b); return -1;
            }
            iid_un_ap  = tripi_v3_bundle_add_image(b, &img_un_ap, false);
            bid_d_unap = tripi_v3_bundle_add_buf(b, dl_un_ap, TRIPI_V3_MM_REUSE, 0, d_un_ap, dl_un_ap);
            tripi_v3_image_free(&img_un_ap); free(d_un_ap);
        }

        int32_t iid_rms_wo = -1, bid_d_rmswo = -1, iid_un_wo = -1, bid_d_unwo = -1;
        if (has_wo) {
            TriPiV3Image img_rwo = {0}, img_uwo = {0}; uint8_t *d_rwo = NULL, *d_uwo = NULL; size_t dl_rwo = 0, dl_uwo = 0;
            if (emit_rms_pack_cl(wo_k, nrb, m, false, gemm_ks, &img_rwo, &d_rwo, &dl_rwo, err, sizeof(err)) != 0 ||
                emit_rows_unpack_cl(wo_npu, nrb, m, false, &img_uwo, &d_uwo, &dl_uwo, err, sizeof(err)) != 0) {
                fprintf(stderr, "tripi-build-tnpu: compile wo M=%d failed: %s\n", m, err);
                tripi_v3_image_free(&img_rwo); tripi_v3_image_free(&img_uwo);
                free(d_rwo); free(d_uwo);
                tripi_v3_bundle_destroy(b); return -1;
            }
            iid_rms_wo  = tripi_v3_bundle_add_image(b, &img_rwo, false);
            bid_d_rmswo = tripi_v3_bundle_add_buf(b, dl_rwo, TRIPI_V3_MM_REUSE, 0, d_rwo, dl_rwo);
            iid_un_wo   = tripi_v3_bundle_add_image(b, &img_uwo, false);
            bid_d_unwo  = tripi_v3_bundle_add_buf(b, dl_uwo, TRIPI_V3_MM_REUSE, 0, d_uwo, dl_uwo);
            tripi_v3_image_free(&img_rwo); tripi_v3_image_free(&img_uwo);
            free(d_rwo); free(d_uwo);
        }

        /* Emit fused single-job chains for both SMMU slot parities (0 and 1) */
        for (int par = 0; par < 2; par++) {
            /* Phase 0: FFN (rms_a -> gemm(gu) -> swiglu/had -> gemm(dn) -> unpack) */
            tripi_v3_bundle_chain_begin(b);
            TriPiV3Arg a_rms[5] = {
                tripi_v3_arg_buf((uint32_t)bid_a_gu, 0),
                tripi_v3_arg_buf((uint32_t)bid_h_in, 0),
                tripi_v3_arg_buf((uint32_t)bid_h_in, 0),
                tripi_v3_arg_buf((uint32_t)bid_d_rmsh, 0),
                tripi_v3_arg_u32(0),
            };
            tripi_v3_bundle_chain_add_cl(b, iid_rms_h, 12, a_rms, 5, 4, NULL, NULL);
            tripi_v3_bundle_chain_add_gemm_gs(b, iid_gemm, bid_d_gemm, gfmt, gemm_ks, 3, nrb, H / slice_k, 2 * ng_gu, rows_g,
                                              tripi_v3_arg_buf((uint32_t)bid_a_gu, 0),
                                              tripi_v3_arg_slot((uint32_t)par, (int64_t)off_gu),
                                              tripi_v3_arg_buf((uint32_t)bid_ct_gu, 0));
            TriPiV3Arg a_sw[4] = {
                tripi_v3_arg_buf((uint32_t)bid_a_dn, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct_gu, 0),
                tripi_v3_arg_buf((uint32_t)bid_d_sw, 0),
                tripi_v3_arg_u32(0),
            };
            tripi_v3_bundle_chain_add_cl(b, iid_sw, 12, a_sw, 4, 3, NULL, NULL);
            tripi_v3_bundle_chain_add_gemm_gs(b, iid_gemm, bid_d_gemm, gfmt, gemm_ks, 3, nrb, ff_npu / slice_k, ng_dn, rows_g,
                                              tripi_v3_arg_buf((uint32_t)bid_a_dn, 0),
                                              tripi_v3_arg_slot((uint32_t)par, (int64_t)off_dn),
                                              tripi_v3_arg_buf((uint32_t)bid_ct_dn, 0));
            TriPiV3Arg a_unh[4] = {
                tripi_v3_arg_buf((uint32_t)bid_y_out, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct_dn, 0),
                tripi_v3_arg_buf((uint32_t)bid_d_unh, 0),
                tripi_v3_arg_u32(0),
            };
            tripi_v3_bundle_chain_add_cl(b, iid_un_h, 12, a_unh, 4, 3, NULL, NULL);
            int32_t j_ffn = tripi_v3_bundle_chain_end(b);
            if (j_ffn < 0) { tripi_v3_bundle_destroy(b); return -1; }
            graphs[n_graphs++] = (TriPiDenseGraphDesc){ TRIPI_NPU_DENSE_PHASE_FFN, par, m, (uint32_t)j_ffn, 1, 0 };

            /* Phase 1: ATTN (rms_a -> gemm(ap) -> unpack) */
            if (an_m > 0) {
                tripi_v3_bundle_chain_begin(b);
                tripi_v3_bundle_chain_add_cl(b, iid_rms_h, 12, a_rms, 5, 4, NULL, NULL);
                tripi_v3_bundle_chain_add_gemm_gs(b, iid_gemm, bid_d_gemm, gfmt, gemm_ks, 3, nrb, H / slice_k, ng_ap_m, rows_g,
                                                  tripi_v3_arg_buf((uint32_t)bid_a_gu, 0),
                                                  tripi_v3_arg_slot((uint32_t)par, (int64_t)off_ap),
                                                  tripi_v3_arg_buf((uint32_t)bid_ct_ap, 0));
                TriPiV3Arg a_una[4] = {
                    tripi_v3_arg_buf((uint32_t)bid_a_out, 0),
                    tripi_v3_arg_buf((uint32_t)bid_ct_ap, 0),
                    tripi_v3_arg_buf((uint32_t)bid_d_unap, 0),
                    tripi_v3_arg_u32(0),
                };
                tripi_v3_bundle_chain_add_cl(b, iid_un_ap, 12, a_una, 4, 3, NULL, NULL);
                int32_t j_ap = tripi_v3_bundle_chain_end(b);
                if (j_ap < 0) { tripi_v3_bundle_destroy(b); return -1; }
                graphs[n_graphs++] = (TriPiDenseGraphDesc){ TRIPI_NPU_DENSE_PHASE_ATTN, par, m, (uint32_t)j_ap, 1, 0 };
            }

            /* Phase 2: WO (rms_a(wo_k) -> gemm(wo) -> unpack(wo_npu)) */
            if (has_wo) {
                tripi_v3_bundle_chain_begin(b);
                TriPiV3Arg a_rwo[5] = {
                    tripi_v3_arg_buf((uint32_t)bid_a_wo, 0),
                    tripi_v3_arg_buf((uint32_t)bid_h_in, 0),
                    tripi_v3_arg_buf((uint32_t)bid_h_in, 0),
                    tripi_v3_arg_buf((uint32_t)bid_d_rmswo, 0),
                    tripi_v3_arg_u32(0),
                };
                tripi_v3_bundle_chain_add_cl(b, iid_rms_wo, 12, a_rwo, 5, 4, NULL, NULL);
                tripi_v3_bundle_chain_add_gemm_gs(b, iid_gemm, bid_d_gemm, gfmt, gemm_ks, 3, nrb, wo_k / slice_k, ng_wo, 0,
                                                  tripi_v3_arg_buf((uint32_t)bid_a_wo, 0),
                                                  tripi_v3_arg_slot((uint32_t)par, (int64_t)off_wo),
                                                  tripi_v3_arg_buf((uint32_t)bid_ct_wo, 0));
                TriPiV3Arg a_uwo[4] = {
                    tripi_v3_arg_buf((uint32_t)bid_wo_out, 0),
                    tripi_v3_arg_buf((uint32_t)bid_ct_wo, 0),
                    tripi_v3_arg_buf((uint32_t)bid_d_unwo, 0),
                    tripi_v3_arg_u32(0),
                };
                tripi_v3_bundle_chain_add_cl(b, iid_un_wo, 12, a_uwo, 4, 3, NULL, NULL);
                int32_t j_wo = tripi_v3_bundle_chain_end(b);
                if (j_wo < 0) { tripi_v3_bundle_destroy(b); return -1; }
                graphs[n_graphs++] = (TriPiDenseGraphDesc){ TRIPI_NPU_DENSE_PHASE_WO, par, m, (uint32_t)j_wo, 1, 0 };
            }
        }
        fprintf(stderr, "  compiled M=%d (nrb=%d, compact=%d, attn=%d, wo=%d)\n",
                m, nrb, compact ? 1 : 0, an_m, has_wo ? wo_npu : 0);
    }

    if (tripi_v3_bundle_finalize_gm(b) != 0) {
        fprintf(stderr, "tripi-build-tnpu: finalize_gm failed\n");
        tripi_v3_bundle_destroy(b); return -1;
    }

    uint64_t pay_len = 0;
    const uint8_t *pay = tripi_v3_bundle_payload(b, &pay_len);
    uint32_t n_bufs   = tripi_v3_bundle_n_bufs(b);
    uint32_t n_relocs = tripi_v3_bundle_n_relocs(b);
    uint32_t n_jobs   = tripi_v3_bundle_n_jobs(b);

    TriPiDenseBundleHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, TRIPI_NPU_DENSE_MAGIC, 8);
    hdr.version       = 1u;
    hdr.header_bytes  = (uint32_t)sizeof(hdr);
    hdr.nl            = nl;
    hdr.H             = H;
    hdr.FF            = FF;
    hdr.ff_npu        = ff_npu;
    hdr.attn_npu      = attn_npu;
    hdr.wo_npu        = wo_npu;
    hdr.wo_k          = wo_k;
    hdr.fmt           = is_tern ? TRIPI_NPU_DENSE_FMT_TERN : (is_q8 ? TRIPI_NPU_DENSE_FMT_Q8 : TRIPI_NPU_DENSE_FMT_Q4T);
    hdr.down_hadamard = down_had ? 1 : 0;
    hdr.hadamard_bs   = had_bs;
    hdr.wo_min_m      = wo_min_m;
    hdr.flags         = TRIPI_NPU_DENSE_FLAG_SWIGLU_UPJ_V2;
    hdr.S_gu          = S_gu;
    hdr.S_dn          = S_dn;
    hdr.S_ap          = S_ap;
    hdr.S_wo          = S_wo;
    hdr.pack_bytes    = pack_bytes;
    hdr.off_gu        = off_gu;
    hdr.off_dn        = off_dn;
    hdr.off_ap        = off_ap;
    hdr.off_wo        = off_wo;
    hdr.n_bufs        = n_bufs;
    hdr.n_relocs      = n_relocs;
    hdr.n_geoms       = (uint32_t)n_geoms;
    hdr.n_graphs      = n_graphs;
    hdr.n_jobs        = n_jobs;
    hdr.bid_gm        = tripi_v3_bundle_gm_bid(b);
    hdr.bid_h_in      = bid_h_in;
    hdr.gm_text_pages   = tripi_v3_bundle_gm_text_pages(b);
    hdr.preload_tcb_bid = tripi_v3_bundle_preload_tcb_bid(b);
    hdr.preload_tcb_off = tripi_v3_bundle_preload_tcb_off(b);
    hdr.preload_ntasks  = tripi_v3_bundle_preload_ntasks(b);

    uint64_t off = align_up_u64(sizeof(hdr), 16ULL);
    hdr.off_bufs    = off; off = align_up_u64(off + (uint64_t)n_bufs   * sizeof(TriPiNpuBufDesc),    16ULL);
    hdr.off_relocs  = off; off = align_up_u64(off + (uint64_t)n_relocs * sizeof(TriPiNpuReloc),      16ULL);
    hdr.off_geoms   = off; off = align_up_u64(off + (uint64_t)n_geoms  * sizeof(TriPiDenseGeomDesc), 16ULL);
    hdr.off_graphs  = off; off = align_up_u64(off + (uint64_t)n_graphs * sizeof(TriPiDenseGraphDesc),16ULL);
    hdr.off_jobs    = off; off = align_up_u64(off + (uint64_t)n_jobs   * sizeof(TriPiNpuJobDesc),    16ULL);
    hdr.off_payload = off;

    /* Atomic write via .tmp.<pid> + rename */
    char out_p[1024], tmp_p[1060];
    snprintf(out_p, sizeof(out_p), "%s/tripi_dense27b.tnpu", cache_dir);
    snprintf(tmp_p, sizeof(tmp_p), "%s.tmp.%ld", out_p, (long)getpid());
    int fd = open(tmp_p, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open"); tripi_v3_bundle_destroy(b); return -1; }

    uint8_t pad16[16] = {0};
    uint64_t cur = 0;
    #define WR_SEC(ptr, sz, target_off) do { \
        if ((target_off) > cur) { if (write_all_fd(fd, pad16, (size_t)((target_off) - cur)) != 0) goto io_err; cur = (target_off); } \
        if ((sz) > 0) { if (write_all_fd(fd, (ptr), (size_t)(sz)) != 0) goto io_err; cur += (sz); } \
    } while (0)

    if (write_all_fd(fd, &hdr, sizeof(hdr)) != 0) goto io_err;
    cur = sizeof(hdr);
    WR_SEC(tripi_v3_bundle_bufs(b),   (uint64_t)n_bufs   * sizeof(TriPiNpuBufDesc),     hdr.off_bufs);
    WR_SEC(tripi_v3_bundle_relocs(b), (uint64_t)n_relocs * sizeof(TriPiNpuReloc),       hdr.off_relocs);
    WR_SEC(gdescs,                    (uint64_t)n_geoms  * sizeof(TriPiDenseGeomDesc),  hdr.off_geoms);
    WR_SEC(graphs,                    (uint64_t)n_graphs * sizeof(TriPiDenseGraphDesc), hdr.off_graphs);
    WR_SEC(tripi_v3_bundle_jobs(b),   (uint64_t)n_jobs   * sizeof(TriPiNpuJobDesc),     hdr.off_jobs);
    WR_SEC(pay,                       pay_len,                                          hdr.off_payload);
    #undef WR_SEC

    fsync(fd);
    close(fd);
    if (rename(tmp_p, out_p) != 0) { perror("rename"); unlink(tmp_p); tripi_v3_bundle_destroy(b); return -1; }
    tripi_v3_bundle_destroy(b);

    /* Immediately preflight-validate emitted TNPU0002 bundle! */
    TriPiDenseBundleHeader vh;
    if (tripi_npu_dense_validate_dir(cache_dir, &vh, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-build-tnpu: self-validation failed: %s\n", err);
        return -1;
    }
    fprintf(stderr, "[tripi-build-tnpu] OK: wrote & validated %s (%.2f MiB, bufs=%u, relocs=%u, graphs=%u, gm_pages=%u)\n",
            out_p, (double)cur / (1024.0 * 1024.0), vh.n_bufs, vh.n_relocs, vh.n_graphs, vh.gm_text_pages);
    return 0;

io_err:
    perror("write");
    close(fd);
    unlink(tmp_p);
    tripi_v3_bundle_destroy(b);
    return -1;
}

/* ============================================================================
 * Minimal Pure-C ZIP_STORED .npz / .npy Reader (for Gemma-4 small vectors)
 * ============================================================================ */
static uint16_t rd_u16_le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static int npz_find_array(const uint8_t *zip, size_t zlen, const char *name,
                          const uint8_t **out_data, size_t *out_bytes) {
    if (!zip || zlen < 22 || !name) return -1;
    char want[128];
    snprintf(want, sizeof(want), "%s.npy", name);
    size_t want_len = strlen(want);

    /* Locate End-of-Central-Directory record (PK\x05\x06) */
    size_t min_pos = (zlen > 65557u) ? (zlen - 65557u) : 0u;
    size_t eocd = SIZE_MAX;
    for (size_t p = zlen - 22u; ; p--) {
        if (rd_u32_le(zip + p) == 0x06054b50u) { eocd = p; break; }
        if (p == min_pos) break;
    }
    if (eocd == SIZE_MAX) return -1;
    uint16_t cd_cnt = rd_u16_le(zip + eocd + 10);
    uint32_t cd_off = rd_u32_le(zip + eocd + 16);
    if (cd_off >= zlen) return -1;

    size_t pos = cd_off;
    for (uint16_t i = 0; i < cd_cnt; i++) {
        if (pos + 46u > zlen || rd_u32_le(zip + pos) != 0x02014b50u) return -1;
        uint16_t comp = rd_u16_le(zip + pos + 10);
        uint32_t usz  = rd_u32_le(zip + pos + 24);
        uint16_t nlen = rd_u16_le(zip + pos + 28);
        uint16_t elen = rd_u16_le(zip + pos + 30);
        uint16_t clen = rd_u16_le(zip + pos + 32);
        uint32_t lhof = rd_u32_le(zip + pos + 42);
        if (pos + 46u + nlen + elen + clen > zlen) return -1;
        if (nlen == want_len && memcmp(zip + pos + 46u, want, want_len) == 0) {
            if (comp != 0) return -2; /* Must be ZIP_STORED */
            if ((size_t)lhof + 30u > zlen || rd_u32_le(zip + lhof) != 0x04034b50u) return -3;
            uint16_t ln = rd_u16_le(zip + lhof + 26);
            uint16_t le = rd_u16_le(zip + lhof + 28);
            size_t doff = (size_t)lhof + 30u + ln + le;
            if (doff + usz > zlen || usz < 10u) return -4;
            const uint8_t *npy = zip + doff;
            if (memcmp(npy, "\x93NUMPY", 6) != 0) return -5;
            uint8_t maj = npy[6];
            size_t hdr_tot = 0;
            if (maj == 1)      hdr_tot = 10u + rd_u16_le(npy + 8);
            else if (maj == 2 || maj == 3) { if (usz < 12u) return -5; hdr_tot = 12u + rd_u32_le(npy + 8); }
            else return -5;
            if (hdr_tot > usz) return -6;
            *out_data  = npy + hdr_tot;
            *out_bytes = usz - hdr_tot;
            return 0;
        }
        pos += 46u + nlen + elen + clen;
    }
    return -1;
}

/* ============================================================================
 * Gemma-4 TNPU0003 / TNPU0004 Builder (--mode gemma4 --cache <dir>)
 * ============================================================================ */
typedef struct {
    TriPiV3GemmFmt fmt;
    int            ks;
    int            ng;
    int            K;
    int32_t        bid_w;
} G4LinearSpec;

typedef struct {
    bool         swa;
    bool         own;
    bool         vsame;
    int          hd;
    int          ff;
    int          ff_idx;
    int          kv_src;
    int          goff_kv;
    G4LinearSpec lin[6]; /* 0=qkv/q, 1=o, 2=gu, 3=dn, 4=pg, 5=pp */
    uint32_t     off_w_in;
    uint32_t     off_w_ffn;
    uint32_t     off_qnw;
    uint32_t     off_knw;
    uint32_t     off_wv_attn;
    uint32_t     off_wv_ffw;
    uint32_t     off_wv_ple;
} G4LayerInfo;

typedef struct {
    int32_t iid_gemm[4];
    int32_t bid_d_gemm[4];
    int32_t iid_rms_rec_h;       int32_t bid_d_rms_rec_h;
    int32_t iid_rms_norm_h[2];   int32_t bid_d_rms_norm_h[2];   /* [ki]: 0=ks8, 1=ks32 (fold_req if split) */
    int32_t iid_rms_norm_h_head; int32_t bid_d_rms_norm_h_head; /* no-req norm for HEAD graph */
    int32_t iid_rms_raw_h[2];    int32_t bid_d_rms_raw_h[2];
    int32_t iid_rms_raw_o[2][2]; int32_t bid_d_rms_raw_o[2][2]; /* [hi][ki]: hi=0 HD256, hi=1 HD512 */
    int32_t iid_pnss;            int32_t iid_pnap; int32_t bid_d_pnres;
    int32_t iid_geglu[4][2];     int32_t bid_d_geglu[4][2];     /* [ffi][ki]: unique FF dims present */
    int32_t iid_gmul[2];         int32_t bid_d_gmul[2];
    int32_t iid_ple_mix;         int32_t bid_d_ple_mix;
    int32_t iid_ple_mix_kv;      int32_t bid_d_ple_mix_kv;
    int32_t iid_un_q[2];         int32_t bid_d_un_q[2];         /* 0=SWA, 1=Global */
    int32_t iid_un_kv[2];        int32_t bid_d_un_kv[2];        /* 0=SWA, 1=Global */
    int32_t iid_kvd[2];          int32_t bid_d_kvd[2];          /* 0=local, 1=global */
    int32_t iid_part[2];         int32_t bid_d_part[2];         /* 0=local, 1=global */
    int32_t iid_comb[2];         int32_t bid_d_comb[2];         /* 0=local, 1=global */
    int32_t iid_head_top;
    int32_t iid_copy_h;
} G4GeomKernels;

typedef struct {
    TriPiG4ChainStepDesc *items;
    uint32_t              n;
    uint32_t              cap;
} G4StepList;

static int g4_steps_push(G4StepList *sl, const TriPiG4ChainStepDesc *st) {
    if (sl->n >= sl->cap) {
        uint32_t nc = sl->cap ? (sl->cap * 2u) : 1024u;
        TriPiG4ChainStepDesc *ni = (TriPiG4ChainStepDesc *)realloc(sl->items, (size_t)nc * sizeof(*ni));
        if (!ni) return -1;
        sl->items = ni;
        sl->cap   = nc;
    }
    sl->items[sl->n++] = *st;
    return 0;
}

static int g4_cpu_fmt_of(TriPiV3GemmFmt fmt) {
    if (fmt == TRIPI_V3_GEMM_TERN) return 3;
    if (fmt == TRIPI_V3_GEMM_Q4M)  return 2;
    if (fmt == TRIPI_V3_GEMM_Q4T)  return 1;
    return 0;
}

static int g4_round12_clamp(int val, int ng_total) {
    if (ng_total <= 0) return 0;
    int r = ((val + 6) / 12) * 12;
    if (r < 12) r = (ng_total >= 12) ? 12 : ng_total;
    if (r > ng_total) {
        r = (ng_total / 12) * 12;
        if (r <= 0) r = ng_total;
    }
    return r;
}

/* Boosted CIX P1 4-complex NPU group split matching E2B manifests and proportional for E4B+ */
static int g4_default_ng_npu(bool own, int kind, int ng_total, int m, TriPiV3GemmFmt fmt) {
    bool is_q4  = (fmt == TRIPI_V3_GEMM_Q4M || fmt == TRIPI_V3_GEMM_Q4T || fmt == TRIPI_V3_GEMM_TERN);
    bool is_q4t = (fmt == TRIPI_V3_GEMM_Q4T || fmt == TRIPI_V3_GEMM_TERN);
    if (kind == 2) { /* gu */
        if (ng_total == 256 || ng_total == 512) {
            if (is_q4t) {
                if (m >= 24) return (ng_total == 256) ? 96  : 192;
                if (m >= 9)  return (ng_total == 256) ? 84  : 168;
                return (ng_total == 256) ? 96 : 192; /* identical M=1..8 NPU/CPU split for lossless DSpark parity */
            }
            if (is_q4) return (ng_total == 256) ? 84 : 168;
            if (ng_total == 256) {
                if (m == 1) return 84;
                if (m <= 4) return 96;
                return 108;
            } else {
                if (m == 1) return 168;
                if (m <= 4) return 192;
                return 204;
            }
        }
        int num = 96;
        if (is_q4t)      num = (m >= 9 && m < 24) ? 84 : 96;
        else if (is_q4)  num = 84;
        else             num = (m == 1) ? 84 : ((m <= 4) ? 96 : 108);
        return g4_round12_clamp((ng_total * num) / 256, ng_total);
    }
    if (kind == 3 || kind == 5 || kind == 1) { /* dn, pp, o */
        if (ng_total <= 36) return (ng_total >= 12) ? 12 : ng_total;
        return g4_round12_clamp((ng_total * 12) / 32, ng_total);
    }
    if (kind == 4) return 0;  /* pg: 100% CPU L2-resident */
    if (kind == 0) {          /* qkv / q */
        if (!own) {
            if (is_q4 && !is_q4t) return 12; /* keep Q4M/CPU split identical across M=1..8 for lossless parity */
            if (is_q4 && m >= 5) return 12;
            return (ng_total <= 48) ? 12 : 24;
        }
        if (ng_total <= 60)  return 12;
        if (ng_total <= 108) return 24;
        return g4_round12_clamp((ng_total * 24) / 97, ng_total);
    }
    if (kind == 6) {          /* ple */
        int e2b_n = (m <= 4) ? 60 : 72;
        if (ng_total == 187) return e2b_n;
        return g4_round12_clamp((ng_total * e2b_n) / 187, ng_total);
    }
    return ng_total;
}

static int g4_default_ng_gpu(int kind, int ng_total, int m, int ng_npu, int cpu_fmt) {
    if (cpu_fmt != 1 || m < 24) return 0;
    int g = 0;
    if (kind == 2) {
        if (ng_total == 256)      g = 8;
        else if (ng_total == 512) g = (m >= 48) ? 20 : 16;
        else {
            int raw = (m >= 48) ? ((ng_total * 20) / 512) : ((ng_total * 16) / 512);
            g = (raw / 4) * 4;
            if (g < 4) g = 4;
        }
    } else if (kind == 3) {
        g = (ng_total <= 36) ? 2 : 4;
        if (g > 16) g = 16; /* keep gpu_N = g*48 <= 768 for tripi_cix gc_part */
    }
    if (g > ng_total - ng_npu) g = ng_total - ng_npu;
    return (g > 0) ? g : 0;
}

static void g4_default_head_split(TriPiV3GemmFmt head_fmt, int m, int vocab,
                                  int *out_npu, int *out_gpu, int *out_cpu) {
    int n_npu = vocab, n_gpu = 0;
    if (head_fmt == TRIPI_V3_GEMM_Q4T || head_fmt == TRIPI_V3_GEMM_TERN) {
        if (m <= 1)      { n_npu = 87552; n_gpu = 0; }
        else if (m <= 4) { n_npu = 86400; n_gpu = 0; }
        else if (m <= 8) { n_npu = 97920; n_gpu = 0; }
        else             { n_npu = 31104; n_gpu = 24576; }
    } else if (head_fmt == TRIPI_V3_GEMM_Q4M) {
        if (m <= 8)      { n_npu = 78336; n_gpu = 0; } /* match M=1..8 Q4M/CPU split for lossless DSpark parity */
        else             { n_npu = 48384; n_gpu = 0; }
    } else {
        if (m <= 1)      { n_npu = 88704; n_gpu = 0; }
        else if (m <= 4) { n_npu = 89856; n_gpu = 0; }
        else             { n_npu = 91008; n_gpu = 0; }
    }
    if (vocab != 262144 && vocab > 0) {
        n_npu = (int)(((int64_t)n_npu * vocab) / 262144);
        n_npu = (n_npu / 48) * 48;
        n_gpu = (int)(((int64_t)n_gpu * vocab) / 262144);
        n_gpu = (n_gpu / 48) * 48;
    }
    if (n_npu > vocab) n_npu = vocab;
    if (n_npu + n_gpu > vocab) n_gpu = vocab - n_npu;
    *out_npu = n_npu;
    *out_gpu = n_gpu;
    *out_cpu = vocab - n_npu - n_gpu;
}

static int parse_g4_fmt(const char *s, TriPiV3GemmFmt *out_fmt, int *out_ks) {
    if (!s || strcmp(s, "q8") == 0)   { *out_fmt = TRIPI_V3_GEMM_Q8;   *out_ks = 8;  return 0; }
    if (strcmp(s, "q4m") == 0)        { *out_fmt = TRIPI_V3_GEMM_Q4M;  *out_ks = 32; return 0; }
    if (strcmp(s, "q4t") == 0)        { *out_fmt = TRIPI_V3_GEMM_Q4T;  *out_ks = 32; return 0; }
    if (strcmp(s, "tern") == 0)       { *out_fmt = TRIPI_V3_GEMM_TERN; *out_ks = 32; return 0; }
    return -1;
}

static int g4_append_vec(uint8_t **slab, size_t *len, size_t *cap,
                         const uint8_t *src, size_t nbytes, uint32_t *out_off) {
    size_t off = (*len + 63u) & ~63u;
    if (off + nbytes > *cap) {
        size_t nc = *cap ? (*cap * 2u) : 65536u;
        while (nc < off + nbytes) nc *= 2u;
        uint8_t *ns = (uint8_t *)realloc(*slab, nc);
        if (!ns) return -1;
        memset(ns + *cap, 0, nc - *cap);
        *slab = ns;
        *cap  = nc;
    }
    memcpy(*slab + off, src, nbytes);
    *len = off + nbytes;
    *out_off = (uint32_t)off;
    return 0;
}

typedef struct {
    bool        split_mode;
    int         nl;
    int32_t     bid_req_lines;
    int32_t     bid_ack_word;
    int32_t     iid_cpu_ack;
    int32_t     bid_d_cpu_ack;
    G4StepList *steps;
} G4SplitCtx;

static int g4_emit_split_gemm(
    TriPiV3Bundle *b,
    const G4GeomKernels *gk,
    const G4SplitCtx *sc,
    const G4LinearSpec *ls,
    int l_idx,
    int kind,
    bool own,
    int nrb,
    int m,
    int ng_eff,
    bool kv_only_tail,
    int goff_kv,
    int32_t bid_a,
    int32_t bid_ct
) {
    int rows_arg = (m <= 12) ? m : 0;
    if (!sc || !sc->split_mode) {
        return tripi_v3_bundle_chain_add_gemm_gs(b, gk->iid_gemm[ls->fmt], gk->bid_d_gemm[ls->fmt],
                                                 ls->fmt, ls->ks, 3, nrb, ls->K / (4 * ls->ks), ng_eff, rows_arg,
                                                 tripi_v3_arg_buf((uint32_t)bid_a, 0),
                                                 tripi_v3_arg_buf((uint32_t)ls->bid_w, 0),
                                                 tripi_v3_arg_buf((uint32_t)bid_ct, 0));
    }

    int ng_npu = g4_default_ng_npu(own, kind, ls->ng, m, ls->fmt);
    if (ng_npu > ng_eff) ng_npu = ng_eff;
    int n0 = ng_npu * 48;
    int cpu_fmt = g4_cpu_fmt_of(ls->fmt);
    int ng_gpu = 0;
    int n_cpu = 0;
    int gpu_n0 = 0;
    int gpu_N = 0;
    int gpu_sk = 1;

    if (kv_only_tail && kind == 0 && goff_kv * 48 >= ng_npu * 48) {
        ng_npu = 0;
        n0 = goff_kv * 48;
        n_cpu = (ng_eff - goff_kv) * 48;
    } else {
        ng_gpu = (ng_eff == ls->ng) ? g4_default_ng_gpu(kind, ls->ng, m, ng_npu, cpu_fmt) : 0;
        gpu_N  = ng_gpu * 48;
        n_cpu  = (ng_eff - ng_npu - ng_gpu) * 48;
        gpu_n0 = (gpu_N > 0) ? (n0 + n_cpu) : 0;
        gpu_sk = (kind == 3 && gpu_N > 0) ? 4 : 1;
    }

    if (ng_npu > 0) {
        if (tripi_v3_bundle_chain_add_gemm_gs(b, gk->iid_gemm[ls->fmt], gk->bid_d_gemm[ls->fmt],
                                              ls->fmt, ls->ks, 3, nrb, ls->K / (4 * ls->ks), ng_npu, rows_arg,
                                              tripi_v3_arg_buf((uint32_t)bid_a, 0),
                                              tripi_v3_arg_buf((uint32_t)ls->bid_w, 0),
                                              tripi_v3_arg_buf((uint32_t)bid_ct, 0)) != 0) return -1;
    }

    TriPiV3Arg a_ack[3] = {
        tripi_v3_arg_buf((uint32_t)sc->bid_ack_word, 0),
        tripi_v3_arg_buf((uint32_t)sc->bid_d_cpu_ack, 0),
        tripi_v3_arg_u32(0),
    };
    if (tripi_v3_bundle_chain_add_cl(b, sc->iid_cpu_ack, 12, a_ack, 3, 2, NULL, NULL) < 0) return -1;

    TriPiG4ChainStepDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.layer      = l_idx;
    desc.kind       = kind;
    desc.fmt        = cpu_fmt;
    desc.K          = ls->K;
    desc.n0         = n0;
    desc.N_cpu      = n_cpu;
    desc.gstride    = nrb * 576;
    desc.M          = m;
    desc.rt         = (m <= 12) ? ((m + 3) / 4) : 3;
    desc.gpu_n0     = gpu_n0;
    desc.gpu_N      = gpu_N;
    desc.gpu_sk     = gpu_sk;
    desc.bid_a_mir  = bid_a;
    desc.bid_ct     = bid_ct;
    desc.weight_idx = (kind == 6) ? (sc->nl * 6) : (l_idx * 6 + kind);
    return g4_steps_push(sc->steps, &desc);
}

static int g4_emit_layer_ops(
    TriPiV3Bundle *b,
    const G4GeomKernels *gk,
    const G4SplitCtx *sc,
    const G4LayerInfo *ly,
    int m,
    int nrb,
    int32_t x_in,
    int32_t x_out,
    int32_t bid_x1,
    int32_t bid_x2,
    int32_t bid_small,
    int32_t bid_kv_k_src,
    int32_t bid_kv_v_src,
    int32_t bid_cs,
    int32_t bid_posb,
    int32_t bid_ple_in,
    int32_t bid_pidx_all,
    int32_t l_idx,
    int32_t bid_ct,
    int32_t bid_a,
    int32_t bid_q_rows,
    int32_t bid_kv_rows,
    int32_t bid_o_rows,
    int32_t bid_ga_part,
    int32_t bid_rms_rec,
    int32_t bid_pn_ss,
    bool kv_write_only,
    bool skip_kv_write
) {
    const int hi   = ly->swa ? 0 : 1;
    const int ffi  = ly->ff_idx;
    const bool sp  = (sc && sc->split_mode);
    #define KI_OF(ks_v) ((m <= 12) ? 0 : (((ks_v) == 8) ? 0 : 1))

    /* 1. Input RMSNorm -> A_h */
    TriPiV3Arg a_rec[4] = {
        tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
        tripi_v3_arg_buf((uint32_t)x_in, 0),
        tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_rec_h, 0),
        tripi_v3_arg_u32(0),
    };
    if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_rec_h, 12, a_rec, 4, 3, NULL, NULL) < 0) return -1;

    {
        int ki = KI_OF(ly->lin[0].ks);
        if (sp) {
            TriPiV3Arg a_nrm[8] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)x_in, 0),
                tripi_v3_arg_buf((uint32_t)bid_small, ly->off_w_in),
                tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_norm_h[ki], 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_req_lines, 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_d_cpu_ack, 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_norm_h[ki], 12, a_nrm, 8, 7, NULL, NULL) < 0) return -1;
        } else {
            TriPiV3Arg a_nrm[6] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)x_in, 0),
                tripi_v3_arg_buf((uint32_t)bid_small, ly->off_w_in),
                tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_norm_h[ki], 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_norm_h[ki], 12, a_nrm, 6, 5, NULL, NULL) < 0) return -1;
        }
    }

    /* 2. QKV / Q GEMM */
    {
        const G4LinearSpec *ls = &ly->lin[0];
        int ng_eff = (skip_kv_write && ly->own && ly->goff_kv > 0) ? ly->goff_kv : ls->ng;
        if (g4_emit_split_gemm(b, gk, sc, ls, l_idx, 0, ly->own, nrb, m, ng_eff,
                               kv_write_only, ly->goff_kv, bid_a, bid_ct) != 0) return -1;
    }

    /* 3. KV write (for layers 0..14 unless skipped in CONT_L14_34) */
    if (ly->own && !skip_kv_write) {
        TriPiV3Arg a_ukv[4] = {
            tripi_v3_arg_buf((uint32_t)bid_kv_rows, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_un_kv[hi], 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_un_kv[hi], 12, a_ukv, 4, 3, NULL, NULL) < 0) return -1;

        TriPiV3Arg a_kvd[8] = {
            tripi_v3_arg_buf((uint32_t)bid_kv_k_src, 0),
            tripi_v3_arg_buf((uint32_t)bid_kv_v_src, 0),
            tripi_v3_arg_buf((uint32_t)bid_kv_rows, 0),
            tripi_v3_arg_buf((uint32_t)bid_small, ly->off_knw),
            tripi_v3_arg_buf((uint32_t)bid_cs, 0),
            tripi_v3_arg_buf((uint32_t)bid_posb, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_kvd[hi], 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_kvd[hi], 12, a_kvd, 8, 7, NULL, NULL) < 0) return -1;
    }

    if (kv_write_only) return 0;

    /* 4. Unpack Q + Flash Attention (part + comb) */
    {
        TriPiV3Arg a_uq[4] = {
            tripi_v3_arg_buf((uint32_t)bid_q_rows, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_un_q[hi], 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_un_q[hi], 12, a_uq, 4, 3, NULL, NULL) < 0) return -1;

        TriPiV3Arg a_pt[10] = {
            tripi_v3_arg_buf((uint32_t)bid_ga_part, 0),
            tripi_v3_arg_buf((uint32_t)bid_q_rows, 0),
            tripi_v3_arg_buf((uint32_t)bid_kv_k_src, 0),
            tripi_v3_arg_buf((uint32_t)bid_kv_v_src, 0),
            tripi_v3_arg_buf((uint32_t)bid_small, ly->off_qnw),
            tripi_v3_arg_buf((uint32_t)bid_cs, 0),
            tripi_v3_arg_buf((uint32_t)bid_posb, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_part[hi], 0),
            tripi_v3_arg_u32((uint32_t)ly->kv_src),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_part[hi], 12, a_pt, 10, 9, NULL, NULL) < 0) return -1;

        TriPiV3Arg a_cb[4] = {
            tripi_v3_arg_buf((uint32_t)bid_o_rows, 0),
            tripi_v3_arg_buf((uint32_t)bid_ga_part, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_comb[hi], 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_comb[hi], 12, a_cb, 4, 3, NULL, NULL) < 0) return -1;
    }

    /* 5. O projection + post_attn_norm residual -> bid_x1 */
    {
        int ki = KI_OF(ly->lin[1].ks);
        if (sp) {
            TriPiV3Arg a_ro[6] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_o_rows, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_raw_o[hi][ki], 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_req_lines, 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_d_cpu_ack, 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_raw_o[hi][ki], 12, a_ro, 6, 5, NULL, NULL) < 0) return -1;
        } else {
            TriPiV3Arg a_ro[4] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_o_rows, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_raw_o[hi][ki], 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_raw_o[hi][ki], 12, a_ro, 4, 3, NULL, NULL) < 0) return -1;
        }

        const G4LinearSpec *ls = &ly->lin[1];
        if (g4_emit_split_gemm(b, gk, sc, ls, l_idx, 1, ly->own, nrb, m, ls->ng, false, 0, bid_a, bid_ct) != 0) return -1;

        TriPiV3Arg a_ps[4] = {
            tripi_v3_arg_buf((uint32_t)bid_pn_ss, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_pnres, 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_pnss, 12, a_ps, 4, 3, NULL, NULL) < 0) return -1;

        TriPiV3Arg a_pa[7] = {
            tripi_v3_arg_buf((uint32_t)bid_x1, 0),
            tripi_v3_arg_buf((uint32_t)x_in, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)bid_small, ly->off_wv_attn),
            tripi_v3_arg_buf((uint32_t)bid_pn_ss, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_pnres, 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_pnap, 12, a_pa, 7, 6, NULL, NULL) < 0) return -1;
    }

    /* 6. FFN: rms(x1, w_ffn) -> gu -> GeGLU -> dn -> post_ffw_norm residual -> bid_x2 */
    {
        TriPiV3Arg a_rf[4] = {
            tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
            tripi_v3_arg_buf((uint32_t)bid_x1, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_rec_h, 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_rec_h, 12, a_rf, 4, 3, NULL, NULL) < 0) return -1;

        int ki_gu = KI_OF(ly->lin[2].ks);
        if (sp) {
            TriPiV3Arg a_nf[8] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_x1, 0),
                tripi_v3_arg_buf((uint32_t)bid_small, ly->off_w_ffn),
                tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_norm_h[ki_gu], 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_req_lines, 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_d_cpu_ack, 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_norm_h[ki_gu], 12, a_nf, 8, 7, NULL, NULL) < 0) return -1;
        } else {
            TriPiV3Arg a_nf[6] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_x1, 0),
                tripi_v3_arg_buf((uint32_t)bid_small, ly->off_w_ffn),
                tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_norm_h[ki_gu], 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_norm_h[ki_gu], 12, a_nf, 6, 5, NULL, NULL) < 0) return -1;
        }

        const G4LinearSpec *lgu = &ly->lin[2];
        if (g4_emit_split_gemm(b, gk, sc, lgu, l_idx, 2, ly->own, nrb, m, lgu->ng, false, 0, bid_a, bid_ct) != 0) return -1;

        int ki_dn = KI_OF(ly->lin[3].ks);
        if (sp) {
            TriPiV3Arg a_ge[6] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_geglu[ffi][ki_dn], 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_req_lines, 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_d_cpu_ack, 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_geglu[ffi][ki_dn], 12, a_ge, 6, 5, NULL, NULL) < 0) return -1;
        } else {
            TriPiV3Arg a_ge[4] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_geglu[ffi][ki_dn], 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_geglu[ffi][ki_dn], 12, a_ge, 4, 3, NULL, NULL) < 0) return -1;
        }

        const G4LinearSpec *ldn = &ly->lin[3];
        if (g4_emit_split_gemm(b, gk, sc, ldn, l_idx, 3, ly->own, nrb, m, ldn->ng, false, 0, bid_a, bid_ct) != 0) return -1;

        TriPiV3Arg a_ps[4] = {
            tripi_v3_arg_buf((uint32_t)bid_pn_ss, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_pnres, 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_pnss, 12, a_ps, 4, 3, NULL, NULL) < 0) return -1;

        TriPiV3Arg a_pa[7] = {
            tripi_v3_arg_buf((uint32_t)bid_x2, 0),
            tripi_v3_arg_buf((uint32_t)bid_x1, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)bid_small, ly->off_wv_ffw),
            tripi_v3_arg_buf((uint32_t)bid_pn_ss, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_pnres, 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_pnap, 12, a_pa, 7, 6, NULL, NULL) < 0) return -1;
    }

    /* 7. Per-Layer Embedding (PLE) residual: raw(x2) -> pg -> gmul(ple_in, pidx[l]) -> pp -> pnres(wv_ple) -> x_out */
    {
        int ki_pg = KI_OF(ly->lin[4].ks);
        if (sp) {
            TriPiV3Arg a_rp[6] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_x2, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_raw_h[ki_pg], 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_req_lines, 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_d_cpu_ack, 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_raw_h[ki_pg], 12, a_rp, 6, 5, NULL, NULL) < 0) return -1;
        } else {
            TriPiV3Arg a_rp[4] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_x2, 0),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_rms_raw_h[ki_pg], 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_rms_raw_h[ki_pg], 12, a_rp, 4, 3, NULL, NULL) < 0) return -1;
        }

        const G4LinearSpec *lpg = &ly->lin[4];
        if (g4_emit_split_gemm(b, gk, sc, lpg, l_idx, 4, ly->own, nrb, m, lpg->ng, false, 0, bid_a, bid_ct) != 0) return -1;

        int ki_pp = KI_OF(ly->lin[5].ks);
        if (sp) {
            TriPiV3Arg a_gm[8] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct, 0),
                tripi_v3_arg_buf((uint32_t)bid_ple_in, 0),
                tripi_v3_arg_buf((uint32_t)bid_pidx_all, (int64_t)l_idx * 4),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_gmul[ki_pp], 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_req_lines, 0),
                tripi_v3_arg_buf((uint32_t)sc->bid_d_cpu_ack, 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_gmul[ki_pp], 12, a_gm, 8, 7, NULL, NULL) < 0) return -1;
        } else {
            TriPiV3Arg a_gm[6] = {
                tripi_v3_arg_buf((uint32_t)bid_a, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct, 0),
                tripi_v3_arg_buf((uint32_t)bid_ple_in, 0),
                tripi_v3_arg_buf((uint32_t)bid_pidx_all, (int64_t)l_idx * 4),
                tripi_v3_arg_buf((uint32_t)gk->bid_d_gmul[ki_pp], 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk->iid_gmul[ki_pp], 12, a_gm, 6, 5, NULL, NULL) < 0) return -1;
        }

        const G4LinearSpec *lpp = &ly->lin[5];
        if (g4_emit_split_gemm(b, gk, sc, lpp, l_idx, 5, ly->own, nrb, m, lpp->ng, false, 0, bid_a, bid_ct) != 0) return -1;

        TriPiV3Arg a_ps[4] = {
            tripi_v3_arg_buf((uint32_t)bid_pn_ss, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_pnres, 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_pnss, 12, a_ps, 4, 3, NULL, NULL) < 0) return -1;

        TriPiV3Arg a_pa[7] = {
            tripi_v3_arg_buf((uint32_t)x_out, 0),
            tripi_v3_arg_buf((uint32_t)bid_x2, 0),
            tripi_v3_arg_buf((uint32_t)bid_ct, 0),
            tripi_v3_arg_buf((uint32_t)bid_small, ly->off_wv_ple),
            tripi_v3_arg_buf((uint32_t)bid_pn_ss, 0),
            tripi_v3_arg_buf((uint32_t)gk->bid_d_pnres, 0),
            tripi_v3_arg_u32(0),
        };
        if (tripi_v3_bundle_chain_add_cl(b, gk->iid_pnap, 12, a_pa, 7, 6, NULL, NULL) < 0) return -1;
    }

    #undef KI_OF
    return 0;
}

static int g4_append_gguf_vec(const TriPiGguf *g, const char *name, size_t want_n,
                              uint8_t **slab, size_t *len, size_t *cap, uint32_t *out_off) {
    size_t got_n = 0;
    float *v = tripi_gguf_alloc_f32(g, name, &got_n);
    if (!v || got_n != want_n) {
        fprintf(stderr, "tripi-build-tnpu: missing or wrong-size GGUF tensor '%s' (got %zu, want %zu)\n",
                name, got_n, want_n);
        free(v);
        return -1;
    }
    int rc = g4_append_vec(slab, len, cap, (const uint8_t *)v, want_n * sizeof(float), out_off);
    free(v);
    return rc;
}

static int g4_append_gguf_vec_plus_scalar(const TriPiGguf *g, const char *name, size_t want_n,
                                          float tail_scalar, uint8_t **slab, size_t *len, size_t *cap,
                                          uint32_t *out_off) {
    size_t got_n = 0;
    float *v = tripi_gguf_alloc_f32(g, name, &got_n);
    if (!v || got_n != want_n) {
        fprintf(stderr, "tripi-build-tnpu: missing or wrong-size GGUF tensor '%s' (got %zu, want %zu)\n",
                name, got_n, want_n);
        free(v);
        return -1;
    }
    float *tmp = (float *)malloc((want_n + 1u) * sizeof(float));
    if (!tmp) { free(v); return -1; }
    memcpy(tmp, v, want_n * sizeof(float));
    tmp[want_n] = tail_scalar;
    free(v);
    int rc = g4_append_vec(slab, len, cap, (const uint8_t *)tmp, (want_n + 1u) * sizeof(float), out_off);
    free(tmp);
    return rc;
}

static int build_gemma4_tnpu(const char *cache_dir, const char *gguf_override,
                             const int *geom_list, int n_geoms,
                             const int *aux_list, int n_aux, bool use_gm, bool split_mode,
                             int global_win) {
    char jp[1024];
    snprintf(jp, sizeof(jp), "%s/gemma4.json", cache_dir);
    TriPiJson *root = tripi_json_parse_file(jp);
    if (!root) { fprintf(stderr, "tripi-build-tnpu: failed to parse %s\n", jp); return -1; }

    int NL    = (int)tripi_json_get_i64(root, "NL", 35);
    int H     = (int)tripi_json_get_i64(root, "H", 1536);
    int PLE   = (int)tripi_json_get_i64(root, "PLE", 256);
    int vocab = (int)tripi_json_get_i64(root, "vocab", 262144);
    bool is_e2b_legacy = (NL == 35 && H == 1536 && PLE == 256);
    int NH             = (int)tripi_json_get_i64(root, "NH", 8);
    int NKV            = (int)tripi_json_get_i64(root, "NKV", 1);
    int FF             = (int)tripi_json_get_i64(root, "FF", is_e2b_legacy ? 6144 : 10240);
    int ff_double_wide = (int)tripi_json_get_i64(root, "ff_double_wide", is_e2b_legacy ? 1 : 0);
    int own_lim        = (int)tripi_json_get_i64(root, "own_lim", is_e2b_legacy ? 15 : NL);
    int swa_stride     = (int)tripi_json_get_i64(root, "swa_stride", is_e2b_legacy ? 5 : 6);
    int W_SWA          = (int)tripi_json_get_i64(root, "w_swa", 512);
    int HD_SWA         = (int)tripi_json_get_i64(root, "hd_swa", 256);
    int HD_GLOB        = (int)tripi_json_get_i64(root, "hd_glob", 512);
    int max_ctx        = (int)tripi_json_get_i64(root, "max_ctx", 131072);
    int vsame_glob_cfg = (int)tripi_json_get_i64(root, "vsame_glob", -1);
    int kv_src_swa_cfg = (int)tripi_json_get_i64(root, "kv_src_swa", -1);
    int kv_src_glo_cfg = (int)tripi_json_get_i64(root, "kv_src_glob", -1);
    float final_logit_softcap = (float)tripi_json_get_num(root, "final_logit_softcap", 30.0);
    float rope_theta_local    = (float)tripi_json_get_num(root, "rope_theta_local", 10000.0);
    float rope_theta_global   = (float)tripi_json_get_num(root, "rope_theta_global", 1000000.0);

    if (NL < 2 || NL > 64 || H <= 0 || (H % 128) != 0 || H * 4 + 64 > 32704 ||
        PLE != 256 || vocab <= 0 || NH <= 0 || NKV <= 0 || (NH % NKV) != 0 ||
        FF <= 0 || (FF % 128) != 0 || own_lim < 2 || own_lim > NL ||
        own_lim > TRIPI_NPU_G4_MAX_KV_LAYERS || swa_stride <= 0 ||
        W_SWA <= 0 || HD_SWA != 256 || HD_GLOB != 512) {
        fprintf(stderr, "tripi-build-tnpu: unsupported Gemma-4 shape NL=%d H=%d PLE=%d FF=%d NH=%d NKV=%d own=%d hd=%d/%d vocab=%d\n",
                NL, H, PLE, FF, NH, NKV, own_lim, HD_SWA, HD_GLOB, vocab);
        tripi_json_free(root);
        return -1;
    }

    int eff_aux_list[8];
    int eff_n_aux = n_aux;
    if (n_aux < 0) {
        if (NL == 35) {
            static const int def_e2b[5] = { 1, 11, 21, 31, 33 };
            memcpy(eff_aux_list, def_e2b, sizeof(def_e2b));
            eff_n_aux = 5;
        } else if (NL == 42) {
            static const int def_e4b[5] = { 5, 11, 17, 23, 35 };
            memcpy(eff_aux_list, def_e4b, sizeof(def_e4b));
            eff_n_aux = 5;
        } else {
            eff_n_aux = 0;
        }
    } else {
        if (n_aux > 8) {
            fprintf(stderr, "tripi-build-tnpu: invalid --aux count %d (expected 0..8)\n", n_aux);
            tripi_json_free(root);
            return -1;
        }
        for (int ai = 0; ai < n_aux; ai++) eff_aux_list[ai] = aux_list[ai];
    }
    for (int ai = 0; ai < eff_n_aux; ai++) {
        if (eff_aux_list[ai] < 0 || eff_aux_list[ai] >= NL) {
            fprintf(stderr, "tripi-build-tnpu: --aux layer index %d out of range [0..%d)\n", eff_aux_list[ai], NL);
            tripi_json_free(root);
            return -1;
        }
        for (int aj = 0; aj < ai; aj++) {
            if (eff_aux_list[aj] == eff_aux_list[ai]) {
                fprintf(stderr, "tripi-build-tnpu: duplicate --aux layer index %d\n", eff_aux_list[ai]);
                tripi_json_free(root);
                return -1;
            }
        }
    }

    bool is_swa_arr[64];
    uint64_t swa_mask = 0ULL;
    const TriPiJson *swa_arr_j = tripi_json_get(root, "is_swa");
    if (swa_arr_j && swa_arr_j->type == TRIPI_JSON_ARRAY && tripi_json_len(swa_arr_j) >= (size_t)NL) {
        for (int l = 0; l < NL; l++) {
            const TriPiJson *it = tripi_json_at(swa_arr_j, (size_t)l);
            bool sw = false;
            if (it) {
                if (it->type == TRIPI_JSON_BOOL)        sw = it->v.b;
                else if (it->type == TRIPI_JSON_NUMBER) sw = (it->v.num != 0.0);
            }
            is_swa_arr[l] = sw;
            if (sw && l < 64) swa_mask |= (1ULL << l);
        }
    } else {
        for (int l = 0; l < NL; l++) {
            bool sw = ((l % swa_stride) != (swa_stride - 1));
            is_swa_arr[l] = sw;
            if (sw && l < 64) swa_mask |= (1ULL << l);
        }
    }
    int kv_src_swa = kv_src_swa_cfg;
    int kv_src_glob = kv_src_glo_cfg;
    if (kv_src_swa < 0 || kv_src_glob < 0) {
        for (int l = 0; l < own_lim; l++) {
            if (is_swa_arr[l]) { if (kv_src_swa_cfg < 0) kv_src_swa = l; }
            else               { if (kv_src_glo_cfg < 0) kv_src_glob = l; }
        }
    }

    const TriPiJson *fmts_obj   = tripi_json_get(root, "fmts");
    const TriPiJson *layers_obj = fmts_obj ? tripi_json_get(fmts_obj, "layers") : NULL;
    const char *def_fmt_s  = fmts_obj ? tripi_json_get_str(fmts_obj, "default", "q8") : "q8";
    const char *head_fmt_s = fmts_obj ? tripi_json_get_str(fmts_obj, "head", def_fmt_s) : "q8";
    const char *ple_fmt_s  = fmts_obj ? tripi_json_get_str(fmts_obj, "ple", "q8") : "q8";
    const char *gguf_json  = tripi_json_get_str(root, "gguf", NULL);
    if (!gguf_json || !gguf_json[0]) gguf_json = tripi_json_get_str(root, "embed_gguf", NULL);
    const char *want_fp    = tripi_json_get_str(root, "model_fingerprint", NULL);

    TriPiV3GemmFmt head_fmt, ple_fmt;
    int head_ks = 8, ple_ks = 8;
    if (parse_g4_fmt(head_fmt_s, &head_fmt, &head_ks) != 0 ||
        parse_g4_fmt(ple_fmt_s,  &ple_fmt,  &ple_ks)  != 0) {
        fprintf(stderr, "tripi-build-tnpu: bad head/ple fmt (%s / %s)\n", head_fmt_s, ple_fmt_s);
        tripi_json_free(root);
        return -1;
    }

    char err[256];
    err[0] = '\0';
    TriPiV3Bundle *b = NULL;

    int max_m = 12;
    for (int gi = 0; gi < n_geoms; gi++) {
        if (geom_list[gi] > max_m) max_m = geom_list[gi];
    }
    const int PLE_ROWS = (max_m > 12) ? max_m : 12;
    const int LOCAL_RING = W_SWA + 48 + 16; /* W_SWA (512) + 48 + 16 = 576 */
    const int GLOBAL_SINK = 64;
    const int TMAX_ROPE = 40960;
    if (global_win != 2048 && global_win != 4096 && global_win != 8192) {
        if (global_win < 2048 || global_win < W_SWA || (global_win % 64) != 0 ||
            global_win <= GLOBAL_SINK || global_win + 64 > TMAX_ROPE - 256 || global_win > 16384) {
            fprintf(stderr, "tripi-build-tnpu: invalid --global-win %d (expected 2048, 4096, 8192, or multiple of 64 in [2048..16384])\n",
                    global_win);
            tripi_json_free(root);
            return -1;
        }
    }
    const int GLOBAL_WIN = global_win;
    const int GLOBAL_RING = GLOBAL_WIN + 48 + 16; /* GLOBAL_WIN + 48 + 16 */
    const float EPS = 1e-6f;
    const int max_nrb = (max_m <= 12) ? 2 : (max_m / 12);
    const int max_phys_m = (max_m <= 12) ? 24 : max_m;

    G4StepList step_list;
    memset(&step_list, 0, sizeof(step_list));

    /* Initialize ALL cleanup-referenced pointers before the first possible goto fail_g4 */
    TriPiGguf *g_src = NULL;
    uint8_t *small_slab = NULL;
    size_t small_len = 0, small_cap = 0;

    /* Load small 1D FP32 norm/scale vectors:
     * Priority: (1) explicit -m <model.gguf>, (2) source GGUF recorded in gemma4.json when readable,
     * (3) legacy outside_small.npz / head_q8.npz / L{l}_small.npz only if GGUF is absent/unreadable. */
    bool use_gguf_small = false;
    const char *gpath = NULL;
    if (gguf_override && gguf_override[0]) {
        use_gguf_small = true;
        gpath = gguf_override;
    } else if (gguf_json && gguf_json[0]) {
        struct stat st_g;
        if (stat(gguf_json, &st_g) == 0 && S_ISREG(st_g.st_mode)) {
            use_gguf_small = true;
            gpath = gguf_json;
        }
    }
    if (!use_gguf_small) {
        char zp_chk[1024];
        struct stat st_chk;
        snprintf(zp_chk, sizeof(zp_chk), "%s/outside_small.npz", cache_dir);
        if (stat(zp_chk, &st_chk) != 0) {
            /* Neither readable GGUF nor legacy .npz: report exact missing GGUF path */
            use_gguf_small = true;
            gpath = gguf_json;
        }
    }
    if (use_gguf_small) {
        if (!gpath || !gpath[0]) {
            fprintf(stderr, "tripi-build-tnpu: missing outside_small.npz and no 'gguf' path in %s "
                            "(pass -m <model.gguf>)\n", jp);
            goto fail_g4;
        }
        g_src = tripi_gguf_open(gpath);
        if (!g_src) {
            fprintf(stderr, "tripi-build-tnpu: failed to open Gemma-4 GGUF '%s' for norm vectors "
                            "(pass -m <model.gguf> if moved)\n", gpath);
            goto fail_g4;
        }
        if (want_fp && want_fp[0]) {
            char cur_fp[TRIPI_SHA256_HEX];
            if (tripi_hash_gguf_model(g_src, 0, cur_fp) != 0 || strcmp(cur_fp, want_fp) != 0) {
                fprintf(stderr, "tripi-build-tnpu: GGUF model_fingerprint mismatch for '%s' vs %s\n",
                        gpath, jp);
                goto fail_g4;
            }
        }
        fprintf(stderr, "[tripi-build-tnpu:gemma4] reading small norm/scale vectors directly from GGUF: %s\n", gpath);
    }

    uint32_t off_out_norm = 0, off_ple_norm = 0;
    int ng_ple = 0, ple_k = 0, ng_head = 0, head_k = 0;
    if (use_gguf_small) {
        const TriPiGgufTensor *t_ple  = tripi_gguf_find_tensor(g_src, "per_layer_model_proj.weight");
        const TriPiGgufTensor *t_emb  = tripi_gguf_find_tensor(g_src, "token_embd.weight");
        if (!t_ple || !tripi_gguf_tensor_match_2d(t_ple, (uint64_t)H, (uint64_t)(NL * PLE)) ||
            !t_emb || tripi_gguf_tensor_eff_ndims(t_emb) != 2u || (int)t_emb->dims[0] != H || (int)t_emb->dims[1] <= 0) {
            fprintf(stderr, "tripi-build-tnpu: Gemma-4 GGUF missing or mismatched per_layer_model_proj/token_embd\n");
            goto fail_g4;
        }
        if ((int)t_emb->dims[1] != vocab) {
            fprintf(stderr, "tripi-build-tnpu: Gemma-4 GGUF vocab (%llu) != gemma4.json vocab (%d)\n",
                    (unsigned long long)t_emb->dims[1], vocab);
            goto fail_g4;
        }
        if (g4_append_gguf_vec(g_src, "output_norm.weight", (size_t)H,
                               &small_slab, &small_len, &small_cap, &off_out_norm) != 0 ||
            g4_append_gguf_vec(g_src, "per_layer_proj_norm.weight", (size_t)PLE,
                               &small_slab, &small_len, &small_cap, &off_ple_norm) != 0) {
            goto fail_g4;
        }
        ng_ple  = ((int)t_ple->dims[1] + 47) / 48;
        ple_k   = (int)t_ple->dims[0];
        ng_head = (vocab + 47) / 48;
        head_k  = (int)t_emb->dims[0];
    } else {
        char zp[1024]; size_t zsz = 0;
        snprintf(zp, sizeof(zp), "%s/outside_small.npz", cache_dir);
        uint8_t *zbuf = read_entire_file(zp, &zsz);
        if (!zbuf) { fprintf(stderr, "tripi-build-tnpu: missing %s\n", zp); goto fail_g4; }
        const uint8_t *d = NULL; size_t dl = 0;
        if (npz_find_array(zbuf, zsz, "output_norm", &d, &dl) != 0 || dl != (size_t)H * 4u ||
            g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &off_out_norm) != 0 ||
            npz_find_array(zbuf, zsz, "per_layer_proj_norm", &d, &dl) != 0 || dl != (size_t)PLE * 4u ||
            g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &off_ple_norm) != 0 ||
            npz_find_array(zbuf, zsz, "ple_meta", &d, &dl) != 0 || dl != 3u * 8u) {
            fprintf(stderr, "tripi-build-tnpu: invalid outside_small.npz\n");
            free(zbuf); goto fail_g4;
        }
        int64_t pm[3];
        memcpy(pm, d, sizeof(pm));
        ng_ple = (int)(pm[1] / 48);
        ple_k  = (int)pm[2];
        free(zbuf);

        snprintf(zp, sizeof(zp), "%s/head_q8.npz", cache_dir);
        zbuf = read_entire_file(zp, &zsz);
        if (!zbuf) { fprintf(stderr, "tripi-build-tnpu: missing %s\n", zp); goto fail_g4; }
        if (npz_find_array(zbuf, zsz, "meta", &d, &dl) != 0 || dl != 3u * 8u) {
            fprintf(stderr, "tripi-build-tnpu: invalid head_q8.npz\n");
            free(zbuf); goto fail_g4;
        }
        int64_t hm[3];
        memcpy(hm, d, sizeof(hm));
        vocab   = (int)hm[0];
        ng_head = (int)(hm[1] / 48);
        head_k  = (int)hm[2];
        free(zbuf);
    }

    /* Validate & register external weight files for PLE & HEAD (zero-CMA WBUF+SLOT) */
    uint64_t ple_wbytes  = (uint64_t)ng_ple  * (uint64_t)tripi_v3_gemm_b_group_bytes(ple_fmt,  ple_ks,  3, ple_k  / (4 * ple_ks));
    uint64_t head_wbytes = (uint64_t)ng_head * (uint64_t)tripi_v3_gemm_b_group_bytes(head_fmt, head_ks, 3, head_k / (4 * head_ks));
    {
        char fp_chk[1024];
        struct stat st_chk;
        snprintf(fp_chk, sizeof(fp_chk), "%s/ple_proj_q8.bin", cache_dir);
        if (stat(fp_chk, &st_chk) != 0 || (uint64_t)st_chk.st_size != ple_wbytes) {
            fprintf(stderr, "tripi-build-tnpu: size mismatch %s (got %lld, want %llu for %s ng=%d K=%d)\n",
                    fp_chk, (stat(fp_chk, &st_chk) == 0 ? (long long)st_chk.st_size : -1LL),
                    (unsigned long long)ple_wbytes, ple_fmt_s, ng_ple, ple_k);
            goto fail_g4;
        }
        snprintf(fp_chk, sizeof(fp_chk), "%s/head_q8.bin", cache_dir);
        if (stat(fp_chk, &st_chk) != 0 || (uint64_t)st_chk.st_size != head_wbytes) {
            fprintf(stderr, "tripi-build-tnpu: size mismatch %s (got %lld, want %llu for %s ng=%d K=%d; "
                            "ensure tripi-pack-npu was run without --no-head)\n",
                    fp_chk, (stat(fp_chk, &st_chk) == 0 ? (long long)st_chk.st_size : -1LL),
                    (unsigned long long)head_wbytes, head_fmt_s, ng_head, head_k);
            goto fail_g4;
        }
    }
    if (tripi_v3_self_test(err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-build-tnpu: toolchain self-test failed: %s\n", err);
        goto fail_g4;
    }
    b = tripi_v3_bundle_create(use_gm, err, sizeof(err));
    if (!b) { fprintf(stderr, "tripi-build-tnpu: bundle_create failed: %s\n", err); goto fail_g4; }

    int32_t bid_w_ple  = tripi_v3_bundle_add_ext_buf(b, ple_wbytes,  TRIPI_V3_MM_STATIC, "ple_proj_q8.bin");
    int32_t bid_w_head = tripi_v3_bundle_add_ext_buf(b, head_wbytes, TRIPI_V3_MM_STATIC, "head_q8.bin");
    if (bid_w_ple < 0 || bid_w_head < 0) goto fail_g4;

    bool fmt_used[4] = { false, false, false, false };
    fmt_used[ple_fmt]  = true;
    fmt_used[head_fmt] = true;

    /* Parse all NL layers from GGUF (or legacy L{l}_small.npz) and register external weight buffers */
    G4LayerInfo layers[64];
    memset(layers, 0, sizeof(layers));
    int ff_vals[4] = { 0, 0, 0, 0 };
    int n_ff_vals = 0;
    int max_ff = FF;
    int max_layer_ng = ng_ple;
    int max_k = H;
    if (NH * HD_GLOB > max_k) max_k = NH * HD_GLOB;
    int first_swa_own = -1, first_glob_own = -1;

    for (int l = 0; l < NL; l++) {
        G4LayerInfo *ly = &layers[l];
        ly->swa    = is_swa_arr[l];
        ly->own    = (l < own_lim);
        ly->hd     = ly->swa ? HD_SWA : HD_GLOB;
        ly->ff     = (!ly->own && ff_double_wide) ? (2 * FF) : FF;
        ly->kv_src = ly->own ? l : (ly->swa ? kv_src_swa : kv_src_glob);
        if (ly->kv_src < 0 || ly->kv_src >= own_lim) {
            fprintf(stderr, "tripi-build-tnpu: invalid kv_src=%d for layer %d (own_lim=%d)\n",
                    ly->kv_src, l, own_lim);
            goto fail_g4;
        }
        if (ly->own) {
            if (ly->swa && first_swa_own < 0)  first_swa_own  = l;
            if (!ly->swa && first_glob_own < 0) first_glob_own = l;
        }

        if (use_gguf_small) {
            char tname[96];
            snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l);
            if (g4_append_gguf_vec(g_src, tname, (size_t)H, &small_slab, &small_len, &small_cap, &ly->off_w_in) != 0) goto fail_g4;
            snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);
            if (g4_append_gguf_vec(g_src, tname, (size_t)H, &small_slab, &small_len, &small_cap, &ly->off_w_ffn) != 0) goto fail_g4;
            snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", l);
            if (g4_append_gguf_vec(g_src, tname, (size_t)ly->hd, &small_slab, &small_len, &small_cap, &ly->off_qnw) != 0) goto fail_g4;
            snprintf(tname, sizeof(tname), "blk.%d.post_attention_norm.weight", l);
            if (g4_append_gguf_vec_plus_scalar(g_src, tname, (size_t)H, 1.0f, &small_slab, &small_len, &small_cap, &ly->off_wv_attn) != 0) goto fail_g4;
            snprintf(tname, sizeof(tname), "blk.%d.post_ffw_norm.weight", l);
            if (g4_append_gguf_vec_plus_scalar(g_src, tname, (size_t)H, 1.0f, &small_slab, &small_len, &small_cap, &ly->off_wv_ffw) != 0) goto fail_g4;

            const TriPiGgufTensor *tg_ff = tripi_gguf_find_tensor_fmt(g_src, "blk.%d.ffn_gate.weight", l);
            if (tg_ff && tripi_gguf_tensor_eff_ndims(tg_ff) == 2u && tg_ff->dims[1] > 0) {
                ly->ff = (int)tg_ff->dims[1];
            }

            float layer_sc = 1.0f;
            snprintf(tname, sizeof(tname), "blk.%d.layer_output_scale.weight", l);
            if (tripi_gguf_find_tensor(g_src, tname)) {
                size_t lsn = 0;
                float *lsv = tripi_gguf_alloc_f32(g_src, tname, &lsn);
                if (!lsv || lsn != 1u) {
                    fprintf(stderr, "tripi-build-tnpu: invalid %s element count (%zu != 1)\n", tname, lsn);
                    free(lsv);
                    goto fail_g4;
                }
                layer_sc = lsv[0];
                free(lsv);
            }
            snprintf(tname, sizeof(tname), "blk.%d.post_norm.weight", l);
            if (g4_append_gguf_vec_plus_scalar(g_src, tname, (size_t)H, layer_sc, &small_slab, &small_len, &small_cap, &ly->off_wv_ple) != 0) goto fail_g4;

            if (ly->own) {
                snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", l);
                if (g4_append_gguf_vec(g_src, tname, (size_t)ly->hd, &small_slab, &small_len, &small_cap, &ly->off_knw) != 0) goto fail_g4;
                const TriPiGgufTensor *tq = tripi_gguf_find_tensor_fmt(g_src, "blk.%d.attn_q.weight", l);
                if (!tq || !tripi_gguf_tensor_match_2d(tq, (uint64_t)H, (uint64_t)(NH * ly->hd))) {
                    fprintf(stderr, "tripi-build-tnpu: missing or invalid blk.%d.attn_q.weight shape in GGUF\n", l);
                    goto fail_g4;
                }
                ly->goff_kv = ((int)tq->dims[1] + 47) / 48;
                ly->vsame   = (tripi_gguf_find_tensor_fmt(g_src, "blk.%d.attn_v.weight", l) == NULL);
            } else {
                ly->vsame = false;
            }
        } else {
            char zp[1024]; size_t zsz = 0;
            snprintf(zp, sizeof(zp), "%s/L%d_small.npz", cache_dir, l);
            uint8_t *zbuf = read_entire_file(zp, &zsz);
            if (!zbuf) { fprintf(stderr, "tripi-build-tnpu: missing %s\n", zp); goto fail_g4; }
            const uint8_t *d = NULL; size_t dl = 0;
            if (npz_find_array(zbuf, zsz, "w_in", &d, &dl) != 0 || dl != (size_t)H * 4u ||
                g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &ly->off_w_in) != 0 ||
                npz_find_array(zbuf, zsz, "w_ffn", &d, &dl) != 0 || dl != (size_t)H * 4u ||
                g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &ly->off_w_ffn) != 0 ||
                npz_find_array(zbuf, zsz, "qnw", &d, &dl) != 0 || dl != (size_t)ly->hd * 4u ||
                g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &ly->off_qnw) != 0 ||
                npz_find_array(zbuf, zsz, "wv_attn", &d, &dl) != 0 || dl != (size_t)(H + 1) * 4u ||
                g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &ly->off_wv_attn) != 0 ||
                npz_find_array(zbuf, zsz, "wv_ffw", &d, &dl) != 0 || dl != (size_t)(H + 1) * 4u ||
                g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &ly->off_wv_ffw) != 0 ||
                npz_find_array(zbuf, zsz, "wv_ple", &d, &dl) != 0 || dl != (size_t)(H + 1) * 4u ||
                g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &ly->off_wv_ple) != 0) {
                fprintf(stderr, "tripi-build-tnpu: missing small vectors in L%d_small.npz\n", l);
                free(zbuf); goto fail_g4;
            }
            if (ly->own) {
                if (npz_find_array(zbuf, zsz, "knw", &d, &dl) != 0 || dl != (size_t)ly->hd * 4u ||
                    g4_append_vec(&small_slab, &small_len, &small_cap, d, dl, &ly->off_knw) != 0) {
                    fprintf(stderr, "tripi-build-tnpu: missing knw in L%d_small.npz\n", l);
                    free(zbuf); goto fail_g4;
                }
                if (npz_find_array(zbuf, zsz, "goff_qkv", &d, &dl) != 0 || dl != 2u * 8u) {
                    fprintf(stderr, "tripi-build-tnpu: missing goff_qkv in L%d_small.npz\n", l);
                    free(zbuf); goto fail_g4;
                }
                int64_t gq[2]; memcpy(gq, d, sizeof(gq));
                ly->goff_kv = (int)gq[1];
            }
            if (npz_find_array(zbuf, zsz, "vsame", &d, &dl) == 0 && dl == 8u) {
                int64_t vs = 0; memcpy(&vs, d, 8u);
                ly->vsame = (vs != 0);
            }
            free(zbuf);
        }

        int ffi = -1;
        for (int fi = 0; fi < n_ff_vals; fi++) {
            if (ff_vals[fi] == ly->ff) { ffi = fi; break; }
        }
        if (ffi < 0) {
            if (n_ff_vals >= 4) {
                fprintf(stderr, "tripi-build-tnpu: too many distinct FF widths (>4)\n");
                goto fail_g4;
            }
            ffi = n_ff_vals++;
            ff_vals[ffi] = ly->ff;
        }
        ly->ff_idx = ffi;
        if (ly->ff > max_ff) max_ff = ly->ff;
        if (ly->ff > max_k)  max_k  = ly->ff;

        char lkey[16];
        snprintf(lkey, sizeof(lkey), "%d", l);
        const TriPiJson *lfmt_obj = layers_obj ? tripi_json_get(layers_obj, lkey) : NULL;

        const char *lnames[6] = { ly->own ? "qkv" : "q", "o", "gu", "dn", "pg", "pp" };
        int kr = (ly->vsame ? 1 : 2) * NKV * ly->hd;
        int ng_q = (NH * ly->hd + 47) / 48;
        int ngs[6] = {
            ly->own ? (ly->goff_kv + (kr + 47) / 48) : ng_q,
            (H + 47) / 48,
            (2 * ly->ff + 47) / 48,
            (H + 47) / 48,
            (PLE + 47) / 48,
            (H + 47) / 48,
        };
        int ks_dim[6] = { H, NH * ly->hd, H, ly->ff, H, PLE };

        for (int k = 0; k < 6; k++) {
            const char *fs = lfmt_obj ? tripi_json_get_str(lfmt_obj, lnames[k], def_fmt_s) : def_fmt_s;
            G4LinearSpec *ls = &ly->lin[k];
            if (parse_g4_fmt(fs, &ls->fmt, &ls->ks) != 0) {
                fprintf(stderr, "tripi-build-tnpu: bad fmt '%s' for L%d_%s\n", fs, l, lnames[k]);
                goto fail_g4;
            }
            fmt_used[ls->fmt] = true;
            ls->ng = ngs[k];
            ls->K  = ks_dim[k];
            if (ls->ng > max_layer_ng) max_layer_ng = ls->ng;
            if (ls->K  > max_k)        max_k        = ls->K;
            uint64_t wb = (uint64_t)ls->ng * (uint64_t)tripi_v3_gemm_b_group_bytes(ls->fmt, ls->ks, 3, ls->K / (4 * ls->ks));
            char rel[64], fullp[1024];
            snprintf(rel, sizeof(rel), "L%d_%s.bin", l, lnames[k]);
            snprintf(fullp, sizeof(fullp), "%s/%s", cache_dir, rel);
            struct stat st;
            if (stat(fullp, &st) != 0 || (uint64_t)st.st_size != wb) {
                fprintf(stderr, "tripi-build-tnpu: size mismatch %s (got %lld, want %llu for %s ng=%d K=%d)\n",
                        fullp, (stat(fullp, &st) == 0 ? (long long)st.st_size : -1LL),
                        (unsigned long long)wb, fs, ls->ng, ls->K);
                goto fail_g4;
            }
            ls->bid_w = tripi_v3_bundle_add_ext_buf(b, wb, TRIPI_V3_MM_STATIC, rel);
            if (ls->bid_w < 0) goto fail_g4;
        }
    }

    if (first_swa_own < 0 || first_glob_own < 0) {
        fprintf(stderr, "tripi-build-tnpu: expected both SWA and Global KV-owning layers (first_swa=%d first_glob=%d)\n",
                first_swa_own, first_glob_own);
        goto fail_g4;
    }
    int vsame_glob = (vsame_glob_cfg >= 0) ? (vsame_glob_cfg != 0 ? 1 : 0)
                                           : (layers[first_glob_own].vsame ? 1 : 0);

    /* Pack all small layer vectors into a single DMA buffer */
    if (g_src) { tripi_gguf_close(g_src); g_src = NULL; }
    int32_t bid_small = tripi_v3_bundle_add_buf(b, small_len, TRIPI_V3_MM_STATIC, 0, small_slab, small_len);
    free(small_slab); small_slab = NULL;
    if (bid_small < 0) goto fail_g4;

    /* Allocate persistent activation, PLE, bounded FP16 KV rings, RoPE (WBUF_PINNED), aux, and scratch buffers */
    uint64_t row_h_bytes = (uint64_t)max_phys_m * (uint64_t)H * 4ULL;
    int32_t bid_x_in    = tripi_v3_bundle_add_buf(b, row_h_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_h_out   = tripi_v3_bundle_add_buf(b, row_h_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_x_l14   = tripi_v3_bundle_add_buf(b, row_h_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_x1      = tripi_v3_bundle_add_buf(b, row_h_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_x2      = tripi_v3_bundle_add_buf(b, row_h_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_ple_in  = tripi_v3_bundle_add_buf(b, (uint64_t)NL * PLE_ROWS * PLE * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_ple_tok = tripi_v3_bundle_add_buf(b, (uint64_t)PLE_ROWS * NL * PLE * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    uint64_t posb_words = (uint64_t)TRIPI_NPU_G4_POSB_BIAS_DATA_OFF +
                          (GLOBAL_RING > 0 ? (uint64_t)GLOBAL_RING : 0ULL);
    int32_t bid_posb    = tripi_v3_bundle_add_buf(b, posb_words * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t pidx_init[64];
    for (int l = 0; l < NL; l++) pidx_init[l] = l * PLE_ROWS * PLE;
    int32_t bid_pidx_all = tripi_v3_bundle_add_buf(b, (size_t)NL * sizeof(int32_t), TRIPI_V3_MM_STATIC, 0, pidx_init, (size_t)NL * sizeof(int32_t));
    int32_t bid_head_out = tripi_v3_bundle_add_buf(b, 12ULL * 12ULL * 4ULL * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);

    int32_t bid_req_lines = -1, bid_ack_word = -1, iid_cpu_ack = -1, bid_d_cpu_ack = -1;
    if (split_mode) {
        bid_req_lines = tripi_v3_bundle_add_buf(b, 12ULL * 64ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        bid_ack_word  = tripi_v3_bundle_add_buf(b, 64ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        TriPiV3Image im_ack; uint8_t *db_ack = NULL; size_t dl_ack = 0;
        if (tripi_g4_emit_cpu_ack_cl(&im_ack, &db_ack, &dl_ack, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-build-tnpu: compile cpu_ack failed: %s\n", err);
            free(db_ack); goto fail_g4;
        }
        iid_cpu_ack   = tripi_v3_bundle_add_image(b, &im_ack, false);
        bid_d_cpu_ack = tripi_v3_bundle_add_buf(b, dl_ack, TRIPI_V3_MM_REUSE, 0, db_ack, dl_ack);
        tripi_v3_image_free(&im_ack); free(db_ack);
    }
    G4SplitCtx sctx = { split_mode, NL, bid_req_lines, bid_ack_word, iid_cpu_ack, bid_d_cpu_ack, &step_list };

    /* RoPE cos/sin tables in zero-CMA pinned WBUF+SLOT (populated at runtime by tripi_npu_g4_open) */
    int32_t bid_cs_local  = tripi_v3_bundle_add_buf(b, (uint64_t)TMAX_ROPE * (uint64_t)HD_SWA  * 4ULL,
                                                    TRIPI_V3_MM_STATIC, TRIPI_NPU_BFLAG_WBUF_PINNED, NULL, 0);
    int32_t bid_cs_global = tripi_v3_bundle_add_buf(b, (uint64_t)TMAX_ROPE * (uint64_t)HD_GLOB * 4ULL,
                                                    TRIPI_V3_MM_STATIC, TRIPI_NPU_BFLAG_WBUF_PINNED, NULL, 0);

    int32_t bid_kv_k[TRIPI_NPU_G4_MAX_KV_LAYERS], bid_kv_v[TRIPI_NPU_G4_MAX_KV_LAYERS];
    for (int i = 0; i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) { bid_kv_k[i] = -1; bid_kv_v[i] = -1; }
    for (int l = 0; l < own_lim; l++) {
        uint64_t kvb = layers[l].swa ? ((uint64_t)LOCAL_RING  * (uint64_t)NKV * (uint64_t)HD_SWA  * 2ULL)
                                     : ((uint64_t)GLOBAL_RING * (uint64_t)NKV * (uint64_t)HD_GLOB * 2ULL);
        bid_kv_k[l] = tripi_v3_bundle_add_buf(b, kvb, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        bid_kv_v[l] = tripi_v3_bundle_add_buf(b, kvb, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    }

    int32_t bid_aux[8], aux_layers[8];
    for (int i = 0; i < 8; i++) { bid_aux[i] = -1; aux_layers[i] = -1; }
    bool aux_has_last = false;
    for (int i = 0; i < eff_n_aux; i++) {
        aux_layers[i] = eff_aux_list[i];
        bid_aux[i]    = tripi_v3_bundle_add_buf(b, row_h_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
        if (aux_layers[i] == NL - 1) aux_has_last = true;
    }

    /* Shared GEMM / attention / norm scratch buffers sized across all geometries */
    uint64_t max_part_f = 0;
    for (int gi = 0; gi < n_geoms; gi++) {
        for (int hi = 0; hi < 2; hi++) {
            TriPiG4AttnCfg ac;
            if (tripi_g4_attn_cfg(NH, NKV, hi ? HD_GLOB : HD_SWA, geom_list[gi], &ac) != 0) goto fail_g4;
            if ((uint64_t)ac.part_floats > max_part_f) max_part_f = (uint64_t)ac.part_floats;
        }
    }
    int max_head_ng = ng_head;
    if (split_mode) {
        max_head_ng = 0;
        for (int m_h = 1; m_h <= 12; m_h++) {
            int hn = 0, hg = 0, hc = 0;
            g4_default_head_split(head_fmt, m_h, vocab, &hn, &hg, &hc);
            int ng_h = (hn + 47) / 48;
            if (ng_h > max_head_ng) max_head_ng = ng_h;
        }
    }
    uint64_t ct_head_bytes  = (uint64_t)max_head_ng * 2ULL * 576ULL * 4ULL;
    uint64_t ct_layer_bytes = (uint64_t)max_layer_ng * (uint64_t)max_nrb * 576ULL * 4ULL;
    uint64_t ct_big_bytes   = (ct_head_bytes > ct_layer_bytes) ? ct_head_bytes : ct_layer_bytes;
    uint64_t a_big_bytes    = (uint64_t)(max_k / 128) * (uint64_t)(max_nrb > 2 ? max_nrb : 2) * 3072ULL;
    int32_t bid_ct_big  = tripi_v3_bundle_add_buf(b, ct_big_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_a_big   = tripi_v3_bundle_add_buf(b, a_big_bytes,  TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_q_rows  = tripi_v3_bundle_add_buf(b, (uint64_t)max_phys_m * (uint64_t)(NH * HD_GLOB) * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_kv_rows = tripi_v3_bundle_add_buf(b, (uint64_t)max_phys_m * (uint64_t)(2 * NKV * HD_GLOB) * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_o_rows  = tripi_v3_bundle_add_buf(b, (uint64_t)max_phys_m * (uint64_t)(NH * HD_GLOB) * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_ga_part = tripi_v3_bundle_add_buf(b, max_part_f * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_rms_rec = tripi_v3_bundle_add_buf(b, (uint64_t)max_phys_m * 16ULL * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_pn_ss   = tripi_v3_bundle_add_buf(b, (uint64_t)max_nrb * 12ULL * 16ULL * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);

    TriPiG4GraphDesc graphs[TRIPI_NPU_MAX_GEOMS * 6];
    uint32_t n_graphs = 0;

    bool ks8_used  = fmt_used[TRIPI_V3_GEMM_Q8];
    bool ks32_used = (fmt_used[TRIPI_V3_GEMM_Q4M] || fmt_used[TRIPI_V3_GEMM_Q4T] || fmt_used[TRIPI_V3_GEMM_TERN]);
    bool emit_v4   = (own_lim > 16 || NL != 35 || H != 1536 || PLE != 256 ||
                      NH != 8 || NKV != 1 || FF != 6144 || ff_double_wide != 1 ||
                      own_lim != 15 || swa_stride != 5 || kv_src_swa != 13 ||
                      kv_src_glob != 14 || vsame_glob != 1 || W_SWA != 512 ||
                      HD_SWA != 256 || HD_GLOB != 512 ||
                      final_logit_softcap < 29.999f || final_logit_softcap > 30.001f);

    fprintf(stderr, "[tripi-build-tnpu] Building %s Gemma-4 %dL(own=%d) H=%d FF=%d(dw=%d) NH=%d NKV=%d (%s, split=%d, %d geoms, %d aux, head=%s, ple=%s)...\n",
            emit_v4 ? "TNPU0004" : "TNPU0003", NL, own_lim, H, FF, ff_double_wide, NH, NKV,
            cache_dir, split_mode ? 1 : 0, n_geoms, eff_n_aux, head_fmt_s, ple_fmt_s);

    int hdr_head_n_npu = vocab;
    if (split_mode) {
        int hn = 0, hg = 0, hc = 0;
        g4_default_head_split(head_fmt, 1, vocab, &hn, &hg, &hc);
        hdr_head_n_npu = hn;
    }

    int kr_swa = (layers[first_swa_own].vsame  ? 1 : 2) * NKV * HD_SWA;
    int kr_glo = (layers[first_glob_own].vsame ? 1 : 2) * NKV * HD_GLOB;

    const bool g4_small_m_opt = tripi_tnpu_small_m_enabled();
    for (int gi = 0; gi < n_geoms; gi++) {
        int m = geom_list[gi];
        TriPiTnpuGeomPlan gp;
        if (!((m >= 1 && m <= 12) || m == 24 || m == 48) ||
            tripi_tnpu_select_geom_plan(m, g4_small_m_opt, &gp) != 0) {
            fprintf(stderr, "tripi-build-tnpu: unsupported Gemma-4 geom M=%d\n", m);
            goto fail_g4;
        }
        int nrb      = gp.nrb;
        int phys_m   = gp.phys_m;
        int rows_arg = gp.rows_g;
        uint64_t cs_bytes = gp.cs_bytes;

        G4GeomKernels gk;
        memset(&gk, 0xFF, sizeof(gk));

        /* Compile only the GEMM formats actually referenced by this cache */
        for (int f = 0; f < 4; f++) {
            if (!fmt_used[f]) continue;
            int ks = (f == TRIPI_V3_GEMM_Q8) ? 8 : 32;
            TriPiV3Image img; uint8_t *db = NULL; size_t dl = 0;
            if (tripi_v3_build_gemm_gs((TriPiV3GemmFmt)f, ks, 3, nrb, rows_arg, (uint32_t)cs_bytes, true, &img, err, sizeof(err)) != 0 ||
                tripi_v3_gemm_gs_descs((TriPiV3GemmFmt)f, ks, 3, rows_arg, true, &db, &dl) != 0) {
                fprintf(stderr, "tripi-build-tnpu: gemm fmt=%d M=%d failed: %s\n", f, m, err);
                free(db); goto fail_g4;
            }
            gk.iid_gemm[f]   = tripi_v3_bundle_add_image(b, &img, false);
            gk.bid_d_gemm[f] = tripi_v3_bundle_add_buf(b, dl, TRIPI_V3_MM_REUSE, 0, db, dl);
            tripi_v3_image_free(&img); free(db);
        }

        /* Compile OpenCL C elementwise / attention / PLE / head kernels for geometry m */
        #define REG_CL_DESC(expr, iid_dst, bid_dst) do { \
            TriPiV3Image _im; uint8_t *_db = NULL; size_t _dl = 0; \
            if ((expr) != 0) { fprintf(stderr, "tripi-build-tnpu: compile M=%d failed (%s): %s\n", m, #iid_dst, err); free(_db); goto fail_g4; } \
            (iid_dst) = tripi_v3_bundle_add_image(b, &_im, false); \
            (bid_dst) = tripi_v3_bundle_add_buf(b, _dl, TRIPI_V3_MM_REUSE, 0, _db, _dl); \
            tripi_v3_image_free(&_im); free(_db); \
        } while (0)

        REG_CL_DESC(tripi_g4_emit_rms_rec_cl(H, m, EPS, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_rec_h, gk.bid_d_rms_rec_h);
        if (m <= 12) {
            REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(H, m, nrb, 32, true,  split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_norm_h[0], gk.bid_d_rms_norm_h[0]);
            REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(H, m, nrb, 32, false, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_raw_h[0],  gk.bid_d_rms_raw_h[0]);
            REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(NH * HD_SWA,  m, nrb, 32, false, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_raw_o[0][0], gk.bid_d_rms_raw_o[0][0]);
            REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(NH * HD_GLOB, m, nrb, 32, false, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_raw_o[1][0], gk.bid_d_rms_raw_o[1][0]);
            for (int ffi = 0; ffi < n_ff_vals; ffi++) {
                REG_CL_DESC(tripi_g4_emit_geglu_ex_cl(ff_vals[ffi], nrb, m, 32, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_geglu[ffi][0], gk.bid_d_geglu[ffi][0]);
            }
            REG_CL_DESC(tripi_g4_emit_gmul_ex_cl(PLE, nrb, m, 32, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_gmul[0], gk.bid_d_gmul[0]);
            if (split_mode) {
                REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(H, m, nrb, 32, true, false, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_norm_h_head, gk.bid_d_rms_norm_h_head);
            } else {
                gk.iid_rms_norm_h_head = gk.iid_rms_norm_h[0];
                gk.bid_d_rms_norm_h_head = gk.bid_d_rms_norm_h[0];
            }
        } else {
            for (int ki = 0; ki < 2; ki++) {
                if (ki == 0 && !ks8_used)  continue;
                if (ki == 1 && !ks32_used) continue;
                int ks = (ki == 0) ? 8 : 32;
                REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(H, m, nrb, ks, true,  split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_norm_h[ki], gk.bid_d_rms_norm_h[ki]);
                REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(H, m, nrb, ks, false, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_raw_h[ki],  gk.bid_d_rms_raw_h[ki]);
                REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(NH * HD_SWA,  m, nrb, ks, false, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_raw_o[0][ki], gk.bid_d_rms_raw_o[0][ki]);
                REG_CL_DESC(tripi_g4_emit_rms_a32f_ex_cl(NH * HD_GLOB, m, nrb, ks, false, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_rms_raw_o[1][ki], gk.bid_d_rms_raw_o[1][ki]);
                for (int ffi = 0; ffi < n_ff_vals; ffi++) {
                    REG_CL_DESC(tripi_g4_emit_geglu_ex_cl(ff_vals[ffi], nrb, m, ks, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_geglu[ffi][ki], gk.bid_d_geglu[ffi][ki]);
                }
                REG_CL_DESC(tripi_g4_emit_gmul_ex_cl(PLE, nrb, m, ks, split_mode, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_gmul[ki], gk.bid_d_gmul[ki]);
            }
        }
        {
            TriPiV3Image im_ss, im_ap; uint8_t *db = NULL; size_t dl = 0;
            if (tripi_g4_emit_pnres_cl(H, nrb, m, EPS, &im_ss, &im_ap, &db, &dl, err, sizeof(err)) != 0) {
                fprintf(stderr, "tripi-build-tnpu: compile pnres M=%d failed: %s\n", m, err); free(db); goto fail_g4;
            }
            gk.iid_pnss    = tripi_v3_bundle_add_image(b, &im_ss, false);
            gk.iid_pnap    = tripi_v3_bundle_add_image(b, &im_ap, false);
            gk.bid_d_pnres = tripi_v3_bundle_add_buf(b, dl, TRIPI_V3_MM_REUSE, 0, db, dl);
            tripi_v3_image_free(&im_ss); tripi_v3_image_free(&im_ap); free(db);
        }
        REG_CL_DESC(tripi_g4_emit_ple_mix_cl(NL, PLE, H, nrb, EPS, m, PLE_ROWS, NL,          &_im, &_db, &_dl, err, sizeof(err)), gk.iid_ple_mix,    gk.bid_d_ple_mix);
        REG_CL_DESC(tripi_g4_emit_ple_mix_cl(NL, PLE, H, nrb, EPS, m, PLE_ROWS, own_lim - 1, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_ple_mix_kv, gk.bid_d_ple_mix_kv);
        REG_CL_DESC(tripi_g4_emit_rows32d_cl(NH * HD_SWA,  nrb, m, 0,  &_im, &_db, &_dl, err, sizeof(err)), gk.iid_un_q[0],  gk.bid_d_un_q[0]);
        REG_CL_DESC(tripi_g4_emit_rows32d_cl(NH * HD_GLOB, nrb, m, 0,  &_im, &_db, &_dl, err, sizeof(err)), gk.iid_un_q[1],  gk.bid_d_un_q[1]);
        REG_CL_DESC(tripi_g4_emit_rows32d_cl(kr_swa, nrb, m, layers[first_swa_own].goff_kv,  &_im, &_db, &_dl, err, sizeof(err)), gk.iid_un_kv[0], gk.bid_d_un_kv[0]);
        REG_CL_DESC(tripi_g4_emit_rows32d_cl(kr_glo, nrb, m, layers[first_glob_own].goff_kv, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_un_kv[1], gk.bid_d_un_kv[1]);
        REG_CL_DESC(tripi_g4_emit_gattn_kvd_f16_cl(NKV, HD_SWA,  EPS, m, kr_swa, layers[first_swa_own].vsame,  LOCAL_RING,  0,           &_im, &_db, &_dl, err, sizeof(err)), gk.iid_kvd[0], gk.bid_d_kvd[0]);
        REG_CL_DESC(tripi_g4_emit_gattn_kvd_f16_cl(NKV, HD_GLOB, EPS, m, kr_glo, layers[first_glob_own].vsame, GLOBAL_RING, GLOBAL_SINK, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_kvd[1], gk.bid_d_kvd[1]);
        REG_CL_DESC(tripi_g4_emit_gattn_part_f16_cl(NH, NKV, HD_SWA,  EPS, m, NH * HD_SWA,  W_SWA,      LOCAL_RING,  0,           &_im, &_db, &_dl, err, sizeof(err)), gk.iid_part[0], gk.bid_d_part[0]);
        REG_CL_DESC(tripi_g4_emit_gattn_part_f16_cl(NH, NKV, HD_GLOB, EPS, m, NH * HD_GLOB, GLOBAL_WIN, GLOBAL_RING, GLOBAL_SINK, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_part[1], gk.bid_d_part[1]);
        REG_CL_DESC(tripi_g4_emit_gattn_comb_f16_cl(NH, NKV, HD_SWA,  m, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_comb[0], gk.bid_d_comb[0]);
        REG_CL_DESC(tripi_g4_emit_gattn_comb_f16_cl(NH, NKV, HD_GLOB, m, &_im, &_db, &_dl, err, sizeof(err)), gk.iid_comb[1], gk.bid_d_comb[1]);
        #undef REG_CL_DESC

        if (aux_has_last) {
            TriPiV3Image im_cp;
            if (tripi_g4_emit_copy_f32_cl(m * H, &im_cp, err, sizeof(err)) != 0) {
                fprintf(stderr, "tripi-build-tnpu: copy_f32 M=%d failed: %s\n", m, err); goto fail_g4;
            }
            gk.iid_copy_h = tripi_v3_bundle_add_image(b, &im_cp, false);
            tripi_v3_image_free(&im_cp);
        }

        int head_npu_m = vocab, head_gpu_m = 0, head_cpu_m = 0;
        if (m <= 12) {
            if (split_mode) g4_default_head_split(head_fmt, m, vocab, &head_npu_m, &head_gpu_m, &head_cpu_m);
            TriPiV3Image im_ht;
            if (tripi_g4_emit_head_top_cl(head_npu_m, nrb, m, &im_ht, err, sizeof(err)) != 0) {
                fprintf(stderr, "tripi-build-tnpu: head_top M=%d failed: %s\n", m, err); goto fail_g4;
            }
            gk.iid_head_top = tripi_v3_bundle_add_image(b, &im_ht, false);
            tripi_v3_image_free(&im_ht);
        }

        /* Graph A1 & A2: PLE (full NL) and PLE_KV (truncated own_lim-1 layers for KV-only prefill) */
        for (int ple_kv = 0; ple_kv < 2; ple_kv++) {
            uint32_t s_first = step_list.n;
            tripi_v3_bundle_chain_begin(b);
            int ki_ple = (m <= 12) ? 0 : ((ple_ks == 8) ? 0 : 1);
            if (split_mode) {
                TriPiV3Arg a_rx[6] = {
                    tripi_v3_arg_buf((uint32_t)bid_a_big, 0),
                    tripi_v3_arg_buf((uint32_t)bid_x_in, 0),
                    tripi_v3_arg_buf((uint32_t)gk.bid_d_rms_raw_h[ki_ple], 0),
                    tripi_v3_arg_buf((uint32_t)bid_req_lines, 0),
                    tripi_v3_arg_buf((uint32_t)bid_d_cpu_ack, 0),
                    tripi_v3_arg_u32(0),
                };
                if (tripi_v3_bundle_chain_add_cl(b, gk.iid_rms_raw_h[ki_ple], 12, a_rx, 6, 5, NULL, NULL) < 0) goto fail_g4;
            } else {
                TriPiV3Arg a_rx[4] = {
                    tripi_v3_arg_buf((uint32_t)bid_a_big, 0),
                    tripi_v3_arg_buf((uint32_t)bid_x_in, 0),
                    tripi_v3_arg_buf((uint32_t)gk.bid_d_rms_raw_h[ki_ple], 0),
                    tripi_v3_arg_u32(0),
                };
                if (tripi_v3_bundle_chain_add_cl(b, gk.iid_rms_raw_h[ki_ple], 12, a_rx, 4, 3, NULL, NULL) < 0) goto fail_g4;
            }
            G4LinearSpec ple_ls = { ple_fmt, ple_ks, ng_ple, ple_k, bid_w_ple };
            int ng_ple_eff = ple_kv ? (((own_lim - 1) * PLE + 47) / 48) : ng_ple;
            if (g4_emit_split_gemm(b, &gk, &sctx, &ple_ls, -1, 6, false, nrb, m, ng_ple_eff, false, 0, bid_a_big, bid_ct_big) != 0) goto fail_g4;

            TriPiV3Arg a_pm[6] = {
                tripi_v3_arg_buf((uint32_t)bid_ple_in, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct_big, 0),
                tripi_v3_arg_buf((uint32_t)bid_ple_tok, 0),
                tripi_v3_arg_buf((uint32_t)bid_small, off_ple_norm),
                tripi_v3_arg_buf((uint32_t)(ple_kv ? gk.bid_d_ple_mix_kv : gk.bid_d_ple_mix), 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, ple_kv ? gk.iid_ple_mix_kv : gk.iid_ple_mix, 12, a_pm, 6, 5, NULL, NULL) < 0) goto fail_g4;
            int32_t j_ple = tripi_v3_bundle_chain_end(b);
            if (j_ple < 0) goto fail_g4;
            graphs[n_graphs++] = (TriPiG4GraphDesc){
                ple_kv ? TRIPI_G4_GRAPH_PLE_KV : TRIPI_G4_GRAPH_PLE, m, phys_m, nrb,
                (uint32_t)j_ple, 1, 0, 0, s_first, step_list.n - s_first
            };
        }

        /* Graph B: FULL (single fused NL-layer TCB chain; always terminates in bid_h_out for odd or even NL!) */
        {
            uint32_t j_first = tripi_v3_bundle_n_jobs(b);
            uint32_t s_first = step_list.n;
            tripi_v3_bundle_chain_begin(b);
            int32_t cur_x = bid_x_in;
            for (int l = 0; l < NL; l++) {
                int cur_aux = -1;
                for (int ai = 0; ai < eff_n_aux; ai++) {
                    if (aux_layers[ai] == l) cur_aux = ai;
                }
                int32_t xi = cur_x;
                int32_t xo;
                if (l == NL - 1)      xo = bid_h_out;
                else if (cur_aux >= 0) xo = bid_aux[cur_aux];
                else                  xo = (xi == bid_x_in) ? bid_h_out : bid_x_in;
                int src = layers[l].kv_src;
                int32_t cs = layers[l].swa ? bid_cs_local : bid_cs_global;
                if (g4_emit_layer_ops(b, &gk, &sctx, &layers[l], m, nrb, xi, xo, bid_x1, bid_x2, bid_small,
                                      bid_kv_k[src], bid_kv_v[src], cs, bid_posb, bid_ple_in,
                                      bid_pidx_all, l, bid_ct_big, bid_a_big, bid_q_rows, bid_kv_rows,
                                      bid_o_rows, bid_ga_part, bid_rms_rec, bid_pn_ss, false, false) != 0) goto fail_g4;
                if (l == NL - 1 && cur_aux >= 0) {
                    TriPiV3Arg a_cp[3] = {
                        tripi_v3_arg_buf((uint32_t)bid_aux[cur_aux], 0),
                        tripi_v3_arg_buf((uint32_t)bid_h_out, 0),
                        tripi_v3_arg_u32(0),
                    };
                    if (tripi_v3_bundle_chain_add_cl(b, gk.iid_copy_h, 12, a_cp, 3, 2, NULL, NULL) < 0) goto fail_g4;
                }
                cur_x = xo;
            }
            if (tripi_v3_bundle_chain_end(b) < 0) goto fail_g4;
            graphs[n_graphs++] = (TriPiG4GraphDesc){ TRIPI_G4_GRAPH_FULL_35L, m, phys_m, nrb, j_first, 1, 0, 0, s_first, step_list.n - s_first };
        }

        /* Graph C: KV_ONLY (L0..own_lim-2 full -> L(own_lim-2) writes bid_x_l14 -> L(own_lim-1) KV-write-only!) */
        {
            uint32_t j_first = tripi_v3_bundle_n_jobs(b);
            uint32_t s_first = step_list.n;
            tripi_v3_bundle_chain_begin(b);
            int32_t cur_x = bid_x_in;
            for (int l = 0; l < own_lim; l++) {
                int32_t xi = cur_x;
                int32_t xo;
                if (l == own_lim - 2)      xo = bid_x_l14;
                else if (l == own_lim - 1) xo = bid_h_out; /* unused: kv_write_only=true */
                else                       xo = (xi == bid_x_in) ? bid_h_out : bid_x_in;
                int src = layers[l].kv_src;
                int32_t cs = layers[l].swa ? bid_cs_local : bid_cs_global;
                if (g4_emit_layer_ops(b, &gk, &sctx, &layers[l], m, nrb, xi, xo, bid_x1, bid_x2, bid_small,
                                      bid_kv_k[src], bid_kv_v[src], cs, bid_posb, bid_ple_in,
                                      bid_pidx_all, l, bid_ct_big, bid_a_big, bid_q_rows, bid_kv_rows,
                                      bid_o_rows, bid_ga_part, bid_rms_rec, bid_pn_ss, (l == own_lim - 1), false) != 0) goto fail_g4;
                cur_x = xo;
            }
            if (tripi_v3_bundle_chain_end(b) < 0) goto fail_g4;
            graphs[n_graphs++] = (TriPiG4GraphDesc){ TRIPI_G4_GRAPH_KV_ONLY_15L, m, phys_m, nrb, j_first, 1, 0, 0, s_first, step_list.n - s_first };
        }

        /* Graph D: CONT (M==1: L(own_lim-1) post-KV reading bid_x_in + L(own_lim)..L(NL-1) -> bid_h_out) */
        if (m == 1) {
            uint32_t j_first = tripi_v3_bundle_n_jobs(b);
            uint32_t s_first = step_list.n;
            tripi_v3_bundle_chain_begin(b);
            int32_t cur_x = bid_x_in;
            for (int l = own_lim - 1; l < NL; l++) {
                int32_t xi = cur_x;
                int32_t xo = (l == NL - 1) ? bid_h_out : ((xi == bid_x_in) ? bid_h_out : bid_x_in);
                int src = layers[l].kv_src;
                int32_t cs = layers[l].swa ? bid_cs_local : bid_cs_global;
                if (g4_emit_layer_ops(b, &gk, &sctx, &layers[l], m, nrb, xi, xo, bid_x1, bid_x2, bid_small,
                                      bid_kv_k[src], bid_kv_v[src], cs, bid_posb, bid_ple_in,
                                      bid_pidx_all, l, bid_ct_big, bid_a_big, bid_q_rows, bid_kv_rows,
                                      bid_o_rows, bid_ga_part, bid_rms_rec, bid_pn_ss, false, (l == own_lim - 1)) != 0) goto fail_g4;
                cur_x = xo;
            }
            if (tripi_v3_bundle_chain_end(b) < 0) goto fail_g4;
            graphs[n_graphs++] = (TriPiG4GraphDesc){ TRIPI_G4_GRAPH_CONT_L14_34, m, phys_m, nrb, j_first, 1, 0, 0, s_first, step_list.n - s_first };
        }

        /* Graph E: HEAD (M <= 12 only: rms(h_out, output_norm) -> gemm(head[0..head_npu_m)) -> head_top) */
        if (m <= 12) {
            uint32_t s_first = step_list.n;
            int ng_head_m = (head_npu_m + 47) / 48;
            tripi_v3_bundle_chain_begin(b);
            TriPiV3Arg a_rc[4] = {
                tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
                tripi_v3_arg_buf((uint32_t)bid_h_out, 0),
                tripi_v3_arg_buf((uint32_t)gk.bid_d_rms_rec_h, 0),
                tripi_v3_arg_u32(0),
            };
            TriPiV3Arg a_nr[6] = {
                tripi_v3_arg_buf((uint32_t)bid_a_big, 0),
                tripi_v3_arg_buf((uint32_t)bid_h_out, 0),
                tripi_v3_arg_buf((uint32_t)bid_small, off_out_norm),
                tripi_v3_arg_buf((uint32_t)bid_rms_rec, 0),
                tripi_v3_arg_buf((uint32_t)gk.bid_d_rms_norm_h_head, 0),
                tripi_v3_arg_u32(0),
            };
            TriPiV3Arg a_ht[3] = {
                tripi_v3_arg_buf((uint32_t)bid_head_out, 0),
                tripi_v3_arg_buf((uint32_t)bid_ct_big, 0),
                tripi_v3_arg_u32(0),
            };
            if (tripi_v3_bundle_chain_add_cl(b, gk.iid_rms_rec_h,       12, a_rc, 4, 3, NULL, NULL) < 0 ||
                tripi_v3_bundle_chain_add_cl(b, gk.iid_rms_norm_h_head, 12, a_nr, 6, 5, NULL, NULL) < 0 ||
                tripi_v3_bundle_chain_add_gemm_gs(b, gk.iid_gemm[head_fmt], gk.bid_d_gemm[head_fmt],
                                                  head_fmt, head_ks, 3, nrb, head_k / (4 * head_ks), ng_head_m, m,
                                                  tripi_v3_arg_buf((uint32_t)bid_a_big, 0),
                                                  tripi_v3_arg_buf((uint32_t)bid_w_head, 0),
                                                  tripi_v3_arg_buf((uint32_t)bid_ct_big, 0)) != 0 ||
                tripi_v3_bundle_chain_add_cl(b, gk.iid_head_top,        12, a_ht, 3, 2, NULL, NULL) < 0) goto fail_g4;
            int32_t j_hd = tripi_v3_bundle_chain_end(b);
            if (j_hd < 0) goto fail_g4;
            if (split_mode) {
                TriPiG4ChainStepDesc hdesc;
                memset(&hdesc, 0, sizeof(hdesc));
                hdesc.layer  = -1;
                hdesc.kind   = 7; /* HEAD split metadata */
                hdesc.fmt    = g4_cpu_fmt_of(head_fmt);
                hdesc.K      = head_k;
                hdesc.n0     = head_npu_m;
                hdesc.N_cpu  = head_cpu_m;
                hdesc.M      = m;
                hdesc.gpu_n0 = head_npu_m;
                hdesc.gpu_N  = head_gpu_m;
                if (g4_steps_push(&step_list, &hdesc) != 0) goto fail_g4;
            }
            graphs[n_graphs++] = (TriPiG4GraphDesc){ TRIPI_G4_GRAPH_HEAD, m, phys_m, nrb, (uint32_t)j_hd, 1, 0, 0, s_first, step_list.n - s_first };
        }
        fprintf(stderr, "  compiled Gemma-4 M=%d (PLE + PLE_KV + FULL_%dL + KV_ONLY_%dL%s%s)\n",
                m, NL, own_lim, (m == 1) ? " + CONT" : "", (m <= 12) ? " + HEAD" : "");
    }

    if (tripi_v3_bundle_finalize_gm(b) != 0) {
        fprintf(stderr, "tripi-build-tnpu: finalize_gm failed\n");
        goto fail_g4;
    }

    uint64_t pay_len = 0;
    const uint8_t *pay = tripi_v3_bundle_payload(b, &pay_len);
    uint32_t n_bufs   = tripi_v3_bundle_n_bufs(b);
    uint32_t n_relocs = tripi_v3_bundle_n_relocs(b);
    uint32_t n_jobs   = tripi_v3_bundle_n_jobs(b);

    size_t hdr_sz = emit_v4 ? sizeof(TriPiG4BundleHeaderV4) : sizeof(TriPiG4BundleHeader);
    uint64_t off = align_up_u64((uint64_t)hdr_sz, 16ULL);
    uint64_t off_bufs        = off; off = align_up_u64(off + (uint64_t)n_bufs       * sizeof(TriPiNpuBufDesc),     16ULL);
    uint64_t off_relocs      = off; off = align_up_u64(off + (uint64_t)n_relocs     * sizeof(TriPiNpuReloc),       16ULL);
    uint64_t off_graphs      = off; off = align_up_u64(off + (uint64_t)n_graphs     * sizeof(TriPiG4GraphDesc),    16ULL);
    uint64_t off_jobs        = off; off = align_up_u64(off + (uint64_t)n_jobs       * sizeof(TriPiNpuJobDesc),     16ULL);
    uint64_t off_patches     = off;
    uint64_t off_chain_steps = off; off = align_up_u64(off + (uint64_t)step_list.n  * sizeof(TriPiG4ChainStepDesc), 16ULL);
    uint64_t off_payload     = off;

    TriPiG4BundleHeader hdr3;
    TriPiG4BundleHeaderV4 hdr4;
    memset(&hdr3, 0, sizeof(hdr3));
    memset(&hdr4, 0, sizeof(hdr4));
    if (emit_v4) {
        memcpy(hdr4.magic, TRIPI_NPU_G4_V4_MAGIC, 8);
        hdr4.version             = 1u;
        hdr4.header_bytes        = (uint32_t)sizeof(hdr4);
        hdr4.nl                  = NL;
        hdr4.H                   = H;
        hdr4.PLE                 = PLE;
        hdr4.vocab               = vocab;
        hdr4.kv_is_f16           = 1;
        hdr4.global_kv_window    = GLOBAL_WIN;
        hdr4.global_kv_sinks     = GLOBAL_SINK;
        hdr4.local_kv_ring       = LOCAL_RING;
        hdr4.global_kv_ring      = GLOBAL_RING;
        hdr4.n_kv_layers         = own_lim;
        hdr4.n_aux_layers        = eff_n_aux;
        hdr4.NH                  = NH;
        hdr4.NKV                 = NKV;
        hdr4.FF                  = FF;
        hdr4.ff_double_wide      = ff_double_wide;
        hdr4.own_lim             = own_lim;
        hdr4.swa_stride          = swa_stride;
        hdr4.kv_src_swa          = kv_src_swa;
        hdr4.kv_src_glob         = kv_src_glob;
        hdr4.vsame_glob          = vsame_glob;
        hdr4.w_swa               = W_SWA;
        hdr4.hd_swa              = HD_SWA;
        hdr4.hd_glob             = HD_GLOB;
        hdr4.max_ctx             = max_ctx;
        hdr4.final_logit_softcap = final_logit_softcap;
        hdr4.swa_mask            = swa_mask;
        hdr4.n_bufs              = n_bufs;
        hdr4.n_relocs            = n_relocs;
        hdr4.n_graphs            = n_graphs;
        hdr4.n_jobs              = n_jobs;
        hdr4.n_patches           = 0;
        hdr4.n_chain_steps       = step_list.n;
        hdr4.bid_gm              = tripi_v3_bundle_gm_bid(b);
        hdr4.bid_x_in            = bid_x_in;
        hdr4.bid_ple_in          = bid_ple_in;
        hdr4.bid_h_out           = bid_h_out;
        hdr4.bid_x_l14           = bid_x_l14;
        hdr4.bid_req_lines       = bid_req_lines;
        hdr4.bid_ack_word        = bid_ack_word;
        hdr4.bid_head_out        = bid_head_out;
        for (int i = 0; i < TRIPI_NPU_G4_MAX_KV_LAYERS; i++) {
            hdr4.bid_kv_k[i] = bid_kv_k[i];
            hdr4.bid_kv_v[i] = bid_kv_v[i];
        }
        for (int i = 0; i < 8; i++) {
            hdr4.bid_aux[i]    = bid_aux[i];
            hdr4.aux_layers[i] = aux_layers[i];
        }
        hdr4.gm_text_pages     = tripi_v3_bundle_gm_text_pages(b);
        hdr4.preload_tcb_bid   = tripi_v3_bundle_preload_tcb_bid(b);
        hdr4.preload_tcb_off   = tripi_v3_bundle_preload_tcb_off(b);
        hdr4.preload_ntasks    = tripi_v3_bundle_preload_ntasks(b);
        hdr4.off_bufs          = off_bufs;
        hdr4.off_relocs        = off_relocs;
        hdr4.off_graphs        = off_graphs;
        hdr4.off_jobs          = off_jobs;
        hdr4.off_patches       = off_patches;
        hdr4.off_chain_steps   = off_chain_steps;
        hdr4.off_payload       = off_payload;
        hdr4.bid_posb          = bid_posb;
        hdr4.bid_ple_tok       = bid_ple_tok;
        hdr4.bid_cs_local      = bid_cs_local;
        hdr4.bid_cs_global     = bid_cs_global;
        hdr4.tmax_rope         = TMAX_ROPE;
        hdr4.head_n_npu        = hdr_head_n_npu;
        hdr4.rope_theta_local  = rope_theta_local;
        hdr4.rope_theta_global = rope_theta_global;
    } else {
        memcpy(hdr3.magic, TRIPI_NPU_G4_MAGIC, 8);
        hdr3.version           = 1u;
        hdr3.header_bytes      = (uint32_t)sizeof(hdr3);
        hdr3.nl                = NL;
        hdr3.H                 = H;
        hdr3.PLE               = PLE;
        hdr3.vocab             = vocab;
        hdr3.kv_is_f16         = 1;
        hdr3.global_kv_window  = GLOBAL_WIN;
        hdr3.global_kv_sinks   = GLOBAL_SINK;
        hdr3.local_kv_ring     = LOCAL_RING;
        hdr3.global_kv_ring    = GLOBAL_RING;
        hdr3.n_kv_layers       = own_lim;
        hdr3.n_aux_layers      = eff_n_aux;
        hdr3.n_bufs            = n_bufs;
        hdr3.n_relocs          = n_relocs;
        hdr3.n_graphs          = n_graphs;
        hdr3.n_jobs            = n_jobs;
        hdr3.n_patches         = 0;
        hdr3.n_chain_steps     = step_list.n;
        hdr3.bid_gm            = tripi_v3_bundle_gm_bid(b);
        hdr3.bid_x_in          = bid_x_in;
        hdr3.bid_ple_in        = bid_ple_in;
        hdr3.bid_h_out         = bid_h_out;
        hdr3.bid_x_l14         = bid_x_l14;
        hdr3.bid_req_lines     = bid_req_lines;
        hdr3.bid_ack_word      = bid_ack_word;
        hdr3.bid_head_out      = bid_head_out;
        for (int i = 0; i < 16; i++) {
            hdr3.bid_kv_k[i] = bid_kv_k[i];
            hdr3.bid_kv_v[i] = bid_kv_v[i];
        }
        for (int i = 0; i < 8; i++) {
            hdr3.bid_aux[i]    = bid_aux[i];
            hdr3.aux_layers[i] = aux_layers[i];
        }
        hdr3.gm_text_pages     = tripi_v3_bundle_gm_text_pages(b);
        hdr3.preload_tcb_bid   = tripi_v3_bundle_preload_tcb_bid(b);
        hdr3.preload_tcb_off   = tripi_v3_bundle_preload_tcb_off(b);
        hdr3.preload_ntasks    = tripi_v3_bundle_preload_ntasks(b);
        hdr3.off_bufs          = off_bufs;
        hdr3.off_relocs        = off_relocs;
        hdr3.off_graphs        = off_graphs;
        hdr3.off_jobs          = off_jobs;
        hdr3.off_patches       = off_patches;
        hdr3.off_chain_steps   = off_chain_steps;
        hdr3.off_payload       = off_payload;
        hdr3.bid_posb          = bid_posb;
        hdr3.bid_ple_tok       = bid_ple_tok;
        hdr3.bid_cs_local      = bid_cs_local;
        hdr3.bid_cs_global     = bid_cs_global;
        hdr3.tmax_rope         = TMAX_ROPE;
        hdr3.head_n_npu        = hdr_head_n_npu;
        hdr3.rope_theta_local  = rope_theta_local;
        hdr3.rope_theta_global = rope_theta_global;
    }

    const char *bname = split_mode ? "tripi_gemma4_split.tnpu" : "tripi_gemma4.tnpu";
    char out_p[1024], tmp_p[1060];
    snprintf(out_p, sizeof(out_p), "%s/%s", cache_dir, bname);
    snprintf(tmp_p, sizeof(tmp_p), "%s.tmp.%ld", out_p, (long)getpid());
    int fd = open(tmp_p, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open"); goto fail_g4; }

    uint8_t pad16[16] = {0};
    uint64_t cur = 0;
    #define WR_SEC(ptr, sz, target_off) do { \
        if ((target_off) > cur) { if (write_all_fd(fd, pad16, (size_t)((target_off) - cur)) != 0) goto io_err_g4; cur = (target_off); } \
        if ((sz) > 0) { if (write_all_fd(fd, (ptr), (size_t)(sz)) != 0) goto io_err_g4; cur += (sz); } \
    } while (0)

    if (emit_v4) {
        if (write_all_fd(fd, &hdr4, sizeof(hdr4)) != 0) goto io_err_g4;
    } else {
        if (write_all_fd(fd, &hdr3, sizeof(hdr3)) != 0) goto io_err_g4;
    }
    cur = (uint64_t)hdr_sz;
    WR_SEC(tripi_v3_bundle_bufs(b),   (uint64_t)n_bufs      * sizeof(TriPiNpuBufDesc),     off_bufs);
    WR_SEC(tripi_v3_bundle_relocs(b), (uint64_t)n_relocs    * sizeof(TriPiNpuReloc),       off_relocs);
    WR_SEC(graphs,                    (uint64_t)n_graphs    * sizeof(TriPiG4GraphDesc),    off_graphs);
    WR_SEC(tripi_v3_bundle_jobs(b),   (uint64_t)n_jobs      * sizeof(TriPiNpuJobDesc),     off_jobs);
    WR_SEC(step_list.items,           (uint64_t)step_list.n * sizeof(TriPiG4ChainStepDesc), off_chain_steps);
    WR_SEC(pay,                       pay_len,                                             off_payload);
    #undef WR_SEC

    fsync(fd);
    close(fd);
    if (rename(tmp_p, out_p) != 0) { perror("rename"); unlink(tmp_p); goto fail_g4; }
    free(step_list.items);
    tripi_v3_bundle_destroy(b);
    tripi_json_free(root);

    TriPiG4BundleHeaderV4 vh;
    if (tripi_npu_g4_validate_file_v4(cache_dir, bname, &vh, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-build-tnpu: %s self-validation failed: %s\n",
                emit_v4 ? "TNPU0004" : "TNPU0003", err);
        return -1;
    }
    fprintf(stderr, "[tripi-build-tnpu] OK: wrote & validated %s (%s, %.2f MiB, bufs=%u, relocs=%u, graphs=%u, jobs=%u, steps=%u, gm_pages=%u)\n",
            out_p, emit_v4 ? "TNPU0004" : "TNPU0003", (double)cur / (1024.0 * 1024.0),
            vh.n_bufs, vh.n_relocs, vh.n_graphs, vh.n_jobs, vh.n_chain_steps, vh.gm_text_pages);
    return 0;

io_err_g4:
    perror("write");
    close(fd);
    unlink(tmp_p);
fail_g4:
    if (g_src) tripi_gguf_close(g_src);
    free(step_list.items);
    free(small_slab);
    if (b) tripi_v3_bundle_destroy(b);
    tripi_json_free(root);
    return -1;
}

/* ============================================================================
 * TNPU0001: MoE Routed-Expert Graph Bundle Builder (Qwen3/3.5/4, MiniCPM5)
 * ============================================================================ */
static int emit_moe_gather_a_cl(int H, int S, int rb,
                                TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                char *err, size_t err_cap) {
    int nsl = H / 128;
    int er  = 12 * rb;
    int ao  = 12 * 512; /* 6144 B; ao + 3072 = 9216 <= 32704 */
    TriPiV3DescSpec ds[2] = {
        { 512u,  0, 0, 0 },
        { 3072u, 0, 0, 0 },
    };
    if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 4096);
    sb_append_v3_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void moe_gather_a(__global half* restrict a, __global float* restrict h_in,\n"
        "                           __global int* restrict tok, __global int* restrict desc, const int core_id) {\n"
        "  for (int u = core_id; u < %d; u += 12) {\n"
        "    int s = u / %d, sl = (u / %d) %% %d, b = u %% %d;\n"
        "    int any_dma = 0;\n"
        "    for (int r = 0; r < 12; r++) {\n"
        "      int t = tok[s * %d + b * 12 + r];\n"
        "      if (t >= 0) {\n"
        "        DMA_FILL(0, DESC(desc, 0), r * 512, (int)(h_in + t * %d + sl * 128));\n"
        "        any_dma = 1;\n"
        "      } else {\n"
        "        __global float* R = LSF(r * 512);\n"
        "        for (int k = 0; k < 128; k += 8) *(__global float8*)(R + k) = BC(0.0f);\n"
        "      }\n"
        "    }\n"
        "    if (any_dma) DMA_WAIT(0);\n"
        "    __global half* A = LSH(%d);\n"
        "    for (int kk = 0; kk < 32; kk++) {\n"
        "      for (int i = 0; i < 3; i++) {\n"
        "        float4 q0 = *(__global float4*)(LSF((4 * i + 0) * 512) + 4 * kk);\n"
        "        float4 q1 = *(__global float4*)(LSF((4 * i + 1) * 512) + 4 * kk);\n"
        "        float4 q2 = *(__global float4*)(LSF((4 * i + 2) * 512) + 4 * kk);\n"
        "        float4 q3 = *(__global float4*)(LSF((4 * i + 3) * 512) + 4 * kk);\n"
        "        *(__global half16*)(A + (kk * 3 + i) * 16) = CVT16(F8(q0, q1), F8(q2, q3));\n"
        "      }\n"
        "    }\n"
        "    DMA_DRAIN(1, DESC(desc, 1), %d, (int)(a + ((s * %d + sl) * %d + b) * 1536));\n"
        "    DMA_WAIT(1);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        S * nsl * rb, nsl * rb, rb, nsl, rb, er, H, ao, ao, nsl, rb);

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

static int emit_moe_swiglu_d_cl(int S, int rb, int FF,
                                TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                char *err, size_t err_cap) {
    int ngh = (FF + 47) / 48;
    int nsl = FF / 128;
    int go  = 4 * 2304;
    int ao  = 2 * go; /* 18432 + 3072 = 21504 <= 32704 */
    TriPiV3DescSpec ds[3] = {
        { 3u * 2304u, 2304u, (uint32_t)(rb * 2304), 2304u },
        { 4u * 2304u, 2304u, (uint32_t)(rb * 2304), 2304u },
        { 3072u,      0,     0,                     0     },
    };
    if (tripi_v3_desc_slots(ds, 3, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 6144);
    sb_append_v3_prelude(&sb);
    sb_append_v3_exp_sw(&sb);
    tripi_v3_sb_puts(&sb,
        "#define CTILE(C, g0, col, i) ((C) + ((col) / 48 - (g0)) * 576 + (((col) % 48) / 16) * 192 + ((i) * 4 + ((col) % 16) / 4) * 16)\n");
    tripi_v3_sb_printf(&sb,
        "__kernel void moe_swiglu_d(__global half* restrict a, __global float* restrict ct,\n"
        "                           __global int* restrict desc, const int core_id) {\n"
        "  for (int u = core_id; u < %d; u += 12) {\n"
        "    int h = u / %d, sl = (u / %d) %% %d, b = u %% %d;\n"
        "    int g0 = (sl * 128) / 48, g1 = (sl * 128 + 127) / 48;\n"
        "    int d = (g1 - g0 == 3) ? 1 : 0;\n"
        "    DMA_FILL(0, DESC(desc, d), 0,  (int)(ct + ((h * %d + g0) * %d + b) * 576));\n"
        "    DMA_FILL(1, DESC(desc, d), %d, (int)(ct + ((%d + h * %d + g0) * %d + b) * 576));\n"
        "    DMA_WAIT(0); DMA_WAIT(1);\n"
        "    __global float* G = LSF(0); __global float* U = LSF(%d); __global half* A = LSH(%d);\n"
        "    for (int kk = 0; kk < 32; kk++) {\n"
        "      for (int i = 0; i < 3; i++) {\n"
        "        int col = sl * 128 + 4 * kk;\n"
        "        __global float* pg = CTILE(G, g0, col, i);\n"
        "        __global float* pu = CTILE(U, g0, col, i);\n"
        "        *(__global half16*)(A + (kk * 3 + i) * 16) =\n"
        "          CVT16(sw(*(__global float8*)pg, *(__global float8*)pu),\n"
        "                sw(*(__global float8*)(pg + 8), *(__global float8*)(pu + 8)));\n"
        "      }\n"
        "    }\n"
        "    DMA_DRAIN(2, DESC(desc, 2), %d, (int)(a + ((h * %d + sl) * %d + b) * 1536));\n"
        "    DMA_WAIT(2);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        S * nsl * rb, nsl * rb, rb, nsl, rb,
        ngh, rb, go, S * ngh, ngh, rb,
        go, ao, ao, nsl, rb);

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

static int emit_moe_slot_rows_cl(int S, int rb, int ng_dn, int H,
                                 TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                 char *err, size_t err_cap) {
    int er   = 12 * rb;
    int cb   = rb * 2304;
    int yo   = cb;
    int tail = (H % 48) ? (H % 48) : 48;
    if (yo + er * 192 > 32704) {
        snprintf(err, err_cap, "slot_rows LSRAM overflow (%d > 32704)", yo + er * 192);
        return -1;
    }
    TriPiV3DescSpec ds[3] = {
        { (uint32_t)cb,               0,                      0,                  0    },
        { (uint32_t)(er * 192),       192u,                   (uint32_t)(H * 4),  192u },
        { (uint32_t)(er * tail * 4),  (uint32_t)(tail * 4),   (uint32_t)(H * 4),  192u },
    };
    if (tripi_v3_desc_slots(ds, 3, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 4096);
    sb_append_v3_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void moe_slot_rows(__global float* restrict y, __global float* restrict ct,\n"
        "                            __global float* restrict wrow, __global int* restrict desc, const int core_id) {\n"
        "  for (int u = core_id; u < %d; u += 12) {\n"
        "    int s = u / %d, g = u %% %d;\n"
        "    DMA_FILL(0, DESC(desc, 0), 0, (int)(ct + (s * %d + g) * %d));\n"
        "    DMA_WAIT(0);\n"
        "    __global float* C = LSF(0); __global float* Y = LSF(%d);\n"
        "    for (int r = 0; r < %d; r++) {\n"
        "      float w = wrow[s * %d + r];\n"
        "      float4 wv = (float4){w, w, w, w};\n"
        "      int b = r / 12, rr = r %% 12;\n"
        "      for (int q = 0; q < 12; q++) {\n"
        "        int col = 4 * q;\n"
        "        *(__global float4*)(Y + r * 48 + col) =\n"
        "          wv * *(__global float4*)(C + b * 576 + (col / 16) * 192 + ((rr / 4) * 4 + (col %% 16) / 4) * 16 + (rr %% 4) * 4);\n"
        "      }\n"
        "    }\n"
        "    if (g == %d) DMA_DRAIN(1, DESC(desc, 2), %d, (int)(y + s * %d + g * 48));\n"
        "    else         DMA_DRAIN(1, DESC(desc, 1), %d, (int)(y + s * %d + g * 48));\n"
        "    DMA_WAIT(1);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        S * ng_dn, ng_dn, ng_dn, ng_dn, rb * 576, yo, er, er,
        ng_dn - 1, yo, er * H, yo, er * H);

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

static int emit_moe_rows_sum_delta_cl(int chunk_m, int npu_topk, int H,
                                      TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                      char *err, size_t err_cap) {
    int ch = 512;
    while (ch > 64 && ((H % ch) != 0 || npu_topk * ch * 4 > 32704)) ch /= 2;
    if ((H % ch) != 0 || npu_topk * ch * 4 > 32704 || (ch % 8) != 0) {
        snprintf(err, err_cap, "cannot fit rows_sum_delta LSRAM (H=%d topk=%d ch=%d)", H, npu_topk, ch);
        return -1;
    }
    int P = H / ch;
    TriPiV3DescSpec ds[1] = { { (uint32_t)(ch * 4), 0, 0, 0 } };
    if (tripi_v3_desc_slots(ds, 1, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 4096);
    sb_append_v3_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void moe_rows_sum_delta(__global float* restrict delta_out, __global float* restrict y,\n"
        "                                 __global int* restrict ent, __global int* restrict desc, const int core_id) {\n"
        "  for (int u = core_id; u < %d; u += 12) {\n"
        "    int t = u / %d, p = u %% %d;\n"
        "    for (int k = 0; k < %d; k++) {\n"
        "      if (k >= 2) DMA_WAIT(k & 1);\n"
        "      DMA_FILL(k & 1, DESC(desc, 0), k * %d, (int)(y + ent[t * %d + k] * %d + p * %d));\n"
        "    }\n"
        "    DMA_WAIT(0);\n"
        "%s"
        "    __global float* O = LSF(0);\n"
        "    for (int i = 0; i < %d; i += 8) {\n"
        "      float8 s = *(__global float8*)(O + i);\n"
        "      for (int k = 1; k < %d; k++) s += *(__global float8*)(LSF(k * %d) + i);\n"
        "      *(__global float8*)(O + i) = s;\n"
        "    }\n"
        "    DMA_DRAIN(3, DESC(desc, 0), 0, (int)(delta_out + t * %d + p * %d));\n"
        "    DMA_WAIT(3);\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        chunk_m * P, P, P, npu_topk, ch * 4, npu_topk, H, ch,
        (npu_topk >= 2) ? "    DMA_WAIT(1);\n" : "",
        ch, npu_topk, ch * 4, H, ch);

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

typedef struct {
    int nl, H, FF, NE, TOPK, split_e, chunk_m;
    int ladder[TRIPI_NPU_MAX_LADDER];
    int n_ladder;
} MoeBuildCfg;

static int build_moe_tnpu(const char *cache_dir, const char *out_override,
                          const MoeBuildCfg *cli_cfg, bool use_gm) {
    MoeBuildCfg cfg = *cli_cfg;
    TriPiJson *root = NULL;

    /* Load geometry from tripi_npu_manifest.json or meta.json when --cache is provided */
    if (cache_dir && cache_dir[0]) {
        const char *cands[2] = { "tripi_npu_manifest.json", "meta.json" };
        for (int ci = 0; ci < 2 && !root; ci++) {
            char mp[1024];
            snprintf(mp, sizeof(mp), "%s/%s", cache_dir, cands[ci]);
            size_t mlen = 0;
            uint8_t *mbuf = read_entire_file(mp, &mlen);
            if (mbuf) {
                root = tripi_json_parse((const char *)mbuf, mlen);
                free(mbuf);
            }
        }
        if (root && root->type == TRIPI_JSON_OBJECT) {
            if (cfg.nl      <= 0) cfg.nl      = (int)tripi_json_get_i64(root, "nl", 0);
            if (cfg.H       <= 0) cfg.H       = (int)tripi_json_get_i64(root, "H", 0);
            if (cfg.FF      <= 0) cfg.FF      = (int)tripi_json_get_i64(root, "FF", 0);
            if (cfg.NE      <= 0) cfg.NE      = (int)tripi_json_get_i64(root, "NE", 0);
            if (cfg.TOPK    <= 0) cfg.TOPK    = (int)tripi_json_get_i64(root, "TOPK", 0);
            if (cfg.split_e <= 0) cfg.split_e = (int)tripi_json_get_i64(root, "split_e", 0);
        } else if (cfg.nl <= 0 || cfg.H <= 0 || cfg.FF <= 0 || cfg.NE <= 0 || cfg.TOPK <= 0 || cfg.split_e <= 0) {
            fprintf(stderr, "tripi-build-tnpu: missing tripi_npu_manifest.json / meta.json in %s "
                            "(run tripi-pack-npu --mode moe-q4m first, or pass --nl --H --FF --NE --TOPK --split-e)\n",
                    cache_dir);
            tripi_json_free(root);
            return -1;
        }
    }
    tripi_json_free(root);

    if (cfg.chunk_m <= 0) cfg.chunk_m = 512;
    const int nl = cfg.nl, H = cfg.H, FF = cfg.FF, NE = cfg.NE, split_e = cfg.split_e, chunk_m = cfg.chunk_m;
    const int npu_topk = (cfg.TOPK > 8 && (cfg.TOPK % 8) == 0) ? 8 : cfg.TOPK;
    const int rb = 2, er = 12 * rb;
    if (nl <= 0 || nl > 256 || H <= 0 || H > 8192 || (H % 128) != 0 ||
        FF <= 0 || FF > 8192 || (FF % 128) != 0 || NE <= 0 || NE > 512 ||
        npu_topk <= 0 || npu_topk > NE || npu_topk > 64 ||
        split_e <= 0 || split_e > NE || chunk_m <= 0 || chunk_m > 512) {
        fprintf(stderr, "tripi-build-tnpu: invalid MoE geometry (nl=%d H=%d FF=%d NE=%d TOPK=%d split_e=%d chunk_m=%d)\n",
                nl, H, FF, NE, cfg.TOPK, split_e, chunk_m);
        return -1;
    }

    const int ng_gu   = (FF + 47) / 48;
    const int npad_gu = ng_gu * 48;
    const int ng_dn   = (H + 47) / 48;
    const int npad_dn = ng_dn * 48;
    const int nsl_gu  = H / 128;
    const int nsl_dn  = FF / 128;
    const int32_t S_gu = (int32_t)((uint64_t)ng_gu * (uint64_t)nsl_gu * 3840ULL);
    const int32_t S_dn = (int32_t)((uint64_t)ng_dn * (uint64_t)nsl_dn * 3840ULL);

    const uint64_t sz_gate  = (uint64_t)split_e * (uint64_t)S_gu;
    const uint64_t sz_up    = (uint64_t)split_e * (uint64_t)S_gu;
    const uint64_t sz_down  = (uint64_t)split_e * (uint64_t)S_dn;
    const uint64_t off_gate = 0ULL;
    const uint64_t off_up   = align_up_u64(off_gate + sz_gate, 2ULL << 20);
    const uint64_t off_down = align_up_u64(off_up   + sz_up,   2ULL << 20);
    const uint64_t pack_bytes = align_up_u64(off_down + sz_down, 2ULL << 20);

    const int spill_slots = (((chunk_m * npu_topk + er - 1) / er + 15) / 16) * 16 + 16;
    int smax = ((split_e + 15) / 16) * 16 + spill_slots;

    int ladder[TRIPI_NPU_MAX_LADDER];
    int n_ladder = 0;
    if (cfg.n_ladder > 0) {
        for (int i = 0; i < cfg.n_ladder && i < TRIPI_NPU_MAX_LADDER; i++) ladder[n_ladder++] = cfg.ladder[i];
        int max_req = ladder[n_ladder - 1];
        if (max_req >= smax) smax = ((max_req + 16 + 15) / 16) * 16;
    } else {
        /* Default bucket ladder anchored at split_e + k*32 covering short prompts (64/80) up to skewed 512-tok chunks */
        int est_spill = (int)(((int64_t)chunk_m * npu_topk * split_e) / NE / er);
        int top = split_e + (((est_spill + 48 + 31) / 32) * 32);
        if (top < split_e + 96) top = split_e + 96;
        int smax_lim = ((smax - 16) / 16) * 16;
        if (top > smax_lim) top = smax_lim;
        int rev[TRIPI_NPU_MAX_LADDER], nr = 0;
        for (int s = top; s >= 64 && nr < 10; s -= 32) rev[nr++] = s;
        if (nr == 0) rev[nr++] = (top >= 16) ? top : 16;
        for (int i = nr - 1; i >= 0; i--) ladder[n_ladder++] = rev[i];
    }
    const int zero_row = smax * er - 1;
    const int max_s    = ladder[n_ladder - 1];
    for (int i = 0; i < n_ladder; i++) {
        if (ladder[i] <= 0 || ladder[i] > smax - 1 || (i > 0 && ladder[i] <= ladder[i - 1])) {
            fprintf(stderr, "tripi-build-tnpu: invalid --ladder at index %d (val=%d, smax-1=%d)\n",
                    i, ladder[i], smax - 1);
            return -1;
        }
    }

    fprintf(stderr, "[tripi-build-tnpu:moe] nl=%d H=%d FF=%d NE=%d TOPK=%d(npu=%d) split_e=%d chunk_m=%d smax=%d ladder=[",
            nl, H, FF, NE, cfg.TOPK, npu_topk, split_e, chunk_m, smax);
    for (int i = 0; i < n_ladder; i++) fprintf(stderr, "%s%d", i ? "," : "", ladder[i]);
    fprintf(stderr, "] pack=%.1fMiB\n", (double)pack_bytes / (1024.0 * 1024.0));

    char err[512];
    err[0] = '\0';
    TriPiV3Bundle *b = tripi_v3_bundle_create(use_gm, err, sizeof(err));
    if (!b) {
        fprintf(stderr, "tripi-build-tnpu: bundle_create failed: %s\n", err);
        return -1;
    }

    /* Named zero-copy DMA bridge buffers */
    int32_t bid_h_in      = tripi_v3_bundle_add_buf(b, (uint64_t)chunk_m * (uint64_t)H * sizeof(float),        TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_delta_out = tripi_v3_bundle_add_buf(b, (uint64_t)chunk_m * (uint64_t)H * sizeof(float),        TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_tok       = tripi_v3_bundle_add_buf(b, (uint64_t)smax * (uint64_t)er * sizeof(int32_t),        TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_sel_gu    = tripi_v3_bundle_add_buf(b, (uint64_t)smax * sizeof(int32_t),                       TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_sel_dn    = tripi_v3_bundle_add_buf(b, (uint64_t)smax * sizeof(int32_t),                       TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_ent       = tripi_v3_bundle_add_buf(b, (uint64_t)chunk_m * (uint64_t)npu_topk * sizeof(int32_t), TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_wrow      = tripi_v3_bundle_add_buf(b, (uint64_t)smax * (uint64_t)er * sizeof(float),          TRIPI_V3_MM_REUSE, 0, NULL, 0);

    /* Lifetime-aliased intermediate scratch buffers (a_in/a_sw share a_buf; ct_gu/ct_dn share ct_buf) */
    uint64_t a_in_bytes  = (uint64_t)max_s * (uint64_t)nsl_gu * (uint64_t)rb * 3072ULL;
    uint64_t a_sw_bytes  = (uint64_t)max_s * (uint64_t)nsl_dn * (uint64_t)rb * 3072ULL;
    uint64_t a_buf_bytes = (a_in_bytes > a_sw_bytes) ? a_in_bytes : a_sw_bytes;
    uint64_t ct_gu_bytes = 2ULL * (uint64_t)max_s * (uint64_t)ng_gu * (uint64_t)rb * 2304ULL;
    uint64_t ct_dn_bytes = (uint64_t)max_s * (uint64_t)ng_dn * (uint64_t)rb * 2304ULL;
    uint64_t ct_bytes    = (ct_gu_bytes > ct_dn_bytes) ? ct_gu_bytes : ct_dn_bytes;
    uint64_t y_bytes     = (uint64_t)smax * (uint64_t)er * (uint64_t)H * sizeof(float);

    int32_t bid_a_buf  = tripi_v3_bundle_add_buf(b, a_buf_bytes, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_ct_buf = tripi_v3_bundle_add_buf(b, ct_bytes,    TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_y      = tripi_v3_bundle_add_buf(b, y_bytes,     TRIPI_V3_MM_REUSE, 0, NULL, 0);
    if (bid_h_in < 0 || bid_delta_out < 0 || bid_tok < 0 || bid_sel_gu < 0 || bid_sel_dn < 0 ||
        bid_ent < 0 || bid_wrow < 0 || bid_a_buf < 0 || bid_ct_buf < 0 || bid_y < 0) {
        fprintf(stderr, "tripi-build-tnpu: failed allocating MoE scratch buffers\n");
        tripi_v3_bundle_destroy(b);
        return -1;
    }

    /* Assemble shared q4m bsel GEMM kernel + descriptors, and compile shared rows_sum_delta */
    TriPiV3Image img_gemm = {0}, img_rsum = {0};
    uint8_t *d_gemm = NULL, *d_rsum = NULL;
    size_t   dl_gemm = 0, dl_rsum = 0;
    if (tripi_v3_build_gemm_gs_ex(TRIPI_V3_GEMM_Q4M, 32, 3, rb, 0, (uint32_t)(rb * 3 * 768), false, true,
                                  &img_gemm, err, sizeof(err)) != 0 ||
        tripi_v3_gemm_gs_descs(TRIPI_V3_GEMM_Q4M, 32, 3, 0, false, &d_gemm, &dl_gemm) != 0 ||
        emit_moe_rows_sum_delta_cl(chunk_m, npu_topk, H, &img_rsum, &d_rsum, &dl_rsum, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-build-tnpu: MoE shared kernel compile failed: %s\n", err);
        tripi_v3_image_free(&img_gemm); tripi_v3_image_free(&img_rsum);
        free(d_gemm); free(d_rsum);
        tripi_v3_bundle_destroy(b);
        return -1;
    }
    int32_t iid_gemm   = tripi_v3_bundle_add_image(b, &img_gemm, false);
    int32_t bid_d_gemm = tripi_v3_bundle_add_buf(b, dl_gemm, TRIPI_V3_MM_REUSE, 0, d_gemm, dl_gemm);
    int32_t iid_rsum   = tripi_v3_bundle_add_image(b, &img_rsum, false);
    int32_t bid_d_rsum = tripi_v3_bundle_add_buf(b, dl_rsum, TRIPI_V3_MM_REUSE, 0, d_rsum, dl_rsum);
    tripi_v3_image_free(&img_gemm); tripi_v3_image_free(&img_rsum);
    free(d_gemm); free(d_rsum);
    if (iid_gemm < 0 || bid_d_gemm < 0 || iid_rsum < 0 || bid_d_rsum < 0) {
        tripi_v3_bundle_destroy(b);
        return -1;
    }

    TriPiNpuGraphDesc graphs[TRIPI_NPU_MAX_LADDER * 2];
    uint32_t n_graphs = 0;

    for (int bi = 0; bi < n_ladder; bi++) {
        int S = ladder[bi];
        TriPiV3Image img_ga = {0}, img_sw = {0}, img_sr = {0};
        uint8_t *d_ga = NULL, *d_sw = NULL, *d_sr = NULL;
        size_t   dl_ga = 0, dl_sw = 0, dl_sr = 0;
        if (emit_moe_gather_a_cl(H, S, rb, &img_ga, &d_ga, &dl_ga, err, sizeof(err)) != 0 ||
            emit_moe_swiglu_d_cl(S, rb, FF, &img_sw, &d_sw, &dl_sw, err, sizeof(err)) != 0 ||
            emit_moe_slot_rows_cl(S, rb, ng_dn, H, &img_sr, &d_sr, &dl_sr, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-build-tnpu: MoE bucket S=%d compile failed: %s\n", S, err);
            tripi_v3_image_free(&img_ga); tripi_v3_image_free(&img_sw); tripi_v3_image_free(&img_sr);
            free(d_ga); free(d_sw); free(d_sr);
            tripi_v3_bundle_destroy(b);
            return -1;
        }
        int32_t iid_ga   = tripi_v3_bundle_add_image(b, &img_ga, false);
        int32_t bid_d_ga = tripi_v3_bundle_add_buf(b, dl_ga, TRIPI_V3_MM_REUSE, 0, d_ga, dl_ga);
        int32_t iid_sw   = tripi_v3_bundle_add_image(b, &img_sw, false);
        int32_t bid_d_sw = tripi_v3_bundle_add_buf(b, dl_sw, TRIPI_V3_MM_REUSE, 0, d_sw, dl_sw);
        int32_t iid_sr   = tripi_v3_bundle_add_image(b, &img_sr, false);
        int32_t bid_d_sr = tripi_v3_bundle_add_buf(b, dl_sr, TRIPI_V3_MM_REUSE, 0, d_sr, dl_sr);
        tripi_v3_image_free(&img_ga); tripi_v3_image_free(&img_sw); tripi_v3_image_free(&img_sr);
        free(d_ga); free(d_sw); free(d_sr);
        if (iid_ga < 0 || bid_d_ga < 0 || iid_sw < 0 || bid_d_sw < 0 || iid_sr < 0 || bid_d_sr < 0) {
            tripi_v3_bundle_destroy(b);
            return -1;
        }

        const uint32_t a_stride_gu = (uint32_t)nsl_gu * (uint32_t)rb * 3072u;
        const uint32_t a_stride_dn = (uint32_t)nsl_dn * (uint32_t)rb * 3072u;
        const uint32_t c_stride_gu = (uint32_t)ng_gu  * (uint32_t)rb * 2304u;
        const uint32_t c_stride_dn = (uint32_t)ng_dn  * (uint32_t)rb * 2304u;
        const int64_t  up_ct_off   = (int64_t)S * (int64_t)c_stride_gu;

        for (int par = 0; par < 2; par++) {
            tripi_v3_bundle_chain_begin(b);
            TriPiV3Arg a_ga[5] = {
                tripi_v3_arg_buf((uint32_t)bid_a_buf, 0),
                tripi_v3_arg_buf((uint32_t)bid_h_in,  0),
                tripi_v3_arg_buf((uint32_t)bid_tok,   0),
                tripi_v3_arg_buf((uint32_t)bid_d_ga,  0),
                tripi_v3_arg_u32(0),
            };
            TriPiV3Arg a_sw[4] = {
                tripi_v3_arg_buf((uint32_t)bid_a_buf,  0),
                tripi_v3_arg_buf((uint32_t)bid_ct_buf, 0),
                tripi_v3_arg_buf((uint32_t)bid_d_sw,   0),
                tripi_v3_arg_u32(0),
            };
            TriPiV3Arg a_sr[5] = {
                tripi_v3_arg_buf((uint32_t)bid_y,      0),
                tripi_v3_arg_buf((uint32_t)bid_ct_buf, 0),
                tripi_v3_arg_buf((uint32_t)bid_wrow,   0),
                tripi_v3_arg_buf((uint32_t)bid_d_sr,   0),
                tripi_v3_arg_u32(0),
            };
            TriPiV3Arg a_rs[5] = {
                tripi_v3_arg_buf((uint32_t)bid_delta_out, 0),
                tripi_v3_arg_buf((uint32_t)bid_y,         0),
                tripi_v3_arg_buf((uint32_t)bid_ent,       0),
                tripi_v3_arg_buf((uint32_t)bid_d_rsum,    0),
                tripi_v3_arg_u32(0),
            };

            if (tripi_v3_bundle_chain_add_cl(b, iid_ga, 12, a_ga, 5, 4, NULL, NULL) < 0 ||
                tripi_v3_bundle_chain_add_gemm_gs_bsel(
                    b, iid_gemm, bid_d_gemm, TRIPI_V3_GEMM_Q4M, 32, 3, rb, nsl_gu, ng_gu, 0,
                    S, a_stride_gu, c_stride_gu,
                    tripi_v3_arg_buf((uint32_t)bid_a_buf, 0),
                    tripi_v3_arg_slot((uint32_t)par, (int64_t)off_gate),
                    tripi_v3_arg_buf((uint32_t)bid_ct_buf, 0),
                    tripi_v3_arg_buf((uint32_t)bid_sel_gu, 0)) != 0 ||
                tripi_v3_bundle_chain_add_gemm_gs_bsel(
                    b, iid_gemm, bid_d_gemm, TRIPI_V3_GEMM_Q4M, 32, 3, rb, nsl_gu, ng_gu, 0,
                    S, a_stride_gu, c_stride_gu,
                    tripi_v3_arg_buf((uint32_t)bid_a_buf, 0),
                    tripi_v3_arg_slot((uint32_t)par, (int64_t)off_up),
                    tripi_v3_arg_buf((uint32_t)bid_ct_buf, up_ct_off),
                    tripi_v3_arg_buf((uint32_t)bid_sel_gu, 0)) != 0 ||
                tripi_v3_bundle_chain_add_cl(b, iid_sw, 12, a_sw, 4, 3, NULL, NULL) < 0 ||
                tripi_v3_bundle_chain_add_gemm_gs_bsel(
                    b, iid_gemm, bid_d_gemm, TRIPI_V3_GEMM_Q4M, 32, 3, rb, nsl_dn, ng_dn, 0,
                    S, a_stride_dn, c_stride_dn,
                    tripi_v3_arg_buf((uint32_t)bid_a_buf, 0),
                    tripi_v3_arg_slot((uint32_t)par, (int64_t)off_down),
                    tripi_v3_arg_buf((uint32_t)bid_ct_buf, 0),
                    tripi_v3_arg_buf((uint32_t)bid_sel_dn, 0)) != 0 ||
                tripi_v3_bundle_chain_add_cl(b, iid_sr,   12, a_sr, 5, 4, NULL, NULL) < 0 ||
                tripi_v3_bundle_chain_add_cl(b, iid_rsum, 12, a_rs, 5, 4, NULL, NULL) < 0) {
                fprintf(stderr, "tripi-build-tnpu: failed building chain for S=%d par=%d\n", S, par);
                tripi_v3_bundle_destroy(b);
                return -1;
            }
            int32_t j_idx = tripi_v3_bundle_chain_end(b);
            if (j_idx < 0) {
                fprintf(stderr, "tripi-build-tnpu: chain_end failed for S=%d par=%d\n", S, par);
                tripi_v3_bundle_destroy(b);
                return -1;
            }
            graphs[n_graphs++] = (TriPiNpuGraphDesc){ par, S, (uint32_t)j_idx, 1u };
        }
    }

    if (tripi_v3_bundle_finalize_gm(b) != 0) {
        fprintf(stderr, "tripi-build-tnpu: finalize_gm failed\n");
        tripi_v3_bundle_destroy(b);
        return -1;
    }

    uint64_t pay_len = 0;
    const uint8_t *pay = tripi_v3_bundle_payload(b, &pay_len);
    uint32_t n_bufs   = tripi_v3_bundle_n_bufs(b);
    uint32_t n_relocs = tripi_v3_bundle_n_relocs(b);
    uint32_t n_jobs   = tripi_v3_bundle_n_jobs(b);

    TriPiNpuBundleHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, TRIPI_NPU_MAGIC, 8);
    hdr.version         = 1u;
    hdr.header_bytes    = (uint32_t)sizeof(hdr);
    hdr.nl              = nl;
    hdr.H               = H;
    hdr.FF              = FF;
    hdr.NE              = NE;
    hdr.TOPK            = npu_topk;
    hdr.split_e         = split_e;
    hdr.q8              = 5;
    hdr.npad_gu         = npad_gu;
    hdr.npad_dn         = npad_dn;
    hdr.S_gu            = S_gu;
    hdr.S_dn            = S_dn;
    hdr.chunk_m         = chunk_m;
    hdr.rb              = rb;
    hdr.er              = er;
    hdr.smax            = smax;
    hdr.zero_row        = zero_row;
    hdr.pack_bytes      = pack_bytes;
    hdr.off_gate        = off_gate;
    hdr.sz_gate         = sz_gate;
    hdr.off_up          = off_up;
    hdr.sz_up           = sz_up;
    hdr.off_down        = off_down;
    hdr.sz_down         = sz_down;
    hdr.n_bufs          = n_bufs;
    hdr.n_relocs        = n_relocs;
    hdr.n_graphs        = n_graphs;
    hdr.n_jobs          = n_jobs;
    hdr.n_ladder        = (uint32_t)n_ladder;
    for (int i = 0; i < n_ladder; i++) hdr.s_ladder[i] = ladder[i];
    hdr.bid_gm          = tripi_v3_bundle_gm_bid(b);
    hdr.bid_h_in        = bid_h_in;
    hdr.bid_delta_out   = bid_delta_out;
    hdr.bid_tok         = bid_tok;
    hdr.bid_sel_gu      = bid_sel_gu;
    hdr.bid_sel_dn      = bid_sel_dn;
    hdr.bid_ent         = bid_ent;
    hdr.bid_wrow        = bid_wrow;
    hdr.gm_text_pages   = tripi_v3_bundle_gm_text_pages(b);
    hdr.preload_tcb_bid = tripi_v3_bundle_preload_tcb_bid(b);
    hdr.preload_tcb_off = tripi_v3_bundle_preload_tcb_off(b);
    hdr.preload_ntasks  = tripi_v3_bundle_preload_ntasks(b);

    uint64_t off = align_up_u64(sizeof(hdr), 16ULL);
    hdr.off_bufs    = off; off = align_up_u64(off + (uint64_t)n_bufs   * sizeof(TriPiNpuBufDesc),   16ULL);
    hdr.off_relocs  = off; off = align_up_u64(off + (uint64_t)n_relocs * sizeof(TriPiNpuReloc),     16ULL);
    hdr.off_graphs  = off; off = align_up_u64(off + (uint64_t)n_graphs * sizeof(TriPiNpuGraphDesc), 16ULL);
    hdr.off_jobs    = off; off = align_up_u64(off + (uint64_t)n_jobs   * sizeof(TriPiNpuJobDesc),   16ULL);
    hdr.off_payload = off;

    char out_p[1024], tmp_p[1060];
    if (out_override && out_override[0]) snprintf(out_p, sizeof(out_p), "%s", out_override);
    else                                 snprintf(out_p, sizeof(out_p), "%s/tripi_moe.tnpu", cache_dir);
    snprintf(tmp_p, sizeof(tmp_p), "%s.tmp.%ld", out_p, (long)getpid());

    int fd = open(tmp_p, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open"); tripi_v3_bundle_destroy(b); return -1; }

    uint8_t pad16[16] = {0};
    uint64_t cur = 0;
    #define WR_SEC(ptr, sz, target_off) do { \
        if ((target_off) > cur) { if (write_all_fd(fd, pad16, (size_t)((target_off) - cur)) != 0) goto io_err_moe; cur = (target_off); } \
        if ((sz) > 0) { if (write_all_fd(fd, (ptr), (size_t)(sz)) != 0) goto io_err_moe; cur += (sz); } \
    } while (0)

    if (write_all_fd(fd, &hdr, sizeof(hdr)) != 0) goto io_err_moe;
    cur = sizeof(hdr);
    WR_SEC(tripi_v3_bundle_bufs(b),   (uint64_t)n_bufs   * sizeof(TriPiNpuBufDesc),   hdr.off_bufs);
    WR_SEC(tripi_v3_bundle_relocs(b), (uint64_t)n_relocs * sizeof(TriPiNpuReloc),     hdr.off_relocs);
    WR_SEC(graphs,                    (uint64_t)n_graphs * sizeof(TriPiNpuGraphDesc), hdr.off_graphs);
    WR_SEC(tripi_v3_bundle_jobs(b),   (uint64_t)n_jobs   * sizeof(TriPiNpuJobDesc),   hdr.off_jobs);
    WR_SEC(pay,                       pay_len,                                        hdr.off_payload);
    #undef WR_SEC

    fsync(fd);
    close(fd);
    if (rename(tmp_p, out_p) != 0) { perror("rename"); unlink(tmp_p); tripi_v3_bundle_destroy(b); return -1; }
    tripi_v3_bundle_destroy(b);

    /* Self-validate written TNPU0001 bundle (and L*_*.bin weights when written into a packed cache dir) */
    TriPiNpuBundleHeader vh;
    if (!out_override && cache_dir && cache_dir[0]) {
        if (tripi_npu_validate_dir(cache_dir, &vh, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-build-tnpu: TNPU0001 self-validation failed: %s\n", err);
            return -1;
        }
    } else {
        size_t flen = 0;
        FILE *vf = fopen(out_p, "rb");
        if (!vf) { perror("fopen"); return -1; }
        fseek(vf, 0, SEEK_END);
        long fsz = ftell(vf);
        rewind(vf);
        uint8_t *fbuf = (fsz > 0) ? (uint8_t *)malloc((size_t)fsz) : NULL;
        if (!fbuf || fread(fbuf, 1, (size_t)fsz, vf) != (size_t)fsz) {
            free(fbuf); fclose(vf);
            fprintf(stderr, "tripi-build-tnpu: failed reading back %s\n", out_p);
            return -1;
        }
        fclose(vf);
        flen = (size_t)fsz;
        int vrc = tripi_npu_validate_buffer(fbuf, flen, &vh, err, sizeof(err));
        free(fbuf);
        if (vrc != 0) {
            fprintf(stderr, "tripi-build-tnpu: TNPU0001 buffer validation failed: %s\n", err);
            return -1;
        }
    }

    fprintf(stderr, "[tripi-build-tnpu] OK: wrote & validated %s (%.2f MiB, bufs=%u, relocs=%u, graphs=%u, jobs=%u, gm_pages=%u)\n",
            out_p, (double)cur / (1024.0 * 1024.0), vh.n_bufs, vh.n_relocs, vh.n_graphs, vh.n_jobs, vh.gm_text_pages);
    return 0;

io_err_moe:
    perror("write");
    close(fd);
    unlink(tmp_p);
    tripi_v3_bundle_destroy(b);
    return -1;
}

/* ============================================================================
 * Anima-Gem-2.9B TNPU0005 Builder (--mode anima --cache <dir> [--geoms 48,96,192])
 * ============================================================================ */
static int emit_anima_pack_a_cl(int K, int ks, int nrb,
                                TriPiV3Image *out_img, uint8_t **out_desc, size_t *out_desc_len,
                                char *err, size_t err_cap) {
    int slice_k = ks * 4;
    int nsl = K / slice_k;
    int nu  = nrb * nsl;
    int xs  = 12 * slice_k * 4; /* bytes per 12xslice_k f32 tile */
    int ob  = ks * 96;          /* bytes per packed half tile */
    int x0  = 0;
    int o0  = 2 * xs;

    TriPiV3DescSpec ds[2] = {
        { (uint32_t)xs, (uint32_t)(slice_k * 4), (uint32_t)(K * 4), (uint32_t)(slice_k * 4) },
        { (uint32_t)ob, 0, 0, 0 },
    };
    if (tripi_v3_desc_slots(ds, 2, out_desc, out_desc_len) != 0) return -1;

    TriPiV3Sb sb;
    tripi_v3_sb_init(&sb, 8192);
    sb_append_v3_prelude(&sb);
    tripi_v3_sb_printf(&sb,
        "__kernel void anima_pack_a(__global half* restrict out, __global float* restrict x, __global int* restrict desc, const int core_id) {\n"
        "  if (core_id < %d) {\n"
        "    int nk = (%d - core_id + 11) / 12;\n"
        "    { int u_ = core_id; int rb_ = u_ / %d, sl_ = u_ %% %d; DMA_FILL(0, DESC(desc, 0), %d, (int)(x + rb_ * %d + sl_ * %d)); }\n"
        "    NOUNROLL for (int k = 0; k < nk; k++) {\n"
        "      int p = k & 1;\n"
        "      if (k + 1 < nk) {\n"
        "        int u_ = core_id + (k + 1) * 12; int rb_ = u_ / %d, sl_ = u_ %% %d;\n"
        "        if (p == 0) DMA_FILL(1, DESC(desc, 0), %d, (int)(x + rb_ * %d + sl_ * %d));\n"
        "        else        DMA_FILL(0, DESC(desc, 0), %d, (int)(x + rb_ * %d + sl_ * %d));\n"
        "      }\n"
        "      if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);\n"
        "      if (k >= 2) { if (p == 0) DMA_WAIT(2); else DMA_WAIT(3); }\n"
        "      int u = core_id + k * 12; int rb = u / %d, sl = u %% %d;\n"
        "      __global float* X = LSF(%d) + p * %d;\n"
        "      __global half*  O = LSH(%d) + p * %d;\n"
        "      NOUNROLL for (int i = 0; i < 3; i++) {\n"
        "        __global float* x0 = X + (4 * i) * %d;\n"
        "        NOUNROLL for (int kq = 0; kq < %d; kq++) {\n"
        "          float8 t01 = F8(*(__global float4*)(x0 + 4 * kq), *(__global float4*)(x0 + %d + 4 * kq));\n"
        "          float8 t23 = F8(*(__global float4*)(x0 + %d + 4 * kq), *(__global float4*)(x0 + %d + 4 * kq));\n"
        "          *(__global half16*)(O + (kq * 3 + i) * 16) = CVT16(t01, t23);\n"
        "        }\n"
        "      }\n"
        "      int dst_off = ((sl * %d + rb) * %d) * 48;\n"
        "      if (p == 0) DMA_DRAIN(2, DESC(desc, 1), %d, (int)(out + dst_off));\n"
        "      else        DMA_DRAIN(3, DESC(desc, 1), %d, (int)(out + dst_off));\n"
        "    }\n"
        "  }\n"
        "  DMA_WAIT_ALL();\n"
        "}\n",
        nu, nu, nsl, nsl, x0, 12 * K, slice_k,
        nsl, nsl, x0 + xs, 12 * K, slice_k, x0, 12 * K, slice_k,
        nsl, nsl, x0, xs / 4, o0, ob / 2,
        slice_k, ks, slice_k, 2 * slice_k, 3 * slice_k,
        nrb, ks, o0, o0 + ob);

    int rc = tripi_v3_compile_cl(sb.data, out_img, err, err_cap);
    tripi_v3_sb_free(&sb);
    return rc;
}

static int build_anima_tnpu(const char *cache_dir, const int *tile_list, int n_tiles, bool use_gm) {
    char err[512] = {0};
    char mp[1024];
    snprintf(mp, sizeof(mp), "%s/meta.json", cache_dir);
    TriPiJson *meta = tripi_json_parse_file(mp);
    if (!meta) { fprintf(stderr, "tripi-build-tnpu: cannot parse %s\n", mp); return -1; }

    int nl = (int)tripi_json_get_i64(meta, "nl", 0);
    const char *fmt_s = tripi_json_get_str(meta, "fmt", "");
    bool is_q4t = (strcmp(fmt_s, "q4t") == 0);
    if (nl <= 0 || (!is_q4t && strcmp(fmt_s, "q8") != 0)) {
        fprintf(stderr, "tripi-build-tnpu: invalid anima meta.json (nl=%d fmt='%s')\n", nl, fmt_s);
        tripi_json_free(meta);
        return -1;
    }

    int n_npu[4] = {0}, n_cpu[4] = {0}, k_dim[4] = {0};
    uint64_t mat_off[6] = {0}, mat_sz[6] = {0};
    const TriPiJson *jn = tripi_json_get(meta, "n_npu");
    const TriPiJson *jc = tripi_json_get(meta, "n_cpu");
    const TriPiJson *jk = tripi_json_get(meta, "k_dim");
    const TriPiJson *jo = tripi_json_get(meta, "mat_off");
    const TriPiJson *js = tripi_json_get(meta, "mat_sz");
    for (int i = 0; i < 4; i++) {
        const TriPiJson *en = tripi_json_at(jn, (size_t)i);
        const TriPiJson *ec = tripi_json_at(jc, (size_t)i);
        const TriPiJson *ek = tripi_json_at(jk, (size_t)i);
        n_npu[i] = en ? (int)en->v.num : 0;
        n_cpu[i] = ec ? (int)ec->v.num : 0;
        k_dim[i] = ek ? (int)ek->v.num : 0;
    }
    for (int i = 0; i < 6; i++) {
        const TriPiJson *eo = tripi_json_at(jo, (size_t)i);
        const TriPiJson *es = tripi_json_at(js, (size_t)i);
        mat_off[i] = eo ? (uint64_t)eo->v.num : 0ULL;
        mat_sz[i]  = es ? (uint64_t)es->v.num : 0ULL;
    }
    uint64_t pack_bytes = (uint64_t)tripi_json_get_i64(meta, "pack_bytes", 0);
    const char *sha_hex = tripi_json_get_str(meta, "pack_sha256", "");
    uint8_t pack_sha[32] = {0};
    if (strlen(sha_hex) == 64) {
        for (int i = 0; i < 32; i++) {
            unsigned int v = 0;
            sscanf(sha_hex + 2 * i, "%02x", &v);
            pack_sha[i] = (uint8_t)v;
        }
    }
    tripi_json_free(meta);

    if (n_tiles <= 0 || n_tiles > TRIPI_NPU_ANIMA_MAX_TILES) return -1;
    int max_tile = 0;
    for (int i = 0; i < n_tiles; i++) {
        if (tile_list[i] <= 0 || (tile_list[i] % 24) != 0 || tile_list[i] > 288) {
            fprintf(stderr, "tripi-build-tnpu: anima tile_m=%d must be a positive multiple of 24 and <= 288 (cs_bytes < 64 KiB)\n", tile_list[i]);
            return -1;
        }
        if (tile_list[i] > max_tile) max_tile = tile_list[i];
    }

    int max_n = 0, max_k = 0;
    for (int s = 0; s < 4; s++) {
        if (n_npu[s] > max_n) max_n = n_npu[s];
        if (k_dim[s] > max_k) max_k = k_dim[s];
    }

    if (tripi_v3_toolchain_init(err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-build-tnpu: toolchain init failed: %s\n", err);
        return -1;
    }

    TriPiV3Bundle *b = tripi_v3_bundle_create(use_gm, err, sizeof(err));
    if (!b) { fprintf(stderr, "tripi-build-tnpu: bundle_create failed: %s\n", err); return -1; }

    const TriPiV3GemmFmt gfmt = is_q4t ? TRIPI_V3_GEMM_Q4T : TRIPI_V3_GEMM_Q8;
    const int ks = is_q4t ? 32 : 8;
    const int max_nrb = max_tile / 12;
    const int max_ng  = (max_n + 47) / 48;

    /* Shared I/O and scratch DMA buffers */
    int32_t bid_x_in  = tripi_v3_bundle_add_buf(b, (uint64_t)max_tile * (uint64_t)max_k * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_y_out = tripi_v3_bundle_add_buf(b, (uint64_t)max_tile * (uint64_t)max_n * 4ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_a_buf = tripi_v3_bundle_add_buf(b, (uint64_t)max_tile * (uint64_t)max_k * 2ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);
    int32_t bid_ct    = tripi_v3_bundle_add_buf(b, (uint64_t)max_ng * (uint64_t)max_nrb * 3ULL * 768ULL, TRIPI_V3_MM_REUSE, 0, NULL, 0);

    uint8_t *d_gemm = NULL; size_t dl_gemm = 0;
    if (tripi_v3_gemm_gs_descs(gfmt, ks, 3, 0, false, &d_gemm, &dl_gemm) != 0) {
        tripi_v3_bundle_destroy(b); return -1;
    }
    int32_t bid_d_gemm = tripi_v3_bundle_add_buf(b, dl_gemm, TRIPI_V3_MM_RODATA, TRIPI_NPU_BFLAG_HAS_INIT, d_gemm, dl_gemm);
    free(d_gemm);

    static const int MAT_SH[6] = { 0, 1, 1, 1, 2, 3 };
    TriPiAnimaGraphDesc graphs[TRIPI_NPU_MAX_SLOTS * TRIPI_ANIMA_MAT_COUNT * TRIPI_NPU_ANIMA_MAX_TILES];
    uint32_t n_graphs = 0;

    fprintf(stderr, "[tripi-build-tnpu] Building TNPU0005 (anima-%s, %dL, N_npu=[%d,%d,%d,%d], %d tiles)...\n",
            is_q4t ? "q4t" : "q8", nl, n_npu[0], n_npu[1], n_npu[2], n_npu[3], n_tiles);

    for (int ti = 0; ti < n_tiles; ti++) {
        int tm  = tile_list[ti];
        int nrb = tm / 12;
        uint32_t cs_bytes = (uint32_t)nrb * 3u * 768u;

        /* Compile 1 GEMM VLIW image per tile_m */
        TriPiV3Image img_gemm = {0};
        if (tripi_v3_build_gemm_gs(gfmt, ks, 3, nrb, 0, cs_bytes, false, &img_gemm, err, sizeof(err)) != 0) {
            fprintf(stderr, "tripi-build-tnpu: gemm_gs(tm=%d) failed: %s\n", tm, err);
            tripi_v3_bundle_destroy(b); return -1;
        }
        int32_t id_gemm = tripi_v3_bundle_add_image(b, &img_gemm, false);
        tripi_v3_image_free(&img_gemm);

        /* Compile pack_a for K=2048 and K=8192 */
        int32_t id_pa[2] = { -1, -1 }, bid_dpa[2] = { -1, -1 };
        const int KS_LIST[2] = { 2048, 8192 };
        for (int ki = 0; ki < 2; ki++) {
            TriPiV3Image ipa = {0}; uint8_t *dp = NULL; size_t dlp = 0;
            if (emit_anima_pack_a_cl(KS_LIST[ki], ks, nrb, &ipa, &dp, &dlp, err, sizeof(err)) != 0) {
                fprintf(stderr, "tripi-build-tnpu: pack_a(K=%d, tm=%d) failed: %s\n", KS_LIST[ki], tm, err);
                tripi_v3_bundle_destroy(b); return -1;
            }
            id_pa[ki]   = tripi_v3_bundle_add_image(b, &ipa, false);
            bid_dpa[ki] = tripi_v3_bundle_add_buf(b, dlp, TRIPI_V3_MM_RODATA, TRIPI_NPU_BFLAG_HAS_INIT, dp, dlp);
            tripi_v3_image_free(&ipa); free(dp);
        }

        /* Compile unpack_c for each distinct shape N_npu[s] */
        int32_t id_un[4] = { -1, -1, -1, -1 }, bid_dun[4] = { -1, -1, -1, -1 };
        for (int s = 0; s < 4; s++) {
            TriPiV3Image iun = {0}; uint8_t *du = NULL; size_t dlu = 0;
            if (emit_rows_unpack_cl(n_npu[s], nrb, tm, false, &iun, &du, &dlu, err, sizeof(err)) != 0) {
                fprintf(stderr, "tripi-build-tnpu: unpack_c(N=%d, tm=%d) failed: %s\n", n_npu[s], tm, err);
                tripi_v3_bundle_destroy(b); return -1;
            }
            id_un[s]   = tripi_v3_bundle_add_image(b, &iun, false);
            bid_dun[s] = tripi_v3_bundle_add_buf(b, dlu, TRIPI_V3_MM_RODATA, TRIPI_NPU_BFLAG_HAS_INIT, du, dlu);
            tripi_v3_image_free(&iun); free(du);
        }

        /* Emit fused single-job chains for each parity (0..1) x matrix (0..5) */
        for (int par = 0; par < TRIPI_NPU_MAX_SLOTS; par++) {
            for (int m = 0; m < TRIPI_ANIMA_MAT_COUNT; m++) {
                int s = MAT_SH[m];
                int K = k_dim[s], N = n_npu[s];
                int ki = (K == 8192) ? 1 : 0;
                int nslices = K / (ks * 4);
                int ngroups = (N + 47) / 48;

                uint32_t jfirst = tripi_v3_bundle_n_jobs(b);
                if (tripi_v3_bundle_chain_begin(b) != 0) { tripi_v3_bundle_destroy(b); return -1; }

                TriPiV3Arg a_pa[4] = {
                    tripi_v3_arg_buf((uint32_t)bid_a_buf, 0),
                    tripi_v3_arg_buf((uint32_t)bid_x_in, 0),
                    tripi_v3_arg_buf((uint32_t)bid_dpa[ki], 0),
                    tripi_v3_arg_u32(0),
                };
                if (tripi_v3_bundle_chain_add_cl(b, id_pa[ki], 12, a_pa, 4, 3, NULL, NULL) < 0) {
                    tripi_v3_bundle_destroy(b); return -1;
                }
                if (tripi_v3_bundle_chain_add_gemm_gs(
                        b, id_gemm, bid_d_gemm, gfmt, ks, 3, nrb, nslices, ngroups, 0,
                        tripi_v3_arg_buf((uint32_t)bid_a_buf, 0),
                        tripi_v3_arg_slot((uint32_t)par, (int64_t)mat_off[m]),
                        tripi_v3_arg_buf((uint32_t)bid_ct, 0)) != 0) {
                    tripi_v3_bundle_destroy(b); return -1;
                }
                TriPiV3Arg a_un[4] = {
                    tripi_v3_arg_buf((uint32_t)bid_y_out, 0),
                    tripi_v3_arg_buf((uint32_t)bid_ct, 0),
                    tripi_v3_arg_buf((uint32_t)bid_dun[s], 0),
                    tripi_v3_arg_u32(0),
                };
                if (tripi_v3_bundle_chain_add_cl(b, id_un[s], 12, a_un, 4, 3, NULL, NULL) < 0) {
                    tripi_v3_bundle_destroy(b); return -1;
                }
                if (tripi_v3_bundle_chain_end(b) < 0) {
                    fprintf(stderr, "tripi-build-tnpu: chain_end failed (par=%d m=%d tm=%d)\n", par, m, tm);
                    tripi_v3_bundle_destroy(b); return -1;
                }

                uint32_t nj = tripi_v3_bundle_n_jobs(b) - jfirst;
                graphs[n_graphs++] = (TriPiAnimaGraphDesc){ par, m, tm, jfirst, nj, 0 };
            }
        }
    }

    if (tripi_v3_bundle_finalize_gm(b) != 0) {
        fprintf(stderr, "tripi-build-tnpu: finalize_gm failed\n");
        tripi_v3_bundle_destroy(b); return -1;
    }

    uint32_t n_bufs = tripi_v3_bundle_n_bufs(b);
    uint32_t n_relocs = tripi_v3_bundle_n_relocs(b);
    uint32_t n_jobs = tripi_v3_bundle_n_jobs(b);
    uint64_t pay_len = 0;
    const uint8_t *pay = tripi_v3_bundle_payload(b, &pay_len);

    TriPiAnimaBundleHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, TRIPI_NPU_ANIMA_MAGIC, 8);
    hdr.version      = 1u;
    hdr.header_bytes = sizeof(hdr);
    hdr.nl           = nl;
    hdr.fmt          = is_q4t ? TRIPI_NPU_ANIMA_FMT_Q4T : TRIPI_NPU_ANIMA_FMT_Q8;
    for (int i = 0; i < 4; i++) { hdr.n_npu[i] = n_npu[i]; hdr.n_cpu[i] = n_cpu[i]; hdr.k_dim[i] = k_dim[i]; }
    hdr.pack_bytes   = pack_bytes;
    for (int i = 0; i < 6; i++) { hdr.mat_off[i] = mat_off[i]; hdr.mat_sz[i] = mat_sz[i]; }
    hdr.n_bufs       = n_bufs;
    hdr.n_relocs     = n_relocs;
    hdr.n_tiles      = (uint32_t)n_tiles;
    for (int i = 0; i < n_tiles; i++) hdr.tiles[i] = tile_list[i];
    hdr.n_graphs     = n_graphs;
    hdr.n_jobs       = n_jobs;
    hdr.bid_gm       = tripi_v3_bundle_gm_bid(b);
    hdr.bid_x_in     = bid_x_in;
    hdr.bid_y_out    = bid_y_out;
    hdr.gm_text_pages   = tripi_v3_bundle_gm_text_pages(b);
    hdr.preload_tcb_bid = tripi_v3_bundle_preload_tcb_bid(b);
    hdr.preload_tcb_off = tripi_v3_bundle_preload_tcb_off(b);
    hdr.preload_ntasks  = tripi_v3_bundle_preload_ntasks(b);
    memcpy(hdr.pack_sha256, pack_sha, 32);

    uint64_t off = align_up_u64(sizeof(hdr), 16ULL);
    hdr.off_bufs    = off; off = align_up_u64(off + (uint64_t)n_bufs   * sizeof(TriPiNpuBufDesc),     16ULL);
    hdr.off_relocs  = off; off = align_up_u64(off + (uint64_t)n_relocs * sizeof(TriPiNpuReloc),       16ULL);
    hdr.off_graphs  = off; off = align_up_u64(off + (uint64_t)n_graphs * sizeof(TriPiAnimaGraphDesc), 16ULL);
    hdr.off_jobs    = off; off = align_up_u64(off + (uint64_t)n_jobs   * sizeof(TriPiNpuJobDesc),     16ULL);
    hdr.off_payload = off;

    char out_p[1024], tmp_p[1060];
    snprintf(out_p, sizeof(out_p), "%s/tripi_anima.tnpu", cache_dir);
    snprintf(tmp_p, sizeof(tmp_p), "%s.tmp.%ld", out_p, (long)getpid());
    int fd = open(tmp_p, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open"); tripi_v3_bundle_destroy(b); return -1; }

    uint8_t pad16[16] = {0};
    uint64_t cur = 0;
    #define WR_SEC(ptr, sz, target_off) do { \
        if ((target_off) > cur) { if (write_all_fd(fd, pad16, (size_t)((target_off) - cur)) != 0) goto io_err; cur = (target_off); } \
        if ((sz) > 0) { if (write_all_fd(fd, (ptr), (size_t)(sz)) != 0) goto io_err; cur += (sz); } \
    } while (0)

    if (write_all_fd(fd, &hdr, sizeof(hdr)) != 0) goto io_err;
    cur = sizeof(hdr);
    WR_SEC(tripi_v3_bundle_bufs(b),   (uint64_t)n_bufs   * sizeof(TriPiNpuBufDesc),     hdr.off_bufs);
    WR_SEC(tripi_v3_bundle_relocs(b), (uint64_t)n_relocs * sizeof(TriPiNpuReloc),       hdr.off_relocs);
    WR_SEC(graphs,                    (uint64_t)n_graphs * sizeof(TriPiAnimaGraphDesc), hdr.off_graphs);
    WR_SEC(tripi_v3_bundle_jobs(b),   (uint64_t)n_jobs   * sizeof(TriPiNpuJobDesc),     hdr.off_jobs);
    WR_SEC(pay,                       pay_len,                                          hdr.off_payload);
    #undef WR_SEC

    fsync(fd);
    close(fd);
    if (rename(tmp_p, out_p) != 0) { perror("rename"); unlink(tmp_p); tripi_v3_bundle_destroy(b); return -1; }
    tripi_v3_bundle_destroy(b);

    TriPiAnimaBundleHeader vh;
    if (tripi_npu_anima_validate_dir(cache_dir, &vh, err, sizeof(err)) != 0) {
        fprintf(stderr, "tripi-build-tnpu: TNPU0005 self-validation failed: %s\n", err);
        return -1;
    }
    fprintf(stderr, "[tripi-build-tnpu] OK: wrote & validated %s (%.2f KiB, bufs=%u, relocs=%u, graphs=%u, gm_pages=%u)\n",
            out_p, (double)cur / 1024.0, vh.n_bufs, vh.n_relocs, vh.n_graphs, vh.gm_text_pages);
    return 0;

io_err:
    perror("write");
    close(fd);
    unlink(tmp_p);
    tripi_v3_bundle_destroy(b);
    return -1;
}

static int parse_int_csv(const char *s, int *out, int max_n) {
    if (!s || !s[0] || !out || max_n <= 0) return -1;
    int n = 0;
    const char *p = s;
    while (*p) {
        if (n >= max_n) return -1;
        char *end = NULL;
        errno = 0;
        long v = strtol(p, &end, 10);
        if (end == p || errno != 0 || v < -2147483647L || v > 2147483647L) return -1;
        out[n++] = (int)v;
        if (*end == ',') {
            p = end + 1;
            if (*p == '\0') return -1;
        } else if (*end == '\0') {
            break;
        } else {
            return -1;
        }
    }
    return n;
}

int main(int argc, char **argv) {
    const char *mode = NULL;
    const char *cache_dir = NULL;
    const char *gguf_path = NULL;
    const char *out_path = NULL;
    const char *geoms_str = NULL;
    const char *ladder_str = NULL;
    const char *aux_str = NULL;
    MoeBuildCfg moe_cfg;
    memset(&moe_cfg, 0, sizeof(moe_cfg));
    bool use_gm = true;
    bool split_mode = false;
    bool self_test = false;
    int global_win = 2048;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) self_test = true;
        else if (strcmp(argv[i], "-V") == 0 || strcmp(argv[i], "--version") == 0) {
            printf("tripi-build-tnpu %s (Pure-C11)\n", TRIPI_VERSION);
            return 0;
        }
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--cache") == 0 && i + 1 < argc) cache_dir = argv[++i];
        else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--gguf") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) gguf_path = argv[++i];
        else if ((strcmp(argv[i], "--out") == 0 || strcmp(argv[i], "-o") == 0) && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--geoms") == 0 && i + 1 < argc) geoms_str = argv[++i];
        else if (strcmp(argv[i], "--ladder") == 0 && i + 1 < argc) ladder_str = argv[++i];
        else if (strcmp(argv[i], "--aux") == 0 && i + 1 < argc) aux_str = argv[++i];
        else if (strcmp(argv[i], "--nl") == 0 && i + 1 < argc) moe_cfg.nl = atoi(argv[++i]);
        else if (strcmp(argv[i], "--H") == 0 && i + 1 < argc) moe_cfg.H = atoi(argv[++i]);
        else if (strcmp(argv[i], "--FF") == 0 && i + 1 < argc) moe_cfg.FF = atoi(argv[++i]);
        else if (strcmp(argv[i], "--NE") == 0 && i + 1 < argc) moe_cfg.NE = atoi(argv[++i]);
        else if (strcmp(argv[i], "--TOPK") == 0 && i + 1 < argc) moe_cfg.TOPK = atoi(argv[++i]);
        else if (strcmp(argv[i], "--split-e") == 0 && i + 1 < argc) moe_cfg.split_e = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chunk-m") == 0 && i + 1 < argc) moe_cfg.chunk_m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-gm") == 0) use_gm = false;
        else if (strcmp(argv[i], "--split") == 0) split_mode = true;
        else if (strcmp(argv[i], "--global-win") == 0 && i + 1 < argc) global_win = atoi(argv[++i]);
        else if (strcmp(argv[i], "--small-m") == 0) setenv("TRIPI_NPU_SMALL_M", "1", 1);
    }

    if (self_test) {
        char err[256];
        if (tripi_v3_self_test(err, sizeof(err)) != 0) {
            fprintf(stderr, "SELF-TEST FAIL: %s\n", err);
            return 1;
        }
        printf("tripi-build-tnpu: Zhouyi V3 toolchain & epilogue self-test PASS\n");
        return 0;
    }

    if (!mode || (!cache_dir && !(strcmp(mode, "moe") == 0 && out_path))) {
        fprintf(stderr,
                "Usage: %s --self-test\n"
                "       %s --mode moe --cache <dir> [--ladder s1,s2,...] [--chunk-m 512] [--no-gm]\n"
                "       %s --mode moe -o <out.tnpu> --nl N --H N --FF N --NE N --TOPK N --split-e N [--ladder ...]\n"
                "       %s --mode dense27b --cache <dir> [--geoms ...] [--no-gm]\n"
                "       %s --mode gemma4 --cache <dir> [-m <model.gguf>] [--geoms ...] [--aux 1,11,21,31,33] [--split] [--global-win 2048|4096|8192] [--no-gm]\n",
                argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    if (strcmp(mode, "moe") == 0) {
        if (ladder_str) {
            moe_cfg.n_ladder = parse_int_csv(ladder_str, moe_cfg.ladder, TRIPI_NPU_MAX_LADDER);
            if (moe_cfg.n_ladder <= 0) { fprintf(stderr, "invalid --ladder\n"); return 1; }
        }
        return build_moe_tnpu(cache_dir, out_path, &moe_cfg, use_gm) == 0 ? 0 : 1;
    }

    if (strcmp(mode, "dense27b") == 0) {
        int gl[TRIPI_NPU_MAX_GEOMS];
        int ng = parse_int_csv(geoms_str ? geoms_str : "1,2,3,4,6,8,24,48", gl, TRIPI_NPU_MAX_GEOMS);
        if (ng <= 0) { fprintf(stderr, "invalid --geoms\n"); return 1; }
        return build_dense27b_tnpu(cache_dir, gl, ng, use_gm) == 0 ? 0 : 1;
    }

    if (strcmp(mode, "gemma4") == 0) {
        int gl[TRIPI_NPU_MAX_GEOMS], al[8];
        int ng = parse_int_csv(geoms_str ? geoms_str : (split_mode ? "1,4,8,12,24,48" : "1,4,8,12"), gl, TRIPI_NPU_MAX_GEOMS);
        int na = -1;
        if (aux_str != NULL) {
            na = (aux_str[0] && strcmp(aux_str, "none") != 0) ? parse_int_csv(aux_str, al, 8) : 0;
            if (na < 0) { fprintf(stderr, "invalid --aux\n"); return 1; }
        }
        if (ng <= 0) { fprintf(stderr, "invalid --geoms\n"); return 1; }
        return build_gemma4_tnpu(cache_dir, gguf_path, gl, ng, al, na, use_gm, split_mode, global_win) == 0 ? 0 : 1;
    }

    if (strcmp(mode, "anima") == 0) {
        int tl[TRIPI_NPU_ANIMA_MAX_TILES];
        int nt = parse_int_csv(geoms_str ? geoms_str : "48,144,288", tl, TRIPI_NPU_ANIMA_MAX_TILES);
        if (nt <= 0) { fprintf(stderr, "invalid --geoms for anima\n"); return 1; }
        return build_anima_tnpu(cache_dir, tl, nt, use_gm) == 0 ? 0 : 1;
    }

    fprintf(stderr, "Unknown --mode %s\n", mode);
    return 1;
}
#endif /* TRIPI_BUILD_TNPU_TEST_ONLY */
